# backend_lab3/main.py
from fastapi import FastAPI, HTTPException
import httpx
import os
import json
import re
from services.prompt_manager import PromptManager
from services.db_search import GameSearcher
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession
from sqlalchemy.orm import sessionmaker
from sqlalchemy import text
import logging
from tenacity import retry, stop_after_attempt, wait_exponential

# Настройка логирования
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Настройки
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql+asyncpg://user:password@postgres:5432/recommender_db")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434").rstrip("/")

app = FastAPI()
prompt_manager = PromptManager()
CHAT_SESSIONS = {}

# Модель запроса без use_rag (агент сам решает!)
class ChatRequest(BaseModel):
    user_message: str
    session_id: str = "default"

# Настройка БД
engine = None
AsyncSessionLocal = None

@app.on_event("startup")
async def startup_event():
    """Инициализация БД при запуске"""
    global engine, AsyncSessionLocal
    try:
        engine = create_async_engine(DATABASE_URL, echo=False)
        AsyncSessionLocal = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
        
        # Проверка подключения
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        logger.info("✅ PostgreSQL connection established")
    except Exception as e:
        logger.error(f"🔥 CRITICAL: Database connection failed: {str(e)}")
        raise

@app.get("/health")
def health_check():
    return {"status": "ok", "service": "backend_lab3"}

@app.get("/ollama/test")
async def test_ollama_connection():
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            # Проверяем базовый URL
            base_url = OLLAMA_URL.replace("/api/chat", "").rstrip("/")
            logger.info(f"Testing Ollama base URL: {base_url}")
            
            # Проверяем не-streaming режим
            test_resp = await client.post(
                f"{base_url}/api/chat",
                json={
                    "model": "llama3.1:8b",
                    "messages": [{"role": "user", "content": "Say 'test' in JSON format"}],
                    "stream": False,
                    "format": "json",
                    "options": {"temperature": 0.0}
                },
                timeout=30.0
            )
            test_resp.raise_for_status()
            test_data = test_resp.json()
            
            raw_content = test_data["message"]["content"]
            logger.info(f"Ollama test raw response: {raw_content}")
            
            return {
                "status": "ok",
                "ollama_url": OLLAMA_URL,
                "test_response": raw_content,
                "streaming_disabled": True
            }
    except Exception as e:
        logger.error(f"Ollama test failed: {str(e)}")
        return {
            "status": "error",
            "ollama_url": OLLAMA_URL,
            "error": str(e),
            "suggestion": "Check if Ollama container is running and accessible"
        }

@app.get("/db/test")
async def test_db():
    if not engine:
        raise HTTPException(503, "Database engine not initialized")
    
    try:
        async with AsyncSessionLocal() as session:
            result = await session.execute(text("SELECT COUNT(*) FROM games"))
            count = result.scalar()
            return {"games_count": count, "status": "ok"}
    except Exception as e:
        logger.error(f"[DB ERROR] {str(e)}")
        raise HTTPException(500, f"Database error: {str(e)}")

def clean_json_response(response_text: str) -> str:
    """Очистка ответа LLM от лишних символов перед парсингом JSON"""
    # Удаляем Markdown-блоки кода
    cleaned = response_text.strip()
    cleaned = re.sub(r'^```json\s*', '', cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'\s*```$', '', cleaned)
    
    # Ищем первый валидный JSON объект
    start_idx = cleaned.find('{')
    end_idx = cleaned.rfind('}') + 1
    
    if start_idx == -1 or end_idx == 0:
        logger.warning(f"No JSON structure found. Raw content: {response_text[:100]}...")
        return cleaned
    
    json_str = cleaned[start_idx:end_idx]
    
    # Дополнительная очистка от невалидных символов
    json_str = re.sub(r'[^\x00-\x7F]+', '', json_str)  # Удаляем non-ASCII символы
    json_str = re.sub(r'\\n', ' ', json_str)  # Заменяем переносы строк
    
    return json_str

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
async def safe_ollama_request(client, url, payload):
    """Безопасный запрос к Ollama с retry-логикой"""
    logger.debug(f"Ollama request payload: {json.dumps(payload, indent=2)}")
    
    try:
        response = await client.post(url, json=payload, timeout=120.0)
        response.raise_for_status()
        
        # Логируем сырые данные для отладки
        raw_response = response.text
        logger.debug(f"Ollama raw response: {raw_response[:200]}...")
        
        return response.json()
    except httpx.HTTPStatusError as e:
        logger.error(f"HTTP error from Ollama: {e.response.status_code}")
        logger.error(f"Response content: {e.response.text[:200]}...")
        raise
    except Exception as e:
        logger.error(f"Unexpected error in Ollama request: {str(e)}")
        raise

def extract_two_channel(decision_data: dict, fallback_text: str):
    """
    Извлекает two-channel запрос из reasoning-ответа LLM.
    """
    short_query = (
        decision_data.get("semantic_query")
        or decision_data.get("short_semantic_query")
        or decision_data.get("action", {}).get("arguments", {}).get("query")
        or fallback_text
    )

    full_preferences = (
        decision_data.get("full_preferences")
        or decision_data.get("preferences")
        or fallback_text
    )

    return short_query.strip(), full_preferences.strip()

@app.post("/chat")
async def chat_endpoint(request: ChatRequest):
    user_message = request.user_message.strip()
    session_id = request.session_id

    if not user_message:
        raise HTTPException(400, "Empty user message")

    try:
        # -----------------------------
        # Session init
        # -----------------------------
        if session_id not in CHAT_SESSIONS:
            CHAT_SESSIONS[session_id] = []

        CHAT_SESSIONS[session_id].append({
            "role": "user",
            "content": user_message
        })

        history_text = "\n".join(
            f"{m['role'].title()}: {m['content']}"
            for m in CHAT_SESSIONS[session_id][-10:]
        )

        # -----------------------------
        # STEP 1 — AGENT REASONING
        # -----------------------------
        reasoning_prompt = prompt_manager.get_reasoning_prompt(
            user_input=user_message,
            history=history_text
        )

        async with httpx.AsyncClient(timeout=60.0) as client:
            base_url = OLLAMA_URL.replace("/api/chat", "").rstrip("/")
            reasoning_resp = await safe_ollama_request(
                client,
                f"{base_url}/api/chat",
                {
                    "model": "llama3.1:8b",
                    "messages": [
                        {"role": "system", "content": reasoning_prompt},
                        {"role": "user", "content": user_message}
                    ],
                    "stream": False,
                    "format": "json",
                    "options": {"temperature": 0.1, "num_ctx": 4096}
                }
            )

        raw_reasoning = reasoning_resp["message"]["content"]
        cleaned_reasoning = clean_json_response(raw_reasoning)

        try:
            decision_data = json.loads(cleaned_reasoning)
        except json.JSONDecodeError:
            decision_data = {
                "thoughts": "Fallback reasoning",
                "action": {
                    "name": "search_games",
                    "arguments": {
                        "query": user_message,
                        "limit": 3,
                        "embedding_model": "nomic-embed-text"
                    }
                }
            }

        thoughts = decision_data.get("thoughts", "")
        action = decision_data.get("action", {})
        action_name = action.get("name", "search_games")
        action_args = action.get("arguments", {})

        logger.info(f"[AGENT] Action={action_name} | Thoughts={thoughts}")

        # -----------------------------
        # STEP 2 — ASK QUESTION
        # -----------------------------
        if action_name == "ask_question":
            question = action_args.get(
                "question",
                "Could you clarify your preferences?"
            )

            CHAT_SESSIONS[session_id].append({
                "role": "assistant",
                "content": question
            })

            return {
                "response": question,
                "steps": {
                    "action": "ask_question",
                    "reasoning": thoughts
                }
            }

        # -----------------------------
        # STEP 3 — TWO-CHANNEL EXTRACTION
        # -----------------------------
        short_query, full_preferences = extract_two_channel(
            decision_data,
            user_message
        )

        logger.info(
            f"[TWO-CHANNEL] short='{short_query}' | full='{full_preferences[:80]}...'"
        )

        # -----------------------------
        # STEP 4 — VECTOR SEARCH (TOOL)
        # -----------------------------
        searcher = GameSearcher()

        rag_results = await searcher.search_games(
            short_query=short_query,
            limit=action_args.get("limit", 3),
            model=action_args.get("embedding_model", "nomic-embed-text")
        )

        logger.info(f"[VECTOR SEARCH] Found {len(rag_results)} games")

        # -----------------------------
        # STEP 5 — RAG GENERATION
        # -----------------------------
        rag_prompt = prompt_manager.get_rag_prompt(
            user_preferences=full_preferences,
            rag_results=rag_results,
            history=history_text
        )

        async with httpx.AsyncClient(timeout=120.0) as client:
            base_url = OLLAMA_URL.replace("/api/chat", "").rstrip("/")
            rag_resp = await safe_ollama_request(
                client,
                f"{base_url}/api/chat",
                {
                    "model": "llama3.1:8b",
                    "messages": [
                        {"role": "system", "content": rag_prompt},
                        {
                            "role": "user",
                            "content": "Return STRICT JSON with explanation and recommendations."
                        }
                    ],
                    "stream": False,
                    "format": "json",
                    "options": {"temperature": 0.3, "num_ctx": 4096}
                }
            )

        raw_rag = rag_resp["message"]["content"]
        cleaned_rag = clean_json_response(raw_rag)

        try:
            rag_data = json.loads(cleaned_rag)
        except json.JSONDecodeError:
            rag_data = {
                "explanation": "Here are some games you may enjoy:",
                "recommendations": [
                    {
                        "name": g["name"],
                        "reason": f"Matches your interest in {short_query}",
                        "similarity": g["similarity"],
                        "genre": g["genre"]
                    }
                    for g in rag_results
                ]
            }

        explanation = rag_data.get("explanation", "")
        recommendations = rag_data.get("recommendations", [])[:3]

        CHAT_SESSIONS[session_id].append({
            "role": "assistant",
            "content": explanation
        })

        # -----------------------------
        # FINAL RESPONSE
        # -----------------------------
        return {
            "explanation": explanation,
            "recommendations": recommendations,
            "query_used": {
                "short_semantic_query": short_query,
                "full_preference_text": full_preferences
            },
            "steps": {
                "reasoning": thoughts,
                "action": "search_games",
                "tools_used": ["vector_search"],
                "games_found": len(rag_results)
            }
        }

    except Exception as e:
        logger.exception(e)
        error_msg = f"{type(e).__name__}: {str(e)}"

        return {
            "response": f"❌ Error: {error_msg}",
            "steps": {
                "error": error_msg
            }
        }

@app.post("/llm/test")
async def test_llm(prompt: str):
    async with httpx.AsyncClient(timeout=30.0) as client:
        base_url = OLLAMA_URL.replace("/api/chat", "").rstrip("/")
        try:
            response = await client.post(
                f"{base_url}/api/chat",
                json={
                    "model": "llama3.1:8b",
                    "messages": [
                        {"role": "system", "content": "You are a helpful assistant."},
                        {"role": "user", "content": prompt}
                    ],
                    "stream": False,
                    "options": {"temperature": 0.7}
                },
                timeout=30.0
            )
            response.raise_for_status()
            return response.json()
        except Exception as e:
            logger.error(f"LLM test failed: {str(e)}")
            return {"error": str(e)}