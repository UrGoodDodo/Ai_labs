# backend_lab3/services/db_search.py
import os
import httpx
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy import text

class GameSearcher:
    def __init__(self):
        self.db_url = os.getenv(
            "DATABASE_URL", 
            "postgresql+asyncpg://user:password@postgres:5432/recommender_db"
        )
        self.engine = create_async_engine(self.db_url, echo=False)
        self.AsyncSessionLocal = sessionmaker(
            self.engine, class_=AsyncSession, expire_on_commit=False
        )
        
        # Базовый URL Ollama (убираем /api/chat из URL)
        ollama_base = os.getenv("OLLAMA_URL", "http://ollama:11434")
        self.ollama_base_url = ollama_base.replace("/api/chat", "").rstrip("/")
        
        # Настройки эмбеддингов по умолчанию
        self.default_embedding_model = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
        self.embedding_type = os.getenv("EMBEDDING_TYPE", "combined")
        self.embedding_model = self.default_embedding_model
        self.embedding_column = self._get_embedding_column()
    
    def _get_embedding_column(self):
        """Определяет имя колонки эмбеддингов в БД на основе текущей модели"""
        model_prefix = "nomic" if "nomic" in self.embedding_model.lower() else "minilm"
        type_suffix = "combined" if self.embedding_type == "combined" else "summary"
        return f"embedding_{type_suffix}_{model_prefix}"
    
    async def get_embedding(self, text: str, model: str = None) -> list:
        """
        Генерация эмбеддинга для текста через Ollama.
        model: если указан, используется вместо self.embedding_model
        """
        use_model = model or self.embedding_model
        async with httpx.AsyncClient(timeout=30.0) as client:
            try:
                response = await client.post(
                    f"{self.ollama_base_url}/api/embeddings",
                    json={"model": use_model, "prompt": text}
                )
                response.raise_for_status()
                embedding = response.json()["embedding"]
                return embedding
            except Exception as e:
                print(f"❌ Ошибка генерации эмбеддинга (model={use_model}): {str(e)}")
                # Возвращаем нулевой вектор соответствующей размерности
                dim = 768 if "nomic" in use_model.lower() else 384
                return [0.0] * dim
    
    async def search_games(self, short_query: str, limit: int = 5, model: str = None) -> list:
        """
        Поиск игр по эмбеддингу запроса.
        model: если указан, временно меняет модель эмбеддингов для этого поиска
        """
        original_model = self.embedding_model  # Сохраняем исходную модель
        
        try:
            # Если передана модель - временно меняем
            if model:
                self.embedding_model = model
                self.embedding_column = self._get_embedding_column()
                print(f"🔧 [DB_SEARCH] Using model: {model}, column: {self.embedding_column}")

            # Генерируем эмбеддинг с текущей моделью
            embedding = await self.get_embedding(short_query, self.embedding_model)
            embedding_str = "[" + ",".join(f"{x:.10f}" for x in embedding) + "]"

            async with self.AsyncSessionLocal() as session:
                result = await session.execute(
                    text(f"""
                    SELECT 
                        title AS name,
                        array_to_string(genres, ', ') AS genre,
                        summary AS description,
                        (1 - ({self.embedding_column} <=> :embedding)) AS similarity
                    FROM games
                    ORDER BY {self.embedding_column} <=> :embedding
                    LIMIT :limit
                    """),
                    {"embedding": embedding_str, "limit": limit}
                )
                rows = result.fetchall()

            games = [
                {
                    "name": row[0],
                    "genre": row[1] or "Unknown",
                    "description": (row[2][:200] + "...") if row[2] and len(row[2]) > 200 else (row[2] or "No description"),
                    "similarity": float(row[3]) if row[3] is not None else 0.0
                }
                for row in rows
            ]

            print(f"[DEBUG] RAG search results ({len(games)} games) using {self.embedding_model}:")
            for i, g in enumerate(games, 1):
                print(f" {i}. {g['name']} ({g['genre']}), similarity={g['similarity']:.4f}")
                print(f"    Description: {g['description'][:100]}...")

            return games

        except Exception as e:
            print(f"❌ Ошибка поиска в БД (model={self.embedding_model}): {str(e)}")
            print(f"[DEBUG] SQL Query attempted on column: {self.embedding_column}")
            return []

        finally:
            # Всегда возвращаем исходную модель
            self.embedding_model = original_model
            self.embedding_column = self._get_embedding_column()