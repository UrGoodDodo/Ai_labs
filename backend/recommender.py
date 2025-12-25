from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Dict, Optional
import httpx
import os
from sqlalchemy import create_engine, text
import numpy as np
from dotenv import load_dotenv

# Load environment variables
load_dotenv('/app/python.env')

# Config
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434")
DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL not set")

app = FastAPI(title="Game Recommender API")


# =====================================================================
#  Data Models
# =====================================================================

class RecommendationRequest(BaseModel):
    description: Optional[str] = None
    game_title: Optional[str] = None
    model: str = "nomic-embed-text"
    data_type: str = "combined"
    distance_metric: str = "cosine"  # cosine, l2, ip
    limit: int = 5


class GameResponse(BaseModel):
    id: int
    title: str
    release_date: Optional[str]
    developers: List[str]
    summary: str
    platforms: List[str]
    genres: List[str]
    rating: Optional[float]
    similarity: float


# =====================================================================
#  Embedding Helpers
# =====================================================================

async def get_embedding(text: str, model: str) -> List[float]:
    """Send text to Ollama and obtain embedding"""
    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            r = await client.post(
                f"{OLLAMA_URL}/api/embeddings",
                json={"model": model, "prompt": text}
            )
            r.raise_for_status()
            return r.json()["embedding"]
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Ollama error: {str(e)}")


def get_embedding_column(model: str, data_type: str) -> str:
    """Select the correct pgvector column"""
    model_map = {
        "nomic-embed-text": "nomic",
        "all-minilm": "minilm"
    }

    key = model_map.get(model, "nomic")

    if data_type == "summary":
        return f"embedding_summary_{key}"
    else:
        return f"embedding_combined_{key}"


def get_distance_operator(metric: str) -> str:
    """pgvector operator"""
    operators = {
        "cosine": "<=>",  # cosine distance
        "l2": "<->",      # Euclidean
        "ip": "<#>"       # inner product (negative -> larger similarity)
    }
    return operators.get(metric, "<=>")


# =====================================================================
#  Core Similarity Search
# =====================================================================

def find_similar_games(
    embedding: List[float],
    embedding_column: str,
    distance_metric: str,
    limit: int = 10,
    exclude_title: Optional[str] = None
) -> List[Dict]:

    engine = create_engine(DATABASE_URL)
    op = get_distance_operator(distance_metric)
    epsilon = 1e-9

    with engine.connect() as conn:

        # Convert embedding to PostgreSQL vector text format
        emb_str = "[" + ",".join(f"{x:.10f}" for x in embedding) + "]"

        # ----------------------------------------------------------
        #  1) Global distance MIN/MAX across the entire DB
        # ----------------------------------------------------------
        range_query = f"""
            SELECT 
                MIN({embedding_column} {op} CAST(:emb AS vector)) AS min_d,
                MAX({embedding_column} {op} CAST(:emb AS vector)) AS max_d
            FROM games
        """

        minmax = conn.execute(text(range_query), {"emb": emb_str}).fetchone()

        global_min = minmax.min_d
        global_max = minmax.max_d

        if global_min is None or global_max is None:
            return []

        # ----------------------------------------------------------
        #  2) Query closest N games
        # ----------------------------------------------------------
        query = f"""
            SELECT
                id, title, release_date, developers, summary, platforms, genres,
                rating,
                {embedding_column} {op} CAST(:emb AS vector) AS distance
            FROM games
            WHERE 1=1
        """

        params = {"emb": emb_str, "limit": limit}

        if exclude_title:
            query += " AND title != :exclude"
            params["exclude"] = exclude_title

        query += f"""
            ORDER BY {embedding_column} {op} CAST(:emb AS vector)
            LIMIT :limit
        """

        rows = conn.execute(text(query), params).fetchall()

        if not rows:
            return []

        # ----------------------------------------------------------
        #  3) Normalize similarity
        # ----------------------------------------------------------
        results = []

        for row in rows:
            d = float(row.distance)

            # Cosine distance: lower → higher similarity
            if distance_metric == "cosine":
                # cosine distance ∈ [0..2], but typical ∈ [0..1]
                similarity = 1 - d
                similarity = max(0.0, min(1.0, similarity))

            else:
                # l2 and ip use global min/max normalization
                if abs(global_max - global_min) < epsilon:
                    similarity = 1.0
                else:
                    normalized = (d - global_min) / (global_max - global_min)
                    similarity = 1 - normalized  # closer → more similar
                    similarity = max(0.0, min(1.0, similarity))

            results.append({
                "id": row.id,
                "title": row.title,
                "release_date": row.release_date.strftime('%Y-%m-%d') if row.release_date else None,
                "developers": row.developers or [],
                "summary": row.summary,
                "platforms": row.platforms or [],
                "genres": row.genres or [],
                "rating": row.rating,
                "similarity": similarity,
                "raw_distance": d,
                "global_min": global_min,
                "global_max": global_max,
            })

        return results


# =====================================================================
#  API
# =====================================================================

@app.get("/")
async def root():
    return {"message": "Game Recommender API is running!"}


@app.get("/games/titles")
async def get_game_titles():
    """Return list of game titles for UI"""
    engine = create_engine(DATABASE_URL)
    with engine.connect() as conn:
        rows = conn.execute(text("SELECT title FROM games ORDER BY title LIMIT 200")).fetchall()
        return [r[0] for r in rows]


@app.post("/recommend/description", response_model=List[GameResponse])
async def recommend_by_description(req: RecommendationRequest):

    if not req.description:
        raise HTTPException(status_code=400, detail="Description is required")

    embedding = await get_embedding(req.description, req.model)
    column = get_embedding_column(req.model, req.data_type)

    results = find_similar_games(
        embedding=embedding,
        embedding_column=column,
        distance_metric=req.distance_metric,
        limit=req.limit
    )

    if not results:
        raise HTTPException(status_code=404, detail="No similar games found")

    return results


@app.post("/recommend/game", response_model=List[GameResponse])
async def recommend_by_game_title(req: RecommendationRequest):

    if not req.game_title:
        raise HTTPException(status_code=400, detail="Game title is required")

    engine = create_engine(DATABASE_URL)

    # --------------------------------------------------------------
    #  Fetch the game from DB
    # --------------------------------------------------------------
    with engine.connect() as conn:
        game = conn.execute(text("""
            SELECT id, title, summary, genres,
                   embedding_summary_nomic, embedding_combined_nomic,
                   embedding_summary_minilm, embedding_combined_minilm
            FROM games 
            WHERE title ILIKE :title
            LIMIT 1
        """), {"title": f"%{req.game_title}%"}).fetchone()

    if not game:
        raise HTTPException(status_code=404, detail=f"Game '{req.game_title}' not found")

    # --------------------------------------------------------------
    #  Select embedding
    # --------------------------------------------------------------
    col = get_embedding_column(req.model, req.data_type)

    if col == "embedding_summary_nomic":
        embedding = game.embedding_summary_nomic

    elif col == "embedding_combined_nomic":
        combined_text = f"{game.summary} Genres: {', '.join(game.genres or [])}"
        embedding = await get_embedding(combined_text, req.model)

    elif col == "embedding_summary_minilm":
        embedding = game.embedding_summary_minilm

    elif col == "embedding_combined_minilm":
        combined_text = f"{game.summary} Genres: {', '.join(game.genres or [])}"
        embedding = await get_embedding(combined_text, req.model)

    else:
        raise HTTPException(status_code=400, detail=f"Invalid embedding column: {col}")

    # --------------------------------------------------------------
    #  Find similar
    # --------------------------------------------------------------
    results = find_similar_games(
        embedding=embedding,
        embedding_column=col,
        distance_metric=req.distance_metric,
        limit=req.limit,
        exclude_title=game.title
    )

    if not results:
        raise HTTPException(status_code=404, detail="No similar games found")

    return results


# =====================================================================
#  Docker Launch
# =====================================================================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
