import httpx
import asyncio
import numpy as np
from sqlalchemy import create_engine, text
import pandas as pd
import os
from dotenv import load_dotenv
import argparse
from datetime import datetime

# Загрузка переменных окружения
load_dotenv('python.env')

# Конфигурация
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://user:password@localhost:5432/recommender_db")
MODEL_NAME = os.getenv("MODEL_NAME", "nomic-embed-text")

def format_game_result(game):
    """Форматирование результата для вывода"""
    return f"""
🎮 {game['title']}
⭐ Рейтинг: {game['rating'] if game['rating'] else 'N/A'}
📅 Дата выхода: {game['release_date'].strftime('%Y-%m-%d') if game['release_date'] else 'N/A'}
👥 Разработчики: {', '.join(game['developers']) if game['developers'] else 'N/A'}
🎮 Платформы: {', '.join(game['platforms']) if game['platforms'] else 'N/A'}
🎯 Жанры: {', '.join(game['genres']) if game['genres'] else 'N/A'}
📝 Количество отзывов: {game['reviews'] if game['reviews'] else 'N/A'}
📊 Сходство: {game['similarity']:.4f}
    """

async def get_embedding(text: str) -> list:
    """Получение эмбеддинга для текста"""
    async with httpx.AsyncClient(timeout=30.0) as client:
        try:
            response = await client.post(
                f"{OLLAMA_URL}/api/embeddings",
                json={"model": MODEL_NAME, "prompt": text}
            )
            response.raise_for_status()
            return response.json()["embedding"]
        except Exception as e:
            print(f"❌ Ошибка при генерации эмбеддинга: {e}")
            raise

def find_similar_games(embedding: list, limit: int = 10, exclude_title: str = None):
    """Поиск похожих игр в базе данных"""
    engine = create_engine(DATABASE_URL)
    
    try:
        with engine.connect() as conn:
            # Преобразуем embedding в строку для PostgreSQL vector
            embedding_str = '[' + ','.join(f'{x:.10f}' for x in embedding) + ']'
            
            # Базовый запрос для поиска похожих игр
            query = """
            SELECT 
                id, title, release_date, developers, summary, platforms, genres,
                rating, plays, playing, backlogs, wishlist, lists, reviews,
                1 - (embedding <=> CAST(:embedding AS vector)) as similarity
            FROM games
            WHERE 1=1
            """
            
            params = {"embedding": embedding_str, "limit": limit}
            
            # Исключаем конкретную игру, если нужно
            if exclude_title:
                query += " AND title != :exclude_title"
                params["exclude_title"] = exclude_title
            
            # Сортировка по сходству
            query += """
            ORDER BY embedding <=> CAST(:embedding AS vector)
            LIMIT :limit
            """
            
            results = conn.execute(text(query), params).fetchall()
            
            # Преобразуем результаты в словари
            games = []
            for row in results:
                game_dict = {
                    'id': row.id,
                    'title': row.title,
                    'release_date': row.release_date,
                    'developers': row.developers,
                    'summary': row.summary,
                    'platforms': row.platforms,
                    'genres': row.genres,
                    'rating': row.rating,
                    'plays': row.plays,
                    'playing': row.playing,
                    'backlogs': row.backlogs,
                    'wishlist': row.wishlist,
                    'lists': row.lists,
                    'reviews': row.reviews,
                    'similarity': float(row.similarity) if row.similarity else 0.0
                }
                games.append(game_dict)
            
            return games
    
    except Exception as e:
        print(f"❌ Ошибка при поиске похожих игр: {e}")
        return []

async def recommend_by_description(description: str, limit: int = 10):
    """Рекомендация игр по описанию"""
    print(f"🔍 Генерация эмбеддинга для описания...")
    print(f"📝 \"{description[:100]}...\"")
    
    try:
        # Получаем эмбеддинг для описания
        embedding = await get_embedding(description)
        
        print(f"✅ Эмбеддинг сгенерирован. Поиск похожих игр...")
        
        # Ищем похожие игры
        similar_games = find_similar_games(embedding, limit)
        
        if not similar_games:
            print("❌ Не найдено похожих игр")
            return []
        
        print(f"\n🎯 Найдено {len(similar_games)} похожих игр:\n")
        
        # Выводим результаты
        for i, game in enumerate(similar_games, 1):
            print(f"{i}. {format_game_result(game)}")
        
        return similar_games
    
    except Exception as e:
        print(f"❌ Ошибка в процессе рекомендации: {e}")
        return []

async def recommend_by_game_title(title: str, limit: int = 10):
    """Рекомендация игр по названию существующей игры"""
    engine = create_engine(DATABASE_URL)
    
    try:
        with engine.connect() as conn:
            # Ищем игру по названию
            game = conn.execute(text("""
                SELECT id, title, embedding 
                FROM games 
                WHERE title ILIKE :title 
                LIMIT 1
            """), {"title": f"%{title}%"}).fetchone()
            
            if not game:
                print(f"❌ Игра с названием '{title}' не найдена в базе")
                return []
            
            print(f"🎮 Найдена игра: {game.title}")
            print(f"🔍 Поиск похожих игр...")
            
            # Ищем похожие игры, исключая саму игру
            similar_games = find_similar_games(game.embedding, limit, exclude_title=game.title)
            
            if not similar_games:
                print("❌ Не найдено похожих игр")
                return []
            
            print(f"\n🎯 Рекомендации для игры '{game.title}':\n")
            
            # Выводим результаты
            for i, game in enumerate(similar_games, 1):
                print(f"{i}. {format_game_result(game)}")
            
            return similar_games
    
    except Exception as e:
        print(f"❌ Ошибка при поиске игры: {e}")
        return []

async def main():
    """Основная функция с аргументами командной строки"""
    parser = argparse.ArgumentParser(description='Рекомендательная система для видеоигр')
    parser.add_argument('--description', type=str, help='Описание игры для поиска похожих')
    parser.add_argument('--game', type=str, help='Название игры для получения рекомендаций')
    parser.add_argument('--limit', type=int, default=5, help='Количество рекомендаций (по умолчанию: 5)')
    
    args = parser.parse_args()
    
    if args.description:
        await recommend_by_description(args.description, args.limit)
    elif args.game:
        await recommend_by_game_title(args.game, args.limit)
    else:
        # Интерактивный режим
        print("🎮 Добро пожаловать в рекомендательную систему для видеоигр!")
        print("Выберите режим:")
        print("1. Поиск по описанию")
        print("2. Рекомендации по названию игры")
        
        choice = input("\nВаш выбор (1/2): ").strip()
        
        if choice == '1':
            description = input("\nВведите описание игры: ").strip()
            limit = int(input("Количество рекомендаций (по умолчанию 5): ") or "5")
            await recommend_by_description(description, limit)
        elif choice == '2':
            game_title = input("\nВведите название игры: ").strip()
            limit = int(input("Количество рекомендаций (по умолчанию 5): ") or "5")
            await recommend_by_game_title(game_title, limit)
        else:
            print("❌ Неверный выбор. Используйте --description или --game для прямого поиска.")

if __name__ == "__main__":
    asyncio.run(main())