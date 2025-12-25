import pandas as pd
import numpy as np
import asyncio
import httpx
import re
from datetime import datetime
import ast
from sqlalchemy import create_engine, text
import os
from dotenv import load_dotenv
from tqdm.asyncio import tqdm_asyncio  # Для прогресс-баров
import time
import logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

# Загрузка переменных окружения
load_dotenv('/app/python.env')

# Конфигурация
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434")
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://user:password@postgres:5432/recommender_db")
CSV_PATH = "/app/data/datasets/popular-video-games/video-games.csv"  # Путь внутри контейнера

# ===== НОВАЯ КОНСТАНТА: ограничение количества игр =====
MAX_GAMES = 2000  # Для тестирования используем только 500 игр
# ======================================================

# Инициализация подключения к БД
engine = create_engine(DATABASE_URL)

async def clean_and_convert_list_field(field: str) -> list:
    """Надёжное преобразование строковых массивов"""
    if pd.isna(field) or not field or field.strip() in ["[]", "['']", '[""]']:
        return []
    
    try:
        # Пытаемся распарсить как Python-литерал
        return ast.literal_eval(field)
    except:
        # Упрощённая очистка
        cleaned = re.sub(r"[\[\]\"']", "", field).strip()
        return [item.strip() for item in cleaned.split(",") if item.strip() and item.lower() != "nan"]

def parse_release_date(date_str: str) -> datetime.date:
    """Преобразует дату вида \"Feb 25, 2022\" в объект date"""
    if not date_str or pd.isna(date_str):
        return None
    
    try:
        # Обрабатываем разные форматы
        if ',' in date_str:
            return datetime.strptime(date_str, "%b %d, %Y").date()
        elif len(date_str) == 4:  # Только год
            return datetime.strptime(f"Jan 01, {date_str}", "%b %d, %Y").date()
        else:
            return datetime.strptime(f"{date_str}, 01", "%b %Y, %d").date()
    except Exception as e:
        logging.warning(f"⚠️ Ошибка парсинга даты '{date_str}': {e}")
        return None

def parse_metric(value: str) -> int:
    """Преобразует метрики вида \"21K\" в числа"""
    if pd.isna(value) or not value:
        return 0
    
    value = str(value).strip().lower()
    if 'k' in value:
        return int(float(value.replace('k', '')) * 1000)
    elif 'm' in value:
        return int(float(value.replace('m', '')) * 1000000)
    else:
        try:
            return int(float(value))
        except:
            return 0

async def get_embedding(text: str, model: str) -> list:
    logging.debug(f"🧠 Запрос эмбеддинга к Ollama для модели {model}")
    logging.debug(f"💬 Текст (первые 50 символов): {text[:50]}...")
    """Получение эмбеддинга для текста с обработкой ошибок"""
    async with httpx.AsyncClient(timeout=60.0) as client:
        try:
            response = await client.post(
                f"{OLLAMA_URL}/api/embeddings",
                json={"model": model, "prompt": text}
            )
            response.raise_for_status()
            return response.json()["embedding"]
        except Exception as e:
            logging.error(f"❌ Ошибка генерации эмбеддинга для '{text[:20]}...': {str(e)}")
            # Возвращаем нулевой вектор вместо ошибки
            dim = 768 if "nomic" in model else 384
            return [0.0] * dim

async def check_ollama_availability():
    """Проверка, готова ли Ollama к работе"""
    async with httpx.AsyncClient(timeout=10.0) as client:
        for i in range(15):  # Пробуем 15 раз
            try:
                response = await client.get(f"{OLLAMA_URL}")
                if response.status_code == 200:
                    logging.info("✅ Ollama доступна")
                    return True
            except Exception as e:
                logging.debug(f"⏳ Попытка подключения к Ollama {i+1}/15: {str(e)}")
            logging.info(f"⏳ Ollama не готова, попытка {i+1}/15...")
            await asyncio.sleep(3)
        logging.error("❌ Ollama недоступна после 15 попыток")
        return False

async def process_row(row: pd.Series) -> dict:
    logging.debug(f"🔧 Начало обработки игры: {row['Title']}")
    logging.debug(f"📝 Raw Developers: {row['Developers']}")
    logging.debug(f"📅 Raw Release_Date: {row['Release_Date']}")
    """Обработка одной строки CSV и генерация эмбеддингов"""
    # Очистка и преобразование данных
    developers = await clean_and_convert_list_field(row['Developers'])
    platforms = await clean_and_convert_list_field(row['Platforms'])
    genres = await clean_and_convert_list_field(row['Genres'])
    
    release_date = parse_release_date(row['Release_Date'])
    rating = float(row['Rating']) if not pd.isna(row['Rating']) else None
    
    # Статистика
    plays = parse_metric(row['Plays'])
    playing = parse_metric(row['Playing'])
    backlogs = parse_metric(row['Backlogs'])
    wishlist = parse_metric(row['Wishlist'])
    lists = parse_metric(row['Lists'])
    reviews = parse_metric(row['Reviews'])
    
    # Генерация эмбеддингов для nomic-embed-text
    summary_nomic = await get_embedding(row['Summary'], "nomic-embed-text")
    
    combined_text = f"{row['Summary']} Genres: {', '.join(genres)}"
    combined_nomic = await get_embedding(combined_text, "nomic-embed-text")
    
    # Генерация эмбеддингов для all-minilm
    summary_minilm = await get_embedding(row['Summary'], "all-minilm")
    combined_minilm = await get_embedding(combined_text, "all-minilm")
    
    return {
        "title": row['Title'],
        "release_date": release_date,
        "developers": developers,
        "summary": row['Summary'],
        "platforms": platforms,
        "genres": genres,
        "rating": rating,
        "plays": plays,
        "playing": playing,
        "backlogs": backlogs,
        "wishlist": wishlist,
        "lists": lists,
        "reviews": reviews,
        "embedding_summary_nomic": summary_nomic,
        "embedding_combined_nomic": combined_nomic,
        "embedding_summary_minilm": summary_minilm,
        "embedding_combined_minilm": combined_minilm
    }

async def load_data_to_db():
    """Основная функция загрузки данных"""
    print("🚀 Начало загрузки данных из CSV...")
    
    # Проверяем доступность Ollama
    print("🔍 Проверка готовности Ollama...")
    if not await check_ollama_availability():
        raise Exception("Ollama недоступна. Проверьте контейнер ollama.")
    
    # Чтение CSV
    df = pd.read_csv(CSV_PATH, on_bad_lines='skip')
    print(f"✅ Загружено {len(df)} игр из CSV")
    
    # ===== УДАЛЕНИЕ ДУБЛИКАТОВ ПО НАЗВАНИЮ =====
    initial_count = len(df)
    df = df.drop_duplicates(subset=['Title'], keep='first')
    duplicates_removed = initial_count - len(df)
    if duplicates_removed > 0:
        print(f"🧹 Удалено {duplicates_removed} дубликатов по названию игр")
    # ==========================================
    
    # ===== ОГРАНИЧЕНИЕ КОЛИЧЕСТВА ИГР =====
    if len(df) > MAX_GAMES:
        df = df.head(MAX_GAMES)
        print(f"⚠️  Датасет ограничен до {MAX_GAMES} игр для тестирования")
    # =====================================
    
    # Обработка данных
    print("🧹 Очистка и преобразование данных...")
    processed_games = []
    
    # Используем tqdm для прогресс-бара
    for _, row in tqdm_asyncio(df.iterrows(), total=len(df), desc="Обработка игр"):
        try:
            game_data = await process_row(row)
            processed_games.append(game_data)
        except Exception as e:
            logging.error(f"❌ Ошибка обработки игры '{row['Title']}': {str(e)}")
            continue
    
    print(f"✅ Обработано {len(processed_games)} игр")
    
    # Загрузка в БД
    print("💾 Загрузка данных в PostgreSQL...")
    start_time = time.time()
    
    try:
        with engine.connect() as conn:
            # ===== НАДЕЖНАЯ ОЧИСТКА ТАБЛИЦЫ =====
            print("🗑️  Очистка таблицы games...")
            conn.execute(text("DELETE FROM games"))
            conn.commit()
            print("✅ Таблица games полностью очищена")
            # ===================================
            
            # ===== ИСПОЛЬЗУЕМ UPSERT ВМЕСТО ПРОСТОГО INSERT =====
            insert_query = """
            INSERT INTO games (
                title, release_date, developers, summary, platforms, genres,
                rating, plays, playing, backlogs, wishlist, lists, reviews,
                embedding_summary_nomic, embedding_combined_nomic,
                embedding_summary_minilm, embedding_combined_minilm
            ) VALUES (
                :title, :release_date, :developers, :summary, :platforms, :genres,
                :rating, :plays, :playing, :backlogs, :wishlist, :lists, :reviews,
                CAST(:embedding_summary_nomic AS vector),
                CAST(:embedding_combined_nomic AS vector),
                CAST(:embedding_summary_minilm AS vector),
                CAST(:embedding_combined_minilm AS vector)
            )
            ON CONFLICT (title) DO UPDATE SET
                release_date = EXCLUDED.release_date,
                developers = EXCLUDED.developers,
                summary = EXCLUDED.summary,
                platforms = EXCLUDED.platforms,
                genres = EXCLUDED.genres,
                rating = EXCLUDED.rating,
                plays = EXCLUDED.plays,
                playing = EXCLUDED.playing,
                backlogs = EXCLUDED.backlogs,
                wishlist = EXCLUDED.wishlist,
                lists = EXCLUDED.lists,
                reviews = EXCLUDED.reviews,
                embedding_summary_nomic = EXCLUDED.embedding_summary_nomic,
                embedding_combined_nomic = EXCLUDED.embedding_combined_nomic,
                embedding_summary_minilm = EXCLUDED.embedding_summary_minilm,
                embedding_combined_minilm = EXCLUDED.embedding_combined_minilm
            """
            # ===================================================
            
            # Пакетная вставка
            batch_size = 50
            for i in tqdm_asyncio(range(0, len(processed_games), batch_size), desc="Загрузка в БД"):
                batch = processed_games[i:i+batch_size]
                
                # Преобразуем векторы в строки для PostgreSQL
                for game in batch:
                    for emb_key in [
                        'embedding_summary_nomic', 'embedding_combined_nomic',
                        'embedding_summary_minilm', 'embedding_combined_minilm'
                    ]:
                        emb = game[emb_key]
                        game[emb_key] = f"[{','.join(f'{x:.10f}' for x in emb)}]"
                
                conn.execute(text(insert_query), batch)
                conn.commit()
        
        total_time = time.time() - start_time
        print(f"✅ Загружено {len(processed_games)} игр за {total_time:.2f} секунд")
        print(f"⚡ Средняя скорость: {len(processed_games)/total_time:.2f} игр/сек")
        
        # ===== ДОПОЛНИТЕЛЬНАЯ СТАТИСТИКА ДЛЯ ОТЧЁТА =====
        print("\n📊 Статистика для лабораторной работы:")
        print(f"- Всего обработано игр: {len(processed_games)}")
        print(f"- Среднее время на игру: {total_time/len(processed_games):.2f} сек")
        print(f"- Использовано моделей: nomic-embed-text (768D) + all-minilm (384D)")
        print(f"- Типы эмбеддингов: только описание + описание с жанрами")
        # ===============================================
        
    except Exception as e:
        logging.exception("❌ Критическая ошибка при загрузке в БД")
        print(f"❌ Критическая ошибка при загрузке в БД: {str(e)}")
        raise

if __name__ == "__main__":
    asyncio.run(load_data_to_db())