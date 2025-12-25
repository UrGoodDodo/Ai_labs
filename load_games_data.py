import pandas as pd
import numpy as np
import httpx
import asyncio
from sqlalchemy import create_engine, text
from tqdm import tqdm
import time
import os
import re
import ast
from datetime import datetime
from dotenv import load_dotenv
import sys

# Загрузка переменных окружения из python.env
load_dotenv('python.env')  # Указываем явный путь к файлу

# Конфигурация (остальное содержимое скрипта остается без изменений)
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://user:password@localhost:5432/recommender_db")
DATASET_PATH = os.getenv("DATASET_PATH", "data/datasets/popular-video-games/video-games.csv")
MODEL_NAME = os.getenv("MODEL_NAME", "nomic-embed-text")
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "20"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))

print("⚙️ Загружены настройки из python.env")
print(f"📊 Путь к датасету: {DATASET_PATH}")
print(f"🤖 Модель эмбеддингов: {MODEL_NAME}")

def clean_k_values(value):
    """Конвертирует значения вида '21K', '4.1K' в числа"""
    if pd.isna(value) or value == '':
        return None
    
    value = str(value).strip().upper()
    if 'K' in value:
        try:
            num = float(value.replace('K', '').strip())
            return int(num * 1000)
        except ValueError:
            return None
    else:
        try:
            return int(float(value))
        except (ValueError, TypeError):
            return None

def parse_list_field(field_value):
    """Парсит поля вида \"['item1', 'item2']\" в Python список"""
    if pd.isna(field_value) or field_value.strip() in ['[]', '', 'nan']:
        return []
    
    field_value = field_value.strip()
    
    # Попытка распарсить как Python список
    try:
        # Заменяем одинарные кавычки на двойные для корректного парсинга
        field_value = field_value.replace("'", '"')
        return ast.literal_eval(field_value)
    except (SyntaxError, ValueError):
        pass
    
    # Альтернативный метод: ручной парсинг
    try:
        # Удаляем квадратные скобки
        field_value = field_value.strip('[]').strip()
        if not field_value:
            return []
        
        # Разделяем по запятым, но учитываем кавычки
        items = []
        current = ''
        in_quotes = False
        
        for char in field_value:
            if char == '"':
                in_quotes = not in_quotes
            elif char == ',' and not in_quotes:
                items.append(current.strip().strip('"').strip("'").strip())
                current = ''
            else:
                current += char
        
        if current.strip():
            items.append(current.strip().strip('"').strip("'").strip())
        
        return [item for item in items if item]
    except Exception as e:
        print(f"⚠️ Ошибка при парсинге списка '{field_value}': {e}")
        return []

def parse_release_date(date_str):
    """Парсит дату в формате 'Feb 25, 2022'"""
    if pd.isna(date_str) or date_str.strip() == '':
        return None
    
    try:
        # Убираем лишние пробелы и обрабатываем разные форматы
        date_str = date_str.strip()
        
        # Попытка 1: стандартный формат
        return datetime.strptime(date_str, '%b %d, %Y').date()
    except ValueError:
        try:
            # Попытка 2: если день без ведущего нуля или другой формат
            parts = date_str.split(',')
            if len(parts) == 2:
                month_day = parts[0].strip()
                year = parts[1].strip()
                
                # Разделяем месяц и день
                month_day_parts = month_day.split()
                if len(month_day_parts) >= 2:
                    month = month_day_parts[0]
                    day = month_day_parts[1].split(',')[0]
                    
                    # Создаем стандартный формат
                    standardized_date = f"{month} {day}, {year}"
                    return datetime.strptime(standardized_date, '%b %d, %Y').date()
        except Exception as e:
            print(f"⚠️ Не удалось распарсить дату '{date_str}': {e}")
            return None

def preprocess_game_data(row):
    """Предобработка данных одной игры"""
    try:
        # Очистка и конвертация числовых полей
        rating = float(row['Rating']) if pd.notna(row['Rating']) and str(row['Rating']).strip() != '' else None
        plays = clean_k_values(row['Plays']) if pd.notna(row['Plays']) else None
        playing = clean_k_values(row['Playing']) if pd.notna(row['Playing']) else None
        backlogs = clean_k_values(row['Backlogs']) if pd.notna(row['Backlogs']) else None
        wishlist = clean_k_values(row['Wishlist']) if pd.notna(row['Wishlist']) else None
        lists = clean_k_values(row['Lists']) if pd.notna(row['Lists']) else None
        reviews = clean_k_values(row['Reviews']) if pd.notna(row['Reviews']) else None
        
        # Парсинг списков
        developers = parse_list_field(row['Developers']) if pd.notna(row['Developers']) else []
        platforms = parse_list_field(row['Platforms']) if pd.notna(row['Platforms']) else []
        genres = parse_list_field(row['Genres']) if pd.notna(row['Genres']) else []
        
        # Парсинг даты
        release_date = parse_release_date(row['Release_Date']) if pd.notna(row['Release_Date']) else None
        
        # Очистка текстовых полей
        title = str(row['Title']).strip() if pd.notna(row['Title']) else 'Unknown Game'
        summary = str(row['Summary']).strip() if pd.notna(row['Summary']) else ''
        
        # Формируем текст для эмбеддинга (очищаем от лишних кавычек и пробелов)
        game_text = f"""
        Title: {title}
        Genres: {', '.join(genres) if genres else 'Unknown'}
        Developers: {', '.join(developers) if developers else 'Unknown'}
        Platforms: {', '.join(platforms) if platforms else 'Unknown'}
        Summary: {summary}
        Release Date: {release_date if release_date else 'Unknown'}
        Rating: {rating if rating else 'Unknown'}
        """
        
        # Удаляем лишние пробелы и переносы
        game_text = re.sub(r'\s+', ' ', game_text).strip()
        
        return {
            'title': title,
            'release_date': release_date,
            'developers': developers,
            'summary': summary,
            'platforms': platforms,
            'genres': genres,
            'rating': rating,
            'plays': plays,
            'playing': playing,
            'backlogs': backlogs,
            'wishlist': wishlist,
            'lists': lists,
            'reviews': reviews,
            'text_for_embedding': game_text
        }
    
    except Exception as e:
        print(f"❌ Ошибка при предобработке игры '{row['Title'] if pd.notna(row['Title']) else 'Unknown'}': {e}")
        return None

async def get_embedding(text: str, retries=0) -> list:
    """Получение эмбеддинга с повторными попытками"""
    async with httpx.AsyncClient(timeout=60.0) as client:  # Увеличиваем таймаут
        try:
            response = await client.post(
                f"{OLLAMA_URL}/api/embeddings",
                json={"model": MODEL_NAME, "prompt": text}
            )
            response.raise_for_status()
            return response.json()["embedding"]
        except Exception as e:
            if retries < MAX_RETRIES:
                print(f"⚠️ Ошибка при генерации эмбеддинга: {e}. Повторная попытка {retries+1}/{MAX_RETRIES}...")
                await asyncio.sleep(2 ** retries)  # Экспоненциальная задержка
                return await get_embedding(text, retries + 1)
            else:
                print(f"❌ Не удалось получить эмбеддинг после {MAX_RETRIES} попыток для текста: {text[:100]}...")
                raise

async def process_batch(batch_df):
    """Обработка батча игр"""
    results = []
    
    for idx, row in batch_df.iterrows():
        try:
            # Предобработка данных
            processed_data = preprocess_game_data(row)
            if not processed_data:
                continue
            
            # Получаем эмбеддинг
            embedding = await get_embedding(processed_data['text_for_embedding'])
            
            # Подготавливаем данные для вставки
            game_data = {
                'title': processed_data['title'],
                'release_date': processed_data['release_date'],
                'developers': processed_data['developers'],
                'summary': processed_data['summary'],
                'platforms': processed_data['platforms'],
                'genres': processed_data['genres'],
                'rating': processed_data['rating'],
                'plays': processed_data['plays'],
                'playing': processed_data['playing'],
                'backlogs': processed_data['backlogs'],
                'wishlist': processed_data['wishlist'],
                'lists': processed_data['lists'],
                'reviews': processed_data['reviews'],
                'embedding': embedding
            }
            
            results.append(game_data)
            print(f"✅ Обработана игра: {processed_data['title']}")
            
        except Exception as e:
            print(f"❌ Ошибка при обработке игры на строке {idx}: {e}")
            continue
    
    return results

async def main():
    """Основная функция загрузки данных"""
    print("📊 Загрузка датасета...")
    
    try:
        # Читаем CSV с правильной обработкой разделителей
        df = pd.read_csv(DATASET_PATH, on_bad_lines='skip', quoting=1)
        
        # Удаляем первый столбец (индекс) если он есть
        if df.columns[0] == '':
            df = df.drop(columns=df.columns[0])
            
        print(f"✅ Загружено {len(df)} записей из датасета")
        
    except Exception as e:
        print(f"❌ Ошибка при загрузке датасета: {e}")
        return
    
    # Очистка данных
    print("🧹 Предобработка данных...")
    
    # Оставляем только игры с описанием
    df = df[df['Summary'].notna() & (df['Summary'].str.len() > 50)]
    
    # Сортируем по рейтингу и количеству отзывов для приоритетной загрузки популярных игр
    df['Reviews_num'] = df['Reviews'].apply(clean_k_values)
    df = df.sort_values(by=['Rating', 'Reviews_num'], ascending=[False, False])
    
    # Ограничиваем до 1000 игр для теста
    df = df.head(1000)
    df = df.reset_index(drop=True)
    
    print(f"✅ Отобрано {len(df)} игр для обработки")
    
    # Подключение к базе данных
    engine = create_engine(DATABASE_URL)
    
    total_games = len(df)
    processed_count = 0
    
    # Разбиваем на батчи
    for i in range(0, total_games, BATCH_SIZE):
        batch_df = df.iloc[i:i+BATCH_SIZE]
        print(f"\n🧩 Обработка батча {i//BATCH_SIZE + 1}/{(total_games + BATCH_SIZE - 1)//BATCH_SIZE} ({len(batch_df)} игр)")
        
        try:
            # Обрабатываем батч
            batch_results = await process_batch(batch_df)
            
            # Загружаем в базу
            if batch_results:
                with engine.connect() as conn:
                    for game in batch_results:
                        try:
                            conn.execute(text("""
                                INSERT INTO games (
                                    title, release_date, developers, summary, platforms, genres,
                                    rating, plays, playing, backlogs, wishlist, lists, reviews, embedding
                                ) VALUES (
                                    :title, :release_date, :developers, :summary, :platforms, :genres,
                                    :rating, :plays, :playing, :backlogs, :wishlist, :lists, :reviews, :embedding
                                )
                                ON CONFLICT (title) DO NOTHING
                            """), game)
                            processed_count += 1
                        except Exception as e:
                            print(f"❌ Ошибка при вставке в базу для игры '{game['title']}': {e}")
                            continue
                    conn.commit()
                
                print(f"💾 Сохранено {len(batch_results)} игр в базу")
            
            # Пауза между батчами
            if i + BATCH_SIZE < total_games:
                print("⏱️ Пауза перед следующим батчом...")
                await asyncio.sleep(3)
                
        except Exception as e:
            print(f"❌ Критическая ошибка в батче: {e}")
            continue
    
    print(f"\n🎉 Загрузка завершена! Обработано {processed_count}/{total_games} игр")

if __name__ == "__main__":
    # Запуск асинхронной функции
    asyncio.run(main())