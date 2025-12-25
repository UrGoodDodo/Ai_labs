-- Подключаемся к базе данных
\c recommender_db;

-- Удаляем расширение, если оно было добавлено кастомно (pgvector в докере обычно уже встроен)
DROP EXTENSION IF EXISTS vector;

-- Создаем расширение pgvector (гарантируем чистое состояние)
CREATE EXTENSION vector;

-- УДАЛЯЕМ СТАРУЮ ТАБЛИЦУ СО ВСЕМИ ЗАВИСИМОСТЯМИ
DROP TABLE IF EXISTS games CASCADE;

-- Создаем новую таблицу с поддержкой сравнения моделей и данных
CREATE TABLE games (
    id SERIAL PRIMARY KEY,
    title VARCHAR(500) NOT NULL UNIQUE,
    release_date DATE,
    developers TEXT[] DEFAULT '{}',
    summary TEXT NOT NULL,
    platforms TEXT[] DEFAULT '{}',
    genres TEXT[] DEFAULT '{}',
    rating FLOAT,
    plays INTEGER,
    playing INTEGER,
    backlogs INTEGER,
    wishlist INTEGER,
    lists INTEGER,
    reviews INTEGER,
    
    -- Эмбеддинги для nomic-embed-text (768D)
    embedding_summary_nomic vector(768),     -- Только описание
    embedding_combined_nomic vector(768),    -- Описание + жанры
    
    -- Эмбеддинги для all-minilm (384D)
    embedding_summary_minilm vector(384),    -- Только описание
    embedding_combined_minilm vector(384),   -- Описание + жанры
    
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Индексы для nomic-embed-text (косинусное сходство)
CREATE INDEX idx_emb_summary_nomic ON games 
USING ivfflat (embedding_summary_nomic vector_cosine_ops) WITH (lists = 100);

CREATE INDEX idx_emb_combined_nomic ON games 
USING ivfflat (embedding_combined_nomic vector_cosine_ops) WITH (lists = 100);

-- Индексы для all-minilm (косинусное сходство)
CREATE INDEX idx_emb_summary_minilm ON games 
USING ivfflat (embedding_summary_minilm vector_cosine_ops) WITH (lists = 100);

CREATE INDEX idx_emb_combined_minilm ON games 
USING ivfflat (embedding_combined_minilm vector_cosine_ops) WITH (lists = 100);

-- Стандартные индексы
CREATE INDEX idx_games_title ON games(title);
CREATE INDEX idx_games_rating ON games(rating DESC);

-- Документация
COMMENT ON TABLE games IS 'Видеоигры для сравнения эмбеддинг-моделей (nomic vs minilm) и типов данных (описание vs описание+жанры)';
COMMENT ON COLUMN games.embedding_summary_nomic IS 'Эмбеддинг ТОЛЬКО описания через nomic-embed-text (768D)';
COMMENT ON COLUMN games.embedding_combined_nomic IS 'Эмбеддинг ОПИСАНИЯ + ЖАНРОВ через nomic-embed-text (768D)';
COMMENT ON COLUMN games.embedding_summary_minilm IS 'Эмбеддинг ТОЛЬКО описания через all-minilm (384D)';
COMMENT ON COLUMN games.embedding_combined_minilm IS 'Эмбеддинг ОПИСАНИЯ + ЖАНРОВ через all-minilm (384D)';