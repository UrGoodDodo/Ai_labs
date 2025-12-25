FROM python:3.10-slim

WORKDIR /app

# Установка системных зависимостей
RUN apt-get update && apt-get install -y \
    gcc \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Установка Python-зависимостей
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Копирование приложения
COPY . .

# Экспонируем порты
EXPOSE 8000 8080

# Команды для запуска
CMD ["uvicorn", "recommender:app", "--host", "0.0.0.0", "--port", "8000"]