# backend_lab3/Dockerfile (ИСПРАВЛЕННАЯ ВЕРСИЯ)
FROM python:3.11-slim

WORKDIR /app

# Системные зависимости — ВСЁ В ОДНОЙ КОМАНДЕ RUN
RUN apt-get update && apt-get install -y \
    gcc \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*  # ← rm должен быть частью той же RUN-инструкции

# Зависимости Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Код приложения
COPY . .

# Проверка здоровья
HEALTHCHECK --interval=30s --timeout=10s --retries=3 \
  CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]