FROM python:3.11-slim

WORKDIR /app

# Python не создаёт файлы байткода
ENV PYTHONDONTWRITEBYTECODE=1

# Логи выводятся без задержки
ENV PYTHONUNBUFFERED=1

# Путь для поиска Python-модулей
ENV PYTHONPATH=/app/src

COPY requirements.txt .

RUN pip install --no-cache-dir torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Код + конфиги для обучения
COPY src ./src
COPY config.json ./config.json