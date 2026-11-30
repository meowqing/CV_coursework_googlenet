FROM python:3.11-slim

WORKDIR /app

# Запрещает Python создавать предварительно скомпилированные файлы байткода
ENV PYTHONDONTWRITEBYTECODE=1
# Cообщения print() и логи будут появляться в Docker-логах практически сразу, а не накапливаться в буфере
ENV PYTHONUNBUFFERED=1
# Добавляет /app/src в пути, по которым Python ищет модули и пакеты
ENV PYTHONPATH=/app/src

COPY requirements.txt .

RUN pip install --no-cache-dir torch torchvision \
    --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY src ./src