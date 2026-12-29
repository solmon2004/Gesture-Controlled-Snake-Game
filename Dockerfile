FROM python:3.12-slim
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

COPY requirements-web.txt ./
RUN pip install --no-cache-dir -r requirements-web.txt

COPY pyproject.toml README.md ./
COPY src/gesture_snake/__init__.py \
     src/gesture_snake/models.py \
     src/gesture_snake/config.py \
     src/gesture_snake/filters.py \
     src/gesture_snake/game.py \
     src/gesture_snake/gestures.py \
     src/gesture_snake/autopilot.py \
     src/gesture_snake/resilience.py \
     src/gesture_snake/web_server.py \
     ./src/gesture_snake/
COPY web ./web
COPY docs ./docs
COPY data/benchmark_latest.json ./data/benchmark_latest.json

EXPOSE 8000
CMD ["sh", "-c", "uvicorn gesture_snake.web_server:app --host 0.0.0.0 --port ${PORT:-8000}"]
