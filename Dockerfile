# Stage 1: Build React + Tailwind frontend
FROM node:20-slim AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: FastAPI backend + static frontend
FROM python:3.11-slim AS runtime
WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    EDUALIGN_EMBED_MODEL=BAAI/bge-small-en-v1.5 \
    EDUALIGN_QDRANT_COLLECTION=edualign_questions_v2 \
    EDUALIGN_MAX_UPLOAD_MB=50 \
    EDUALIGN_SERVE_FRONTEND=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY scripts/ ./scripts/
COPY data/processed/ ./data/processed/
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

EXPOSE 8000

CMD ["sh", "-c", "uvicorn src.edualign.api:app --host 0.0.0.0 --port ${PORT:-8000}"]
