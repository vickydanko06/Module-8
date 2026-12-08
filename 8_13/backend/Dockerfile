# backend/Dockerfile  (STARTER)
# ================================
# Build context: ./backend
# Runs the FastAPI RAG API via uvicorn

# TODO: FROM python:3.11-slim
FROM python:3.11-slim

WORKDIR /app

# TODO: COPY requirements.txt .
# TODO: RUN pip install --no-cache-dir -r requirements.txt
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# TODO: COPY . .   ← copy all backend source files (Dockerfile excludes .env via .dockerignore)
COPY . .

# TODO: EXPOSE 8000
EXPOSE 8000

# TODO: CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port","8000"]