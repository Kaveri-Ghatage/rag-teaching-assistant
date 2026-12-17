FROM python:3.11-slim

WORKDIR /app
ENV HF_HOME=/app/.cache/huggingface PYTHONUNBUFFERED=1

# Dependencies first, for layer caching. CPU-only PyTorch keeps the image much smaller.
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

# Download the reranker while building, so the first question does not have to.
RUN python -c "from sentence_transformers import CrossEncoder; CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"

COPY . .

# Do not run the server as root.
RUN useradd --create-home appuser && chown -R appuser /app/.cache
USER appuser

# Ollama runs as a separate container (see docker-compose.yml)
ENV OLLAMA_URL=http://ollama:11434
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
