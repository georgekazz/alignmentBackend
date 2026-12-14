FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    # One worker keeps one copy of the language model and one matcher cache in memory.
    # More workers each load their own copy and compute the same matches again.
    WEB_CONCURRENCY=1

WORKDIR /app

# CPU build of torch (the default one bundles CUDA, several GB the server does not use)
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.9.1

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download the embedding model at build time so the first semantic match needs no internet.
ARG EMBEDDING_MODEL=paraphrase-multilingual-MiniLM-L12-v2
ENV EMBEDDING_MODEL=${EMBEDDING_MODEL}
RUN python -c "import os; from sentence_transformers import SentenceTransformer; SentenceTransformer(os.environ['EMBEDDING_MODEL'])"

COPY app ./app

EXPOSE 7861

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7861/health', timeout=4)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7861", "--proxy-headers"]
