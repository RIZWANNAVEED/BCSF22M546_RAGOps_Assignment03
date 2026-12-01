FROM python:3.12-slim AS api
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY ragops/ ragops/
USER 65532:65532
EXPOSE 8000
CMD ["uvicorn", "ragops.app:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]

FROM api AS worker
USER root
RUN apt-get update && apt-get install -y --no-install-recommends poppler-utils tesseract-ocr && rm -rf /var/lib/apt/lists/*
USER 65532:65532

FROM api AS embedding
USER root
COPY requirements-embed.txt .
RUN pip install --no-cache-dir -r requirements-embed.txt && mkdir -p /opt/model && chown 65532:65532 /opt/model
USER 65532:65532
ENV MODEL_CACHE=/opt/model HF_HUB_DISABLE_XET=1
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5',cache_dir='/opt/model',threads=1)"
ENV HF_HUB_OFFLINE=1
