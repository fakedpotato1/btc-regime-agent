# One image for both the backend (FastAPI) and the frontend (Streamlit); docker-compose.yml picks the command.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    HAYSTACK_TELEMETRY_ENABLED=False \
    FASTEMBED_CACHE_PATH=/opt/models/fastembed \
    HF_HOME=/opt/models/huggingface

# Run as an ordinary user, not root
RUN useradd --create-home app && mkdir -p /opt/models && chown app /opt/models
WORKDIR /app

COPY requirements-app.txt .
RUN pip install -r requirements-app.txt

USER app
# Download the embedding model and its tokenizer while building, so the first start needs no download
RUN python -c "from fastembed import TextEmbedding; TextEmbedding('BAAI/bge-small-en-v1.5'); \
from tokenizers import Tokenizer; Tokenizer.from_pretrained('BAAI/bge-small-en-v1.5')"

# Code, model and the data the app reads (all small: about 5 MB)
COPY --chown=app .streamlit ./.streamlit
COPY --chown=app src ./src
COPY --chown=app models ./models
COPY --chown=app knowledge ./knowledge
COPY --chown=app data/processed/btc_daily_rv.csv data/processed/regime_forecasts.parquet \
     data/processed/btcusdt_1h_usable.parquet ./data/processed/

EXPOSE 8000 8501
# Backend by default: load the documents into MongoDB (skipped when unchanged), then start the API
CMD ["sh", "-c", "python -m rag.store && exec uvicorn api.main:app --host 0.0.0.0 --port 8000"]
