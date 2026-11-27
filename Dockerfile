# Climate Change Awareness API: container image
# Build (from the repo root, after filling model_store/):
#     python3 src/api/download_models.py
#     docker build -t climate-api .
# Run:
#     docker run --rm -p 8000:8000 climate-api
# Then open http://127.0.0.1:8000/docs

# Same Python version as training (3.12), small "slim" variant
FROM python:3.12-slim

# No .pyc files, logs appear immediately, src/ is importable, models come only from the baked-in folder
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    MODEL_DIR=/app/model_store \
    MODEL_REGISTRY_FALLBACK=0 \
    RAIN_MODEL_DIR=/app/model_store/rain \
    PORT=8000 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    PREDICTION_LOG_PATH=/app/logs/predictions.jsonl \
    DRIFT_REPORT_DIR=/app/reports/monitoring

WORKDIR /app

# LightGBM needs the OpenMP system library (libgomp), which the slim image leaves out
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Libraries first: this layer is cached and only rebuilt when requirements-api.txt changes
COPY requirements-api.txt .
RUN pip install --no-cache-dir -r requirements-api.txt

# Only the code the API needs (no notebooks, no training scripts, no data)
COPY src/api src/api
COPY src/climate_models src/climate_models
COPY src/monitoring src/monitoring

# The four champion models, rain included, downloaded from the registry before the build
# (src/api/download_models.py). The repo's rain_package/ is NOT used in the image.
COPY model_store model_store

# Fail the build if the models do not load and predict with these library versions
RUN python -m api.smoke_test

# Do not run as root inside the container
RUN mkdir -p /app/logs /app/reports/monitoring \
    && useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000

# Docker marks the container healthy only while /health answers
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '8000') + '/health', timeout=4).status == 200 else 1)"

# Hosting platforms choose the port and pass it in PORT; locally it stays 8000
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
