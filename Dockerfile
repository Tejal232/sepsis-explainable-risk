# Multi-stage: the API image is slim and CPU-only; the train target carries torch + lightgbm.
# No GPU base image, matching the $0 constraint (no GPU instance free tier).

FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=0

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# ---- API image ---------------------------------------------------------------
FROM base AS api

COPY requirements.txt ./
# Runtime subset only: keeps the Lambda/API image small and avoids a torch download.
RUN pip install --no-cache-dir \
      "numpy>=1.26,<2.1" \
      "pandas>=2.1,<3.0" \
      "scikit-learn>=1.4,<2.0" \
      "scipy>=1.11" \
      "pydantic>=2.7,<3.0" \
      "fastapi>=0.111" \
      "uvicorn[standard]>=0.30" \
      "pyarrow>=15.0" \
      "joblib>=1.3" \
      "python-dotenv>=1.0" \
      "onnxruntime>=1.18"

COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir -e .

ENV SER_ALLOW_DEMO_MODEL=1 \
    SER_ARTIFACT_DIR=/app/artifacts \
    SER_DATA_DIR=/app/data \
    PORT=8000

RUN mkdir -p /app/artifacts /app/data

# Non-root: the container only ever reads artifacts and writes the local alert log.
RUN useradd -m -u 10001 ser && chown -R ser:ser /app
USER ser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/healthz || exit 1

CMD ["uvicorn", "sepsis_risk.api:app", "--host", "0.0.0.0", "--port", "8000"]

# ---- Training image ----------------------------------------------------------
FROM base AS train

COPY requirements.txt ./
# CPU wheels: the GRU over a 24-hour window trains in hours on laptop CPU.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml ./
COPY src ./src
COPY scripts ./scripts
RUN pip install --no-cache-dir -e .

WORKDIR /app
CMD ["python", "-c", "print('use: docker compose --profile train run train')"]
