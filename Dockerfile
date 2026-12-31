# syntax=docker/dockerfile:1

# --- Stage 1: Builder ---
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --upgrade pip && \
    TORCH_REQ="$(grep -E '^torch==' requirements.txt)" && \
    XGB_REQ="$(grep -E '^xgboost==' requirements.txt | sed 's/^xgboost==/xgboost-cpu==/')" && \
    grep -vE '^(torch|xgboost)==' requirements.txt > /tmp/requirements-docker.txt && \
    pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu ${TORCH_REQ} && \
    pip install --no-cache-dir ${XGB_REQ} -r /tmp/requirements-docker.txt && \
    rm -f /tmp/requirements-docker.txt

COPY pyproject.toml README.md ./
COPY src/ ./src/
RUN pip install --no-cache-dir --no-deps .


# --- Stage 2: Slim Runtime ---
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH="/app/src" \
    HF_HOME="/app/.cache/huggingface"

WORKDIR /app

# Install OpenMP runtime for CPU XGBoost / ONNX / PyTorch inference
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user (UID 1000 matches Hugging Face Spaces runtime convention)
RUN groupadd --system --gid 1000 appuser && \
    useradd --system --uid 1000 --gid appuser --create-home appuser && \
    mkdir -p /app/artifacts /app/reports /app/.cache/huggingface && \
    chown -R appuser:appuser /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=appuser:appuser configs/ ./configs/
COPY --chown=appuser:appuser src/ ./src/
COPY --chown=appuser:appuser scripts/ ./scripts/
COPY --chown=appuser:appuser reports/ ./reports/
COPY --chown=appuser:appuser .streamlit/ ./.streamlit/

USER appuser

EXPOSE 7860 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["python", "scripts/start_hf_space.py"]
