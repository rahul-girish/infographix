# Stage 1: Build minidvc binary cleanly (no gcc/build-essential left in final image)
FROM debian:bookworm-slim AS minidvc-builder

RUN apt-get update && apt-get install -y --no-install-recommends \
    git build-essential libssl-dev libzstd-dev pkg-config make ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 https://github.com/rahul-girish/minidvc.git /tmp/minidvc \
    && cd /tmp/minidvc \
    && make \
    && install -m 755 minidvc /usr/local/bin/minidvc


# Stage 2: Lightweight Python runtime for cloud retraining (Azure Container Apps Jobs / ACI)
FROM python:3.12-slim

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    HOME=/home/appuser \
    CLEARML_CACHE_DIR=/home/appuser/.clearml \
    MPLCONFIGDIR=/tmp/matplotlib

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 libssl3 libzstd1 ca-certificates curl git \
    && rm -rf /var/lib/apt/lists/*

COPY --from=minidvc-builder /usr/local/bin/minidvc /usr/local/bin/minidvc

WORKDIR /app

# Install PyTorch (CPU by default; pass --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124 for GPU)
RUN pip install --no-cache-dir --index-url "${TORCH_INDEX_URL}" "torch>=2.3.0"

COPY retraining/requirements.txt ./retraining/requirements.txt
RUN pip install --no-cache-dir -r retraining/requirements.txt

# Copy training source modules, retraining entrypoint, and minidvc project metadata (never credentials!)
COPY src/ ./src/
COPY retraining/ ./retraining/
COPY .mydvc/project ./.mydvc/project
COPY .mydvc/manifests/ ./.mydvc/manifests/

RUN rm -rf src/test_*.py retraining/test_*.py src/**/__pycache__ retraining/**/__pycache__

RUN groupadd --gid 10001 appuser \
    && useradd --uid 10001 --gid 10001 --create-home --shell /usr/sbin/nologin appuser \
    && mkdir -p /app/data /app/outputs /home/appuser/.clearml \
    && chown -R appuser:appuser /app /home/appuser

USER appuser

ENTRYPOINT ["python", "-u", "-m", "retraining.retrain"]
