# Multi-stage Dockerfile for Shelfsense (Azure VM / Docker Compose deployment)
#
# Targets:
#   runtime-light  - control, inventory, gateway (+ built webapp), simulator (~300 MB)
#   runtime-edge   - edge-pos, edge-web, edge-marketplace (adds CPU-only PyTorch + checkpoints)

# ── Stage 1: Build React frontend ───────────────────────────────────────────
FROM node:22-alpine AS webapp-build
WORKDIR /app/webapp
COPY webapp/package.json webapp/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY webapp/ ./
RUN npm run build

# ── Stage 2: Lightweight Python runtime (control, inventory, gateway, sim) ──
FROM python:3.11-slim AS runtime-light
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    "fastapi>=0.115" \
    "uvicorn[standard]>=0.32" \
    "httpx>=0.27" \
    "pydantic>=2.9" \
    "redis>=5.2" \
    "psutil>=6.0" \
    "numpy<2.0" \
    "pandas<2.2" \
    "pyarrow<18" \
    "PyYAML"

COPY edge_system/ ./edge_system/
COPY drift_pipeline/ ./drift_pipeline/
COPY --from=webapp-build /app/webapp/dist ./webapp/dist
COPY data/processed_m5_v4/ ./data/processed_m5_v4/

RUN mkdir -p /app/outputs/system/state /app/outputs/drift/results

EXPOSE 8000 8001 8020 8030

# ── Stage 3: Edge node runtime (CPU-only PyTorch + TFT/PPO checkpoints) ─────
FROM runtime-light AS runtime-edge

ARG FYP_GIT_COMMIT=""
ENV FYP_GIT_COMMIT=${FYP_GIT_COMMIT}

# Install CPU-only PyTorch (~200 MB vs ~2.5 GB CUDA) and the exact ML runtime
# stack with a torch==2.3.1+cpu constraint so pip never pulls CUDA/NVIDIA wheels.
# `u8darts` provides the `darts` module (TimeSeries, mase) without xgboost/nccl.
RUN printf 'torch==2.3.1+cpu\n' > /tmp/constraints.txt && \
    pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
      -c /tmp/constraints.txt \
      "torch==2.3.1+cpu" \
      "lightning==2.6.1" \
      "pytorch-forecasting==1.7.0" \
      "u8darts==0.33.0" \
      "gymnasium==1.2.3" \
      "stable-baselines3==2.8.0" \
      "scikit-learn==1.4.2" \
      "rich" \
      "tensorboard" \
      "matplotlib" && \
    rm -f /tmp/constraints.txt

COPY outputs/drift/checkpoints/base_v4/ ./outputs/drift/checkpoints/base_v4/
COPY outputs/drift/results/calibration.json ./outputs/drift/results/calibration.json

EXPOSE 8010 8011 8012
