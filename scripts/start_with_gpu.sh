#!/usr/bin/env bash
# Launch Shelfsense locally while automatically starting and stopping the
# CUDA retrain_worker on the Windows GPU laptop over SSH.
#
# Usage:
#   ./scripts/start_with_gpu.sh            # pulls on GPU laptop, starts worker + Redis + Shelfsense
#   ./scripts/start_with_gpu.sh --no-pull  # skip git pull on GPU laptop
#   GPU_HOST=gpu ./scripts/start_with_gpu.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

GPU_HOST="${GPU_HOST:-gpu}"
GPU_REPO="${GPU_REPO:-C:\\Users\\Syakir\\Downloads\\Projects\\fyp}"
GPU_PYTHON="${GPU_PYTHON:-C:\\Users\\Syakir\\Downloads\\Projects\\fyp\\.venv\\Scripts\\python.exe}"
GPU_PORT="${GPU_PORT:-8040}"
DO_PULL=1
EXTRA_ARGS=()

for arg in "$@"; do
  if [[ "$arg" == "--no-pull" ]]; then
    DO_PULL=0
  else
    EXTRA_ARGS+=("$arg")
  fi
done

GPU_IP="$(ssh -G "$GPU_HOST" | awk '/^hostname / { print $2; exit }')"
if [[ -z "$GPU_IP" ]]; then
  echo "[start] Could not resolve HostName for SSH host '$GPU_HOST'" >&2
  exit 1
fi

TOKEN="$(.venv/bin/python -c 'import secrets; print(secrets.token_urlsafe(12))')"
WORKER_URL="http://${GPU_IP}:${GPU_PORT}"
SSH_PID=""

stop_remote_worker() {
  ssh -o BatchMode=yes -o ConnectTimeout=5 "$GPU_HOST" \
    "powershell -NoProfile -Command \"Get-NetTCPConnection -State Listen -LocalPort ${GPU_PORT} -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id \$_.OwningProcess -Force -ErrorAction SilentlyContinue }\"" \
    >/dev/null 2>&1 || true
}

cleanup() {
  echo ""
  echo "[start] Stopping remote retrain_worker on ${GPU_HOST} (${GPU_IP}) ..."
  if [[ -n "$SSH_PID" ]] && kill -0 "$SSH_PID" 2>/dev/null; then
    kill "$SSH_PID" 2>/dev/null || true
  fi
  stop_remote_worker
}
trap cleanup EXIT INT TERM

echo "[start] Connecting to ${GPU_HOST} (${GPU_IP}) ..."
if [[ "$DO_PULL" -eq 1 ]]; then
  echo "[start] Syncing repo on ${GPU_HOST} (git pull --ff-only) ..."
  ssh -o BatchMode=yes "$GPU_HOST" "cd /d \"${GPU_REPO}\" && git pull --ff-only"
fi

echo "[start] Clearing any old worker on port ${GPU_PORT} ..."
stop_remote_worker

echo "[start] Starting retrain_worker on ${GPU_HOST} (port ${GPU_PORT}) ..."
ssh -o BatchMode=yes "$GPU_HOST" \
  "cd /d \"${GPU_REPO}\" && \"${GPU_PYTHON}\" -m edge_system.edge.retrain_worker --port ${GPU_PORT} --token ${TOKEN}" \
  > /tmp/fyp_remote_worker.log 2>&1 &
SSH_PID=$!

echo -n "[start] Waiting for worker at ${WORKER_URL} "
READY=0
for _ in $(seq 1 30); do
  if curl -fsS --max-time 2 -H "X-Token: ${TOKEN}" "${WORKER_URL}/health" >/dev/null 2>&1; then
    READY=1
    break
  fi
  if ! kill -0 "$SSH_PID" 2>/dev/null; then
    echo " FAILED"
    cat /tmp/fyp_remote_worker.log >&2 || true
    exit 1
  fi
  echo -n "."
  sleep 0.5
done
echo ""

if [[ "$READY" -ne 1 ]]; then
  echo "[start] Timed out waiting for worker at ${WORKER_URL}. Log:" >&2
  cat /tmp/fyp_remote_worker.log >&2 || true
  exit 1
fi

echo "[start] Worker is up: $(curl -fsS -H "X-Token: ${TOKEN}" "${WORKER_URL}/health")"

echo "[start] Ensuring Redis is running ..."
docker compose up -d redis

echo "[start] Launching Shelfsense ..."
.venv/bin/python -m edge_system.run_system --scenario demo \
  --retrain-worker "${WORKER_URL}" \
  --retrain-token "${TOKEN}" \
  "${EXTRA_ARGS[@]}"
