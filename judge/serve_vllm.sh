#!/usr/bin/env bash
set -euo pipefail

# OpenAI-compatible vLLM server for base judge model + optional LoRA adapter.
# Usage:
#   BASE_MODEL=Qwen/Qwen2.5-3B-Instruct \
#   LORA_ADAPTER_PATH=judge/outputs/judge-lora \
#   ./judge/serve_vllm.sh

BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-3B-Instruct}"
LORA_NAME="${LORA_NAME:-judge-lora}"
LORA_ADAPTER_PATH="${LORA_ADAPTER_PATH:-}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8001}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.85}"
DTYPE="${DTYPE:-auto}"

CMD=(
  vllm serve "${BASE_MODEL}"
  --host "${HOST}"
  --port "${PORT}"
  --max-model-len "${MAX_MODEL_LEN}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
  --dtype "${DTYPE}"
)

if [[ -n "${LORA_ADAPTER_PATH}" ]]; then
  CMD+=(
    --enable-lora
    --max-lora-rank 16
    --lora-modules "${LORA_NAME}=${LORA_ADAPTER_PATH}"
  )
fi

echo "Launching vLLM OpenAI-compatible server: ${CMD[*]}"
exec "${CMD[@]}"
