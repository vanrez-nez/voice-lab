#!/usr/bin/env bash
set -euo pipefail

model_name="${WHISPER_MODEL_NAME:-base}"
model_path="/models/ggml-${model_name}.bin"

if [ ! -f "${model_path}" ]; then
  /app/models/download-ggml-model.sh "${model_name}" /models
fi

gpu_args=()
if [ "${WHISPER_DEVICE:-gpu}" = "cpu" ]; then
  gpu_args+=(--no-gpu)
else
  gpu_args+=(--device "${WHISPER_DEVICE_ID:-0}")
fi

exec whisper-server \
  --host 0.0.0.0 \
  --port 8080 \
  -m "${model_path}" \
  --inference-path /v1/audio/transcriptions \
  --tmp-dir /tmp \
  --convert \
  "${gpu_args[@]}"
