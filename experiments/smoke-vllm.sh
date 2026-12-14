#!/usr/bin/env bash
# Smoke test: start `vllm serve` with a tiny model, wait for /health, send one chat
# completion, then shut the server down. Usage: ./experiments/smoke-vllm.sh [model]
set -euo pipefail
unset PYTHONPATH  # ROS sets it to Python 3.14 packages

MODEL="${1:-Qwen/Qwen3-0.6B}"
PORT="${PORT:-8000}"
LOG="$(mktemp -t vllm-smoke.XXXX.log)"

uv run --no-sync vllm serve "$MODEL" \
  --port "$PORT" \
  --max-model-len 4096 \
  --gpu-memory-utilization 0.5 >"$LOG" 2>&1 &
PID=$!
trap 'kill $PID 2>/dev/null; wait $PID 2>/dev/null || true' EXIT

echo "vllm serve $MODEL (pid $PID), log: $LOG"
for _ in $(seq 1 180); do
  if curl -sf "http://localhost:$PORT/health" >/dev/null; then break; fi
  if ! kill -0 "$PID" 2>/dev/null; then echo "vllm exited early:"; tail -30 "$LOG"; exit 1; fi
  sleep 2
done
curl -sf "http://localhost:$PORT/health" >/dev/null || { echo "timed out"; tail -30 "$LOG"; exit 1; }

grep -E "KV cache|Maximum concurrency" "$LOG" || true
curl -sf "http://localhost:$PORT/v1/chat/completions" \
  -H 'Content-Type: application/json' \
  -d "{\"model\": \"$MODEL\", \"max_tokens\": 64,
       \"messages\": [{\"role\": \"user\", \"content\": \"Say hello in one short sentence. /no_think\"}]}" \
  | jq -r '.choices[0].message.content, "usage: \(.usage)"'
echo "smoke test OK"
