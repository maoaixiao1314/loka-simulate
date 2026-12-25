#!/bin/bash
# Usage: BEHAVIOR_MODEL_TOKEN=... bash start.sh <gpu number> [port]
# Takes the training team's GPU lock and refuses a card that is already in use.
set -euo pipefail
card=$1; export PORT=${2:-18090}
root=/workspace/action-poc
here=$(cd "$(dirname "$0")" && pwd)
exec 9>>"$root/weights/autobiography-v21-lab/gpu-$card.lock"
flock -n 9 || { echo "gpu $card is reserved"; exit 1; }
free=$(nvidia-smi -i "$card" --query-gpu=memory.free --format=csv,noheader,nounits)
[ "$free" -ge 74000 ] || { echo "gpu $card is in use"; exit 1; }
export CUDA_VISIBLE_DEVICES=$card OMP_NUM_THREADS=3 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export MODEL_DIR=${MODEL_DIR:-$root/weights/Qwen3.8-27B}
nv="$root/.venv/lib/python3.12/site-packages/nvidia"
export LD_LIBRARY_PATH="$nv/cublas/lib:$nv/cuda_runtime/lib:${LD_LIBRARY_PATH:-}"
exec ${LIMIT:+timeout "$LIMIT"} "$root/.venv/bin/python" -u "$here/score_server.py"
