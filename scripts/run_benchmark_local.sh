#!/usr/bin/env bash
set -euo pipefail

# Local / no-Slurm replacement for the A2 Q8 Slurm array benchmark.
# Runs smaller batch sizes sequentially and auto-detects cuda/mps/cpu.
#
# Usage:
#   ./scripts/run_benchmark_local.sh
#   ./scripts/run_benchmark_local.sh --script path/to/benchmark.py --model-size small
#   BATCH_SIZES="8 16 32" ./scripts/run_benchmark_local.sh

SCRIPT_PATH="${SCRIPT_PATH:-experiments/benchmarking/benchmark.py}"
MODEL_SIZE="${MODEL_SIZE:-small}"
BATCH_SIZES="${BATCH_SIZES:-8 16 32 64}"
NUM_WORKERS="${NUM_WORKERS:-0}"
DEVICE="${DEVICE:-}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --script)       SCRIPT_PATH="$2"; shift 2 ;;
    --model-size)   MODEL_SIZE="$2"; shift 2 ;;
    --batch-sizes)  BATCH_SIZES="$2"; shift 2 ;;
    --num-workers)  NUM_WORKERS="$2"; shift 2 ;;
    --device)       DEVICE="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $(basename "$0") [--script PATH] [--model-size SIZE] [--batch-sizes \"8 16 32 64\"] [--num-workers N] [--device cuda|mps|cpu]"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 1
      ;;
  esac
done

if [[ -z "$DEVICE" ]]; then
  DEVICE="$(python -c "import torch; print('cuda' if torch.cuda.is_available() else ('mps' if hasattr(torch.backends, 'mps') and torch.backends.mps.is_available() else 'cpu'))")"
fi

if [[ ! -f "$SCRIPT_PATH" ]]; then
  echo "Benchmark script not found: $SCRIPT_PATH" >&2
  echo "Pass your implemented script with --script path/to/benchmark.py" >&2
  exit 1
fi

mkdir -p logs
echo "Local fallback benchmark | device=$DEVICE | model_size=$MODEL_SIZE | num_workers=$NUM_WORKERS"

for bs in $BATCH_SIZES; do
  echo "==> Running batch_size=$bs"
  python "$SCRIPT_PATH" \
    --batch_size "$bs" \
    --model_size "$MODEL_SIZE" \
    --device "$DEVICE" \
    --num_workers "$NUM_WORKERS" \
    2>&1 | tee "logs/bench_local_bs${bs}.out"
done
