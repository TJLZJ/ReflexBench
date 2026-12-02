#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
task=${1:-ball_catching}
horizon=${2:-10}
steps=${3:-100}
gpu_pair=${4:-0,1}
shift "$(( $# < 4 ? $# : 4 ))"
mkdir -p .tmp
run_root=${PI05_RUN_ROOT:-/mnt/public/jzc/ReflexBench/runs/v1}
mkdir -p "$run_root/.locks"
exec 7>"$run_root/.locks/$task-h$horizon.lock"
flock -n 7 || { echo 'This task/horizon run already has a trainer'; exit 1; }
IFS=, read -ra cards <<< "$gpu_pair"
test "${#cards[@]}" = 2 && test "${cards[0]}" != "${cards[1]}" || { echo 'Two distinct GPUs are required'; exit 1; }
mapfile -t cards < <(printf '%s\n' "${cards[@]}" | sort -n)
for card in "${cards[@]}"; do
  [[ "$card" =~ ^[0-9]+$ ]] || { echo "Invalid GPU index: $card"; exit 1; }
  exec {gpu_lock}>".tmp/pi05-gpu-$card.lock"
  flock -n "$gpu_lock" || { echo "A ReflexBench trainer already holds GPU $card"; exit 1; }
done
for card in "${cards[@]}"; do
  used=$(nvidia-smi -i "$card" --query-gpu=memory.used --format=csv,noheader,nounits)
  test "$used" -lt 512 || { echo "GPU $card is occupied ($used MiB); no job started"; exit 1; }
done
export CUDA_VISIBLE_DEVICES="$gpu_pair" XLA_PYTHON_CLIENT_MEM_FRACTION=0.90
export OPENPI_DATA_HOME=/mnt/public/jzc/.cache/openpi
export OMP_NUM_THREADS=8
exec bash scripts/pi05/run_python.sh scripts/pi05/train.py \
  --task "$task" --horizon "$horizon" --steps "$steps" --batch-size 32 --fsdp-devices 2 \
  --data /mnt/public/jzc/ReflexBench/data/pi05-v1 \
  --base-params /mnt/public/jzc/.cache/openpi/openpi-assets/checkpoints/pi05_base/params \
  --output "$run_root" "$@"
