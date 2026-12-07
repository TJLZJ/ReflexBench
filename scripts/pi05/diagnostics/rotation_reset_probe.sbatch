#!/usr/bin/env bash
#SBATCH --job-name=reflex-reset-probe
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --exclude=node2
#SBATCH --output=/shared/public/%u/ReflexBench/pi05/logs/%x-%j.log
set -euo pipefail
cd "$HOME/Projects/ReflexBench"
label=${1:?baseline or candidate label}
count=${2:?number of environments}
protocol=${3:?expected native protocol ID}
out="/shared/public/$(id -un)/ReflexBench/pi05/rotation-reset-validation-20261208/$SLURM_JOB_ID-$label-n$count"
test ! -e "$out"
mkdir -p "$out"
exec python3 scripts/pi05/progress_watchdog.py --trace "$out/progress.jsonl" --output "$out/watchdog" \
  --startup-timeout 600 --stall-timeout 180 -- \
  bash run-sim6.sh scripts/pi05/diagnostics/rotation_reset_probe.py --headless --enable_cameras \
  --num_envs "$count" --expected-protocol "$protocol" --output "$out/report.json"
