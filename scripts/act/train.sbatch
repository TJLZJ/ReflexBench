#!/usr/bin/env bash
#SBATCH --job-name=reflex-act
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/shared/public/%u/ReflexBench/act/logs/%x-%j.log
set -euo pipefail
cd "$HOME/Projects/ReflexBench"
export TMPDIR="$PWD/.tmp"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
task=${1:?task required}
steps=${2:-3000}
run_name=${3:-baseline-v1}
output="/shared/public/$(id -un)/ReflexBench/act/$run_name/$task"
exec .act-venv/bin/python scripts/act/train.py --task "$task" --steps "$steps" --output "$output"
