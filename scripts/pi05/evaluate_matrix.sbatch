#!/usr/bin/env bash
#SBATCH --job-name=reflex-pi05-matrix
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=/shared/public/%u/ReflexBench/pi05/logs/%x-%A_%a.log
set -euo pipefail
cd "$HOME/Projects/ReflexBench"
bash scripts/pi05/run_python.sh scripts/pi05/evaluate_matrix.py --registry "${1:?registry required}" --worker
