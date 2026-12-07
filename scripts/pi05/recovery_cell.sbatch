#!/usr/bin/env bash
#SBATCH --job-name=reflex-pi05-recovery
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=/shared/public/%u/ReflexBench/pi05/logs/%x-%A_%a.log
set -euo pipefail
cd "$HOME/Projects/ReflexBench"
exec python3 scripts/pi05/recovery_dispatcher.py --worker "${1:?contract required}" "${2:?intent required}"
