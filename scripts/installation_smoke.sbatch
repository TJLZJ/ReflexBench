#!/usr/bin/env bash
#SBATCH --job-name=reflex-check
#SBATCH --array=0-5%2
#SBATCH --gres=shard:4
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=/shared/public/%u/ReflexBench/validation/%x-%A_%a.log
set -euo pipefail
cd "$HOME/Projects/ReflexBench"
tasks=(BallCatching BallThrowing ConveyorBeltPickAndPlace RollingBallInterception RotatingPegInsertion WhackAMole)
task="${tasks[$SLURM_ARRAY_TASK_ID]}-Franka-Play-v0"
out="/shared/public/$(id -un)/ReflexBench/validation/${task}.json"
bash run.sh scripts/installation_smoke.py --headless --task "$task" --steps 30 --output "$out"
test -s "$out"
