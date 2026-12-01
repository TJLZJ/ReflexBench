#!/usr/bin/env bash
#SBATCH --job-name=reflex-act-six
#SBATCH --array=0-4%2
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=/shared/public/%u/ReflexBench/act/logs/%x-%A_%a.log
set -euo pipefail
cd "$HOME/Projects/ReflexBench"
tasks=(conveyor_belt_pick_and_place whack_a_mole rolling_ball_interception ball_throwing rotating_peg_insertion)
bash scripts/act/train.sbatch "${tasks[$SLURM_ARRAY_TASK_ID]}" 3000 baseline-v1
