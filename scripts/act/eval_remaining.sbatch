#!/usr/bin/env bash
#SBATCH --job-name=reflex-act-eval-six
#SBATCH --array=0-4%1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=/shared/public/%u/ReflexBench/act/logs/%x-%A_%a.log
set -euo pipefail
cd "$HOME/Projects/ReflexBench"
tasks=(conveyor_belt_pick_and_place whack_a_mole rolling_ball_interception ball_throwing rotating_peg_insertion)
bash scripts/act/eval.sbatch "${tasks[$SLURM_ARRAY_TASK_ID]}" baseline-v1 20
