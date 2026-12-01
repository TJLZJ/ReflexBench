#!/usr/bin/env bash
#SBATCH --job-name=reflex-sim6
#SBATCH --array=0-5%1
#SBATCH --gres=shard:6
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:15:00
#SBATCH --no-requeue
#SBATCH --output=/shared/public/%u/ReflexBench/validation/sim6/%x-%A_%a.log
set -euo pipefail
cd "$HOME/Projects/ReflexBench"
tasks=(BallCatching BallThrowing ConveyorBeltPickAndPlace RollingBallInterception RotatingPegInsertion WhackAMole)
task="${tasks[${SLURM_ARRAY_TASK_ID:-0}]}-Franka-DataCollection-v0"
out="/shared/public/$(id -un)/ReflexBench/validation/sim6/$task/result.json"
bash run-sim6.sh scripts/installation_smoke.py --headless --enable_cameras --task "$task" --steps 30 --output "$out" &
sim_pid=$!
echo "SIMULATION_PID=$sim_pid"
(
    while kill -0 "$sim_pid" 2>/dev/null; do
        nvidia-smi pmon -c 1 2>/dev/null | awk -v pid="$sim_pid" '$2 == pid {print "GPU_PROCESS_AUDIT " $0}'
        sleep 5
    done
) &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
wait "$sim_pid"
test -s "$out"
