#!/usr/bin/env bash
#SBATCH --job-name=reflex-pi05-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=/shared/public/%u/ReflexBench/pi05/logs/%x-%j.log
set -euo pipefail
cd "$HOME/Projects/ReflexBench"
checkpoint=${1:?checkpoint required}
mode=${2:?sync/async/rtc required}
execute=${3:?E required}
seed=${4:-10000}
episodes=${5:-20}
task=$(bash scripts/pi05/run_python.sh -c 'import json,sys;print(json.load(open(sys.argv[1]+"/run.json"))["task"])' "$checkpoint")
job_tag=${SLURM_JOB_ID:?}
if test -n "${SLURM_ARRAY_JOB_ID:-}"; then job_tag="${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID:?}"; fi
out="/shared/public/$(id -un)/ReflexBench/pi05/evaluations/$job_tag-$task-$mode-e$execute-seed$seed"
mkdir -p "$out" .tmp
export TMPDIR="$PWD/.tmp" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export OPENPI_DATA_HOME="/shared/public/$(id -un)/ReflexBench/pi05/openpi-cache"
export XLA_PYTHON_CLIENT_PREALLOCATE=false HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}" no_proxy="127.0.0.1,localhost,${no_proxy:-}"
base_port=$((20000 + ($(id -u) - 2001) * 50))
port_locks="/shared/public/$(id -un)/.locks/pi05-ports"
mkdir -p "$port_locks"
port=''
for ((offset=3;offset<50;offset++)); do
  candidate=$((base_port+offset))
  exec 8>"$port_locks/$(hostname -s)-$candidate.lock"
  if flock -n 8; then port=$candidate; break; fi
done
test -n "$port" || { echo 'No free policy port in the user allocation'; exit 1; }
bash scripts/pi05/run_python.sh scripts/pi05/policy_server.py --checkpoint "$checkpoint" --port "$port" --run-id "$SLURM_JOB_ID" --ready-file "$out/server-ready.json" > "$out/server.log" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true' EXIT
ready=0
for ((i=0;i<900;i++)); do
  kill -0 "$server" || { tail -60 "$out/server.log"; exit 1; }
  if test -f "$out/server-ready.json" && curl --noproxy '*' --max-time 2 -fsS "http://127.0.0.1:$port/info" > "$out/policy-info.json" 2>/dev/null; then
    bash scripts/pi05/run_python.sh -c 'import json,sys,pathlib; info=json.load(open(sys.argv[1])); meta=json.load(open(sys.argv[3]+"/run.json")); assert info["run_id"]==sys.argv[2] and info["checkpoint"]==str(pathlib.Path(sys.argv[3]).resolve()) and info["task"]==meta["task"] and info["action_horizon"]==meta["horizon"]' "$out/policy-info.json" "$SLURM_JOB_ID" "$checkpoint"
    ready=1; break
  fi
  sleep 1
done
test "$ready" = 1
bash run-sim6.sh scripts/evaluation/eval.py --headless --enable_cameras \
  --backend server --server_url "http://127.0.0.1:$port" --task_profile "$task" \
  --num_envs 1 --num_episodes "$episodes" --seed "$seed" --control joint_pos --state_format joint \
  --obs_mode vla --ctrl_freq 25 --inference_mode "$mode" --delay_steps 2 --replan_steps "$execute" \
  --gripper_open_threshold 0.03 --image_format png --video_dir "$out/videos" --video_cam fixed_cam \
  --video_fps 25 --output "$out/results.json"
curl --noproxy '*' -fsS "http://127.0.0.1:$port/stats" > "$out/policy-stats.json"
bash scripts/pi05/run_python.sh scripts/pi05/summarize.py "$out/results.json" --expected-episodes "$episodes" --output "$out/summary.json"
