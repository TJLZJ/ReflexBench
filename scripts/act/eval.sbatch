#!/usr/bin/env bash
#SBATCH --job-name=reflex-act-eval
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=/shared/public/%u/ReflexBench/act/logs/%x-%j.log
set -euo pipefail
cd "$HOME/Projects/ReflexBench"
export TMPDIR="$PWD/.tmp" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONUNBUFFERED=1
export NO_PROXY="127.0.0.1,localhost,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"
task=${1:?task required}
run_name=${2:-baseline-v1}
episodes=${3:-20}
base="/shared/public/$(id -un)/ReflexBench/act/$run_name/$task"
out="$base/evaluations/sim6-${SLURM_JOB_ID:?Slurm job required}"
mkdir -p "$out"
checkpoint=$(readlink -f "$base/checkpoints/last/pretrained_model")
test -f "$checkpoint/model.safetensors"
sha256sum "$checkpoint/model.safetensors" "$checkpoint/config.json" > "$out/checkpoint-sha256.txt"
port=$((20000 + ($(id -u) - 2001) * 50 + 4))
.act-venv/bin/python scripts/act/policy_server.py --checkpoint "$checkpoint" --port "$port" > "$out/policy-server.log" 2>&1 &
server_pid=$!
trap 'kill "$server_pid" 2>/dev/null || true; wait "$server_pid" 2>/dev/null || true' EXIT
ready=0
for ((attempt=0; attempt<120; attempt++)); do
    kill -0 "$server_pid" || { cat "$out/policy-server.log"; exit 1; }
    if curl --noproxy '*' -fsS "http://127.0.0.1:$port/info" > "$out/policy-info.json"; then
        ready=1
        break
    fi
    sleep 1
done
test "$ready" = 1
bash run-sim6.sh scripts/evaluation/eval.py \
    --headless --enable_cameras --backend server --server_url "http://127.0.0.1:$port" \
    --task_profile "$task" --num_envs 1 --num_episodes "$episodes" \
    --control joint_pos --state_format joint --obs_mode vla \
    --ctrl_freq 25 --infer_freq 25 --execution_horizon 1 --async_chunk_steps 1 --inference_mode async \
    --seed 1000 --video_dir "$out/videos" --video_cam fixed_cam --video_fps 25 \
    --output "$out/eval-$episodes.json"
curl --noproxy '*' -fsS "http://127.0.0.1:$port/stats" > "$out/policy-stats.json"
test -s "$out/eval-$episodes.json"
.act-venv/bin/python - "$out/eval-$episodes.json" "$episodes" "$out/policy-stats.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
assert r["metrics"]["total_episodes"] == len(r["episodes"]) == int(sys.argv[2]), r["metrics"]
assert r["config"]["backend"] == "server" and r["config"]["obs_mode"] == "vla"
assert r["metrics"]["mean_length"] > 0
s = json.load(open(sys.argv[3]))
assert s["predictions"] > 0 and s["errors"] == 0, s
print("COMPLETE_EVALUATION", json.dumps(r["metrics"]))
PY
