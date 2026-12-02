#!/usr/bin/env bash
# Run one deterministic shard of the 18 task/H configurations, stopping on failure.
set -euo pipefail
cd "$(dirname "$0")/../.."
cards=${1:?GPU pair required}
shard=${2:?zero-based shard required}
shards=${3:?number of shards required}
pilot_report=${4:?validated three-mode pilot summary required}
steps=${5:-10000}
run_root=${PI05_RUN_ROOT:-/mnt/public/jzc/ReflexBench/runs/v1}
log_root=${PI05_LOG_ROOT:-/mnt/public/jzc/ReflexBench/logs}
mkdir -p "$run_root/.locks" "$log_root"
exec 6>"$run_root/.locks/matrix-shard-$shard-of-$shards.lock"
flock -n 6 || { echo 'This matrix shard is already active'; exit 1; }
bash scripts/pi05/run_python.sh -c '
import json,sys
rows=json.load(open(sys.argv[1])); expected={"sync","async","rtc"}
assert len(rows)==3 and {r["mode"] for r in rows}==expected
assert all(r["task"]=="BallCatching-Franka-DataCollection-v0" and r["H"]==10 and r["E"]==3 and r["episodes"]>=20 for r in rows)
assert len({r["checkpoint_id"] for r in rows})==1
assert 0 <= int(sys.argv[2]) < int(sys.argv[3])
' "$pilot_report" "$shard" "$shards"
configs_text=$(bash scripts/pi05/run_python.sh -c '
import json
seen=set()
for row in json.load(open("scripts/pi05/evaluation_matrix.json"))["cells"]:
 key=(row["task"],row["H"])
 if key not in seen:
  seen.add(key);print(*key)
assert len(seen)==18
')
mapfile -t configs <<< "$configs_text"
test "${#configs[@]}" = 18
for index in "${!configs[@]}"; do
  (( index % shards == shard )) || continue
  read -r task horizon <<< "${configs[$index]}"
  run="$run_root/pi05_reflex_${task}_h$horizon/seed42"
  if test -f "$run/completed.json" && ! test -f "$run/run.json"; then
    echo "Completion marker has no provenance: $run"; exit 1
  fi
  resume=()
  if test -f "$run/run.json"; then
    resume=(--resume)
    bash scripts/pi05/run_python.sh -c '
import json,sys
from pathlib import Path
from provenance import fingerprints,validate_resume
run=Path(sys.argv[1]);task=sys.argv[2];h=int(sys.argv[3]);target=int(sys.argv[4])
previous=json.loads((run/"run.json").read_text())
current={**previous,"task":task,"horizon":h,"batch_size":32,"requested_steps":target,
         **fingerprints(Path.cwd(),Path("/mnt/public/jzc/ReflexBench/data/pi05-v1"),task,"d711565315886bb571dfcb12a1288a99cfee1857")}
validate_resume(previous,current)
' "$run" "$task" "$horizon" "$steps"
  fi
  if test -f "$run/completed.json" && bash scripts/pi05/run_python.sh -c 'import json,sys; assert json.load(open(sys.argv[1]))["steps"]==int(sys.argv[2])' "$run/completed.json" "$steps"; then
    bash scripts/pi05/run_python.sh -c '
import json,sys
from pathlib import Path
from checkpoint_manifest import verify
from provenance import validate_resume
run=Path(sys.argv[1]);complete=json.loads((run/"completed.json").read_text())
current=json.loads((run/"run.json").read_text());best=Path(complete["best"]["checkpoint"])
identity=verify(best)
validate_resume(json.loads((best/"run.json").read_text()),current)
assert identity["training_step"]==complete["best"]["step"]<=complete["steps"]
assert current["requested_steps"]==complete["steps"]
' "$run"
    echo "Already complete: $task H=$horizon steps=$steps"
    continue
  fi
  echo "Starting $task H=$horizon target=$steps GPUs=$cards"
  bash scripts/pi05/launch_train.sh "$task" "$horizon" "$steps" "$cards" "${resume[@]}" \
    > "$log_root/matrix-$task-h$horizon.log" 2>&1
  # Let the just-exited CUDA context release its allocation before the next job.
  sleep 3
done
echo "MATRIX_SHARD_COMPLETE $shard/$shards"
