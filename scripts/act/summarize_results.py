"""Collect complete 20-episode Sim6 evaluations, retaining the exact evidence paths."""
import argparse
import json
from pathlib import Path

from train import TASKS

p = argparse.ArgumentParser()
p.add_argument("--root", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--require-all", action="store_true")
args = p.parse_args()
results = []
missing = []
for task in TASKS:
    valid = []
    for f in (args.root / task / "evaluations").glob("sim6-*/eval-20.json"):
        stats = f.parent / "policy-stats.json"
        if not stats.is_file():
            continue
        r, s = json.loads(f.read_text()), json.loads(stats.read_text())
        m = r["metrics"]
        if m["total_episodes"] != 20 or len(r["episodes"]) != 20:
            continue
        assert len({x["episode"] for x in r["episodes"]}) == 20
        assert m["successes"] == sum(bool(x["success"]) for x in r["episodes"])
        assert abs(m["success_rate"] - m["successes"] / 20) < 1e-6
        assert s["errors"] == 0 and s["predictions"] > 0
        assert r["config"]["async_chunk_steps"] == 1
        valid.append((int(f.parent.name.removeprefix("sim6-")), f, r, s))
    if not valid:
        missing.append(task)
        continue
    job, path, result, server = max(valid, key=lambda x: x[0])
    config_path = args.root / task / "checkpoints/003000/pretrained_model/train_config.json"
    train_cfg = json.loads(config_path.read_text())
    assert train_cfg["steps"] == 3000
    results.append({"task": task, "training_steps": train_cfg["steps"],
                    "training_episodes": len(train_cfg["dataset"]["episodes"]),
                    "evaluation_episodes": 20, "successes": result["metrics"]["successes"],
                    "success_rate": result["metrics"]["success_rate"], "eval_job_id": job,
                    "policy_predictions": server["predictions"], "policy_errors": server["errors"],
                    "result": str(path), "checkpoint": server["checkpoint"]})
summary = {"simulation": "Isaac Sim 6.0.1, local Isaac Lab 2.3.2 compatibility patches",
           "protocol": "short ACT baseline, 25Hz async, one action per update, seed1000",
           "results": results, "missing": missing, "all_six_complete": not missing}
args.output.write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
if args.require_all and missing:
    raise SystemExit("Incomplete evaluations: " + ", ".join(missing))
