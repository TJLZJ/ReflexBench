"""Train a per-task ACT baseline using the pinned public ReflexBench dataset."""
import argparse
import json
from pathlib import Path
import sys

import pyarrow.parquet as pq

TASKS = {
    "ball_catching": 0,
    "conveyor_belt_pick_and_place": 1,
    "whack_a_mole": 2,
    "rolling_ball_interception": 3,
    "ball_throwing": 4,
    "rotating_peg_insertion": 5,
}
REVISION = "9295b6e9878609a992047f0b8b65421a493299e7"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dataset", default="/shared/data/ReflexBench")
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()
    # LeRobot validates CLI overrides separately; these arguments belong to this wrapper.
    sys.argv = [sys.argv[0]]
    from lerobot.configs.default import DatasetConfig, WandBConfig
    from lerobot.configs.train import TrainPipelineConfig
    from lerobot.policies.act.configuration_act import ACTConfig
    from lerobot.scripts.lerobot_train import train

    rows = pq.read_table(Path(args.dataset) / "data/chunk-000/file-000.parquet",
                         columns=["episode_index", "task_index"]).to_pylist()
    episodes = sorted({r["episode_index"] for r in rows if r["task_index"] == TASKS[args.task]})
    assert len(episodes) == (236 if TASKS[args.task] == 1 else 200)
    cfg = TrainPipelineConfig(
        dataset=DatasetConfig(repo_id="cyx337/ReflexBench_dataset", root=args.dataset,
                              revision=REVISION, episodes=episodes, video_backend="pyav"),
        policy=ACTConfig(device="cuda", push_to_hub=False, chunk_size=16, n_action_steps=1,
                         optimizer_lr=1e-4, optimizer_lr_backbone=1e-5),
        output_dir=args.output, job_name=f"reflex_act_{args.task}", seed=42,
        num_workers=4, batch_size=args.batch_size, steps=args.steps,
        eval_freq=0, log_freq=50, save_freq=1000,
        wandb=WandBConfig(enable=args.wandb, project="ReflexBench-ACT", mode="online"),
    )
    print(json.dumps({"task": args.task, "episodes": len(episodes), "steps": args.steps,
                      "dataset_revision": REVISION, "evaluation": "fresh simulator resets"}), flush=True)
    train(cfg)


if __name__ == "__main__":
    main()
