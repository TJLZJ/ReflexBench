"""Check source indices and decode observations without changing shared source files."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from lerobot.datasets.lerobot_dataset import LeRobotDataset

p = argparse.ArgumentParser()
p.add_argument("--output", required=True)
args = p.parse_args()
root = Path("/shared/data/ReflexBench")
rows = pq.read_table(root / "data/chunk-000/file-000.parquet").to_pylist()
episodes = pq.read_table(root / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
counts = Counter(r["episode_index"] for r in rows)
assert len(rows) == 40869 and len(counts) == len(episodes) == 1236
for ep in episodes:
    assert counts[ep["episode_index"]] == ep["length"]
    assert all(r["episode_index"] == ep["episode_index"]
               for r in rows[ep["dataset_from_index"]:ep["dataset_to_index"]])
dataset = LeRobotDataset("cyx337/ReflexBench_dataset", root=root, video_backend="pyav",
                        revision="9295b6e9878609a992047f0b8b65421a493299e7")
samples = []
for task in range(6):
    indices = [i for i, r in enumerate(rows) if r["task_index"] == task]
    for index in (indices[0], indices[len(indices)//2], indices[-1]):
        item = dataset[index]
        assert item["action"].shape == item["observation.state"].shape == (8,)
        assert np.isfinite(item["action"].numpy()).all()
        for key in dataset.meta.camera_keys:
            image = item[key]
            assert image.shape == (3, 224, 224) and float(image.std()) > 0
        samples.append({"task_index": task, "frame": index})
result = {"episodes": len(episodes), "frames": len(rows), "decoded_samples": samples,
          "task_frames": dict(Counter(r["task_index"] for r in rows)), "passed": True}
Path(args.output).write_text(json.dumps(result, indent=2))
print(json.dumps(result), flush=True)
