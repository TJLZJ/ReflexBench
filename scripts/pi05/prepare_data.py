"""Validate the pinned LeRobot v3 release and materialize aligned read-only inputs.

The source is never modified. RGB decoding is done once, not on every training
sample. The resulting mmap arrays are a derived training cache, not new demos.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

REVISION = "9295b6e9878609a992047f0b8b65421a493299e7"
TASKS = ("ball_catching", "conveyor_belt_pick_and_place", "whack_a_mole",
         "rolling_ball_interception", "ball_throwing", "rotating_peg_insertion")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    return h.hexdigest()


def prepare(source, output):
    if output.exists():
        raise FileExistsError(f"Use a new output directory; refusing to mix caches: {output}")
    info = json.loads((source / "meta/info.json").read_text())
    assert (info["total_frames"], info["total_episodes"], info["fps"]) == (40869, 1236, 25)
    files = sorted(source.glob("data/*/*.parquet"))
    table = pa.concat_tables([pq.read_table(p) for p in files]).sort_by("index")
    arrays = {k: np.asarray(table[k].to_pylist()) for k in table.column_names}
    n = len(table)
    assert np.array_equal(arrays["index"], np.arange(n))
    for key in ("observation.state", "action"):
        assert arrays[key].shape == (n, 8) and np.isfinite(arrays[key]).all()
        assert set(np.unique(arrays[key][:, 7])).issubset({0., 1.})
    episodes = pa.concat_tables([pq.read_table(p) for p in sorted(source.glob("meta/episodes/*/*.parquet"))]).to_pylist()
    prompts = {int(r["task_index"]): r["task"] for r in pq.read_table(source / "meta/tasks.parquet").to_pylist()}
    output.mkdir(parents=True)
    for key, dest in (("observation.state", "state"), ("action", "action"),
                      ("episode_index", "episode"), ("task_index", "task")):
        np.save(output / f"{dest}.npy", arrays[key].astype(np.float32 if dest in ("state", "action") else np.int64))
    end_index = np.empty(n, dtype=np.int64)
    video_mapping = {}
    for camera in ("fixed_cam", "wrist_cam"):
        key = f"observation.images.{camera}"
        mapping = {}
        for ep in episodes:
            start, end = ep["dataset_from_index"], ep["dataset_to_index"]
            eid = ep["episode_index"]
            assert end - start == ep["length"]
            assert np.all(arrays["episode_index"][start:end] == eid)
            assert np.array_equal(arrays["frame_index"][start:end], np.arange(end-start))
            assert np.allclose(arrays["timestamp"][start:end], np.arange(end-start)/25, atol=1e-5)
            assert len(set(arrays["task_index"][start:end])) == 1
            end_index[start:end] = end
            path = info["video_path"].format(video_key=key,
                chunk_index=ep[f"videos/{key}/chunk_index"], file_index=ep[f"videos/{key}/file_index"])
            first = round(ep[f"videos/{key}/from_timestamp"] * 25)
            for offset, index in enumerate(range(start, end)):
                assert (path, first+offset) not in mapping
                mapping[(path, first+offset)] = index
        images = np.lib.format.open_memmap(output / f"{camera}.npy", mode="w+", dtype=np.uint8,
                                           shape=(n, 224, 224, 3))
        count, unreferenced = 0, 0
        referenced = set(mapping)
        for path in sorted({p for p, _ in mapping}):
            with av.open(str(source/path)) as container:
                stream = container.streams.video[0]
                stream.thread_type = "AUTO"
                for frame in container.decode(stream):
                    index = round(float(frame.pts * frame.time_base) * 25)
                    dst = mapping.pop((path, index), None)
                    if dst is None:
                        if (path,index) in referenced:
                            raise ValueError(f"Duplicate video timestamp {path}:{index}")
                        # The released concatenated videos contain gaps between
                        # retained episodes. Metadata, not a global frame index,
                        # decides which RGB frames correspond to dataset rows.
                        unreferenced += 1
                        continue
                    rgb = frame.to_ndarray(format="rgb24")
                    assert rgb.shape == (224, 224, 3)
                    images[dst] = rgb
                    count += 1
        assert not mapping and count == n
        images.flush()
        video_mapping[camera] = {"decoded_aligned_frames": count, "unreferenced_video_frames":unreferenced,
                                 "sha256": digest(output/f"{camera}.npy")}
        print(camera, video_mapping[camera], flush=True)
    np.save(output / "episode_end.npy", end_index)
    splits = {}
    for task_id, task in enumerate(TASKS):
        ids = np.unique(arrays["episode_index"][arrays["task_index"] == task_id])
        assert len(ids) == (236 if task_id == 1 else 200)
        shuffled = np.random.default_rng(42).permutation(ids)
        nval = math.ceil(len(ids)*0.1)
        val, train = sorted(shuffled[:nval].tolist()), sorted(shuffled[nval:].tolist())
        assert not set(train).intersection(val)
        train_mask = np.isin(arrays["episode_index"], train)
        stats = {}
        for key, src in (("state", "observation.state"), ("actions", "action")):
            values = arrays[src][train_mask]
            stats[key] = {"mean": values.mean(0).tolist(), "std": values.std(0).tolist(),
                          "q01": np.quantile(values, .01, axis=0).tolist(),
                          "q99": np.quantile(values, .99, axis=0).tolist()}
        (output/task).mkdir()
        (output/task/"norm_stats.json").write_text(json.dumps({"norm_stats": stats}, indent=2))
        splits[task] = {"task_id": task_id, "prompt": prompts[task_id], "train": train, "val": val}
    manifest = {"source": str(source), "revision": REVISION, "fps": 25, "frames": n,
        "episodes": len(episodes), "split_seed": 42, "tasks": splits, "cameras": video_mapping,
        "source_sha256": {str(p.relative_to(source)): digest(p) for p in sorted(source.rglob("*")) if p.is_file()},
        "representation": "absolute_joint_targets_7_plus_open_gripper_01",
        "state_gripper_open_threshold_m": 0.03, "normalization": "train_frames_only_per_task"}
    (output/"manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"complete": True, "frames": n, "episodes": len(episodes),
                      "splits": {t: [len(x['train']), len(x['val'])] for t,x in splits.items()}}), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    prepare(a.source, a.output)
