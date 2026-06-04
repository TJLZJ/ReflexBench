#!/usr/bin/env python3
"""Measure policy-server inference latency in milliseconds.

The script talks to the same HTTP API used by ``eval.py``:

    python scripts/evaluation/measure_policy_latency.py \
        --server_url http://localhost:8000 \
        --obs_mode vla --num_envs 1 --iterations 100 --warmup 10

For servers that require task-specific observation fields, pass a captured
request body with ``--payload_json``. The payload is reused for every request
while ``step_ids`` are advanced to avoid looking like an identical timestep.

Synthetic VLA proprio size must match the trained policy (e.g. Franka ACT
often uses 8-D state: 7 joints + gripper). Use ``--state_format auto`` (default,
same rule as ``eval.py``: ``joint`` under ``joint_pos``, else ``eef_pose``) or
``--state_format joint``; ``both`` sends extra EEF fields and can break
LeRobot preprocessors if stats were fit on 8-D only.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime
from typing import Any

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from policy_client import PolicyClient, encode_images_base64  # noqa: E402


def resolve_state_format(args: argparse.Namespace) -> str:
    """Match ``eval.py``: auto → joint for joint_pos, else eef_pose."""
    if args.state_format != "auto":
        return args.state_format
    return "joint" if args.control == "joint_pos" else "eef_pose"


def resolve_image_history(args: argparse.Namespace, info: dict[str, Any] | None = None) -> int:
    """Use the server's temporal-frame requirement unless explicitly overridden."""
    if args.image_history > 0:
        return args.image_history
    if info:
        for key in ("num_temporal_frames", "image_history"):
            value = info.get(key)
            if value is not None:
                return max(1, int(value))
    return 1


def percentile(values: list[float], pct: float) -> float:
    """Return the nearest-rank percentile for a non-empty list."""
    if not values:
        return 0.0
    sorted_values = sorted(values)
    idx = round((pct / 100.0) * (len(sorted_values) - 1))
    return sorted_values[idx]


def build_state_payload(args: argparse.Namespace) -> dict[str, Any]:
    state_fmt = resolve_state_format(args)
    return {
        "type": "state",
        "num_envs": args.num_envs,
        "state": np.zeros((args.num_envs, args.state_dim), dtype=np.float32).tolist(),
        "control_mode": args.control,
        "action_format": args.action_format,
        "state_format": state_fmt,
        "orientation_rep": args.orientation_rep,
        "step_ids": [0] * args.num_envs,
    }


def build_vla_payload(args: argparse.Namespace, info: dict[str, Any] | None = None) -> dict[str, Any]:
    state_fmt = resolve_state_format(args)
    image_history = resolve_image_history(args, info)
    image = np.zeros((args.image_height, args.image_width, 3), dtype=np.uint8)
    if image_history <= 1:
        encoded_images: list[Any] = encode_images_base64(
            [image] * args.num_envs, quality=args.jpeg_quality
        )
    else:
        encoded_frame = encode_images_base64([image], quality=args.jpeg_quality)[0]
        encoded_images = [
            [encoded_frame for _ in range(image_history)] for _ in range(args.num_envs)
        ]
    cam_names = [c.strip() for c in args.cam_names.split(",") if c.strip()]

    payload: dict[str, Any] = {
        "type": "vla",
        "num_envs": args.num_envs,
        "control_mode": args.control,
        "action_format": args.action_format,
        "state_format": state_fmt,
        "orientation_rep": args.orientation_rep,
        "images": {cam: list(encoded_images) for cam in cam_names},
        "task_description": args.task_description,
        "step_ids": [0] * args.num_envs,
    }
    if image_history > 1:
        payload["image_history"] = image_history
        payload["image_history_stride"] = args.image_history_stride

    proprio: dict[str, Any] = {
        "gripper_state": np.ones((args.num_envs, 1), dtype=np.float32).tolist(),
    }
    if state_fmt in ("joint", "both"):
        proprio["joint_positions"] = np.zeros(
            (args.num_envs, args.joint_dim), dtype=np.float32
        ).tolist()
    if state_fmt in ("eef_pose", "both"):
        proprio["eef_pos"] = np.zeros((args.num_envs, 3), dtype=np.float32).tolist()
        orient_dim = 3 if args.orientation_rep == "euler" else 4
        eef_orient = np.zeros((args.num_envs, orient_dim), dtype=np.float32)
        if args.orientation_rep == "quat":
            eef_orient[:, 0] = 1.0
        proprio["eef_orient"] = eef_orient.tolist()

    payload["proprioception"] = proprio
    return payload


def load_payload(args: argparse.Namespace, info: dict[str, Any] | None = None) -> dict[str, Any]:
    if args.payload_json:
        with open(args.payload_json, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if not isinstance(payload, dict):
            raise ValueError("--payload_json must contain a JSON object")
        return payload

    if args.obs_mode == "state":
        return build_state_payload(args)
    return build_vla_payload(args, info)


def set_step_ids(payload: dict[str, Any], step_id: int) -> None:
    num_envs = int(payload.get("num_envs", 1))
    payload["step_ids"] = [step_id] * num_envs


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "mean_ms": statistics.fmean(values) if values else 0.0,
        "median_ms": statistics.median(values) if values else 0.0,
        "min_ms": min(values) if values else 0.0,
        "max_ms": max(values) if values else 0.0,
        "p90_ms": percentile(values, 90),
        "p95_ms": percentile(values, 95),
        "p99_ms": percentile(values, 99),
        "stdev_ms": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def print_summary(title: str, summary: dict[str, float]) -> None:
    print(f"{title}:")
    print(
        "  "
        f"mean={summary['mean_ms']:.3f} ms, "
        f"median={summary['median_ms']:.3f} ms, "
        f"p90={summary['p90_ms']:.3f} ms, "
        f"p95={summary['p95_ms']:.3f} ms, "
        f"p99={summary['p99_ms']:.3f} ms"
    )
    print(
        "  "
        f"min={summary['min_ms']:.3f} ms, "
        f"max={summary['max_ms']:.3f} ms, "
        f"stdev={summary['stdev_ms']:.3f} ms"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark policy-server /predict latency.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--server_url", type=str, required=True, help="Policy server base URL")
    parser.add_argument("--timeout", type=float, default=120.0, help="HTTP timeout in seconds")
    parser.add_argument("--iterations", type=int, default=100, help="Measured /predict calls")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup calls excluded from stats")
    parser.add_argument("--output", type=str, default=None, help="Optional JSON output path")
    parser.add_argument(
        "--payload_json",
        type=str,
        default=None,
        help="Optional /predict request JSON to replay instead of synthetic payloads",
    )

    obs = parser.add_argument_group("Synthetic observation")
    obs.add_argument("--obs_mode", type=str, default="vla", choices=["state", "vla"])
    obs.add_argument("--num_envs", type=int, default=1)
    obs.add_argument("--state_dim", type=int, default=1, help="Flat state dim for --obs_mode state")
    obs.add_argument("--joint_dim", type=int, default=7, help="Joint position dim for VLA payloads")
    obs.add_argument("--cam_names", type=str, default="fixed_cam,wrist_cam")
    obs.add_argument("--image_width", type=int, default=320)
    obs.add_argument("--image_height", type=int, default=240)
    obs.add_argument("--jpeg_quality", type=int, default=90)
    obs.add_argument(
        "--image_history",
        type=int,
        default=0,
        help="Number of temporal frames per camera; 0 auto-detects from /info.",
    )
    obs.add_argument("--image_history_stride", type=int, default=1)
    obs.add_argument("--task_description", type=str, default="manipulate the object")

    rep = parser.add_argument_group("Representation")
    rep.add_argument("--control", type=str, default="joint_pos", choices=["joint_pos", "ik_abs", "ik_rel"])
    rep.add_argument("--action_format", type=str, default="abs_joint")
    rep.add_argument(
        "--state_format",
        type=str,
        default="auto",
        choices=["auto", "joint", "eef_pose", "both"],
        help="Proprio layout; auto matches eval.py (joint_pos→joint, ik_*→eef_pose).",
    )
    rep.add_argument("--orientation_rep", type=str, default="quat", choices=["quat", "euler"])

    args = parser.parse_args()
    if args.iterations <= 0:
        parser.error("--iterations must be positive")
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if args.num_envs <= 0:
        parser.error("--num_envs must be positive")
    if args.image_history < 0:
        parser.error("--image_history must be >= 0")
    if args.image_history_stride <= 0:
        parser.error("--image_history_stride must be positive")
    return args


def main() -> None:
    args = parse_args()
    client = PolicyClient(args.server_url, timeout=args.timeout)

    try:
        info = client.get_info()
        payload = load_payload(args, info)
        print(f"[INFO] Server: {args.server_url}")
        print(f"[INFO] Model info: {json.dumps(info, ensure_ascii=False)}")
        if not args.payload_json and args.obs_mode == "vla":
            print(f"[INFO] Synthetic VLA proprio state_format (resolved): {resolve_state_format(args)!r}")
            print(f"[INFO] Synthetic VLA image_history (resolved): {resolve_image_history(args, info)}")

        total_calls = args.warmup + args.iterations
        wall_ms: list[float] = []
        server_ms: list[float] = []
        errors = 0

        for i in range(total_calls):
            set_step_ids(payload, i)
            try:
                t0 = time.perf_counter()
                result = client.predict(payload)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
            except Exception as exc:
                errors += 1
                print(f"[ERROR] Request {i + 1}/{total_calls} failed: {exc}", file=sys.stderr)
                continue

            measured_wall = float(result.get("wall_latency_s", elapsed_ms / 1000.0)) * 1000.0
            measured_server = float(result.get("server_latency_s", 0.0)) * 1000.0
            if i >= args.warmup:
                wall_ms.append(measured_wall)
                if measured_server > 0.0:
                    server_ms.append(measured_server)

        wall_summary = summarize(wall_ms)
        server_summary = summarize(server_ms)

        print()
        print(f"[RESULT] completed={len(wall_ms)}/{args.iterations}, errors={errors}")
        print_summary("Wall latency (client round-trip)", wall_summary)
        if server_ms:
            print_summary("Server latency (reported by /predict)", server_summary)
        else:
            print("Server latency: not reported by /predict")

        if args.output:
            output = {
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "server_url": args.server_url,
                "server_info": info,
                "config": vars(args),
                "completed": len(wall_ms),
                "errors": errors,
                "wall_latency_ms": wall_ms,
                "server_latency_ms": server_ms,
                "summary": {
                    "wall_latency": wall_summary,
                    "server_latency": server_summary if server_ms else None,
                },
            }
            output_dir = os.path.dirname(os.path.abspath(args.output))
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(output, f, indent=2, ensure_ascii=False)
            print(f"[INFO] Wrote JSON: {args.output}")
    finally:
        client.close()


if __name__ == "__main__":
    main()
