#!/usr/bin/env python3
"""Batch evaluation across control / inference frequencies.

This script repeatedly invokes ``eval.py`` with different ``--ctrl_freq``
or ``--infer_freq`` values, collects per-run JSON results, and produces
a summary table.

Usage examples::

    # Sweep control frequencies (fixed inference frequency = 25 Hz)
    python sweep_eval.py \
        --sweep ctrl_freq \
        --ctrl_freqs 2.5 5 12.5 25 50 \
        --task PickPlace-Conveyor-Franka-DataCollection-v0 \
        --backend local --model_path /path/to/act_model \
        --task_profile pick_place_conveyor \
        --inference_mode sync --infer_freq 25 \
        --num_episodes 200 --num_envs 1

    # Sweep inference frequencies (fixed ctrl_freq)
    python sweep_eval.py \
        --sweep infer_freq \
        --infer_freqs 1 2 5 10 25 \
        --fixed_ctrl_freq 100 \
        --task PickPlace-Conveyor-Franka-DataCollection-v0 \
        --backend local --model_path /path/to/act_model \
        --task_profile pick_place_conveyor \
        --inference_mode async \
        --num_episodes 200 --num_envs 1
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime


def build_eval_cmd(
    eval_script: str,
    base_args: list[str],
    ctrl_freq: float | None,
    infer_freq: float | None,
    output_path: str,
) -> list[str]:
    """Build the command line for a single eval.py invocation.

    Parameters
    ----------
    ctrl_freq : optional control frequency in Hz to pass via ``--ctrl_freq``.
    infer_freq : optional inference frequency in Hz to pass via ``--infer_freq``.
    """
    cmd = [sys.executable, eval_script] + list(base_args)
    if ctrl_freq is not None:
        cmd += ["--ctrl_freq", str(ctrl_freq)]
    if infer_freq is not None:
        cmd += ["--infer_freq", str(infer_freq)]
    cmd += ["--output", output_path]
    return cmd


def main():
    parser = argparse.ArgumentParser(
        description="Sweep evaluation across frequencies.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--sweep",
        type=str,
        required=True,
        choices=["ctrl_freq", "infer_freq"],
        help="Which dimension to sweep.",
    )
    parser.add_argument(
        "--ctrl_freqs",
        type=float,
        nargs="+",
        default=None,
        help="List of control frequencies to sweep (for --sweep ctrl_freq).",
    )
    parser.add_argument(
        "--infer_freqs",
        type=float,
        nargs="+",
        default=None,
        help="List of inference frequencies in Hz to sweep (for --sweep infer_freq). "
        "Forwarded to eval.py as --infer_freq <Hz>.",
    )
    parser.add_argument(
        "--fixed_ctrl_freq",
        type=float,
        default=None,
        help="Fixed control freq to use when sweeping infer_freq.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Directory for per-run and summary JSON files. Default: sweep_results/<timestamp>",
    )

    # All remaining args are forwarded to eval.py
    args, remaining = parser.parse_known_args()

    eval_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval.py")
    if not os.path.isfile(eval_script):
        print(f"[ERROR] eval.py not found at: {eval_script}")
        sys.exit(1)

    # Determine sweep configs
    configs: list[dict] = []
    if args.sweep == "ctrl_freq":
        if not args.ctrl_freqs:
            parser.error("--ctrl_freqs is required when --sweep ctrl_freq")
        for freq in args.ctrl_freqs:
            configs.append({"ctrl_freq": freq, "infer_freq": None, "label": f"ctrl_{freq}Hz"})
    elif args.sweep == "infer_freq":
        if not args.infer_freqs:
            parser.error("--infer_freqs is required when --sweep infer_freq")
        for freq in args.infer_freqs:
            period_ms = 1000.0 / freq
            configs.append({
                "ctrl_freq": args.fixed_ctrl_freq,
                "infer_freq": freq,
                "label": f"infer_{freq}Hz_period{period_ms:.0f}ms",
            })

    # Output directory
    if args.output_dir:
        out_dir = args.output_dir
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sweep_results", timestamp)
    os.makedirs(out_dir, exist_ok=True)

    print(f"[SWEEP] {len(configs)} configurations → {out_dir}")
    print(f"[SWEEP] Base args: {' '.join(remaining)}")
    print()

    # Run each configuration
    all_results: list[dict] = []
    for i, cfg in enumerate(configs):
        label = cfg["label"]
        out_json = os.path.join(out_dir, f"{label}.json")
        cmd = build_eval_cmd(
            eval_script, remaining,
            ctrl_freq=cfg["ctrl_freq"],
            infer_freq=cfg["infer_freq"],
            output_path=out_json,
        )
        print(f"[SWEEP] [{i + 1}/{len(configs)}] {label}")
        print(f"  CMD: {' '.join(cmd)}")
        print()

        ret = subprocess.run(cmd, cwd=os.path.dirname(eval_script))
        if ret.returncode != 0:
            print(f"  [WARN] eval.py exited with code {ret.returncode}")

        # Collect result
        if os.path.isfile(out_json):
            with open(out_json) as f:
                result = json.load(f)
            result["sweep_label"] = label
            result["sweep_config"] = cfg
            all_results.append(result)
        else:
            print(f"  [WARN] No output file: {out_json}")

    # Summary
    print(f"\n{'=' * 70}")
    print(f"  SWEEP SUMMARY — {len(all_results)}/{len(configs)} completed")
    print(f"{'=' * 70}")
    header = f"  {'Config':<30} {'SR':>6} {'Ret':>8} {'Len':>8} {'Jerk':>8}"
    print(header)
    print(f"  {'-' * 66}")
    for r in all_results:
        m = r.get("metrics", {})
        label = r.get("sweep_label", "?")
        sr = m.get("success_rate", 0) * 100
        ret = m.get("mean_return", 0)
        length = m.get("mean_length", 0)
        jerk = m.get("mean_avg_jerk", 0)
        print(f"  {label:<30} {sr:>5.1f}% {ret:>8.2f} {length:>8.1f} {jerk:>8.4f}")
    print(f"{'=' * 70}\n")

    # Write summary JSON
    summary_path = os.path.join(out_dir, "sweep_summary.json")
    with open(summary_path, "w") as f:
        json.dump({
            "sweep_type": args.sweep,
            "num_configs": len(configs),
            "configs": configs,
            "results": all_results,
        }, f, indent=2)
    print(f"[SWEEP] Summary → {summary_path}")


if __name__ == "__main__":
    main()
