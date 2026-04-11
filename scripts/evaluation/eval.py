#!/usr/bin/env python3
# Copyright (c) 2022-2026, EMBench Project Developers.
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate policies under simulated inference latency via a remote policy server.

Time model
~~~~~~~~~~
All durations in this script are expressed in **milliseconds (ms)** and
converted internally to simulation sub-steps via::

    sim_steps = round(latency_ms / (sim_dt * 1000))

where ``sim_dt`` is the physics timestep (e.g. 0.01 s for 100 Hz).  One
**control step** (``env.step()``) always executes ``decimation`` physics
sub-steps, so the control period is ``sim_dt * decimation`` seconds.

Because latency is measured in ms (not in control steps), it is independent
of ``ctrl_freq``.  For example, ``--latency 100`` always equals 10 physics
sub-steps at 100 Hz regardless of whether the robot runs at 1 Hz or 50 Hz.

Simulated Synchronous Inference (``--inference_mode sync``)
    1. At sim time *t*, capture O_t.  Pause sim, call server (blocking).
    2. Advance physics by ``latency_ms`` with **zero actions** (latency
       penalty).  If latency is not a multiple of the control period,
       sub-control-step advancement is used.
    3. Execute the **just-returned** action chunk — one action per
       control step, H steps total.
    4. Repeat from 1.

Simulated Asynchronous Inference (``--inference_mode async``)
    1. At sim time *t*, capture O_t.  Pause sim, call server (blocking).
    2. Advance physics by ``latency_ms`` using the **previous cycle's**
       action chunk (one action per control step, cycling through the
       chunk).
    3. Store the just-returned actions for the *next* cycle.
    4. Repeat from 1.
    Actions are always one-cycle stale, reproducing real-world pipelined
    deployment where the robot keeps moving with old actions while the
    next inference runs.

Both modes support ``--latency <ms>`` (fixed) and ``--use_real_latency``
(measure actual wall-clock inference time per cycle, in ms).

How to use
----------
1. Start a policy server that implements the API in POLICY_SERVER.md
   (GET /info, POST /predict, optional POST /reset). Example::

       python your_policy_server.py   # e.g. listen on http://localhost:8000

2. From the project root, run eval with Isaac Sim (headless or with UI)::

       python scripts/evaluation/eval.py --task <TASK> --server_url <URL> [options]

   Or from scripts/evaluation/::

       python eval.py --task <TASK> --server_url <URL> [options]

3. Required: ``--task`` (e.g. PickPlace-Conveyor-Franka-v0),
   ``--server_url`` (e.g. http://localhost:8000).

4. Optional: ``--inference_mode sync|async``, ``--latency <ms>``,
   ``--use_real_latency``, ``--obs_mode state|vla``, ``--ctrl_freq`` (Hz),
   ``--control joint_pos|ik_abs|ik_rel``, ``--state_format auto|joint|eef_pose|both``,
   ``--orientation_rep quat|euler`` (default quat, same as collect), ``--num_episodes``,
   ``--output results.json``.  With ``--state_format auto`` (default), state follows
   control (joint_pos→joint, ik_abs|ik_rel→eef_pose), matching data collection.

Usage examples
--------------
    # Sync, 100 ms latency, state obs, 50 episodes
    python eval.py --task PickPlace-Conveyor-Franka-v0 \\
        --server_url http://localhost:8000 \\
        --inference_mode sync --latency 100 \\
        --num_episodes 50 --output results_sync.json

    # Async, real latency, VLA + IK absolute (state_format=auto → eef_pose, orient=quat like collect)
    python eval.py --task PickPlace-Conveyor-Franka-DataCollection-v0 \\
        --server_url http://localhost:8000 \\
        --inference_mode async --use_real_latency \\
        --control ik_abs --obs_mode vla --task_description "pick up the object" \\
        --num_episodes 20 --output results_async.json

    # Override control frequency to 10 Hz, joint pos (state_format=auto → joint)
    python eval.py --task PickPlace-Conveyor-Franka-v0 \\
        --server_url http://localhost:8000 --ctrl_freq 10 \\
        --control joint_pos
"""

from __future__ import annotations

import argparse
import re
from datetime import datetime

from isaaclab.app import AppLauncher

# ───────────────────────── CLI ───────────────────────── #

parser = argparse.ArgumentParser(
    description="Evaluate policies with simulated inference latency.",
    formatter_class=argparse.RawDescriptionHelpFormatter,
)

g_task = parser.add_argument_group("Task")
g_task.add_argument("--task", type=str, required=True, help="Registered Gym task name")
g_task.add_argument("--num_envs", type=int, default=4)
g_task.add_argument("--num_episodes", type=int, default=100, help="Total episodes to evaluate")

g_inf = parser.add_argument_group("Inference")
g_inf.add_argument("--server_url", type=str, required=True, help="Policy server base URL")
g_inf.add_argument(
    "--inference_mode",
    type=str,
    default="async",
    choices=["sync", "async"],
    help="sync = pause + penalty; async = pipeline. Default: async",
)
g_inf.add_argument(
    "--latency",
    type=float,
    default=50.0,
    help="Fixed inference latency in milliseconds (default: 50). "
    "Converted to simulation sub-steps internally.",
)
g_inf.add_argument(
    "--use_real_latency",
    action="store_true",
    help="Measure actual wall-clock inference time (ms) and use that as "
    "the latency instead of the fixed --latency value.",
)

g_ctrl = parser.add_argument_group("Control & representation")
g_ctrl.add_argument(
    "--control",
    type=str,
    default="joint_pos",
    choices=["joint_pos", "ik_abs", "ik_rel"],
    help="Robot control mode (joint_pos: 7+1, ik_abs: 6+1, ik_rel: 6+1). Default: joint_pos",
)
g_ctrl.add_argument(
    "--state_format",
    type=str,
    default="auto",
    choices=["auto", "joint", "eef_pose", "both"],
    help="Proprioception format: auto (follow control, same as collect) | joint | eef_pose | both. Default: auto",
)
g_ctrl.add_argument(
    "--orientation_rep",
    type=str,
    default="quat",
    choices=["quat", "euler"],
    help="EEF orientation in state: quat (w,x,y,z, 4D) or euler (roll,pitch,yaw, 3D). Default: quat (same as collect)",
)
g_ctrl.add_argument(
    "--action_scale",
    type=float,
    default=1.0,
    help="Scale factor for arm/pose actions before env.step (gripper unchanged). Default: 1.0",
)

g_obs = parser.add_argument_group("Observation")
g_obs.add_argument(
    "--obs_mode",
    type=str,
    default="vla",
    choices=["state", "vla"],
    help="state = flat vector; vla = images + proprioception. Default: vla",
)
g_obs.add_argument("--task_description", type=str, default="manipulate the object")
g_obs.add_argument("--cam_names", type=str, default="", help="Comma-separated; empty = auto-detect")
g_obs.add_argument("--ee_frame", type=str, default="ee_frame")
g_obs.add_argument("--arm_joints", type=str, default="panda_joint.*")
g_obs.add_argument("--finger_joints", type=str, default="panda_finger.*")

g_out = parser.add_argument_group("Output")
g_out.add_argument("--output", type=str, default=None, help="Save results JSON to this path")
g_out.add_argument(
    "--video_dir",
    type=str,
    default=None,
    help="Directory to save per-episode videos for ALL envs. Omit to disable.",
)
g_out.add_argument("--video_fps", type=int, default=30, help="Video FPS (default: 30)")
g_out.add_argument(
    "--video_cam",
    type=str,
    default=None,
    help="Scene camera name for per-env video (auto-detect if omitted). "
    "Requires a task with cameras (e.g. DataCollection variant).",
)

g_sim = parser.add_argument_group("Sim")
g_sim.add_argument("--disable_fabric", action="store_true", default=False)
g_sim.add_argument(
    "--ctrl_freq",
    type=float,
    default=None,
    help="Override robot control frequency (Hz). Adjusts decimation while keeping "
    "physics dt unchanged. Default: use task config (e.g. 50 Hz).",
)

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
if args_cli.obs_mode == "vla" or args_cli.video_dir:
    args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ───────────────── Post-launcher imports ─────────────── #

import json  # noqa: E402
import math  # noqa: E402
import os  # noqa: E402
import queue  # noqa: E402
import sys  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # noqa: E402

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

import isaaclab_tasks  # noqa: F401, E402
from isaaclab_tasks.utils import parse_env_cfg  # noqa: E402

import EMBench.tasks  # noqa: F401, E402

from policy_client import PolicyClient, encode_images_base64  # noqa: E402

# Control mode → action format (same as collect_vla_data.py for eval/collect consistency)
_CONTROL_TO_ACTION_FMT: dict[str, str] = {
    "joint_pos": "abs_joint",
    "ik_abs": "abs_eef_pose",
    "ik_rel": "rel_eef_pose",
}


# ─────────────────── Video Writer ────────────────────── #


class AsyncVideoWriter:
    """Background-thread video writer that manages per-env streams.

    All encoding and disk I/O happens on a single daemon thread.
    The main loop only calls non-blocking ``put_frame`` / ``finish_episode``.
    While recording, each env writes to a temp file; ``finish_episode``
    renames it to include the episode index and success/fail tag.
    """

    _SENTINEL = object()

    def __init__(self, video_dir: str, fps: int = 30):
        self.video_dir = video_dir
        self.fps = fps
        os.makedirs(video_dir, exist_ok=True)

        self._q: queue.Queue = queue.Queue(maxsize=2000)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    # -- public API (called from main thread, non-blocking) --

    def start_episode(self, env_id: int) -> None:
        """Begin recording a new episode for *env_id*."""
        self._q.put(("START", env_id, None, None))

    def put_frame(self, env_id: int, frame: np.ndarray) -> None:
        """Enqueue one RGB frame for *env_id*. Drops if queue is full."""
        try:
            self._q.put_nowait(("FRAME", env_id, frame, None))
        except queue.Full:
            pass

    def finish_episode(self, env_id: int, ep_idx: int, success: bool) -> None:
        """Finalize video for *env_id*, rename with ep_idx and result."""
        self._q.put(("END", env_id, ep_idx, success))

    def close(self) -> None:
        """Flush all remaining items and stop the background thread."""
        self._q.put(self._SENTINEL)
        self._thread.join(timeout=60)

    # -- background thread --

    def _loop(self) -> None:
        import av as _av
        from fractions import Fraction

        # env_id → (container, stream, frame_count, temp_path)
        writers: dict[int, tuple[_av.container.OutputContainer, _av.stream.Stream, int, str]] = {}

        def _open(env_id: int) -> None:
            tmp = os.path.join(self.video_dir, f"_rec_env{env_id}.mp4")
            container = _av.open(tmp, mode="w")
            stream = container.add_stream("libx264", rate=self.fps)
            stream.pix_fmt = "yuv420p"
            stream.time_base = Fraction(1, self.fps)
            writers[env_id] = (container, stream, 0, tmp)

        def _write(env_id: int, frame_rgb: np.ndarray) -> None:
            if env_id not in writers:
                return
            container, stream, count, tmp = writers[env_id]
            h, w = frame_rgb.shape[:2]
            if stream.width == 0:
                stream.width = w
                stream.height = h
            vf = _av.VideoFrame.from_ndarray(frame_rgb, format="rgb24")
            vf.pts = count
            vf.time_base = Fraction(1, self.fps)
            for packet in stream.encode(vf):
                container.mux(packet)
            writers[env_id] = (container, stream, count + 1, tmp)

        def _close(env_id: int) -> None:
            if env_id not in writers:
                return
            container, stream, _, tmp = writers.pop(env_id)
            for packet in stream.encode():
                container.mux(packet)
            container.close()
            return tmp

        while True:
            item = self._q.get()
            if item is self._SENTINEL:
                for eid in list(writers):
                    tmp = _close(eid)
                    if tmp is not None and os.path.isfile(tmp):
                        try:
                            os.remove(tmp)
                        except OSError:
                            pass
                break

            tag, env_id, arg1, arg2 = item

            if tag == "START":
                if env_id in writers:
                    tmp = _close(env_id)
                    if tmp is not None and os.path.isfile(tmp):
                        try:
                            os.remove(tmp)
                        except OSError:
                            pass
                _open(env_id)

            elif tag == "FRAME":
                _write(env_id, arg1)

            elif tag == "END":
                tmp = _close(env_id)
                if tmp is not None:
                    ep_idx, success = arg1, arg2
                    label = "success" if success else "fail"
                    final = os.path.join(
                        self.video_dir, f"episode_{ep_idx:04d}_{label}.mp4"
                    )
                    try:
                        os.replace(tmp, final)
                    except OSError:
                        pass


# ─────────────────────── Evaluator ───────────────────── #


class Evaluator:
    """Run evaluation under simulated inference latency."""

    def __init__(self, args: argparse.Namespace):
        # Task
        self.task: str = args.task
        self.num_envs: int = args.num_envs
        self.num_episodes: int = args.num_episodes

        # Inference
        self.server_url: str = args.server_url
        self.inference_mode: str = args.inference_mode
        self.latency_ms: float = args.latency
        self.use_real_latency: bool = args.use_real_latency

        # Control & representation (aligned with collect: action/state/rotation follow controller)
        self.control_mode: str = args.control
        self.action_fmt: str = _CONTROL_TO_ACTION_FMT[self.control_mode]
        if getattr(args, "state_format", "auto") == "auto":
            self.state_fmt = "joint" if self.control_mode == "joint_pos" else "eef_pose"
        else:
            self.state_fmt = args.state_format
        self.orient_rep: str = args.orientation_rep
        self.action_scale: float = args.action_scale

        # Observation
        self.obs_mode: str = args.obs_mode
        self.task_description: str = args.task_description
        self.cam_arg: str = args.cam_names
        self.ee_frame_name: str = args.ee_frame
        self.arm_pattern: str = args.arm_joints
        self.finger_pattern: str = args.finger_joints
        self.needs_eef: bool = self.state_fmt in ("eef_pose", "both")

        # Sim override
        self.ctrl_freq_override: float | None = args.ctrl_freq

        # Output
        self.output_path: str | None = args.output
        self.video_dir: str | None = args.video_dir
        self.video_fps: int = args.video_fps
        self.video_cam_arg: str | None = args.video_cam

        # Populated by setup()
        self.env: gym.Env = None  # type: ignore[assignment]
        self.menv: ManagerBasedRLEnv = None  # type: ignore[assignment]
        self.client: PolicyClient = None  # type: ignore[assignment]
        self.env_dt: float = 0.0
        self.action_horizon: int = 1
        self.cam_names: list[str] = []
        self.arm_ids: list[int] = []
        self.finger_ids: list[int] = []

        # Per-env episode tracking
        self._ep_return: list[float] = []
        self._ep_length: list[int] = []
        self._max_phase: list[int] = []
        self.results: list[dict] = []

    # ─────────────── Setup ─────────────── #

    def setup(self) -> None:
        env_cfg = parse_env_cfg(
            self.task,
            device=args_cli.device,
            num_envs=self.num_envs,
            use_fabric=not args_cli.disable_fabric,
        )

        # Override control mode (arm action space)
        self._apply_control_mode(env_cfg)

        # Override robot control frequency by adjusting decimation only.
        # render_interval is NOT changed — cameras keep running at sim_freq.
        if self.ctrl_freq_override is not None:
            new_dec = max(1, round(1.0 / (env_cfg.sim.dt * self.ctrl_freq_override)))
            old_freq = 1.0 / (env_cfg.sim.dt * env_cfg.decimation)
            env_cfg.decimation = new_dec
            actual_freq = 1.0 / (env_cfg.sim.dt * new_dec)
            print(
                f"[INFO] Control freq override: {old_freq:.1f} Hz → {actual_freq:.1f} Hz "
                f"(decimation {new_dec}, physics dt={env_cfg.sim.dt})"
            )

        self.sim_dt: float = env_cfg.sim.dt
        self.sim_freq: float = 1.0 / self.sim_dt
        self.decimation: int = env_cfg.decimation
        self.env_dt: float = self.sim_dt * self.decimation
        self.ctrl_freq: float = 1.0 / self.env_dt
        self.env = gym.make(self.task, cfg=env_cfg)
        self.menv = self.env.unwrapped  # type: ignore[assignment]

        # IK control changes the action dimension; disable the env's
        # built-in IK override which assumes joint_pos (8D) actions.
        if self.control_mode in ("ik_abs", "ik_rel"):
            self.menv.enable_ik_override = False

        # Video: under user dir create subdir {task}_{timestamp}
        self._video: AsyncVideoWriter | None = None
        self._video_cam_name: str | None = None
        self._video_actual_dir: str | None = None  # path passed to writer (for display)
        if self.video_dir:
            cam = self._resolve_video_cam()
            if cam is not None:
                self._video_cam_name = cam
                task_safe = re.sub(r"[<>:\"/\\|?*]", "_", self.task).strip(" .") or "task"
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                subdir = f"{task_safe}_{timestamp}"
                self._video_actual_dir = os.path.join(self.video_dir, subdir)
                self._video = AsyncVideoWriter(self._video_actual_dir, self.video_fps)
            else:
                print("[WARN] No scene camera found for per-env video. "
                      "Use a task with cameras (e.g. DataCollection variant) "
                      "or specify --video_cam. Video disabled.")

        # Enable per-physics-step video frame buffering inside the env
        if self._video and self._video_cam_name:
            if hasattr(self.menv, "enable_substep_recording"):
                self.menv.enable_substep_recording(self._video_cam_name)

        # Policy client
        self.client = PolicyClient(self.server_url)
        info = self.client.get_info()
        self.action_horizon = info.get("action_horizon", 1)

        if self.inference_mode == "async" and not self.use_real_latency:
            lat_sim = round(self.latency_ms / (self.sim_dt * 1000.0))
            lat_ctrl = lat_sim // self.decimation + (1 if lat_sim % self.decimation else 0)
            if self.action_horizon < lat_ctrl:
                print(
                    f"[WARN] action_horizon ({self.action_horizon}) < control steps "
                    f"in latency period ({lat_ctrl}). Some steps will use zero actions."
                )

        # VLA sensors
        if self.obs_mode == "vla":
            robot = self.menv.scene["robot"]
            self.arm_ids = list(robot.find_joints([self.arm_pattern])[0])
            self.finger_ids = list(robot.find_joints([self.finger_pattern])[0])
            self.cam_names = self._detect_cameras()

        # Per-env tracking
        self._ep_return = [0.0] * self.num_envs
        self._ep_length = [0] * self.num_envs
        self._max_phase = [0] * self.num_envs

        self._print_config()

    def _apply_control_mode(self, env_cfg) -> None:
        """Override env_cfg.actions.arm_action to match the desired control mode."""
        if self.control_mode == "joint_pos":
            return

        from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
        from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg

        from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG

        env_cfg.scene.robot = FRANKA_PANDA_HIGH_PD_CFG.replace(
            prim_path="{ENV_REGEX_NS}/Robot"
        )
        env_cfg.scene.robot.spawn.activate_contact_sensors = True

        if self.control_mode == "ik_abs":
            env_cfg.actions.arm_action = DifferentialInverseKinematicsActionCfg(
                asset_name="robot",
                joint_names=["panda_joint.*"],
                body_name="panda_hand",
                controller=DifferentialIKControllerCfg(
                    command_type="pose",
                    use_relative_mode=False,
                    ik_method="dls",
                ),
                body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(
                    pos=[0.0, 0.0, 0.107]
                ),
            )
            print("[INFO] Control mode: IK absolute pose (action dim = 6 + 1 gripper)")
        elif self.control_mode == "ik_rel":
            env_cfg.actions.arm_action = DifferentialInverseKinematicsActionCfg(
                asset_name="robot",
                joint_names=["panda_joint.*"],
                body_name="panda_hand",
                controller=DifferentialIKControllerCfg(
                    command_type="pose",
                    use_relative_mode=True,
                    ik_method="dls",
                ),
                scale=1.0,
                body_offset=DifferentialInverseKinematicsActionCfg.OffsetCfg(
                    pos=[0.0, 0.0, 0.107]
                ),
            )
            print("[INFO] Control mode: IK relative pose (action dim = 6 + 1 gripper)")

    @staticmethod
    def _quat_to_euler(q: torch.Tensor) -> torch.Tensor:
        """Quaternion (w,x,y,z) → euler (roll, pitch, yaw).  (..., 4) → (..., 3)."""
        w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
        roll = torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = torch.asin(torch.clamp(2 * (w * y - z * x), -1.0, 1.0))
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return torch.stack([roll, pitch, yaw], dim=-1)

    def _detect_cameras(self) -> list[str]:
        if self.cam_arg:
            return [
                n.strip()
                for n in self.cam_arg.split(",")
                if n.strip() and n.strip() in self.menv.scene.keys()
            ]
        found: list[str] = []
        for key in self.menv.scene.keys():
            ent = self.menv.scene[key]
            if (
                hasattr(ent, "data")
                and hasattr(ent.data, "output")
                and isinstance(ent.data.output, dict)
                and "rgb" in ent.data.output
            ):
                found.append(key)
        return found

    def _resolve_video_cam(self) -> str | None:
        """Pick the scene camera to use for per-env video capture."""
        if self.video_cam_arg:
            if self.video_cam_arg in self.menv.scene.keys():
                return self.video_cam_arg
            print(f"[WARN] --video_cam '{self.video_cam_arg}' not in scene.")
            return None
        for key in self.menv.scene.keys():
            ent = self.menv.scene[key]
            if (
                hasattr(ent, "data")
                and hasattr(ent.data, "output")
                and isinstance(ent.data.output, dict)
                and "rgb" in ent.data.output
            ):
                return key
        return None

    def _print_config(self) -> None:
        lat_sim = round(self.latency_ms / (self.sim_dt * 1000.0))
        print(f"\n{'=' * 60}")
        print(f"  Task            : {self.task}")
        print(f"  Inference mode  : {self.inference_mode}")
        if self.use_real_latency:
            print(f"  Latency         : measured from real inference time (ms)")
        else:
            print(f"  Latency         : {self.latency_ms:.1f} ms ({lat_sim} sim steps)")
        print(f"  Action horizon  : {self.action_horizon}")
        print(f"  Control mode    : {self.control_mode}")
        print(f"  Action format   : {self.action_fmt}")
        print(f"  State format    : {self.state_fmt} (orient={self.orient_rep})")
        print(f"  Action scale    : {self.action_scale} (arm/pose only, gripper unchanged)")
        print(f"  Obs mode        : {self.obs_mode}")
        print(f"  Num envs        : {self.num_envs}")
        print(f"  Num episodes    : {self.num_episodes}")
        print(f"  Sim freq        : {self.sim_freq:.0f} Hz (sim_dt={self.sim_dt:.4f}s)")
        print(f"  Ctrl freq       : {self.ctrl_freq:.1f} Hz (decimation={self.decimation})")
        print(f"  Server          : {self.server_url}")
        if self.cam_names:
            print(f"  Cameras         : {self.cam_names}")
        if self._video and self._video_actual_dir:
            print(f"  Video           : {self._video_actual_dir} @ {self.video_fps} FPS (cam={self._video_cam_name})")
        print(f"{'=' * 60}\n")

    # ─────────── Observation builder ─────────── #

    def _clone_obs(self, obs_buf) -> dict | torch.Tensor:
        """Return a copy of obs_buf (dict of tensors or single tensor)."""
        if isinstance(obs_buf, dict):
            return {k: v.clone() if isinstance(v, torch.Tensor) else v for k, v in obs_buf.items()}
        return obs_buf.clone()

    def _build_obs(self, obs) -> dict:
        """Package env observation for the policy server."""
        payload: dict = {
            "num_envs": self.num_envs,
            "step_ids": list(self._ep_length),
        }

        if self.obs_mode == "state":
            state = obs["policy"] if isinstance(obs, dict) else obs
            payload["type"] = "state"
            payload["state"] = state.cpu().numpy().tolist()
            payload["control_mode"] = self.control_mode
            payload["action_format"] = self.action_fmt
            payload["state_format"] = self.state_fmt
            payload["orientation_rep"] = self.orient_rep
            return payload

        # VLA mode: proprioception + images
        payload["type"] = "vla"
        robot = self.menv.scene["robot"]

        finger_mean = robot.data.joint_pos[:, self.finger_ids].mean(dim=-1, keepdim=True)
        gripper_state = (finger_mean > 0.035).float().cpu().numpy()

        proprio: dict = {"gripper_state": gripper_state.tolist()}

        if self.state_fmt in ("joint", "both"):
            joint_pos = robot.data.joint_pos[:, self.arm_ids].cpu().numpy()
            proprio["joint_positions"] = joint_pos.tolist()

        if self.needs_eef and self.ee_frame_name in self.menv.scene.keys():
            from isaaclab.utils.math import subtract_frame_transforms

            ee = self.menv.scene[self.ee_frame_name]
            pos_b, quat_b = subtract_frame_transforms(
                robot.data.root_pos_w,
                robot.data.root_quat_w,
                ee.data.target_pos_w[:, 0, :],
                ee.data.target_quat_w[:, 0, :],
            )
            proprio["eef_pos"] = pos_b.cpu().numpy().tolist()
            if self.orient_rep == "euler":
                orient = self._quat_to_euler(quat_b).cpu().numpy()
            else:
                orient = quat_b.cpu().numpy()
            proprio["eef_orient"] = orient.tolist()

        payload["proprioception"] = proprio
        payload["control_mode"] = self.control_mode
        payload["action_format"] = self.action_fmt
        payload["state_format"] = self.state_fmt
        payload["orientation_rep"] = self.orient_rep

        images: dict[str, list[str]] = {}
        for cam in self.cam_names:
            raw = self.menv.scene[cam].data.output["rgb"]
            imgs = [raw[i, ..., :3].cpu().numpy().astype(np.uint8) for i in range(self.num_envs)]
            images[cam] = encode_images_base64(imgs)
        payload["images"] = images
        payload["task_description"] = self.task_description

        return payload

    # ───────── Phase / episode tracking ──────── #

    def _track_phase(self) -> None:
        """Snapshot max task_phase *before* the step that may trigger auto-reset."""
        if not hasattr(self.menv, "task_phase"):
            return
        for eid in range(self.num_envs):
            ph = int(self.menv.task_phase[eid].item())
            if ph > self._max_phase[eid]:
                self._max_phase[eid] = ph

    # ─────────── Video capture ─────────── #

    def _capture_frame(self) -> None:
        """Enqueue per-env video frames.

        If the env buffers sub-step frames (one per physics step), all of
        them are written so the video runs at sim_freq regardless of the
        robot control frequency.  Otherwise falls back to a single frame
        from the current camera state.
        """
        if self._video is None:
            return
        substep = getattr(self.menv, "_substep_frames", None)
        if substep:
            for frame_batch in substep:
                for eid in range(self.num_envs):
                    self._video.put_frame(eid, frame_batch[eid])
            substep.clear()
        else:
            rgb = self.menv.scene[self._video_cam_name].data.output["rgb"]
            for eid in range(self.num_envs):
                frame = rgb[eid, ..., :3].cpu().numpy().astype(np.uint8)
                self._video.put_frame(eid, frame)

    def _process_dones(
        self,
        rew: torch.Tensor,
        terminated: torch.Tensor,
        truncated: torch.Tensor,
    ) -> list[int]:
        """Record finished episodes. Returns list of env IDs that just reset."""
        dones = terminated | truncated
        has_phase = hasattr(self.menv, "task_phase")
        reset_ids: list[int] = []

        for eid in range(self.num_envs):
            self._ep_return[eid] += rew[eid].item()
            self._ep_length[eid] += 1

            if not dones[eid]:
                continue

            # Determine success: prefer env's task_completed signal (object_in_box),
            # fall back to max_phase, then terminated-vs-truncated.
            tc = getattr(self.menv, "_last_step_task_completed", None)
            if tc is not None:
                success = bool(tc[eid].item()) if hasattr(tc[eid], "item") else bool(tc[eid])
            elif has_phase:
                success = self._max_phase[eid] >= 4
            else:
                success = bool(terminated[eid]) and not bool(truncated[eid])
            ep_idx = len(self.results)
            self.results.append({
                "episode": ep_idx,
                "success": success,
                "return": round(self._ep_return[eid], 4),
                "length": self._ep_length[eid],
                "max_phase": self._max_phase[eid] if has_phase else -1,
            })

            n = len(self.results)
            sr = sum(r["success"] for r in self.results) / n * 100
            tag = "OK" if success else "FAIL"
            print(
                f"  [{tag}] ep {n}: len={self._ep_length[eid]}  "
                f"ret={self._ep_return[eid]:.1f}  |  SR={sr:.1f}% ({n}/{self.num_episodes})"
            )

            if self._video is not None:
                self._video.finish_episode(eid, ep_idx, success)
                if not self._done_enough():
                    self._video.start_episode(eid)

            self._ep_return[eid] = 0.0
            self._ep_length[eid] = 0
            self._max_phase[eid] = 0
            reset_ids.append(eid)

        if reset_ids:
            self.client.notify_reset(reset_ids)
        return reset_ids

    def _done_enough(self) -> bool:
        return len(self.results) >= self.num_episodes

    # ─────────── Common inference call ─────────── #

    def _infer(self, obs) -> tuple[torch.Tensor, float]:
        """Pause sim, call server, return ``(actions, latency_ms)``.

        Measures wall-clock time of the blocking call.  If
        ``--use_real_latency`` is set, the measured time is used;
        otherwise the fixed ``--latency`` value is used.

        Returns:
            actions: ``(N, H, action_dim)`` tensor on device.
            latency_ms: latency in milliseconds.
        """
        payload = self._build_obs(obs)

        t0 = time.monotonic()
        result = self.client.predict(payload)
        wall_ms = (time.monotonic() - t0) * 1000.0

        actions = torch.tensor(
            result["actions"], device=self.menv.device, dtype=torch.float32
        )
        if self.action_scale != 1.0 and actions.shape[-1] > 1:
            actions = actions.clone()
            actions[..., :-1] *= self.action_scale

        latency = wall_ms if self.use_real_latency else self.latency_ms
        return actions, latency

    # ═══════════════════════════════════════════════════════ #
    #          Simulated Synchronous Inference                #
    # ═══════════════════════════════════════════════════════ #

    def _latency_to_sim_steps(self, latency_ms: float) -> int:
        """Convert latency in ms to number of physics sub-steps."""
        return max(0, round(latency_ms / (self.sim_dt * 1000.0)))

    def _run_sync(self) -> None:
        """Pause → infer → latency penalty (ms) → execute H actions.

        Latency is expressed in ms and converted to physics sub-steps.
        If latency does not align with full control steps, the remainder
        is handled via ``advance_sim`` (sub-control-step physics).
        After the latency period, the action chunk is executed — one
        action per control step, H steps total.
        """
        obs, _ = self.env.reset()
        if self._video:
            for eid in range(self.num_envs):
                self._video.start_episode(eid)
        zero = torch.zeros(self.env.action_space.shape, device=self.menv.device)
        dec = self.decimation
        has_advance = hasattr(self.menv, "advance_sim")

        while not self._done_enough():
            # ① Pause sim — capture observation and infer
            self._track_phase()
            acts, lat_ms = self._infer(obs)

            # ② Latency penalty: advance sim by lat_ms (zero actions)
            lat_sim = self._latency_to_sim_steps(lat_ms)
            full_ctrl = lat_sim // dec
            remainder = lat_sim % dec

            for _ in range(full_ctrl):
                self._track_phase()
                obs, rew, term, trunc, _info = self.env.step(zero)
                self._capture_frame()
                self._process_dones(rew, term, trunc)
                if self._done_enough():
                    return

            if remainder > 0:
                if has_advance:
                    self.menv.advance_sim(remainder, zero)
                    obs = self._clone_obs(self.menv.obs_buf)
                    self._capture_frame()
                else:
                    self._track_phase()
                    obs, rew, term, trunc, _info = self.env.step(zero)
                    self._capture_frame()
                    self._process_dones(rew, term, trunc)
                    if self._done_enough():
                        return

            # ③ Execute chunk: one action per control step
            H = acts.shape[1]
            for h in range(H):
                self._track_phase()
                obs, rew, term, trunc, _info = self.env.step(acts[:, h, :])
                self._capture_frame()
                resets = self._process_dones(rew, term, trunc)
                if resets and h < H - 1:
                    for eid in resets:
                        acts[eid, h + 1 :, :] = 0.0
                if self._done_enough():
                    return

    # ═══════════════════════════════════════════════════════ #
    #         Simulated Asynchronous Inference                #
    # ═══════════════════════════════════════════════════════ #

    def _run_async(self) -> None:
        """Pause → infer → execute *previous* chunk for latency_ms.

        Each cycle advances sim by ``latency_ms`` worth of physics
        sub-steps.  The actions executed are always from the *previous*
        inference (one cycle stale), reproducing real-world pipelined
        deployment.

        Cycle::

            ① Pause sim.  Capture O_t.  Blocking infer → A_t (+ latency_ms).
            ② Resume sim.  Execute prev_actions at ctrl_freq for the
               duration of the latency.  Sub-control-step remainder is
               handled via ``advance_sim``.
            ③ Store A_t as prev_actions for next cycle.
            ④ Repeat from ①.

        First cycle has no previous actions → zero actions.
        """
        obs, _ = self.env.reset()
        if self._video:
            for eid in range(self.num_envs):
                self._video.start_episode(eid)
        zero = torch.zeros(self.env.action_space.shape, device=self.menv.device)
        dec = self.decimation
        has_advance = hasattr(self.menv, "advance_sim")

        prev_actions: torch.Tensor | None = None

        while not self._done_enough():
            # ① Pause sim — capture observation and infer
            self._track_phase()
            new_actions, lat_ms = self._infer(obs)

            # ② Execute PREVIOUS chunk during the latency period
            lat_sim = self._latency_to_sim_steps(lat_ms)
            full_ctrl = lat_sim // dec
            remainder = lat_sim % dec
            # Must call env.step() at least once per cycle for episode
            # bookkeeping (termination checks, episode_length_buf, resets).
            if full_ctrl == 0:
                full_ctrl = 1
                remainder = 0
            aidx = 0

            for _ in range(full_ctrl):
                self._track_phase()
                if prev_actions is not None and aidx < prev_actions.shape[1]:
                    action = prev_actions[:, aidx, :]
                    aidx += 1
                else:
                    action = zero

                obs, rew, term, trunc, _info = self.env.step(action)
                self._capture_frame()
                resets = self._process_dones(rew, term, trunc)
                if resets and prev_actions is not None:
                    if aidx < prev_actions.shape[1]:
                        for eid in resets:
                            prev_actions[eid, aidx:, :] = 0.0
                if self._done_enough():
                    return

            if remainder > 0:
                if prev_actions is not None and aidx < prev_actions.shape[1]:
                    action = prev_actions[:, aidx, :]
                else:
                    action = zero
                if has_advance:
                    self.menv.advance_sim(remainder, action)
                    obs = self._clone_obs(self.menv.obs_buf)
                    self._capture_frame()
                else:
                    self._track_phase()
                    obs, rew, term, trunc, _info = self.env.step(action)
                    self._capture_frame()
                    self._process_dones(rew, term, trunc)
                    if self._done_enough():
                        return

            # ③ Store current result for the next cycle
            prev_actions = new_actions

    # ═══════════════════════════════════════════════════════ #
    #                    Entry point                          #
    # ═══════════════════════════════════════════════════════ #

    def run(self) -> None:
        self.setup()
        try:
            if self.inference_mode == "sync":
                self._run_sync()
            else:
                self._run_async()
        except KeyboardInterrupt:
            print("\n[INFO] Interrupted by user.")
        finally:
            if self._video:
                self._video.close()
            self._report()
            self.client.close()
            self.env.close()

    # ─────────── Reporting ─────────── #

    def _report(self) -> None:
        n = len(self.results)
        if n == 0:
            print("[WARN] No completed episodes.")
            return

        successes = sum(r["success"] for r in self.results)
        returns = [r["return"] for r in self.results]
        lengths = [r["length"] for r in self.results]

        summary = {
            "config": {
                "task": self.task,
                "inference_mode": self.inference_mode,
                "latency_ms": self.latency_ms,
                "use_real_latency": self.use_real_latency,
                "action_horizon": self.action_horizon,
                "obs_mode": self.obs_mode,
                "num_envs": self.num_envs,
                "sim_freq_hz": round(self.sim_freq, 2),
                "ctrl_freq_hz": round(self.ctrl_freq, 2),
                "sim_dt": self.sim_dt,
                "env_dt": self.env_dt,
            },
            "metrics": {
                "total_episodes": n,
                "successes": successes,
                "success_rate": round(successes / n, 4),
                "mean_return": round(float(np.mean(returns)), 4),
                "std_return": round(float(np.std(returns)), 4),
                "mean_length": round(float(np.mean(lengths)), 2),
                "std_length": round(float(np.std(lengths)), 2),
            },
            "episodes": self.results,
        }

        print(f"\n{'=' * 60}")
        print(f"  Episodes    : {n}")
        print(f"  Success     : {successes}/{n} = {successes / n * 100:.1f}%")
        print(f"  Return      : {np.mean(returns):.2f} ± {np.std(returns):.2f}")
        print(f"  Length      : {np.mean(lengths):.1f} ± {np.std(lengths):.1f}")
        print(f"{'=' * 60}\n")

        if self.output_path:
            os.makedirs(os.path.dirname(self.output_path) or ".", exist_ok=True)
            with open(self.output_path, "w") as f:
                json.dump(summary, f, indent=2)
            print(f"[INFO] Results → {self.output_path}")


# ───────────────────── main ──────────────────────────── #


def main():
    Evaluator(args_cli).run()
    simulation_app.close()


if __name__ == "__main__":
    main()
