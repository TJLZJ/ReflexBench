#!/usr/bin/env python3
"""
ACT 评测脚本：同步推理模式 — 推理期间机械臂冻结，扫描控制频率/推理频率

核心原理 (Sync Chunk Inference)：
  推理时机械臂冻结（保持当前关节位置），但世界（传送带/方块）继续运动。
  推理完成后，按控制频率逐步执行 chunk 中的动作。

  循环：
    观测 → 推理（arm冻结, 世界继续）→ 执行 chunk → 观测 → ...

  与异步推理的关键区别：
    - 同步：推理期间 arm 不动，只有世界在动
    - 异步：推理期间 arm 继续执行上一次 chunk 的动作

  实验目标：
    - 固定推理频率（默认 25Hz = 40ms 等效）时扫描控制频率
    - 固定控制频率时扫描推理频率
    - 与异步推理对比，量化"推理期间 arm 冻结"的成功率损失

使用方法:
    cd ~/IsaacLab

    # 扫描控制频率（固定推理频率 25Hz，等效 40ms）
    ./isaaclab.sh -p .../eval_act_sync_chunk.py --headless \\
        --sweep ctrl_freq \\
        --infer_freq 25 \\
        --ctrl_freqs 2.5 5 8.33 12.5 25 50 100 \\
        --execution_horizon 8

    # 扫描推理频率（固定控制频率 25Hz）
    ./isaaclab.sh -p .../eval_act_sync_chunk.py --headless \\
        --sweep infer_freq \\
        --ctrl_freq 25 \\
        --infer_freqs 1.5625 3.125 6.25 12.5 25 50 100 \\
        --execution_horizon 8
"""

from __future__ import annotations

import sys
import os
import argparse
import json
import time
import cv2
from datetime import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from isaaclab.app import AppLauncher

# ===== 命令行参数 =====
parser = argparse.ArgumentParser(
    description="ACT Eval: Sync Chunk Inference — sweep ctrl_freq or infer_freq",
)
parser.add_argument(
    "--sweep", type=str, choices=["ctrl_freq", "infer_freq", "infer_latency"], default="ctrl_freq",
    help="Sweep mode: ctrl_freq (fixed infer freq, vary ctrl) or infer_freq (fixed ctrl, vary infer freq). infer_latency is kept as a legacy alias.",
)
parser.add_argument(
    "--model_path", type=str,
    default=os.path.join(
        os.path.dirname(__file__),
        "outputs_12.5hz_v0.3_balanced_15_10/checkpoints/last/pretrained_model",
    ),
    help="Path to pretrained ACT model",
)
# 控制频率参数
parser.add_argument(
    "--ctrl_freq", type=float, default=25.0,
    help="Fixed control frequency (Hz), used when --sweep infer_freq (default: 25)",
)
parser.add_argument(
    "--ctrl_freqs", type=float, nargs="+",
    default=[1.56, 2.08, 2.5, 3.125, 4.17, 5.0, 6.25, 8.33, 12.5, 25.0, 33.33, 50.0, 100.0],
    help="Control frequencies to sweep (Hz), used when --sweep ctrl_freq",
)
# 推理频率参数
parser.add_argument(
    "--infer_freq", type=float, default=None,
    help="Fixed inference frequency (Hz), used when --sweep ctrl_freq (default: 25)",
)
parser.add_argument(
    "--infer_freqs", type=float, nargs="+", default=None,
    help="Inference frequencies to sweep (Hz), used when --sweep infer_freq",
)
# 兼容旧命令：仍可用延迟传参，内部会转成频率
parser.add_argument(
    "--simulated_infer_ms", type=float, default=None,
    help="Legacy alias: fixed inference latency (ms), used when --sweep ctrl_freq",
)
parser.add_argument(
    "--infer_latencies", type=float, nargs="+", default=None,
    help="Legacy alias: inference latencies (ms), used when --sweep infer_latency",
)
parser.add_argument(
    "--execution_horizon", type=int, default=None,
    help="每次推理后执行的动作数 (default: model's chunk_size)",
)
parser.add_argument("--num_groups", type=int, default=7, help="Number of Y-position groups")
parser.add_argument("--tests_per_group", type=int, default=7, help="Tests per group")
parser.add_argument("--output_dir", type=str, default=None, help="Directory to save results")
parser.add_argument(
    "--temporal_ensemble_coeff", type=float, default=None,
    help="Temporal ensemble coefficient (None=disabled)",
)
parser.add_argument("--video", action="store_true", help="Record videos for all test episodes")
parser.add_argument("--video_dir", type=str, default=None, help="Custom directory to save videos")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.enable_cameras = True

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ===== AppLauncher 之后的导入 =====
import numpy as np
import torch
import gymnasium as gym
from isaaclab.envs import ManagerBasedRLEnv

import EMBench.tasks  # noqa: F401

# ===== 常量 =====
ACTION_SCALE = 0.1
SIM_DT = 0.01          # 物理步长 100Hz
TRAIN_DECIMATION = 4   # 训练环境 manager tick: 25Hz
CTRL_FREQ_REL_TOL = 0.05
Y_MIN = -0.3
Y_MAX = 0.4
BASE_SEED = 42
BOX_X_RANGE = (-0.15, 0.15)
BOX_Y_RANGE = (-0.6, -0.3)
BOX_Z_RANGE = (0.02, 0.05)

PHASE_NAMES = {0: "接近", 1: "提升", 2: "运送", 3: "释放", 4: "回位", 5: "完成"}
DEFAULT_INFER_FREQ = 25.0
DEFAULT_INFER_FREQS = [1.5625, 3.125, 6.25, 12.5, 25.0, 50.0, 100.0]


# ============================================================
#  工具函数
# ============================================================
def _fmt_lat(ms: float) -> str:
    return f"{ms:g}"


def _fmt_freq(f: float) -> str:
    return f"{f:g}"


def quantize_frequency_to_physics_steps(freq_hz: float, label: str) -> tuple[int, float]:
    if freq_hz <= 0:
        raise ValueError(f"{label} 必须 > 0，收到 {freq_hz}.")
    n_steps = max(1, round(1.0 / freq_hz / SIM_DT))
    actual_freq = 1.0 / (n_steps * SIM_DT)
    rel_err = abs(actual_freq - freq_hz) / freq_hz
    if rel_err > CTRL_FREQ_REL_TOL:
        raise ValueError(
            f"{label}={freq_hz}Hz 无法在 {SIM_DT * 1000:.0f}ms 物理步网格上精确表示，"
            f"实际会变成 {actual_freq:.4f}Hz（误差 {rel_err * 100:.1f}%）。"
        )
    return n_steps, actual_freq


def quantize_infer_frequency(freq_hz: float, label: str = "infer_freq") -> tuple[int, float, float]:
    n_steps, actual_freq = quantize_frequency_to_physics_steps(freq_hz, label)
    actual_ms = n_steps * SIM_DT * 1000.0
    return n_steps, actual_freq, actual_ms


def install_phase_tracker(manager_env: ManagerBasedRLEnv) -> bool:
    manager_env._phase_at_term = -1
    if not hasattr(manager_env, "_reset_idx"):
        print("  [WARN] _reset_idx not found — will use max_phase heuristic")
        return False
    original_reset_idx = manager_env._reset_idx

    def _patched_reset_idx(env_ids, *args, **kwargs):
        if len(env_ids) > 0 and hasattr(manager_env, "task_phase"):
            manager_env._phase_at_term = manager_env.task_phase[env_ids[0]].item()
        return original_reset_idx(env_ids, *args, **kwargs)

    manager_env._reset_idx = _patched_reset_idx
    print("  Phase tracker installed (for diagnostics only)")
    return True


def is_object_in_box(manager_env: ManagerBasedRLEnv, env_id: int = 0) -> bool:
    object_asset = manager_env.scene["object"]
    object_pos_w = object_asset.data.root_pos_w[env_id, :3]
    env_origin = manager_env.scene.env_origins[env_id, :3]
    object_pos_local = object_pos_w - env_origin
    return bool(
        BOX_X_RANGE[0] <= object_pos_local[0].item() <= BOX_X_RANGE[1]
        and BOX_Y_RANGE[0] <= object_pos_local[1].item() <= BOX_Y_RANGE[1]
        and BOX_Z_RANGE[0] <= object_pos_local[2].item() <= BOX_Z_RANGE[1]
    )


# ============================================================
#  模型加载
# ============================================================
def _ensure_lerobot_importable():
    """Ensure lerobot is importable. If installed via pip, nothing to do.
    Otherwise check LEROBOT_SRC env var or fall back to ~/lerobot/src."""
    try:
        import lerobot  # noqa: F401
        return
    except ImportError:
        pass
    src = os.environ.get("LEROBOT_SRC", os.path.expanduser("~/lerobot/src"))
    if os.path.isdir(src):
        sys.path.insert(0, src)
    else:
        raise ImportError(
            "Cannot import lerobot. Install via pip or set LEROBOT_SRC "
            "to the path containing the lerobot package (e.g. /path/to/lerobot/src)."
        )


def load_act_model(model_path: str, temporal_ensemble_coeff: float | None = None):
    print("[1/2] Loading ACT model ...")
    _ensure_lerobot_importable()

    from lerobot.policies.act.modeling_act import ACTPolicy
    from lerobot.policies.factory import make_pre_post_processors

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    policy = ACTPolicy.from_pretrained(model_path)

    if temporal_ensemble_coeff is not None:
        policy.config.temporal_ensemble_coeff = temporal_ensemble_coeff
        from lerobot.policies.act.modeling_act import ACTTemporalEnsembler
        policy.temporal_ensembler = ACTTemporalEnsembler(
            temporal_ensemble_coeff, policy.config.chunk_size
        )
        print(f"  Temporal Ensemble enabled: coeff={temporal_ensemble_coeff}")

    policy.to(device)
    policy.eval()

    preprocessor, postprocessor = make_pre_post_processors(
        policy.config,
        model_path,
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )

    print(f"  Model loaded on {device}, chunk_size={policy.config.chunk_size}, "
          f"n_action_steps={policy.config.n_action_steps}")
    return policy, preprocessor, postprocessor, device


# ============================================================
#  环境初始化
# ============================================================
def setup_environment():
    print("[2/2] Setting up environment ...")

    from EMBench.tasks.manager_based.pick_place_conveyor.config.franka.joint_pos_env_cfg import FrankaPickPlaceConveyorEnvCfg_PLAY
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import CameraCfg
    from isaaclab.utils.math import quat_from_euler_xyz
    import math

    env_cfg = FrankaPickPlaceConveyorEnvCfg_PLAY()
    env_cfg.scene.num_envs = 1
    env_cfg.observations.policy.enable_corruption = False
    env_cfg.events.print_pos = None
    env_cfg.decimation = TRAIN_DECIMATION
    env_cfg.sim.render_interval = 1

    cam_dt = 0.01

    _roll = math.radians(180)
    _pitch = math.radians(-35)
    _yaw = math.radians(180)
    q = quat_from_euler_xyz(
        torch.tensor([_roll]), torch.tensor([_pitch]), torch.tensor([_yaw])
    ).squeeze().tolist()
    FIXED_CAM_QUAT = (q[3], q[0], q[1], q[2])

    env_cfg.scene.fixed_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/fixed_cam",
        update_period=cam_dt, height=224, width=224, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0, focus_distance=400.0,
            horizontal_aperture=20.955, clipping_range=(0.1, 5),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(1.5, 0.1, 1.1), rot=FIXED_CAM_QUAT, convention="world",
        ),
    )

    env_cfg.scene.wrist_cam = CameraCfg(
        prim_path="{ENV_REGEX_NS}/Robot/panda_hand/wrist_cam",
        update_period=cam_dt, height=224, width=224, data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            focal_length=24.0, focus_distance=400.0,
            horizontal_aperture=20.955, clipping_range=(0.01, 100.0),
        ),
        offset=CameraCfg.OffsetCfg(
            pos=(0.2, 0.0, -0.1),
            rot=(0.6830, -0.1830, -0.1830, 0.6830),
            convention="ros",
        ),
    )

    env = gym.make("PickPlace-Conveyor-Franka-Play-v0", cfg=env_cfg)
    manager_env: ManagerBasedRLEnv = env.unwrapped
    manager_env.enable_ik_override = False
    print("  IK override DISABLED — ACT controls the full episode")
    print(
        f"  Environment ready  (decimation={TRAIN_DECIMATION}, "
        f"physics_dt={manager_env.physics_dt}s, step_dt={manager_env.step_dt}s)"
    )
    return env, manager_env


# ============================================================
#  观测 / 动作辅助函数
# ============================================================
def get_observation(manager_env: ManagerBasedRLEnv, env_id: int = 0):
    fixed_rgb = (
        manager_env.scene["fixed_cam"]
        .data.output["rgb"][env_id][..., :3]
        .cpu().numpy().astype(np.uint8)
    )
    wrist_rgb = (
        manager_env.scene["wrist_cam"]
        .data.output["rgb"][env_id][..., :3]
        .cpu().numpy().astype(np.uint8)
    )
    robot = manager_env.scene["robot"]
    arm_joint_ids = robot.find_joints(["panda_joint.*"])[0]
    joint_pos = robot.data.joint_pos[env_id, arm_joint_ids].cpu().numpy()
    finger_ids = robot.find_joints(["panda_finger.*"])[0]
    finger_pos = robot.data.joint_pos[env_id, finger_ids].mean().item()
    gripper_state = np.array([1.0 if finger_pos > 0.03 else 0.0], dtype=np.float32)
    state = np.concatenate([joint_pos, gripper_state]).astype(np.float32)
    return fixed_rgb, wrist_rgb, state


def build_obs_dict(fixed_rgb, wrist_rgb, state, device):
    return {
        "observation.images.fixed_cam": (
            torch.from_numpy(fixed_rgb).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device)
        ),
        "observation.images.wrist_cam": (
            torch.from_numpy(wrist_rgb).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device)
        ),
        "observation.state": (
            torch.from_numpy(state).float().unsqueeze(0).to(device)
        ),
    }


def prepare_env_action(action_np, current_joint_pos, device):
    joint_rel = (action_np[:7] - current_joint_pos) / ACTION_SCALE
    gripper = 1.0 if float(action_np[7]) > 0.5 else -1.0
    arr = np.concatenate([joint_rel, np.array([gripper], dtype=np.float32)])
    return torch.tensor(arr, dtype=torch.float32, device=device).unsqueeze(0)


def apply_interval_events_physics_step(manager_env: ManagerBasedRLEnv) -> None:
    """Match PickPlaceConveyorEnv.step: interval terms every physics sub-step with physics_dt."""
    if "interval" in manager_env.event_manager.available_modes:
        manager_env.event_manager.apply(mode="interval", dt=manager_env.physics_dt)


def physics_step_with_target(
    manager_env: ManagerBasedRLEnv,
    action_np: np.ndarray,
    arm_joint_ids,
    device,
    is_rendering: bool,
) -> None:
    robot = manager_env.scene["robot"]
    current_joint_pos = robot.data.joint_pos[0, arm_joint_ids].cpu().numpy()
    env_action = prepare_env_action(action_np, current_joint_pos, device)

    manager_env.action_manager.process_action(env_action)
    manager_env._sim_step_counter += 1
    manager_env.action_manager.apply_action()
    manager_env.scene.write_data_to_sim()
    manager_env.sim.step(render=False)
    if manager_env._sim_step_counter % manager_env.cfg.sim.render_interval == 0 and is_rendering:
        manager_env.sim.render()
    manager_env.scene.update(dt=manager_env.physics_dt)
    apply_interval_events_physics_step(manager_env)


def physics_step_freeze_arm(
    manager_env: ManagerBasedRLEnv,
    arm_joint_ids,
    device,
    is_rendering: bool,
    last_gripper_cmd: float,
) -> None:
    """1个物理步：arm 保持当前位置 (target=current)，世界继续运动。"""
    robot = manager_env.scene["robot"]
    current_pos = robot.data.joint_pos[0, arm_joint_ids].cpu().numpy()
    gripper_val = 1.0 if last_gripper_cmd > 0.5 else 0.0
    freeze_target = np.concatenate([current_pos, np.array([gripper_val], dtype=np.float32)])
    physics_step_with_target(manager_env, freeze_target, arm_joint_ids, device, is_rendering)


def manager_tick_post_physics(manager_env: ManagerBasedRLEnv):
    manager_env.episode_length_buf += 1
    manager_env.common_step_counter += 1

    manager_env.reset_buf = manager_env.termination_manager.compute()
    manager_env.reset_terminated = manager_env.termination_manager.terminated
    manager_env.reset_time_outs = manager_env.termination_manager.time_outs
    manager_env.reward_buf = manager_env.reward_manager.compute(dt=manager_env.step_dt)

    reset_env_ids = manager_env.reset_buf.nonzero(as_tuple=False).squeeze(-1)
    if len(reset_env_ids) > 0:
        manager_env._reset_idx(reset_env_ids)
        if manager_env.sim.has_rtx_sensors() and manager_env.cfg.num_rerenders_on_reset > 0:
            for _ in range(manager_env.cfg.num_rerenders_on_reset):
                manager_env.sim.render()

    manager_env.command_manager.compute(dt=manager_env.step_dt)
    manager_env.obs_buf = manager_env.observation_manager.compute(update_history=True)

    return (
        manager_env.obs_buf,
        manager_env.reward_buf,
        manager_env.reset_terminated,
        manager_env.reset_time_outs,
        manager_env.extras,
    )


def refresh_observations_without_advancing_episode(manager_env: ManagerBasedRLEnv) -> None:
    if manager_env.sim.has_rtx_sensors():
        manager_env.sim.render()
    manager_env.scene.update(dt=manager_env.physics_dt)
    manager_env.obs_buf = manager_env.observation_manager.compute(update_history=True)


# ============================================================
#  测试场景生成
# ============================================================
def generate_test_y_positions(num_groups: int, tests_per_group: int):
    bin_width = (Y_MAX - Y_MIN) / num_groups
    positions = []
    for g in range(num_groups):
        y_lo = Y_MIN + g * bin_width
        y_hi = y_lo + bin_width
        half_sp = bin_width / (2 * tests_per_group)
        ys = np.linspace(y_lo + half_sp, y_hi - half_sp, tests_per_group)
        positions.append(ys)
    return positions


def override_object_y(manager_env: ManagerBasedRLEnv, target_y: float, env_id: int = 0):
    obj = manager_env.scene["object"]
    root_state = obj.data.root_state_w.clone()
    env_origin_y = manager_env.scene.env_origins[env_id, 1].item()
    root_state[env_id, 1] = env_origin_y + target_y
    root_state[env_id, 7:13] = 0.0
    obj.write_root_state_to_sim(root_state)


# ============================================================
#  平滑度指标
# ============================================================
def calculate_smoothness(actions_list: list[np.ndarray]) -> tuple[float, float]:
    if len(actions_list) < 3:
        return 0.0, 0.0
    actions = np.array(actions_list)
    arm_actions = actions[:, :7]
    diff1 = np.linalg.norm(np.diff(arm_actions, axis=0), axis=1)
    avg_diff = np.mean(diff1)
    diff2 = np.linalg.norm(np.diff(arm_actions, n=2, axis=0), axis=1)
    avg_jerk = np.mean(diff2)
    return float(avg_diff), float(avg_jerk)


# ============================================================
#  动作收集
# ============================================================
def collect_action_chunk(policy, obs_dict, preprocessor, postprocessor, n_actions):
    obs = preprocessor(obs_dict)

    t0 = time.time()
    with torch.no_grad():
        raw_chunk = policy.predict_action_chunk(obs)
    t_infer = time.time() - t0

    chunk = postprocessor(raw_chunk).cpu().numpy()
    if chunk.ndim == 3:
        chunk = chunk.squeeze(0)

    return list(chunk[:n_actions]), t_infer


# ============================================================
#  评测核心逻辑：同步推理（arm 冻结 + chunk 执行）
# ============================================================
def run_single_episode_sync(
    env, manager_env, policy, preprocessor, postprocessor,
    device, default_joint_pos,
    ctrl_freq: float,
    simulated_infer_ms: float,
    execution_horizon: int,
    max_physics_steps: int,
    record_video: bool = False,
) -> dict:
    """同步推理：推理期间 arm 冻结，世界继续；推理完后执行 chunk。"""
    n_ctrl_phys, _actual_ctrl_freq = quantize_frequency_to_physics_steps(ctrl_freq, "ctrl_freq")
    n_infer_phys = max(1, round(simulated_infer_ms / 1000.0 / SIM_DT))

    robot = manager_env.scene["robot"]
    arm_joint_ids = robot.find_joints(["panda_joint.*"])[0]
    is_rendering = manager_env.sim.has_gui() or manager_env.sim.has_rtx_sensors()

    step = 0
    done = False
    max_phase = 0
    success = False
    total_reward = 0.0
    end_reason = "timeout"
    total_physics = 0
    frames = []
    executed_actions = []
    object_in_box = False

    real_infer_times: list[float] = []
    n_freeze_steps = 0
    n_execute_steps = 0

    manager_env._phase_at_term = -1

    last_gripper_cmd = 1.0  # 默认张开

    def _check_done_and_success():
        """检查 object_in_box 和 manager tick 后的终止条件。"""
        nonlocal done, success, end_reason, object_in_box, total_reward, max_phase

        if hasattr(manager_env, "task_phase"):
            max_phase = max(max_phase, manager_env.task_phase[0].item())

        object_in_box = is_object_in_box(manager_env, env_id=0)
        if object_in_box:
            success = True
            done = True
            end_reason = "success"
            return

        if total_physics % TRAIN_DECIMATION == 0:
            _obs, reward, terminated, truncated, _info = manager_tick_post_physics(manager_env)
            total_reward += reward.sum().item()
            if terminated.any() or truncated.any():
                done = True
                if truncated.any():
                    end_reason = "timeout"
                elif terminated.any():
                    if is_object_in_box(manager_env, env_id=0):
                        success = True
                        end_reason = "success"
                    else:
                        end_reason = "dropped"

    while not done and total_physics < max_physics_steps:
        # === 观测 ===
        fixed_rgb, wrist_rgb, state = get_observation(manager_env, env_id=0)
        obs_dict = build_obs_dict(fixed_rgb, wrist_rgb, state, device)

        # === 推理（实际计算 + 模拟延迟期间 arm 冻结）===
        chunk, t_real = collect_action_chunk(
            policy, obs_dict, preprocessor, postprocessor, execution_horizon
        )
        real_infer_times.append(t_real)

        # --- 冻结阶段：arm 保持当前位置，世界继续 ---
        for _ in range(n_infer_phys):
            if done or total_physics >= max_physics_steps:
                break
            physics_step_freeze_arm(
                manager_env, arm_joint_ids, device, is_rendering, last_gripper_cmd
            )
            total_physics += 1
            n_freeze_steps += 1
            _check_done_and_success()

        # === 执行阶段：逐步执行 chunk 中的动作 ===
        for action_np in chunk:
            if done or total_physics >= max_physics_steps:
                break
            last_gripper_cmd = float(action_np[7])
            executed_actions.append(action_np)
            step += 1

            if record_video:
                frame = (
                    manager_env.scene["fixed_cam"]
                    .data.output["rgb"][0][..., :3]
                    .cpu().numpy().astype(np.uint8)
                )
                frames.append(frame)

            for _ in range(n_ctrl_phys):
                if done or total_physics >= max_physics_steps:
                    break
                physics_step_with_target(
                    manager_env, action_np, arm_joint_ids, device, is_rendering
                )
                total_physics += 1
                n_execute_steps += 1
                _check_done_and_success()

    avg_real_ms = (sum(real_infer_times) / len(real_infer_times) * 1000) if real_infer_times else 0
    avg_diff, avg_jerk = calculate_smoothness(executed_actions)

    # 有效推理频率 = 1 / (冻结时间 + 执行时间)
    n_inferences = len(real_infer_times)
    cycle_phys = n_infer_phys + execution_horizon * n_ctrl_phys
    effective_infer_freq = 1.0 / (cycle_phys * SIM_DT) if cycle_phys > 0 else 0
    video_fps = (len(frames) / (total_physics * SIM_DT)) if record_video and total_physics > 0 else 0.0

    return {
        "success": success,
        "steps": step,
        "max_phase": max_phase,
        "terminated_phase": manager_env._phase_at_term,
        "end_reason": end_reason,
        "object_in_box": object_in_box,
        "total_reward": round(total_reward, 2),
        "real_infer_ms": round(avg_real_ms, 1),
        "simulated_infer_ms": simulated_infer_ms,
        "n_inferences": n_inferences,
        "effective_infer_freq_hz": round(effective_infer_freq, 2),
        "n_freeze_steps": n_freeze_steps,
        "n_execute_steps": n_execute_steps,
        "freeze_ratio": round(n_freeze_steps / max(total_physics, 1), 3),
        "avg_diff": round(avg_diff, 4),
        "avg_jerk": round(avg_jerk, 4),
        "total_physics_steps": total_physics,
        "sim_time_s": round(total_physics * SIM_DT, 2),
        "video_fps": round(video_fps, 3),
        "frames": frames if record_video else None,
    }


# ============================================================
#  结果输出
# ============================================================
def _group_stats(details: list[dict]) -> dict:
    n = len(details)
    if n == 0:
        return {}
    n_success = sum(1 for d in details if d["success"])
    n_timeout = sum(1 for d in details if d["end_reason"] == "timeout")
    n_dropped = sum(1 for d in details if d["end_reason"] == "dropped")

    grasp_rate = sum(1 for d in details if d["max_phase"] >= 1) / n * 100
    lift_rate = sum(1 for d in details if d["max_phase"] >= 2) / n * 100

    succ_steps = [d["steps"] for d in details if d["success"]]
    avg_succ_steps = sum(succ_steps) / len(succ_steps) if succ_steps else 0

    fail_phases = [d["max_phase"] for d in details if not d["success"]]
    avg_fail_phase = sum(fail_phases) / len(fail_phases) if fail_phases else -1

    return {
        "n": n,
        "success": n_success,
        "timeout": n_timeout,
        "dropped": n_dropped,
        "grasp_rate": grasp_rate,
        "lift_rate": lift_rate,
        "avg_succ_steps": avg_succ_steps,
        "avg_fail_phase": avg_fail_phase,
    }


def _detail_avg(details: list[dict], key: str, default=0) -> float:
    vals = [d[key] for d in details if key in d]
    return sum(vals) / len(vals) if vals else default


def print_config_results(label: str, results_by_group: dict, num_groups: int):
    bin_w = (Y_MAX - Y_MIN) / num_groups

    all_det = []
    for g_data in results_by_group.values():
        all_det.extend(g_data["details"])
    avg_eff_hz = _detail_avg(all_det, "effective_infer_freq_hz")
    avg_freeze = _detail_avg(all_det, "freeze_ratio")
    avg_diff = _detail_avg(all_det, "avg_diff")
    avg_jerk = _detail_avg(all_det, "avg_jerk")

    print(f"\n{'=' * 90}")
    print(f"  {label}  "
          f"[有效推理{avg_eff_hz:.1f}Hz, "
          f"冻结{avg_freeze:.1%}, 跳变{avg_diff:.4f}, Jerk{avg_jerk:.4f}]")
    print(f"{'=' * 90}")
    print(f"  {'组':>3}  {'Y 区间':>16}  {'测试':>4} {'成功':>4} {'成功率':>6}"
          f"  {'抓取%':>5} {'提升%':>5}  {'超时':>4} {'掉落':>4}  {'成功步':>6}")
    print(f"  {'─' * 3}  {'─' * 16}  {'─' * 4} {'─' * 4} {'─' * 6}"
          f"  {'─' * 5} {'─' * 5}  {'─' * 4} {'─' * 4}  {'─' * 6}")

    all_details: list[dict] = []
    for g in range(num_groups):
        y_lo = Y_MIN + g * bin_w
        y_hi = y_lo + bin_w
        r = results_by_group[g]
        details = r["details"]
        all_details.extend(details)
        s = _group_stats(details)
        rate = s["success"] / s["n"] * 100 if s["n"] else 0
        avg_ss = f"{s['avg_succ_steps']:.0f}" if s["avg_succ_steps"] > 0 else "—"
        print(
            f"  {g:>3}  [{y_lo:+.2f},{y_hi:+.2f})  "
            f"{s['n']:>4} {s['success']:>4} {rate:>5.1f}%"
            f"  {s['grasp_rate']:>5.1f} {s['lift_rate']:>5.1f}"
            f"  {s['timeout']:>4} {s['dropped']:>4}"
            f"  {avg_ss:>6}"
        )

    ts = _group_stats(all_details)
    rate_all = ts["success"] / ts["n"] * 100 if ts["n"] else 0
    avg_ss_all = f"{ts['avg_succ_steps']:.0f}" if ts["avg_succ_steps"] > 0 else "—"
    print(f"  {'─' * 3}  {'─' * 16}  {'─' * 4} {'─' * 4} {'─' * 6}"
          f"  {'─' * 5} {'─' * 5}  {'─' * 4} {'─' * 4}  {'─' * 6}")
    print(
        f"  {'合计':>3}  {'':>16}  "
        f"{ts['n']:>4} {ts['success']:>4} {rate_all:>5.1f}%"
        f"  {ts['grasp_rate']:>5.1f} {ts['lift_rate']:>5.1f}"
        f"  {ts['timeout']:>4} {ts['dropped']:>4}"
        f"  {avg_ss_all:>6}"
    )
    print(f"{'=' * 90}")

    if ts["n"] > ts["success"]:
        fail_details = [d for d in all_details if not d["success"]]
        phase_hist = {}
        for d in fail_details:
            p = d["max_phase"]
            phase_hist[p] = phase_hist.get(p, 0) + 1
        parts = []
        for p in sorted(phase_hist.keys()):
            name = PHASE_NAMES.get(p, f"P{p}")
            parts.append(f"Phase {p}({name}):{phase_hist[p]}")
        print(f"  失败 episode 卡在: {', '.join(parts)}")


# ============================================================
#  主函数
# ============================================================
def _collect_all_details(results_by_group):
    all_det = []
    for g_data in results_by_group.values():
        all_det.extend(g_data["details"])
    return all_det


def main():
    sweep_mode = "infer_freq" if args_cli.sweep == "infer_latency" else args_cli.sweep
    print("=" * 90)
    print(f"  ACT Evaluation: Sync Chunk Inference — sweep {sweep_mode}")
    print("=" * 90)

    policy, preprocessor, postprocessor, device = load_act_model(
        args_cli.model_path, args_cli.temporal_ensemble_coeff
    )
    execution_horizon = args_cli.execution_horizon or policy.config.chunk_size
    print(f"  Execution horizon: {execution_horizon} (model chunk_size={policy.config.chunk_size})")

    env, manager_env = setup_environment()
    has_tracker = install_phase_tracker(manager_env)

    robot = manager_env.scene["robot"]
    arm_joint_ids = robot.find_joints(["panda_joint.*"])[0]
    default_joint_pos = robot.data.default_joint_pos[0, arm_joint_ids].cpu().numpy()

    num_groups = args_cli.num_groups
    tests_per_group = args_cli.tests_per_group
    total_tasks = num_groups * tests_per_group
    test_y_positions = generate_test_y_positions(num_groups, tests_per_group)
    episode_time_s = manager_env.max_episode_length_s
    max_physics_steps = int(episode_time_s / SIM_DT)

    # --- 构建测试配置列表 ---
    test_configs = []

    if sweep_mode == "ctrl_freq":
        infer_freq = (
            args_cli.infer_freq
            if args_cli.infer_freq is not None
            else (1000.0 / args_cli.simulated_infer_ms if args_cli.simulated_infer_ms is not None else DEFAULT_INFER_FREQ)
        )
        n_infer_phys, actual_infer_freq, actual_infer_ms = quantize_infer_frequency(infer_freq)
        print(f"  固定推理频率: {_fmt_freq(infer_freq)}Hz "
              f"(实际{actual_infer_freq:.2f}Hz, {actual_infer_ms:.1f}ms, {n_infer_phys} 物理步)")
        print(f"  扫描控制频率: {[_fmt_freq(f) for f in args_cli.ctrl_freqs]} Hz")

        for cf in args_cli.ctrl_freqs:
            n_ctrl, actual_cf = quantize_frequency_to_physics_steps(cf, "ctrl_freq")
            test_configs.append({
                "result_key": f"ctrl_{_fmt_freq(cf)}hz",
                "display_label": f"控制频率 {_fmt_freq(cf)}Hz (实际{actual_cf:.2f}Hz)",
                "ctrl_freq": cf,
                "infer_ms": actual_infer_ms,
                "infer_freq": actual_infer_freq,
            })

    elif sweep_mode == "infer_freq":
        n_ctrl, actual_ctrl = quantize_frequency_to_physics_steps(args_cli.ctrl_freq, "ctrl_freq")
        infer_freqs = (
            args_cli.infer_freqs
            if args_cli.infer_freqs is not None
            else (
                [1000.0 / lat_ms for lat_ms in args_cli.infer_latencies]
                if args_cli.infer_latencies is not None
                else DEFAULT_INFER_FREQS
            )
        )
        print(f"  固定控制频率: {_fmt_freq(args_cli.ctrl_freq)}Hz (实际{actual_ctrl:.2f}Hz)")
        print(f"  扫描推理频率: {[_fmt_freq(f) for f in infer_freqs]} Hz")

        for inf_f in infer_freqs:
            _n_infer, actual_inf, actual_ms = quantize_infer_frequency(inf_f)
            test_configs.append({
                "result_key": f"infer_{_fmt_freq(inf_f)}hz",
                "display_label": f"推理频率 {_fmt_freq(inf_f)}Hz (实际{actual_inf:.2f}Hz, {actual_ms:.1f}ms)",
                "ctrl_freq": args_cli.ctrl_freq,
                "infer_ms": actual_ms,
                "infer_freq": actual_inf,
            })

    print(f"  共 {len(test_configs)} 个配置, 每个 {total_tasks} episodes")
    print(f"  成功判定: object in box")

    # ===== 评测 =====
    all_results: dict[str, dict] = {}
    eval_t0 = time.time()
    bin_width = (Y_MAX - Y_MIN) / num_groups

    for idx, cfg in enumerate(test_configs):
        print(f"\n{'=' * 90}")
        print(f"  [{idx + 1}/{len(test_configs)}] {cfg['display_label']} "
              f"(ctrl={_fmt_freq(cfg['ctrl_freq'])}Hz, infer={cfg['infer_freq']:.2f}Hz, "
              f"延迟={cfg['infer_ms']:.1f}ms, "
              f"EH={execution_horizon}, 限时{episode_time_s:g}s)")
        print(f"{'=' * 90}")

        freq_results: dict[int, dict] = {}
        for g in range(num_groups):
            freq_results[g] = {"total": 0, "success": 0, "total_steps": 0, "details": []}

        task_cnt = 0
        for group_idx in range(num_groups):
            for test_idx in range(tests_per_group):
                task_cnt += 1
                target_y = float(test_y_positions[group_idx][test_idx])

                seed = BASE_SEED + group_idx * tests_per_group + test_idx
                torch.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                np.random.seed(seed)

                env.reset()
                policy.reset()
                override_object_y(manager_env, target_y, env_id=0)
                refresh_observations_without_advancing_episode(manager_env)

                result = run_single_episode_sync(
                    env, manager_env, policy, preprocessor, postprocessor,
                    device, default_joint_pos,
                    ctrl_freq=cfg["ctrl_freq"],
                    simulated_infer_ms=cfg["infer_ms"],
                    execution_horizon=execution_horizon,
                    max_physics_steps=max_physics_steps,
                    record_video=args_cli.video,
                )

                if args_cli.video and result["frames"]:
                    res_tag = "success" if result["success"] else "fail"
                    v_dir = args_cli.video_dir or os.path.join(
                        os.path.dirname(__file__), "eval_results",
                        f"sync_videos_{cfg['result_key']}",
                    )
                    os.makedirs(v_dir, exist_ok=True)
                    v_path = os.path.join(v_dir, f"{cfg['result_key']}_G{group_idx}_T{test_idx}_{res_tag}.mp4")
                    h, w, _ = result["frames"][0].shape
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    out_v = cv2.VideoWriter(v_path, fourcc, result.get("video_fps", 25.0) or 25.0, (w, h))
                    for f in result["frames"]:
                        out_v.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
                    out_v.release()

                freq_results[group_idx]["total"] += 1
                if result["success"]:
                    freq_results[group_idx]["success"] += 1
                freq_results[group_idx]["total_steps"] += result["steps"]
                freq_results[group_idx]["details"].append({
                    k: result[k] for k in [
                        "success", "steps", "max_phase", "terminated_phase",
                        "end_reason", "object_in_box", "total_reward",
                        "real_infer_ms", "simulated_infer_ms", "n_inferences",
                        "effective_infer_freq_hz", "freeze_ratio", "avg_diff", "avg_jerk",
                    ]
                } | {"test_idx": test_idx, "target_y": target_y})

                succ_so_far = sum(r["success"] for r in freq_results.values())
                rate_so_far = succ_so_far / task_cnt * 100
                tag = " OK " if result["success"] else "FAIL"
                print(
                    f"  [{task_cnt:>3}/{total_tasks}] "
                    f"G{group_idx} T{test_idx:>2} y={target_y:+.3f} | "
                    f"{tag} ({result['end_reason']:>7}) "
                    f"EffHz:{result['effective_infer_freq_hz']:>4.1f} "
                    f"Frz:{result['freeze_ratio']:>4.1%} "
                    f"Jk:{result['avg_jerk']:>6.4f} | "
                    f"Ph:{result['max_phase']}->{result['terminated_phase']} "
                    f"Box:{'Y' if result['object_in_box'] else 'N'} "
                    f"St:{result['steps']:>4} | "
                    f"Sum: {succ_so_far}/{task_cnt} ({rate_so_far:.1f}%)"
                )

        all_results[cfg["result_key"]] = freq_results
        print_config_results(cfg["display_label"], freq_results, num_groups)

    # ===== 汇总 =====
    print(f"\n\n{'#' * 90}")
    print(f"  汇总：{'控制频率' if sweep_mode == 'ctrl_freq' else '推理频率'} vs 成功率 "
          f"(Sync, EH={execution_horizon})")
    print(f"{'#' * 90}")
    for cfg in test_configs:
        rg = all_results[cfg["result_key"]]
        all_det = _collect_all_details(rg)
        ts = _group_stats(all_det)
        rate = ts["success"] / ts["n"] * 100 if ts["n"] else 0
        avg_frz = _detail_avg(all_det, "freeze_ratio")
        print(f"  {cfg['display_label']:>50}  成功率:{rate:>5.1f}%  冻结:{avg_frz:>4.1%}")
    print(f"{'#' * 90}")

    # ===== 保存 JSON =====
    output_dir = args_cli.output_dir or os.path.join(os.path.dirname(__file__), "eval_results")
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_path = os.path.join(output_dir, f"sync_{sweep_mode}_{timestamp}.json")

    json_out = {
        "config": {
            "model_path": args_cli.model_path,
            "sweep_mode": sweep_mode,
            "execution_horizon": execution_horizon,
            "num_groups": num_groups,
            "tests_per_group": tests_per_group,
            "total_sim_time_s": episode_time_s,
            "temporal_ensemble_coeff": args_cli.temporal_ensemble_coeff,
            "base_seed": BASE_SEED,
            "timestamp": timestamp,
            "total_time_s": round(time.time() - eval_t0, 1),
            "success_criterion": {
                "type": "object_in_box",
                "box_x_range": list(BOX_X_RANGE),
                "box_y_range": list(BOX_Y_RANGE),
                "box_z_range": list(BOX_Z_RANGE),
            },
            "eval_mode": "sync_chunk_inference",
        },
        "results": {},
    }

    if sweep_mode == "ctrl_freq":
        json_out["config"]["infer_freq"] = test_configs[0]["infer_freq"]
        json_out["config"]["simulated_infer_ms"] = test_configs[0]["infer_ms"]
        json_out["config"]["ctrl_freqs"] = args_cli.ctrl_freqs
    else:
        json_out["config"]["ctrl_freq"] = args_cli.ctrl_freq
        json_out["config"]["infer_freqs"] = [cfg["infer_freq"] for cfg in test_configs]
        json_out["config"]["simulated_infer_ms_list"] = [cfg["infer_ms"] for cfg in test_configs]

    for cfg in test_configs:
        rg = all_results[cfg["result_key"]]
        all_det = _collect_all_details(rg)
        ts = _group_stats(all_det)

        json_out["results"][cfg["result_key"]] = {
            "ctrl_freq": cfg["ctrl_freq"],
            "infer_freq": cfg["infer_freq"],
            "simulated_infer_ms": cfg["infer_ms"],
            "effective_infer_freq_hz": round(_detail_avg(all_det, "effective_infer_freq_hz"), 2),
            "avg_real_infer_ms": round(_detail_avg(all_det, "real_infer_ms"), 1),
            "avg_freeze_ratio": round(_detail_avg(all_det, "freeze_ratio"), 3),
            "avg_diff": round(_detail_avg(all_det, "avg_diff"), 4),
            "avg_jerk": round(_detail_avg(all_det, "avg_jerk"), 4),
            "summary": {
                "total": ts["n"],
                "success": ts["success"],
                "rate_pct": round(ts["success"] / ts["n"] * 100, 2) if ts["n"] else 0,
                "grasp_rate_pct": round(ts["grasp_rate"], 2),
                "lift_rate_pct": round(ts["lift_rate"], 2),
                "timeout": ts["timeout"],
                "dropped": ts["dropped"],
                "avg_success_steps": round(ts["avg_succ_steps"], 1),
            },
            "per_group": {},
        }
        for g in range(num_groups):
            y_lo = Y_MIN + g * bin_width
            y_hi = y_lo + bin_width
            gs = _group_stats(rg[g]["details"])
            json_out["results"][cfg["result_key"]]["per_group"][f"group_{g}"] = {
                "y_range": [round(y_lo, 2), round(y_hi, 2)],
                "total": gs["n"] if gs else 0,
                "success": gs["success"] if gs else 0,
                "rate_pct": round(gs["success"] / gs["n"] * 100, 2) if gs and gs["n"] else 0,
                "details": rg[g]["details"],
            }

    with open(result_path, "w", encoding="utf-8") as f:
        json.dump(json_out, f, indent=2, ensure_ascii=False)
    print(f"\n  结果已保存: {result_path}")

    total_time = time.time() - eval_t0
    print(f"  总耗时: {total_time:.0f}s ({total_time / 60:.1f}min)\n")

    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
