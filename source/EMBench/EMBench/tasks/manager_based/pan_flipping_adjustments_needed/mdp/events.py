# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer
from isaaclab.utils.math import subtract_frame_transforms

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def _resolve_env_ids(env: ManagerBasedEnv, env_ids: torch.Tensor | None) -> torch.Tensor:
    if env_ids is None:
        return torch.arange(env.num_envs, device=env.device)
    if env_ids.dim() == 0:
        return env_ids.unsqueeze(0)
    return env_ids


def _ensure_pan_flipping_buffers(env: ManagerBasedEnv) -> None:
    if not hasattr(env, "task_phase"):
        env.task_phase = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
    if not hasattr(env, "object_on_pan"):
        env.object_on_pan = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    if not hasattr(env, "lift_off_detected"):
        env.lift_off_detected = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    if not hasattr(env, "flip_angle"):
        env.flip_angle = torch.zeros(env.num_envs, dtype=torch.float32, device=env.device)
    if not hasattr(env, "object_initial_up"):
        env.object_initial_up = torch.zeros(env.num_envs, 3, dtype=torch.float32, device=env.device)
        env.object_initial_up[:, 2] = 1.0
    if not hasattr(env, "recatch_counter"):
        env.recatch_counter = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
    if not hasattr(env, "settle_counter"):
        env.settle_counter = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)


def reset_task_phase(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
) -> None:
    env_ids = _resolve_env_ids(env, env_ids)
    _ensure_pan_flipping_buffers(env)

    env.task_phase[env_ids] = 0
    env.object_on_pan[env_ids] = True
    env.lift_off_detected[env_ids] = False
    env.flip_angle[env_ids] = 0.0
    env.object_initial_up[env_ids] = 0.0
    env.object_initial_up[env_ids, 2] = 1.0
    env.recatch_counter[env_ids] = 0
    env.settle_counter[env_ids] = 0


def reset_object_on_pan(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    z_offset: float = 0.03,
    pos_noise: float = 0.005,
) -> None:
    env_ids = _resolve_env_ids(env, env_ids)
    _ensure_pan_flipping_buffers(env)

    obj: RigidObject = env.scene[object_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]

    ee_pos_w = ee_frame.data.target_pos_w[env_ids, 0, :]

    root_state = obj.data.default_root_state.clone()[env_ids]
    noise = (torch.rand((len(env_ids), 2), device=env.device) * 2.0 - 1.0) * pos_noise
    root_state[:, 0] = ee_pos_w[:, 0] + noise[:, 0]
    root_state[:, 1] = ee_pos_w[:, 1] + noise[:, 1]
    root_state[:, 2] = ee_pos_w[:, 2] + z_offset
    root_state[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0], device=env.device)
    root_state[:, 7:] = 0.0

    obj.write_root_state_to_sim(root_state, env_ids=env_ids)


def update_pan_position(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    pan_cfg: SceneEntityCfg = SceneEntityCfg("pan"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    z_offset: float = -0.02,
    rim_cfg_name: str | None = None,
    rim_z_offset: float = -0.013,
) -> None:
    """Move pan (and optional rim) to follow the end-effector pose."""
    env_ids = _resolve_env_ids(env, env_ids)

    pan: RigidObject = env.scene[pan_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]

    ee_pos_w = ee_frame.data.target_pos_w[env_ids, 0, :]
    ee_quat_w = ee_frame.data.target_quat_w[env_ids, 0, :]

    root_state = pan.data.default_root_state.clone()[env_ids]
    root_state[:, 0] = ee_pos_w[:, 0]
    root_state[:, 1] = ee_pos_w[:, 1]
    root_state[:, 2] = ee_pos_w[:, 2] + z_offset
    root_state[:, 3:7] = ee_quat_w
    root_state[:, 7:] = 0.0

    pan.write_root_state_to_sim(root_state, env_ids=env_ids)

    # Optionally update a visual rim to follow the same EE pose
    if rim_cfg_name is not None:
        rim: RigidObject = env.scene[rim_cfg_name]
        rim_state = rim.data.default_root_state.clone()[env_ids]
        rim_state[:, 0] = ee_pos_w[:, 0]
        rim_state[:, 1] = ee_pos_w[:, 1]
        rim_state[:, 2] = ee_pos_w[:, 2] + rim_z_offset
        rim_state[:, 3:7] = ee_quat_w
        rim_state[:, 7:] = 0.0
        rim.write_root_state_to_sim(rim_state, env_ids=env_ids)


def _quat_to_up_vector(quat: torch.Tensor) -> torch.Tensor:
    """Extract the local +Z axis from quaternion (w,x,y,z). Returns (N, 3)."""
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    ux = 2.0 * (x * z + w * y)
    uy = 2.0 * (y * z - w * x)
    uz = 1.0 - 2.0 * (x * x + y * y)
    return torch.stack([ux, uy, uz], dim=1)


def update_object_tracking(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    pan_radius: float = 0.10,
    pan_height_tolerance: float = 0.04,
) -> None:
    env_ids = _resolve_env_ids(env, env_ids)
    _ensure_pan_flipping_buffers(env)

    obj: RigidObject = env.scene[object_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]

    obj_pos_w = obj.data.root_pos_w[env_ids, :3]
    obj_quat_w = obj.data.root_quat_w[env_ids]
    ee_pos_w = ee_frame.data.target_pos_w[env_ids, 0, :]

    xy_dist = torch.norm(obj_pos_w[:, :2] - ee_pos_w[:, :2], dim=1)
    z_diff = obj_pos_w[:, 2] - ee_pos_w[:, 2]
    on_pan = (xy_dist <= pan_radius) & (z_diff >= -0.01) & (z_diff <= pan_height_tolerance)

    was_on = env.object_on_pan[env_ids]
    env.object_on_pan[env_ids] = on_pan

    just_left = was_on & (~on_pan)
    if just_left.any():
        left_ids = env_ids[just_left]
        env.lift_off_detected[left_ids] = True
        env.object_initial_up[left_ids] = _quat_to_up_vector(obj.data.root_quat_w[left_ids])

    current_up = _quat_to_up_vector(obj_quat_w)
    tracked = env.lift_off_detected[env_ids]
    if tracked.any():
        tracked_ids = env_ids[tracked]
        initial_up = env.object_initial_up[tracked_ids]
        current_up_tracked = current_up[tracked]
        # dot product -> angle via acos
        dot = torch.clamp(
            (initial_up * current_up_tracked).sum(dim=1), -1.0, 1.0
        )
        env.flip_angle[tracked_ids] = torch.acos(dot)


def check_recatch(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    pan_radius: float = 0.10,
    pan_height_tolerance: float = 0.04,
    stabilize_steps: int = 10,
    min_flip_angle_rad: float = 2.443,  # ~140 degrees
    max_flip_angle_rad: float = 3.840,  # ~220 degrees
) -> None:
    env_ids = _resolve_env_ids(env, env_ids)
    _ensure_pan_flipping_buffers(env)

    on_pan = env.object_on_pan[env_ids]
    lifted = env.lift_off_detected[env_ids]
    recatch_candidates = on_pan & lifted

    if recatch_candidates.any():
        cand_ids = env_ids[recatch_candidates]
        env.recatch_counter[cand_ids] += 1

        obj: RigidObject = env.scene[object_cfg.name]
        obj_vel = obj.data.root_lin_vel_w[cand_ids, :3]
        damped_velocity = torch.cat(
            (obj_vel * 0.7, obj.data.root_ang_vel_w[cand_ids] * 0.7),
            dim=-1,
        )
        obj.write_root_velocity_to_sim(damped_velocity, env_ids=cand_ids)

        flip_ok = (
            (env.flip_angle[cand_ids] >= min_flip_angle_rad)
            & (env.flip_angle[cand_ids] <= max_flip_angle_rad)
        )
        stable = env.recatch_counter[cand_ids] >= stabilize_steps
        completed = flip_ok & stable & (env.task_phase[cand_ids] >= 3)
        if completed.any():
            env.task_phase[cand_ids[completed]] = 4

    not_on = env_ids[~recatch_candidates]
    if len(not_on) > 0:
        env.recatch_counter[not_on] = 0


def check_phase_transitions(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    settle_steps: int = 12,
) -> None:
    """Phase machine: 0=settle, 1=preload, 2=toss, 3=ballistic/wait, 4=done."""
    env_ids = _resolve_env_ids(env, env_ids)
    _ensure_pan_flipping_buffers(env)

    phase = env.task_phase[env_ids].clone()

    # Phase 0 -> 1: object settled on pan
    in_phase_0 = phase == 0
    if in_phase_0.any():
        p0_ids = env_ids[in_phase_0]
        env.settle_counter[p0_ids] += 1
        settled = env.settle_counter[p0_ids] >= settle_steps
        if settled.any():
            env.task_phase[p0_ids[settled]] = 1

    # Phase 1 -> 2: preload complete (immediate transition, scripted policy drives timing)
    to_phase_2 = phase == 1
    if to_phase_2.any():
        env.task_phase[env_ids[to_phase_2]] = 2

    # Phase 2 -> 3: lift-off detected
    to_phase_3 = (phase == 2) & env.lift_off_detected[env_ids]
    if to_phase_3.any():
        env.task_phase[env_ids[to_phase_3]] = 3

    # Phase 3 -> 4: handled by check_recatch (flip + stable re-catch)
