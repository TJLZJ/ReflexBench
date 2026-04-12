# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def object_on_pan(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    pan_radius: float = 0.10,
    pan_height_tolerance: float = 0.04,
) -> torch.Tensor:
    """True when object is within the pan's footprint above the EE.

    Used internally by events; also available as a termination helper.
    """
    from isaaclab.sensors import FrameTransformer

    obj: RigidObject = env.scene[object_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]

    obj_pos_w = obj.data.root_pos_w[:, :3]
    ee_pos_w = ee_frame.data.target_pos_w[:, 0, :]

    xy_dist = torch.norm(obj_pos_w[:, :2] - ee_pos_w[:, :2], dim=1)
    z_diff = obj_pos_w[:, 2] - ee_pos_w[:, 2]

    in_radius = xy_dist <= pan_radius
    in_height = (z_diff >= -0.01) & (z_diff <= pan_height_tolerance)
    return in_radius & in_height


def object_on_ground(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    min_height: float = 0.02,
) -> torch.Tensor:
    """True when the object has fallen below *min_height* (i.e. hit the ground)."""
    obj: RigidObject = env.scene[object_cfg.name]
    # Only terminate after lift-off has been detected (avoid false trigger at start)
    lift_off = getattr(env, "lift_off_detected", None)
    if lift_off is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return lift_off & (obj.data.root_pos_w[:, 2] < min_height)


def object_out_of_workspace(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    xy_limit: float = 0.8,
    z_limit: float = 1.5,
) -> torch.Tensor:
    """True when the object has exited the allowed workspace."""
    obj: RigidObject = env.scene[object_cfg.name]
    obj_pos_local = obj.data.root_pos_w[:, :3] - env.scene.env_origins
    xy_out = torch.norm(obj_pos_local[:, :2], dim=1) > xy_limit
    z_out = obj_pos_local[:, 2] > z_limit
    return xy_out | z_out


def task_completed(env: ManagerBasedRLEnv) -> torch.Tensor:
    """True when the task phase has reached 4 (flip + re-catch + stabilize done)."""
    if not hasattr(env, "task_phase"):
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return env.task_phase == 4
