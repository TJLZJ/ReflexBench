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


def object_in_box(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """True when object is inside the target box region (env-local coords).

    Box region is defined relative to env origin, using the randomised
    box_target_position stored in the env.
    """
    if not hasattr(env, "box_target_position"):
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    obj: RigidObject = env.scene[object_cfg.name]
    pos_local = obj.data.root_pos_w[:, :3] - env.scene.env_origins[:, :3]
    box_center = env.box_target_position

    half_w = 0.09
    in_x = (pos_local[:, 0] >= box_center[:, 0] - half_w) & (
        pos_local[:, 0] <= box_center[:, 0] + half_w
    )
    in_y = (pos_local[:, 1] >= box_center[:, 1] - half_w) & (
        pos_local[:, 1] <= box_center[:, 1] + half_w
    )
    in_z = (pos_local[:, 2] >= 0.02) & (pos_local[:, 2] <= 0.12)
    return in_x & in_y & in_z


def task_completed(env: ManagerBasedRLEnv) -> torch.Tensor:
    if not hasattr(env, "task_phase"):
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return env.task_phase == 4
