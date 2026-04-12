# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer
from isaaclab.utils.math import subtract_frame_transforms

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _quat_rotate_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    q_w = q[:, 0:1]
    q_vec = q[:, 1:4]
    a = torch.cross(q_vec, v, dim=1)
    b = torch.cross(q_vec, a, dim=1)
    return v + 2.0 * (-q_w * a + b)


def object_position_in_robot_root_frame(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """(N, 3) object position in robot base frame."""
    robot = env.scene[robot_cfg.name]
    obj: RigidObject = env.scene[object_cfg.name]
    obj_pos_w = obj.data.root_pos_w[:, :3]
    obj_pos_b, _ = subtract_frame_transforms(
        robot.data.root_pos_w, robot.data.root_quat_w, obj_pos_w
    )
    return obj_pos_b


def object_orientation_in_robot_root_frame(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """(N, 4) object quaternion (w,x,y,z)."""
    obj: RigidObject = env.scene[object_cfg.name]
    return obj.data.root_quat_w


def object_velocity_in_robot_root_frame(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """(N, 3) object linear velocity in robot base frame."""
    robot = env.scene[robot_cfg.name]
    obj: RigidObject = env.scene[object_cfg.name]
    obj_vel_w = obj.data.root_lin_vel_w[:, :3]
    return _quat_rotate_inverse(robot.data.root_quat_w, obj_vel_w)


def ee_position_in_robot_root_frame(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """(N, 3) end-effector position in robot base frame."""
    robot = env.scene[robot_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    ee_pos_w = ee_frame.data.target_pos_w[:, 0, :]
    ee_pos_b, _ = subtract_frame_transforms(
        robot.data.root_pos_w, robot.data.root_quat_w, ee_pos_w
    )
    return ee_pos_b


def gripper_width_obs(
    env: ManagerBasedRLEnv,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """(N, 1) normalized gripper opening width."""
    from isaaclab.assets import Articulation

    robot: Articulation = env.scene[robot_cfg.name]
    finger_joint_ids = robot.find_joints(["panda_finger.*"])[0]
    finger_pos = robot.data.joint_pos[:, finger_joint_ids]
    finger_width = finger_pos.sum(dim=1)
    normalized = torch.clamp(finger_width / 0.08, 0.0, 1.0)
    return normalized.unsqueeze(1)


def task_phase_obs(env: ManagerBasedRLEnv) -> torch.Tensor:
    """(N, 1) normalized task phase 0..4 -> 0.0..1.0."""
    if not hasattr(env, "task_phase"):
        return torch.zeros((env.num_envs, 1), device=env.device)
    return env.task_phase.unsqueeze(1).float() / 4.0


def object_on_pan_obs(env: ManagerBasedRLEnv) -> torch.Tensor:
    """(N, 1) 1.0 if object is on pan, 0.0 otherwise."""
    if not hasattr(env, "object_on_pan"):
        return torch.ones((env.num_envs, 1), device=env.device)
    return env.object_on_pan.unsqueeze(1).float()


def lift_off_detected_obs(env: ManagerBasedRLEnv) -> torch.Tensor:
    """(N, 1) 1.0 if lift-off detected."""
    if not hasattr(env, "lift_off_detected"):
        return torch.zeros((env.num_envs, 1), device=env.device)
    return env.lift_off_detected.unsqueeze(1).float()


def flip_angle_obs(env: ManagerBasedRLEnv) -> torch.Tensor:
    """(N, 1) flip angle normalized by pi."""
    if not hasattr(env, "flip_angle"):
        return torch.zeros((env.num_envs, 1), device=env.device)
    return (env.flip_angle / torch.pi).unsqueeze(1)
