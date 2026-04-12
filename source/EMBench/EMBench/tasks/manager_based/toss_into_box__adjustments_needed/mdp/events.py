# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Event terms for toss-into-box: reset, phase transitions, box position randomisation.

Phase machine:
    0: Approach – move EE toward object on table
    1: Grasp & lift – close gripper, lift above safe height
    2: Swing – execute predefined joint trajectory (gripper closed)
    3: Ballistic – gripper opened, object in flight / landing
    4: Done – object in box, task success
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from pxr import PhysxSchema, UsdPhysics

from isaaclab.assets import RigidObject
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import FrameTransformer
from isaaclab.sim.utils import get_all_matching_child_prims

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


# ------------------------------------------------------------------ #
#  Startup
# ------------------------------------------------------------------ #


def fix_box_collision(env: ManagerBasedEnv, env_ids: torch.Tensor) -> None:
    """Force convex decomposition on box meshes for correct collision.

    Reused from pick_place_conveyor – prevents Isaac Lab from simplifying the
    concave bin mesh into a convex hull (which would seal the opening).
    """
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    for env_id in env_ids[:1]:
        box_path = f"/World/envs/env_{env_id.item()}/TargetBox"
        meshes = get_all_matching_child_prims(box_path, lambda p: p.GetTypeName() == "Mesh")
        for mesh_prim in meshes:
            if not UsdPhysics.MeshCollisionAPI(mesh_prim):
                UsdPhysics.MeshCollisionAPI.Apply(mesh_prim)
            mesh_collision_api = UsdPhysics.MeshCollisionAPI(mesh_prim)
            mesh_collision_api.GetApproximationAttr().Set(UsdPhysics.Tokens.convexDecomposition)
            if not PhysxSchema.PhysxConvexDecompositionCollisionAPI(mesh_prim):
                PhysxSchema.PhysxConvexDecompositionCollisionAPI.Apply(mesh_prim)


# ------------------------------------------------------------------ #
#  Reset events
# ------------------------------------------------------------------ #


def reset_task_phase(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Reset task phase, one-shot flags and internal buffers.

    Task phases (toss-into-box):
        0: Approach  – move to object
        1: Grasp & Lift – close gripper, lift to safe height
        2: Swing – execute pre-defined throw trajectory (gripper closed)
        3: Ballistic – object released, in flight / landing
        4: Done – object in box (success)
    """
    if not hasattr(env, "task_phase"):
        env.task_phase = torch.zeros(env.num_envs, dtype=torch.int32, device=env.device)
    else:
        env.task_phase[env_ids] = 0

    # Reset one-shot reward flags
    for flag_name in [
        "_grasp_success_given",
        "_lift_milestone_given",
        "_object_in_box_given",
    ]:
        if hasattr(env, flag_name):
            getattr(env, flag_name)[env_ids] = False

    # Nominal box position (env-local coords) – will be randomised by reset_box_position
    if not hasattr(env, "box_target_position"):
        env.box_target_position = torch.zeros(env.num_envs, 3, device=env.device)
        # Default: box directly in front of robot at ~0.45 m on the ground
        env.box_target_position[:, 0] = 0.0      # x (left/right)
        env.box_target_position[:, 1] = -0.45     # y (forward in scene)
        env.box_target_position[:, 2] = 0.074     # z (on ground)


def reset_box_position(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    x_range: tuple[float, float] = (-0.05, 0.05),
    y_range: tuple[float, float] = (-0.05, 0.05),
) -> None:
    """Randomise box target position within small range around nominal.

    The visual box mesh stays at its initial USD position (acceptable for
    v1 where randomisation is ±5 cm).  Only ``env.box_target_position``
    changes, which drives the success check and observation.
    """
    if not hasattr(env, "box_target_position"):
        return

    n = len(env_ids)
    # Nominal position
    nominal_x = 0.0
    nominal_y = -0.45
    nominal_z = 0.074

    dx = torch.rand(n, device=env.device) * (x_range[1] - x_range[0]) + x_range[0]
    dy = torch.rand(n, device=env.device) * (y_range[1] - y_range[0]) + y_range[0]

    env.box_target_position[env_ids, 0] = nominal_x + dx
    env.box_target_position[env_ids, 1] = nominal_y + dy
    env.box_target_position[env_ids, 2] = nominal_z


# ------------------------------------------------------------------ #
#  Interval event: phase transitions
# ------------------------------------------------------------------ #


def check_phase_transitions(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    grasp_threshold: float = 0.03,
    lift_height: float = 0.25,
) -> None:
    """Check and execute phase transitions for the toss-into-box task.

    Transitions:
        0 → 1 : EE near object + gripper closed  (grasp detected)
        1 → 2 : object above *lift_height* + still grasped
        2 → 3 : object released  (gripper open OR ee-object dist > release_dist)
        3 → 4 : object inside box  (geometric containment)

    Drop fallback:
        1 → 0 : grasp lost before lift complete
    """
    if not hasattr(env, "task_phase"):
        return

    obj: RigidObject = env.scene[object_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    robot = env.scene[robot_cfg.name]

    object_pos_w = obj.data.root_pos_w[:, :3]
    ee_pos_w = ee_frame.data.target_pos_w[:, 0, :]

    ee_object_distance = torch.norm(object_pos_w - ee_pos_w, dim=1)

    # Gripper closure check
    finger_joint_ids = robot.find_joints(["panda_finger.*"])[0]
    finger_pos = robot.data.joint_pos[:, finger_joint_ids]
    finger_width = finger_pos.sum(dim=1)
    is_gripper_closed = finger_width < 0.05
    is_gripper_open = finger_width >= 0.06

    is_grasping = (ee_object_distance < grasp_threshold) & is_gripper_closed
    object_height = object_pos_w[:, 2]

    # ========== Phase 0 → 1: Grasp success ==========
    phase_0_mask = env.task_phase == 0
    can_0_to_1 = phase_0_mask & is_grasping
    if can_0_to_1.any():
        env.task_phase[can_0_to_1] = 1

    # ========== Phase 1 → 2: Lift complete ==========
    phase_1_mask = env.task_phase == 1
    can_1_to_2 = phase_1_mask & is_grasping & (object_height >= lift_height)
    if can_1_to_2.any():
        env.task_phase[can_1_to_2] = 2

    # Phase 1 drop fallback → Phase 0
    phase_1_dropped = phase_1_mask & (~is_grasping)
    if phase_1_dropped.any():
        env.task_phase[phase_1_dropped] = 0
        if hasattr(env, "_grasp_success_given"):
            env._grasp_success_given[phase_1_dropped] = False

    # ========== Phase 2 → 3: Object released ==========
    # Triggered when gripper opens or object separates from EE significantly
    phase_2_mask = env.task_phase == 2
    release_dist = 0.08  # object drifted away from EE
    is_released = is_gripper_open | (ee_object_distance > release_dist)
    can_2_to_3 = phase_2_mask & is_released
    if can_2_to_3.any():
        env.task_phase[can_2_to_3] = 3

    # ========== Phase 3 → 4: Object in box ==========
    phase_3_mask = env.task_phase == 3
    if phase_3_mask.any() and hasattr(env, "box_target_position"):
        obj_pos_local = object_pos_w - env.scene.env_origins[:, :3]
        box_center = env.box_target_position

        half_w = 0.09  # half of box opening (~0.18 m)
        in_x = (obj_pos_local[:, 0] >= box_center[:, 0] - half_w) & (
            obj_pos_local[:, 0] <= box_center[:, 0] + half_w
        )
        in_y = (obj_pos_local[:, 1] >= box_center[:, 1] - half_w) & (
            obj_pos_local[:, 1] <= box_center[:, 1] + half_w
        )
        in_z = (obj_pos_local[:, 2] >= 0.02) & (obj_pos_local[:, 2] <= 0.12)
        in_box = in_x & in_y & in_z
        can_3_to_4 = phase_3_mask & in_box
        if can_3_to_4.any():
            env.task_phase[can_3_to_4] = 4
