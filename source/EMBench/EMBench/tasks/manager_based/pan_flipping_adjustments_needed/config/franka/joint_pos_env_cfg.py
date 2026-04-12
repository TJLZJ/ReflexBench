# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.sensors import FrameTransformerCfg
from isaaclab.sensors.frame_transformer.frame_transformer_cfg import OffsetCfg
from isaaclab.sim.schemas.schemas_cfg import CollisionPropertiesCfg, RigidBodyPropertiesCfg
from isaaclab.utils import configclass

from isaaclab.markers.config import FRAME_MARKER_CFG  # noqa: E402
from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG  # noqa: E402

from ... import mdp
from ...pan_flipping_env_cfg import PanFlippingEnvCfg


@configclass
class FrankaPanFlippingEnvCfg(PanFlippingEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()

        self.scene.robot = FRANKA_PANDA_HIGH_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot.spawn.activate_contact_sensors = True

        self.actions.arm_action = mdp.RelativeJointPositionActionCfg(
            asset_name="robot",
            joint_names=["panda_joint.*"],
            scale=0.1,
            use_zero_offset=True,
        )
        self.actions.gripper_action = mdp.BinaryJointPositionActionCfg(
            asset_name="robot",
            joint_names=["panda_finger.*"],
            open_command_expr={"panda_finger_.*": 0.04},
            close_command_expr={"panda_finger_.*": 0.0},
        )

        # Surrogate thick block (v1: easier than thin pancake)
        # Plan spec: 0.04 x 0.04 x 0.015 m, mass 0.03-0.05 kg
        self.scene.object = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Object",
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=[0.3, 0.0, 0.50],
                rot=[1, 0, 0, 0],
            ),
            spawn=sim_utils.CuboidCfg(
                size=(0.04, 0.04, 0.015),
                rigid_props=RigidBodyPropertiesCfg(
                    solver_position_iteration_count=16,
                    solver_velocity_iteration_count=1,
                    max_angular_velocity=1000.0,
                    max_linear_velocity=10.0,
                    max_depenetration_velocity=5.0,
                    disable_gravity=False,
                ),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.04),
                collision_props=CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.85, 0.65, 0.30),
                ),
            ),
        )

        # Pan base plate (flat disc with collision — the cooking surface)
        # Plan spec: diameter 0.18-0.22 m → radius 0.10 m
        self.scene.pan = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Pan",
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=[0.3, 0.0, 0.485],
                rot=[1, 0, 0, 0],
            ),
            spawn=sim_utils.CylinderCfg(
                radius=0.10,
                height=0.005,
                rigid_props=RigidBodyPropertiesCfg(
                    disable_gravity=True,
                ),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.35),
                collision_props=CollisionPropertiesCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.15, 0.15, 0.15),
                ),
            ),
        )

        # Pan rim (slightly larger, taller cylinder — visual lip, no collision)
        # Creates the raised-edge look of a shallow pan/skillet
        self.scene.pan_rim = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/PanRim",
            init_state=RigidObjectCfg.InitialStateCfg(
                pos=[0.3, 0.0, 0.491],
                rot=[1, 0, 0, 0],
            ),
            spawn=sim_utils.CylinderCfg(
                radius=0.105,
                height=0.018,
                rigid_props=RigidBodyPropertiesCfg(
                    disable_gravity=True,
                ),
                mass_props=sim_utils.MassPropertiesCfg(mass=0.05),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(0.20, 0.20, 0.22),
                ),
            ),
        )

        marker_cfg = FRAME_MARKER_CFG.copy()
        marker_cfg.markers["frame"].scale = (0.1, 0.1, 0.1)
        marker_cfg.prim_path = "/Visuals/FrameTransformer"
        self.scene.ee_frame = FrameTransformerCfg(
            prim_path="{ENV_REGEX_NS}/Robot/panda_link0",
            debug_vis=False,
            visualizer_cfg=marker_cfg,
            target_frames=[
                FrameTransformerCfg.FrameCfg(
                    prim_path="{ENV_REGEX_NS}/Robot/panda_hand",
                    name="end_effector",
                    offset=OffsetCfg(pos=[0.0, 0.0, 0.1034]),
                ),
            ],
        )


@configclass
class FrankaPanFlippingEnvCfg_PLAY(FrankaPanFlippingEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 50
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
