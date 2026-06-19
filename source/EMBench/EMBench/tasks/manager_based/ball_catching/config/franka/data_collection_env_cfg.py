# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import math

import isaaclab.sim as sim_utils
import torch
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_from_euler_xyz

from EMBench.fabric_fixes import mark_wrist_cam_usd_dirty

from .joint_pos_env_cfg import FrankaBallCatchingEnvCfg

_roll = math.radians(235)#左右
_pitch = math.radians(-40)#上下
_yaw = math.radians(180)
_FIXED_CAM_QUAT_X = quat_from_euler_xyz(
    torch.tensor([_roll]),
    torch.tensor([_pitch]),
    torch.tensor([_yaw]),
).squeeze().tolist()
FIXED_CAM_QUAT = (
    _FIXED_CAM_QUAT_X[3],
    _FIXED_CAM_QUAT_X[0],
    _FIXED_CAM_QUAT_X[1],
    _FIXED_CAM_QUAT_X[2],
)


@configclass
class FrankaBallCatchingDataCollectionEnvCfg(FrankaBallCatchingEnvCfg):
    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.num_envs = 5
        self.scene.env_spacing = 2.5
        self.observations.policy.enable_corruption = False
        self.events.reset_ball_state.params["launch_speed"] = 3.0

        self.scene.fixed_cam = CameraCfg(
            prim_path="{ENV_REGEX_NS}/fixed_cam",
            update_period=0.0,
            height=224,
            width=224,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0,
                focus_distance=400.0,
                horizontal_aperture=20.955,
                clipping_range=(0.1, 5),
            ),
            offset=CameraCfg.OffsetCfg(
                pos=(1.8, 1.3, 2),
                rot=FIXED_CAM_QUAT,
                convention="world",
            ),
        )

        self.scene.wrist_cam = CameraCfg(
            prim_path="{ENV_REGEX_NS}/Robot/panda_hand/wrist_cam",
            update_period=0.0,
            height=224,
            width=224,
            data_types=["rgb"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0,
                focus_distance=400.0,
                horizontal_aperture=20.955,
                clipping_range=(0.01, 100.0),
            ),
            offset=CameraCfg.OffsetCfg(
                #y左右，z前后，x上下摇头
                #pos=(0.15, 0.04, -0.10),#腕部相机只看杯子
                #pos=(0.20, 0.04, -0.70),#腕部相机能看到完整轨迹
                #rot=(0.5582, -0.2104, -0.1508, 0.7883),#腕部相机只看杯子
                #rot=(0.5965, -0.0073, 0.1272, 0.7924),#腕部相机能看到完整轨迹
                pos=(0.2, 0.0, -0.10),#原始
                rot=(0.6830, -0.1830, -0.1830, 0.6830),#原始
                convention="ros",
            ),
        )

        # Workaround for upstream Fabric localMatrix corruption on child-mounted
        # wrist_cam. Must run after all other reset events and before the first
        # sim.render(). See md_file/problem/wrist_cam_inconsistency_report.md.
        self.events.mark_wrist_cam_usd_dirty = EventTerm(
            func=mark_wrist_cam_usd_dirty,
            mode="reset",
        )
