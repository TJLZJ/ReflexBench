# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Toss into box: throw a pre-grasped ball into a target box in front of the robot.

Registered envs:
- TossIntoBox-Franka-v0: joint position control
- TossIntoBox-Franka-Play-v0: joint position (play / eval)
- TossIntoBox-Franka-IK-Abs-v0: IK absolute pose
- TossIntoBox-Franka-IK-Rel-v0: IK relative pose
- TossIntoBox-Franka-DataCollection-v0: with fixed + wrist cameras
"""

import gymnasium as gym

from .toss_into_box_env_cfg import TossIntoBoxEnvCfg

__all__ = ["TossIntoBoxEnvCfg"]


_AGENTS_PKG = f"{__name__}.config.franka.agents"


gym.register(
    id="TossIntoBox-Franka-v0",
    entry_point=f"{__name__}.toss_into_box_env:TossIntoBoxEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config.franka:FrankaTossIntoBoxEnvCfg",
        "skrl_cfg_entry_point": f"{_AGENTS_PKG}:skrl_ppo_cfg.yaml",
    },
)

gym.register(
    id="TossIntoBox-Franka-Play-v0",
    entry_point=f"{__name__}.toss_into_box_env:TossIntoBoxEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config.franka:FrankaTossIntoBoxEnvCfg_PLAY",
        "skrl_cfg_entry_point": f"{_AGENTS_PKG}:skrl_ppo_cfg.yaml",
    },
)

gym.register(
    id="TossIntoBox-Franka-IK-Abs-v0",
    entry_point=f"{__name__}.toss_into_box_env:TossIntoBoxEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config.franka:FrankaTossIntoBoxEnvCfg_IK_Abs",
        "skrl_cfg_entry_point": f"{_AGENTS_PKG}:skrl_ppo_cfg.yaml",
    },
)

gym.register(
    id="TossIntoBox-Franka-IK-Rel-v0",
    entry_point=f"{__name__}.toss_into_box_env:TossIntoBoxEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config.franka:FrankaTossIntoBoxEnvCfg_IK_Rel",
        "skrl_cfg_entry_point": f"{_AGENTS_PKG}:skrl_ppo_cfg.yaml",
    },
)

gym.register(
    id="TossIntoBox-Franka-DataCollection-v0",
    entry_point=f"{__name__}.toss_into_box_env:TossIntoBoxEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config.franka:FrankaTossIntoBoxDataCollectionEnvCfg",
        "skrl_cfg_entry_point": f"{_AGENTS_PKG}:skrl_ppo_cfg.yaml",
    },
)
