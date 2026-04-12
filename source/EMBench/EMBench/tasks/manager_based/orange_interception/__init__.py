# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from .orange_interception_env_cfg import OrangeInterceptionEnvCfg

__all__ = ["OrangeInterceptionEnvCfg"]


gym.register(
    id="OrangeInterception-Franka-v0",
    entry_point=f"{__name__}.orange_interception_env:OrangeInterceptionEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config.franka:FrankaOrangeInterceptionEnvCfg",
    },
)

gym.register(
    id="OrangeInterception-Franka-Play-v0",
    entry_point=f"{__name__}.orange_interception_env:OrangeInterceptionEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config.franka:FrankaOrangeInterceptionEnvCfg_PLAY",
    },
)

gym.register(
    id="OrangeInterception-Franka-IK-Abs-v0",
    entry_point=f"{__name__}.orange_interception_env:OrangeInterceptionEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config.franka:FrankaOrangeInterceptionEnvCfg_IK_Abs",
    },
)

gym.register(
    id="OrangeInterception-Franka-IK-Rel-v0",
    entry_point=f"{__name__}.orange_interception_env:OrangeInterceptionEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config.franka:FrankaOrangeInterceptionEnvCfg_IK_Rel",
    },
)

gym.register(
    id="OrangeInterception-Franka-DataCollection-v0",
    entry_point=f"{__name__}.orange_interception_env:OrangeInterceptionEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config.franka:FrankaOrangeInterceptionDataCollectionEnvCfg",
    },
)
