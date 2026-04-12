# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from .pan_flipping_env_cfg import PanFlippingEnvCfg

__all__ = ["PanFlippingEnvCfg"]


gym.register(
    id="PanFlipping-Franka-v0",
    entry_point=f"{__name__}.pan_flipping_env:PanFlippingEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config.franka:FrankaPanFlippingEnvCfg",
    },
)

gym.register(
    id="PanFlipping-Franka-Play-v0",
    entry_point=f"{__name__}.pan_flipping_env:PanFlippingEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config.franka:FrankaPanFlippingEnvCfg_PLAY",
    },
)

gym.register(
    id="PanFlipping-Franka-IK-Abs-v0",
    entry_point=f"{__name__}.pan_flipping_env:PanFlippingEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config.franka:FrankaPanFlippingEnvCfg_IK_Abs",
    },
)

gym.register(
    id="PanFlipping-Franka-IK-Rel-v0",
    entry_point=f"{__name__}.pan_flipping_env:PanFlippingEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config.franka:FrankaPanFlippingEnvCfg_IK_Rel",
    },
)

gym.register(
    id="PanFlipping-Franka-DataCollection-v0",
    entry_point=f"{__name__}.pan_flipping_env:PanFlippingEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config.franka:FrankaPanFlippingDataCollectionEnvCfg",
    },
)
