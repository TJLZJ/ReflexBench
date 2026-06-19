# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym

from .rotating_disc_insertion_env_cfg import RotatingDiscInsertionEnvCfg

__all__ = ["RotatingDiscInsertionEnvCfg"]


gym.register(
    id="RotatingDiscInsertion-Franka-v0",
    entry_point=f"{__name__}.rotating_disc_insertion_env:RotatingDiscInsertionEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config.franka:FrankaRotatingDiscInsertionEnvCfg",
    },
)

gym.register(
    id="RotatingDiscInsertion-Franka-Play-v0",
    entry_point=f"{__name__}.rotating_disc_insertion_env:RotatingDiscInsertionEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config.franka:FrankaRotatingDiscInsertionEnvCfg_PLAY",
    },
)

gym.register(
    id="RotatingDiscInsertion-Franka-IK-Abs-v0",
    entry_point=f"{__name__}.rotating_disc_insertion_env:RotatingDiscInsertionEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config.franka:FrankaRotatingDiscInsertionEnvCfg_IK_Abs",
    },
)

gym.register(
    id="RotatingDiscInsertion-Franka-IK-Rel-v0",
    entry_point=f"{__name__}.rotating_disc_insertion_env:RotatingDiscInsertionEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config.franka:FrankaRotatingDiscInsertionEnvCfg_IK_Rel",
    },
)

gym.register(
    id="RotatingDiscInsertion-Franka-DataCollection-v0",
    entry_point=f"{__name__}.rotating_disc_insertion_env:RotatingDiscInsertionEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config.franka:FrankaRotatingDiscInsertionDataCollectionEnvCfg",
    },
)
