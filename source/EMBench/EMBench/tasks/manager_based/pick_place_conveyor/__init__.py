# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Pick-place from conveyor: pick object from moving conveyor and lift to target height.

Registered envs:
- PickPlace-Conveyor-Franka-v0: joint position control
- PickPlace-Conveyor-Franka-Play-v0: joint position (play)
- PickPlace-Conveyor-Franka-IK-Abs-v0: IK absolute pose
- PickPlace-Conveyor-Franka-IK-Rel-v0: IK relative pose
- PickPlace-Conveyor-Franka-DataCollection-v0: with cameras
"""

import gymnasium as gym

from .pick_place_conveyor_env_cfg import PickPlaceConveyorEnvCfg

_AGENTS_PKG = f"{__name__}.config.franka.agents"

gym.register(
    id="PickPlace-Conveyor-Franka-v0",
    entry_point=f"{__name__}.pick_place_conveyor_env:PickPlaceConveyorEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config.franka:FrankaPickPlaceConveyorEnvCfg",
        "rsl_rl_cfg_entry_point": f"{_AGENTS_PKG}.rsl_rl_ppo_cfg:PickPlaceConveyorPPORunnerCfg",
        "skrl_cfg_entry_point": f"{_AGENTS_PKG}:skrl_ppo_cfg.yaml",
        "rl_games_cfg_entry_point": f"{_AGENTS_PKG}:rl_games_ppo_cfg.yaml",
        "sb3_cfg_entry_point": f"{_AGENTS_PKG}:sb3_ppo_cfg.yaml",
    },
)

gym.register(
    id="PickPlace-Conveyor-Franka-Play-v0",
    entry_point=f"{__name__}.pick_place_conveyor_env:PickPlaceConveyorEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config.franka:FrankaPickPlaceConveyorEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{_AGENTS_PKG}.rsl_rl_ppo_cfg:PickPlaceConveyorPPORunnerCfg",
        "skrl_cfg_entry_point": f"{_AGENTS_PKG}:skrl_ppo_cfg.yaml",
        "rl_games_cfg_entry_point": f"{_AGENTS_PKG}:rl_games_ppo_cfg.yaml",
        "sb3_cfg_entry_point": f"{_AGENTS_PKG}:sb3_ppo_cfg.yaml",
    },
)

gym.register(
    id="PickPlace-Conveyor-Franka-IK-Abs-v0",
    entry_point=f"{__name__}.pick_place_conveyor_env:PickPlaceConveyorEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config.franka:FrankaPickPlaceConveyorEnvCfg_IK_Abs",
        "skrl_cfg_entry_point": f"{_AGENTS_PKG}:skrl_ppo_cfg.yaml",
    },
)

gym.register(
    id="PickPlace-Conveyor-Franka-IK-Rel-v0",
    entry_point=f"{__name__}.pick_place_conveyor_env:PickPlaceConveyorEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config.franka:FrankaPickPlaceConveyorEnvCfg_IK_Rel",
        "skrl_cfg_entry_point": f"{_AGENTS_PKG}:skrl_ppo_cfg.yaml",
    },
)

gym.register(
    id="PickPlace-Conveyor-Franka-DataCollection-v0",
    entry_point=f"{__name__}.pick_place_conveyor_env:PickPlaceConveyorEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.config.franka:FrankaPickPlaceConveyorDataCollectionEnvCfg",
        "rsl_rl_cfg_entry_point": f"{_AGENTS_PKG}.rsl_rl_ppo_cfg:PickPlaceConveyorPPORunnerCfg",
        "skrl_cfg_entry_point": f"{_AGENTS_PKG}:skrl_ppo_cfg.yaml",
    },
)
