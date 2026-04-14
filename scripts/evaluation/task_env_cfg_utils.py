from __future__ import annotations

import copy


def get_task_cfg_classes(gym_id: str):
    if "PickPlace" in gym_id:
        from EMBench.tasks.manager_based.pick_place_conveyor.config.franka.data_collection_env_cfg import (
            FrankaPickPlaceConveyorDataCollectionEnvCfg,
        )
        from EMBench.tasks.manager_based.pick_place_conveyor.config.franka.joint_pos_env_cfg import (
            FrankaPickPlaceConveyorEnvCfg_PLAY,
        )

        return FrankaPickPlaceConveyorEnvCfg_PLAY, FrankaPickPlaceConveyorDataCollectionEnvCfg
    if "BallCatching" in gym_id:
        from EMBench.tasks.manager_based.ball_catching.config.franka.data_collection_env_cfg import (
            FrankaBallCatchingDataCollectionEnvCfg,
        )
        from EMBench.tasks.manager_based.ball_catching.config.franka.joint_pos_env_cfg import (
            FrankaBallCatchingEnvCfg_PLAY,
        )

        return FrankaBallCatchingEnvCfg_PLAY, FrankaBallCatchingDataCollectionEnvCfg
    if "OrangeInterception" in gym_id:
        from EMBench.tasks.manager_based.orange_interception.config.franka.data_collection_env_cfg import (
            FrankaOrangeInterceptionDataCollectionEnvCfg,
        )
        from EMBench.tasks.manager_based.orange_interception.config.franka.joint_pos_env_cfg import (
            FrankaOrangeInterceptionEnvCfg_PLAY,
        )

        return FrankaOrangeInterceptionEnvCfg_PLAY, FrankaOrangeInterceptionDataCollectionEnvCfg
    if "WhackAMole" in gym_id:
        from EMBench.tasks.manager_based.whack_a_mole.config.franka.data_collection_env_cfg import (
            FrankaWhackAMoleDataCollectionEnvCfg,
        )
        from EMBench.tasks.manager_based.whack_a_mole.config.franka.joint_pos_env_cfg import (
            FrankaWhackAMoleEnvCfg_PLAY,
        )

        return FrankaWhackAMoleEnvCfg_PLAY, FrankaWhackAMoleDataCollectionEnvCfg
    raise ValueError(f"Unknown gym_id: {gym_id}")


def get_data_collection_camera_cfgs(gym_id: str):
    _, data_collection_cfg_cls = get_task_cfg_classes(gym_id)
    data_collection_env_cfg = data_collection_cfg_cls()
    return (
        copy.deepcopy(data_collection_env_cfg.scene.fixed_cam),
        copy.deepcopy(data_collection_env_cfg.scene.wrist_cam),
    )
