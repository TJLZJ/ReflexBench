"""ReflexBench joint-space inputs; deliberately no LIBERO delta-pose transform."""
import dataclasses
import json
from pathlib import Path

import numpy as np
from openpi import transforms
from openpi.models.pi0_config import Pi0Config
from openpi.shared import normalize
from openpi.training import config, optimizer, weight_loaders

OPENPI_COMMIT = "d711565315886bb571dfcb12a1288a99cfee1857"
TASKS = ("ball_catching", "conveyor_belt_pick_and_place", "whack_a_mole",
         "rolling_ball_interception", "ball_throwing", "rotating_peg_insertion")


@dataclasses.dataclass(frozen=True)
class ReflexInputs(transforms.DataTransformFn):
    def __call__(self, data):
        state = np.asarray(data["state"], dtype=np.float32)
        assert state.shape == (8,)
        fixed, wrist = np.asarray(data["fixed_cam"]), np.asarray(data["wrist_cam"])
        assert fixed.shape == wrist.shape == (224, 224, 3)
        assert fixed.dtype == wrist.dtype == np.uint8
        out = {"state": state, "image": {"base_0_rgb": fixed, "left_wrist_0_rgb": wrist,
               "right_wrist_0_rgb": np.zeros_like(fixed)},
               "image_mask": {"base_0_rgb": np.True_, "left_wrist_0_rgb": np.True_, "right_wrist_0_rgb": np.False_},
               "prompt": data["prompt"]}
        if "actions" in data:
            out["actions"] = np.asarray(data["actions"], dtype=np.float32)
        return out


@dataclasses.dataclass(frozen=True)
class ReflexOutputs(transforms.DataTransformFn):
    def __call__(self, data):
        return {"actions": np.asarray(data["actions"])[..., :8]}


@dataclasses.dataclass(frozen=True)
class ReflexDataConfig(config.DataConfigFactory):
    repo_id: str | None = None
    cache_root: str = ""
    task: str = "ball_catching"

    def create(self, assets_dirs, model_config):
        stats = normalize.load(Path(self.cache_root)/self.task) if self.cache_root else None
        return config.DataConfig(asset_id=self.task, norm_stats=stats, use_quantile_norm=True,
            data_transforms=transforms.Group(inputs=[ReflexInputs()], outputs=[ReflexOutputs()]),
            model_transforms=config.ModelTransformFactory()(model_config))


def make_config(task, horizon, cache_root="", base_params="", output="", steps=10000, batch=32, fsdp=2, resume=False):
    if task not in TASKS or horizon not in (10, 30, 50):
        raise ValueError((task, horizon))
    return config.TrainConfig(name=f"pi05_reflex_{task}_h{horizon}", exp_name="seed42",
        model=Pi0Config(pi05=True, action_horizon=horizon),
        data=ReflexDataConfig(cache_root=str(cache_root), task=task),
        weight_loader=weight_loaders.CheckpointWeightLoader(str(base_params)),
        batch_size=batch, fsdp_devices=fsdp, num_workers=0,
        num_train_steps=steps, checkpoint_base_dir=str(output),
        lr_schedule=optimizer.CosineDecaySchedule(warmup_steps=1000, peak_lr=2.5e-5,
                                                  decay_steps=30000, decay_lr=2.5e-6),
        optimizer=optimizer.AdamW(clip_gradient_norm=1.0),
        ema_decay=None, seed=42, save_full_state=True, keep_period=None,
        resume=resume, wandb_enabled=False, valid=True)


class ReflexDataset:
    def __init__(self, root, task, horizon, split):
        self.root, self.task, self.horizon = Path(root), task, horizon
        self.manifest = json.loads((self.root/"manifest.json").read_text())
        self.arrays = {k: np.load(self.root/f"{k}.npy", mmap_mode="r")
                       for k in ("state", "action", "episode", "episode_end", "fixed_cam", "wrist_cam")}
        self.indices = np.flatnonzero(np.isin(self.arrays["episode"], self.manifest["tasks"][task][split]))
        self.prompt = self.manifest["tasks"][task]["prompt"]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        i = self.indices[i]
        action_indices = np.minimum(i + np.arange(self.horizon), self.arrays["episode_end"][i]-1)
        assert np.all(self.arrays["episode"][action_indices] == self.arrays["episode"][i])
        return {"state": self.arrays["state"][i].copy(), "actions": self.arrays["action"][action_indices].copy(),
                "fixed_cam": self.arrays["fixed_cam"][i], "wrist_cam": self.arrays["wrist_cam"][i], "prompt": self.prompt}
