"""Finite installation check; zero actions do not measure policy performance."""
import argparse
import json
import os
import sys
import traceback
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="BallCatching-Franka-Play-v0")
parser.add_argument("--steps", type=int, default=30)
parser.add_argument("--output", required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym
import torch
from isaaclab_tasks.utils import parse_env_cfg
import reflexbench.tasks  # noqa: F401

env = None
try:
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=1)
    cfg.seed = 42
    env = gym.make(args.task, cfg=cfg)
    # A scene can step with missing USD references; do not report that as success.
    from pxr import Usd, UsdGeom, UsdPhysics
    stage = env.unwrapped.scene.stage
    robot_meshes = [p for p in Usd.PrimRange(stage.GetPrimAtPath("/World/envs/env_0/Robot"), Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Mesh)]
    assert robot_meshes, "Robot meshes did not load"
    assert any(p.HasAPI(UsdPhysics.CollisionAPI) for p in robot_meshes), "Robot collision meshes did not load"
    env.reset(seed=42)
    with torch.inference_mode():
        for _ in range(args.steps):
            _, reward, _, _, _ = env.step(torch.zeros(env.action_space.shape, device=env.unwrapped.device))
            assert torch.isfinite(reward).all(), "nonfinite reward"
    robot = env.unwrapped.scene["robot"]
    assert torch.isfinite(robot.data.joint_pos).all(), "nonfinite joints"
    result = {"task": args.task, "steps": args.steps, "device": str(env.unwrapped.device),
              "joint_shape": list(robot.data.joint_pos.shape), "robot_mesh_count": len(robot_meshes), "cameras": {}}
    if args.enable_cameras:
        from PIL import Image
        for name in ("fixed_cam", "wrist_cam"):
            rgb = env.unwrapped.scene[name].data.output["rgb"][0, ..., :3].cpu().numpy()
            assert rgb.shape == (224, 224, 3), (name, rgb.shape)
            assert rgb.max() > rgb.min(), f"blank image: {name}"
            target = Path(args.output).with_name(name + ".png")
            target.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgb).save(target)
            result["cameras"][name] = {"shape": list(rgb.shape), "min": int(rgb.min()), "max": int(rgb.max()), "image": str(target)}
    if args.enable_cameras:
        from pxr import UsdGeom
        from reflexbench.fabric_fixes import mark_wrist_cam_usd_dirty
        for name in ("fixed_cam", "wrist_cam"):
            camera = env.unwrapped.scene[name]
            prim = camera._sensor_prims[0].GetPrim()
            print("CAMERA_DIAGNOSTIC", name, "CFG", camera.cfg.offset,
                  "DATA", camera.data.pos_w, camera.data.quat_w_world,
                  "USD", UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(0), flush=True)
        mark_wrist_cam_usd_dirty(env.unwrapped, None, sensor_name="fixed_cam")
        for _ in range(8):
            env.unwrapped.sim.render()
        camera = env.unwrapped.scene["fixed_cam"]
        camera.update(0.04, force_recompute=True)
        rgb = camera.data.output["rgb"][0, ..., :3].cpu().numpy()
        Image.fromarray(rgb).save(Path(args.output).with_name("fixed_cam_reauthored.png"))
        print("CAMERA_AFTER", camera.data.pos_w, camera.data.quat_w_world, "RANGE", rgb.min(), rgb.max(), flush=True)
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2) + "\n")
    print("REFLEXBENCH_INSTALLATION_PASS " + json.dumps(result), flush=True)
except BaseException:
    # Kit's default fast shutdown exits the interpreter with code 0. Preserve
    # a failed validation's traceback and nonzero exit code before teardown.
    traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(1)
finally:
    if env is not None:
        env.close()
    app.close()
