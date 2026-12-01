# ReflexBench camera evaluation on driver-615 compute nodes

This is a locally validated compatibility configuration, not an upstream-supported Isaac Lab 2.3 / Isaac Sim 6 combination. The original Isaac Sim 5.1 environment and `run.sh` remain available for short dev-machine comparisons. Follow `/shared/README.md`; long runs and batch evaluation use Slurm.

## Runtime and provenance

- Runtime: `.sim6-venv`, Python 3.12.14, Isaac Sim 6.0.1.0, PyTorch 2.11.0+cu130, NumPy 2.3.1, PyAV 19.0.2.
- Framework: independent `~/Projects/IsaacLab-2.3.2-sim6`, upstream tag `v2.3.2`, commit `37ddf626871758333d6ed89cf64ad702aef127d0` plus `patches/isaaclab-2.3.2-sim6.patch`.
- Asset files: the same pinned 5.1 scene assets used by the original installation, at `/shared/public/jianzhongchen/ReflexBench/assets/5.1`. Their manifest records hashes and original NVIDIA URLs.
- `uv pip check` passes for all 235 installed distributions. The exact installed environment is recorded in `install-logs/sim6-requirements.txt`.

No task dynamics, geometry, material coefficients, action representation, camera offset values, camera resolution, or success criteria were deliberately changed. Simulator-version differences can still affect rendering and physics, so 5.1 and 6.0.1 success rates must be reported separately.

## Compatibility changes

The patch applies only to the separate framework checkout:

1. Match the fixed NumPy, Pillow, Starlette and packaging dependencies of Sim 6.0.1; use dex-retargeting 0.5.0, whose declared requirements support NumPy 2.
2. Relocate `omni.physics.tensors.impl.api` imports to `omni.physics.tensors.api`, following the upstream module rename. Defer an unused legacy soft-body type annotation; this does **not** validate the old deformable-object implementation.
3. Allow a missing default viewport in headless rendering; query the renamed deformable USD schema by its applied-schema name; rename the shader-creation keyword `name` to `prim_name`.
4. Add the Sim 6 rendering-manager and Hydra-texture Kit extensions required to produce headless camera frames, and update Kit experience version/registry metadata.
5. Map the allocated CUDA device's UUID to Vulkan's device UUID, select that rendering device explicitly, and disable multi-GPU rendering. `scripts/sim6_gpu.py` fails instead of silently using an unallocated default GPU. The smoke jobs also log the simulation PID's `nvidia-smi pmon` C+G rows.

### Fixed-camera Fabric synchronization

The original benchmark already synchronizes the wrist camera's configured local matrix into Fabric on reset. In Sim 6, the standalone fixed camera also needs this synchronization: its USD world transform and reported sensor pose were correct while its rendered frame was almost uniformly white (range 236–245). Reauthoring the *same configured matrix* restored the robot, cup, and floor without changing any camera extrinsic values.

`run-sim6.sh` sets `REFLEXBENCH_SIM6_CAMERA_SYNC=1`. Only with this switch, the existing reset callback also initializes the fixed camera's lazy Fabric view and applies the same matrix synchronization to `fixed_cam`. The 5.1 runner does not enable this switch.

Evidence is in `/shared/public/jianzhongchen/ReflexBench/validation/sim6/camera-probe/`: `fixed_cam.png` before synchronization and `fixed_cam_reauthored.png` after. Probe job `149990` records the configured offsets, sensor poses and USD transforms. The improved installation check requires RGB standard deviation greater than 2, in addition to correct shape and nonuniform pixels, to reject this nearly blank failure mode.

## Installation

Run on dev, using the normal shared uv cache and a project-local temporary directory. The first large Sim installation and shader build can take several minutes. Do not modify any shared site-packages or cache files.

```bash
cd ~/Projects/ReflexBench
mkdir -p .tmp install-logs
export TMPDIR="$PWD/.tmp"
uv venv -p 3.12 .sim6-venv
uv pip install --python .sim6-venv/bin/python \
  'isaacsim[all,extscache]==6.0.1' \
  --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match

# Run once in a fresh, independent framework checkout.
git clone --branch v2.3.2 --depth 1 https://github.com/isaac-sim/IsaacLab.git ../IsaacLab-2.3.2-sim6
git -C ../IsaacLab-2.3.2-sim6 apply "$PWD/patches/isaaclab-2.3.2-sim6.patch"
UV_COMPILE_BYTECODE=0 uv pip install --python .sim6-venv/bin/python \
  --constraint patches/sim6-base-constraints.txt --build-constraints build-constraints.txt \
  -e ../IsaacLab-2.3.2-sim6/source/isaaclab \
  -e ../IsaacLab-2.3.2-sim6/source/isaaclab_assets \
  -e ../IsaacLab-2.3.2-sim6/source/isaaclab_tasks \
  -e ../IsaacLab-2.3.2-sim6/source/isaaclab_rl \
  -e source/reflexbench 'av==19.0.2' requests
uv pip check --python .sim6-venv/bin/python
```

The additional index strategy is needed because NVIDIA's index lists `mujoco-usd-converter` but lacks the exact 0.2.0 version required by Sim 6.0.1; that version is available from PyPI. Both sources are explicit package indexes, and the installed base dependency versions are pinned in the constraints file.

## Validation and use

```bash
cd ~/Projects/ReflexBench
mkdir -p /shared/public/"$(id -un)"/ReflexBench/validation/sim6
sbatch --array=0-5%2 scripts/sim6_smoke.sbatch
```

Each task runs one camera-enabled environment for 30 steps and checks finite joints/rewards, loaded robot and collision meshes, and both 224×224 RGB cameras. Per-task images and JSON are saved under `validation/sim6/<Task>-Franka-DataCollection-v0/`. The script requests 6 GPU shards, 4 CPU threads, 24 GB RAM and a 15-minute limit per task. Two concurrent tasks use 12 shards in total.

On 2026-12-01, array **150003**, tasks 0–5, completed with exit code 0 for all six DataCollection environments. Every task had 22 robot meshes including collision geometry, finite states/rewards, and two valid RGB frames. Fixed/wrist standard deviations were respectively: ball catching 64.29/61.68, ball throwing 53.36/60.00, conveyor pick-and-place 48.27/58.01, rolling-ball interception 58.68/73.03, rotating-peg insertion 56.45/67.46, and whack-a-mole 54.76/63.13. First shader builds took up to 6m40s; warm checks took 27–53s. All 12 saved frames were visually inspected: the corresponding robot, objects and scene are visible in both cameras. The logged simulation PID has compute and graphics contexts on the allocated GPU UUID. These are installation checks, not policy success-rate measurements.

For policy evaluation, run `bash run-sim6.sh scripts/evaluation/eval.py ...` inside a Slurm allocation. Use the independently trained ACT HTTP server; do not install LeRobot into the simulator environment. See `ACT.md` and `scripts/act/eval.sbatch` for the complete two-process job. The runner preserves administrator Kit cache settings and uses `.tmp` for temporary files.

The 2026-12-01 ACT ball-catching verification used 3,000 training updates and 20 fresh simulator episodes, with the official task profile, joint-position control, 25 Hz control/inference, and one executed action per update. Sim 6 job `150012` completed with **1/20 successes** and 20 saved videos. This is an end-to-end baseline verification, not a converged-policy or paper-result reproduction. The separate short dev test using Sim 5.1 obtained 2/20; the two runs are not pooled.
