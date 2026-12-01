# ReflexBench on 4090-40ka

Read `/shared/README.md` before installation or execution; it is authoritative.

- Project: `/shared/home/jianzhongchen/Projects/ReflexBench`, branch `jzc-dev`.
- Origin: `https://github.com/TJLZJ/ReflexBench.git`.
- Upstream: `https://github.com/LxRoboticsLab/ReflexBench.git`.
- Upstream baseline: `8bb931485093c6d98f8729774ad01bf824964e16`.
- Isaac Lab: sibling `../IsaacLab-2.3.2`, tag `v2.3.2`, commit `37ddf626871758333d6ed89cf64ad702aef127d0`.
- Python 3.11; Isaac Sim 5.1.0; PyTorch 2.7.0 + CUDA 12.6 (resolved by Isaac Sim); torchvision 0.22.0.

## Cluster rules

Use `uv pip`, or system `pixi` for conda packages. Do not install conda, modify shared hardlinked site-packages, or change UV_CACHE_DIR/UV_LINK_MODE/PIXI_CACHE_DIR. For third-party changes, use a separate source checkout and editable install. Temporary files belong in `.tmp` under this project, never `/tmp`. Use `cdu`, never `du`. Preserve administrator OMNI_KIT cache settings. Download Hugging Face assets through the default shared cache, pin revisions, and never use `--local-dir` or change HF_HOME/HF_HUB_CACHE.

Code and environments live under `~/Projects`. Large outputs belong in `/shared/public/jianzhongchen/ReflexBench` (public; no credentials). Long jobs and batch simulations must use Slurm with explicit GPU, CPU, RAM and time requests. Never SSH directly to compute nodes or interrupt other jobs. Dev is for installation and short debugging only; check `gpus` before use.

## Compatibility boundary

This installation uses the upstream-declared Isaac Sim 5.1 API. On the current driver 615 compute nodes, **camera/render workloads must use Isaac Sim 6.x**, which requires a separately validated ReflexBench migration. Isaac Sim 5.1 camera smoke tests may run briefly on dev (driver 580), as allowed by the cluster guide. Headless non-render simulation can be tested with Slurm. Do not interpret installation smoke tests as reproduction of published policy success rates.

## Installation

Apply `patches/isaaclab-2.3.2-sim51-starlette.patch` to the sibling Isaac Lab source checkout once (`git -C ../IsaacLab-2.3.2 apply "$PWD/patches/isaaclab-2.3.2-sim51-starlette.patch"`). Its only change pins Starlette 0.45.3, satisfying Isaac Sim 5.1's FastAPI 0.115.7 requirement; the upstream Lab 0.49.1 pin conflicts with that requirement. This does not change simulator/task code or shared site-packages. The build constraint restores pkg_resources for flatdict's legacy build.

```bash
cd ~/Projects/ReflexBench
mkdir -p .tmp install-logs
export TMPDIR="$PWD/.tmp"
uv venv -p 3.11 .venv
uv pip install --python .venv/bin/python 'isaacsim[all,extscache]==5.1.0' --extra-index-url https://pypi.nvidia.com
printf '%s\n' 'setuptools<82' > build-constraints.txt
uv pip install --python .venv/bin/python --build-constraints build-constraints.txt \
  -e ../IsaacLab-2.3.2/source/isaaclab \
  -e ../IsaacLab-2.3.2/source/isaaclab_assets \
  -e ../IsaacLab-2.3.2/source/isaaclab_tasks \
  -e '../IsaacLab-2.3.2/source/isaaclab_rl[skrl]' \
  -e source/reflexbench torch==2.7.0 torchvision==0.22.0 warp-lang==1.9.1 'setuptools<82'
uv pip check --python .venv/bin/python
```

`run.sh` loads the administrator's Kit cache configuration and sets the temporary directory and CPU thread limits. Supply the Slurm-assigned GPU unchanged; on dev select an idle GPU explicitly.

## NVIDIA scene assets

The simulator's remote USD resolver failed to load some nested meshes through the cluster network, even though HTTPS downloads succeed. Mirror the exact upstream 5.1 assets, including USD dependencies and textures, before using this installation:

```bash
uv venv -p 3.11 .assets-venv
uv pip install --python .assets-venv/bin/python usd-core==25.11 requests
.assets-venv/bin/python scripts/download_sim_assets.py /shared/public/jianzhongchen/ReflexBench/assets/5.1
```

The downloader writes `manifest.json` with source URLs and SHA256 hashes. `run.sh` selects this local asset root only when the complete manifest exists. Three task USD paths now use `ISAAC_NUCLEUS_DIR` rather than hardcoded HTTPS strings, preserving the original asset version and all physics parameters. `installation_smoke.py` checks that robot meshes and collision meshes are present, as a scene can otherwise step despite missing USD references.

Also apply `patches/isaaclab-2.3.2-local-assets.patch` to the sibling Isaac Lab checkout once. It allows `REFLEXBENCH_ASSET_ROOT` to select the local mirror explicitly; the Kit persistent setting otherwise overwrites the environment-level asset-root override during startup. The original cloud root remains the fallback when this variable is absent.

```bash
bash run.sh scripts/list_envs.py
# Six task checks, at most two short Slurm jobs at a time.
sbatch scripts/installation_smoke.sbatch
# Finite headless check on a compute node, with conservative startup RAM.
srun --gres=shard:4 -c 4 --mem=16G --time=00:15:00 \
  bash run.sh scripts/installation_smoke.py --headless \
  --task BallCatching-Franka-Play-v0 --steps 30 \
  --output /shared/public/jianzhongchen/ReflexBench/validation/ball-catching-state.json
```

Planning demonstrations additionally require cuRobo; LeRobot conversion is optional. Neither is required for environment stepping or camera validation. No policy training or full benchmark evaluation is part of this installation.

## Verified on 2026-12-01

- `uv pip check`: all 210 installed distributions compatible; exact versions are saved locally in `installed-requirements.txt`.
- Registered all 30 variants across the six benchmark tasks.
- Slurm array `146846`: all six `*-Franka-Play-v0` tasks ran 30 steps with one environment, finite robot states, and 22 robot meshes including collision geometry. All six jobs completed with exit code 0; no missing USD references appeared in these logs.
- On dev, `BallCatching-Franka-DataCollection-v0` ran 30 steps with fixed and wrist RGB cameras, each 224x224x3; nonuniform images were saved and visually inspected. The final camera run exited 0.
- Verification files: `/shared/public/jianzhongchen/ReflexBench/validation`; final camera log: `install-logs/camera-final.log`; six-task logs: `validation/reflex-check-146846_*.log`.
- The smoke script retains Isaac Sim's default fast shutdown. Explicit slow extension teardown caused exit-time crashes; failed assertions are printed and return a nonzero process status before Kit can mask them during shutdown.

These checks validate environment installation, stepping, asset integrity and sample camera output. They do not validate a learned policy, task success rates, all control variants, or planning data collection. cuRobo and optional LeRobot conversion dependencies are not installed.
