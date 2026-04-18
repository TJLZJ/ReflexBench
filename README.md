# EMBench: Efficient Manipulation Benchmark

## Installation

- Install Isaac Lab by following the [installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html).
  We recommend using the conda or uv installation as it simplifies calling Python scripts from the terminal.

- Clone or copy this project/repository separately from the Isaac Lab installation (i.e. outside the `IsaacLab` directory).

- Install [cuRobo](https://curobo.org) (required for planning-based data collection):

    ```bash
    # Option A: install from source (recommended)
    git clone https://github.com/NVlabs/curobo.git
    pip install -e curobo/

    # Option B: install from pip (if available)
    pip install nvidia-curobo
    ```

- Using a python interpreter that has Isaac Lab installed, install the library in editable mode using:

    ```bash
    python -m pip install -e source/EMBench
    ```

- Verify that the extension is correctly installed by:

    - List available tasks:

        ```bash
        python scripts/list_envs.py
        ```

    - Run a task with dummy agents (zero or random actions):

        ```bash
        python scripts/zero_agent.py --task=<TASK_NAME>
        python scripts/random_agent.py --task=<TASK_NAME>
        ```

## Codebase Structure

```
EMBench/
├── source/EMBench/                    # Python extension (pip install -e source/EMBench)
│   └── EMBench/
│       └── tasks/
│           └── manager_based/         # Manager-based RL envs
│               ├── pick_place_conveyor/
│               ├── ball_catching/
│               ├── whack_a_mole/
│               ├── toss_into_box/
│               ├── pan_flipping/
│               ├── orange_interception/
│               └── rotating_disc_insertion/
├── scripts/
│   ├── list_envs.py
│   ├── zero_agent.py / random_agent.py
│   ├── skrl/ , rsl_rl/                # RL Training & play
│   ├── data_collection/               # collect_vla_data.py, planning_policy.py, convert_to_lerobot.py
│   ├── act_training/                  # train_act.py, eval_act_async.py, eval_act_sync_chunk.py
│   └── evaluation/                    # Unified evaluation framework
│       ├── eval.py                    # Main evaluator (local ACT + remote server backends)
│       ├── task_profiles.py           # Task profile registry, success checks, overrides
│       ├── sweep_eval.py              # Batch frequency sweep runner
│       ├── policy_client.py           # HTTP client for remote policy servers
│       └── POLICY_SERVER.md           # Policy server API specification
└── README.md
```

## Supported Tasks

| Task | Gym ID | Description |
|------|--------|-------------|
| **Pick-place conveyor** | `PickPlace-Conveyor-Franka-{v0,Play-v0,IK-Abs-v0,IK-Rel-v0,DataCollection-v0}` | Pick object from moving conveyor and place in box |
| **Ball catching** | `BallCatching-Franka-{v0,Play-v0,IK-Abs-v0,IK-Rel-v0,DataCollection-v0}` | Intercept and catch a launched ball with a bucket |
| **Whack-a-mole** | `WhackAMole-Franka-{v0,Play-v0,IK-Abs-v0,IK-Rel-v0,DataCollection-v0}` | Reactively strike popping moles within time windows |
| **Toss into box** | `TossIntoBox-Franka-{v0,Play-v0,IK-Abs-v0,IK-Rel-v0,DataCollection-v0}` | Grasp an object and toss it into a target box |
| **Pan flipping** | `PanFlipping-Franka-{v0,Play-v0,IK-Abs-v0,IK-Rel-v0,DataCollection-v0}` | Flip a pancake by tossing it with a pan |
| **Orange interception** | `OrangeInterception-Franka-{v0,Play-v0,IK-Abs-v0,IK-Rel-v0,DataCollection-v0}` | Intercept an orange rolling down a ramp with a cup |
| **Rotating disc insertion** | `RotatingDiscInsertion-Franka-{v0,Play-v0,IK-Abs-v0,IK-Rel-v0,DataCollection-v0}` | Insert a peg into a hole on a rotating disc |

### Supported Control Modes

| Control mode | `--control` flag | Action format | Action dim |
|--------------|------------------|---------------|------------|
| **Joint position (relative)** | `joint_pos` | Absolute joint targets + gripper | 7 + 1 |
| **IK absolute pose** | `ik_abs` | EEF pose (x,y,z + euler) + gripper | 7 + 1 |
| **IK relative pose** | `ik_rel` | EEF delta (dx,dy,dz + euler) + gripper | 6 + 1 |

### Time Modeling

| Concept | Symbol | Unit | Meaning |
|---------|--------|------|---------|
| Physics timestep | `sim_dt` | seconds | Duration of one physics sub-step (e.g. 0.01 s for 100 Hz) |
| Simulation frequency | `sim_freq` | Hz | `1 / sim_dt`. Rate at which physics, rendering, cameras run |
| Control period | `decimation` | sub-steps | Number of physics sub-steps per robot control step |
| Control frequency | `ctrl_freq` | Hz | `sim_freq / decimation`. How often the robot receives a new action |
| Control step dt | `env_dt` | seconds | `sim_dt × decimation`. Simulated time per `env.step()` |

---

## Usage

### Data Collection

#### Planning Policy (Scripted Trajectory)

Each task has a dedicated planning policy that generates scripted expert demonstrations via cuRobo motion planning.

**Pick-place conveyor** (checkpoint-based or planning):

```bash
python scripts/data_collection/collect_vla_data.py \
  --task PickPlace-Conveyor-Franka-DataCollection-v0 \
  --policy checkpoint \
  --checkpoint <path-to-checkpoint>/agent_XXXXX.pt \
  --control joint_pos \
  --balanced_bins 8 \
  --balanced_y_range='0.0,0.4' \
  --num_episodes 240 \
  --num_envs 20 \
  --headless \
  --output scripts/data_collection/collected_data/<your_dataset>.hdf5
```

**Ball catching**:

```bash
python scripts/data_collection/collect_vla_data.py \
  --task BallCatching-Franka-DataCollection-v0 \
  --policy planning \
  --control joint_pos \
  --num_envs 4 \
  --num_episodes 10 \
  --planning_speed 4.0 \
  --headless
```

**Whack-a-mole**:

```bash
python scripts/data_collection/collect_vla_data.py \
  --task WhackAMole-Franka-DataCollection-v0 \
  --policy planning \
  --control joint_pos \
  --num_envs 1 \
  --num_episodes 100 \
  --planning_speed 4.0 \
  --headless
```

**Toss into box**:

```bash
python scripts/data_collection/collect_vla_data.py \
  --task TossIntoBox-Franka-DataCollection-v0 \
  --policy planning \
  --control joint_pos \
  --num_envs 4 \
  --num_episodes 10 \
  --planning_speed 4.0 \
  --headless
```

**Pan flipping**:

```bash
python scripts/data_collection/collect_vla_data.py \
  --task PanFlipping-Franka-DataCollection-v0 \
  --policy planning \
  --control joint_pos \
  --num_envs 4 \
  --num_episodes 10 \
  --planning_speed 1.0 \
  --headless
```

**Orange interception**:

```bash
python scripts/data_collection/collect_vla_data.py \
  --task OrangeInterception-Franka-DataCollection-v0 \
  --policy planning \
  --control joint_pos \
  --num_envs 1 \
  --num_episodes 100 \
  --planning_speed 4.0 \
  --headless
```

**Rotating disc insertion**:

```bash
python scripts/data_collection/collect_vla_data.py \
  --task RotatingDiscInsertion-Franka-DataCollection-v0 \
  --policy planning \
  --control joint_pos \
  --num_envs 4 \
  --num_episodes 10 \
  --planning_speed 1.0 \
  --headless
```

Key arguments:

- **`--policy`**: `planning` (scripted cuRobo trajectory), `checkpoint` (trained RL policy), or `teleoperation` (SpaceMouse)
- **`--control`**: `joint_pos`, `ik_abs`, or `ik_rel` — determines action/state format
- **`--planning_speed`**: Trajectory speed scale (>1 = faster, fewer interpolated points)
- **`--num_envs`**: Number of parallel environments
- **`--headless`**: Run without GUI (add this for batch collection)
- **`--output`**: Output HDF5 path (default: auto-generated in `scripts/data_collection/collected_data/`)

#### SpaceMouse Teleoperation

```bash
sudo chmod 666 /dev/hidraw*

python scripts/data_collection/collect_vla_data.py \
  --task PickPlace-Conveyor-Franka-DataCollection-v0 \
  --policy teleoperation \
  --num_episodes 20
```

- Forces `num_envs=1` and `control=ik_rel`
- **Left button**: toggle gripper; **Right button**: discard episode & reset

### LeRobot Dataset Conversion

Convert collected HDF5 to a [LeRobot](https://github.com/huggingface/lerobot) dataset:

```bash
python scripts/data_collection/convert_to_lerobot.py \
  --input scripts/data_collection/collected_data/<your_dataset>.hdf5 \
  --output scripts/data_collection/lerobot_dataset/<your_dataset>
```

Optional: `--target_fps 10` to downsample, `--success_only` to keep only successful episodes.

### ACT Training

Train an [ACT](https://github.com/tonyzhaozh/act) model on the converted LeRobot dataset:

```bash
python scripts/act_training/train_act.py \
  --input scripts/data_collection/lerobot_dataset/<your_dataset> \
  --output scripts/act_training/outputs/<your_experiment> \
  --batch_size 64 \
  --steps 50000 \
  --chunk_size 8 \
  --log_freq 100 \
  --save_freq 10000
```

Monitor training:

```bash
tensorboard --logdir scripts/act_training/outputs
```

### ACT Evaluation

All ACT evaluation is done through the unified `scripts/evaluation/eval.py` with `--backend local`.

#### Single Run

**Synchronous inference** (freeze-arm during the inference period):

```bash
python scripts/evaluation/eval.py --headless \
  --task PickPlace-Conveyor-Franka-DataCollection-v0 \
  --backend local \
  --model_path <path-to-act-checkpoint>/pretrained_model \
  --ctrl_freq 100 --infer_freq 25 \
  --inference_mode sync \
  --execution_horizon 8 \
  --num_episodes 200 --seed 42 \
  --output results_sync.json
```

**Asynchronous inference** (execute previous chunk during inference):

```bash
python scripts/evaluation/eval.py --headless \
  --task PickPlace-Conveyor-Franka-DataCollection-v0 \
  --backend local \
  --model_path <path-to-act-checkpoint>/pretrained_model \
  --ctrl_freq 100 --infer_freq 25 \
  --inference_mode async \
  --execution_horizon 8 \
  --num_episodes 200 --seed 42 \
  --output results_async.json
```

> **Two frequencies, one mental model**: `--ctrl_freq` is how often the robot
> *consumes* an action; `--infer_freq` is how often the policy *produces* a
> new chunk. They are independent. A typical deployment has `ctrl_freq >
> infer_freq` (e.g. 100 Hz control + 25 Hz inference + `execution_horizon 8`
> → one 8-action chunk covers 80 ms while inference takes 40 ms, keeping the
> pipeline full). If you do not pass `--ctrl_freq`, the task config default
> is used.

> **Note**: Evaluation uses the `DataCollection-v0` variant (not `Play-v0`) so that the
> scene, cameras and reset events exactly match the data-collection pipeline, including
> the `mark_wrist_cam_usd_dirty` Fabric-sync workaround. This eliminates any
> train/eval domain shift from camera configuration. The `Play-v0` variant is retained
> for RL training & play (no cameras, 50 parallel envs).

Key arguments:

- **`--backend`**: `local` (load ACT model directly) or `server` (HTTP policy server)
- **`--model_path`**: Path to trained ACT checkpoint (required for `local` backend)
- **`--task`**: Registered Gym name (e.g. `PickPlace-Conveyor-Franka-DataCollection-v0`). The matching task profile (success criteria, action scale, phase names, WhackAMole popup overrides) is resolved automatically. Cameras are carried by the `DataCollection-v0` env cfg itself.
- **`--inference_mode`**: `sync` (freeze-arm during inference period) or `async` (pipelined)
- **`--ctrl_freq`**: Control frequency in Hz (how often an action is consumed). Default: task config
- **`--infer_freq`**: Inference frequency in Hz (how often a new chunk is produced, e.g. `25` → one chunk every 40 ms). Default: 20 Hz
- **`--use_real_latency`**: Use measured wall-clock inference time per cycle instead of the fixed `--infer_freq` value
- **`--execution_horizon`**: Number of actions to execute per inference (overrides model chunk_size)
- **`--temporal_ensemble_coeff`**: Temporal ensemble weight for ACT (0 = disabled)
- **`--seed`**: Random seed for reproducibility
- **`--debug_whack`**: Print WhackAMole press-detection diagnostics each step
- **`--video_dir <dir>`**: Enable per-episode MP4 recording for **all** envs and cameras. Outputs go to `<video_dir>/<task>_<timestamp>/episode_XXXX_{success|fail}_<cam>.mp4`. Omit to disable recording
- **`--video_cam <names>`**: Comma-separated scene camera names to record (default: auto-detect all cameras with RGB output, typically `fixed_cam,wrist_cam`)
- **`--video_fps <int>`**: Video FPS (default: 30). Independent of `--ctrl_freq`; frames are buffered on every physics substep

#### Other Tasks

The examples above use `pick_place_conveyor`. For the other three reactive tasks,
swap `--task` as shown below; all other flags carry over.

**Ball catching** (intercept a launched ball with a bucket):

```bash
python scripts/evaluation/eval.py --headless \
  --task BallCatching-Franka-DataCollection-v0 \
  --backend local \
  --model_path <path-to-act-checkpoint>/pretrained_model \
  --ctrl_freq 100 --infer_freq 25 \
  --inference_mode async \
  --execution_horizon 8 \
  --num_episodes 200 --seed 42 \
  --output results_ball_catching.json
```

**Orange interception** (intercept an orange rolling down a ramp with a cup):

```bash
python scripts/evaluation/eval.py --headless \
  --task OrangeInterception-Franka-DataCollection-v0 \
  --backend local \
  --model_path <path-to-act-checkpoint>/pretrained_model \
  --ctrl_freq 100 --infer_freq 25 \
  --inference_mode async \
  --execution_horizon 8 \
  --num_episodes 200 --seed 42 \
  --output results_orange_interception.json
```

**Whack-a-mole** (reactively strike popping moles within time windows):

```bash
python scripts/evaluation/eval.py --headless \
  --task WhackAMole-Franka-DataCollection-v0 \
  --backend local \
  --model_path <path-to-act-checkpoint>/pretrained_model \
  --ctrl_freq 100 --infer_freq 25 \
  --inference_mode async \
  --execution_horizon 8 \
  --num_episodes 100 --seed 42 \
  --output results_whack_a_mole.json
```

> WhackAMole's longer episode length (20 s) and popup timing (2 s duration, 0.3 s gap)
> are auto-applied from the task profile during eval, so you don't need to pass them on
> the CLI. Add `--debug_whack` if you want per-step press-detection diagnostics.

#### Frequency Sweep

Use `sweep_eval.py` to batch-run eval.py across multiple frequencies:

Sweep **control frequency**:

```bash
python scripts/evaluation/sweep_eval.py \
  --sweep ctrl_freq \
  --ctrl_freqs 2.5 5 12.5 25 50 \
  --task PickPlace-Conveyor-Franka-DataCollection-v0 \
  --backend local --model_path <path-to-act-checkpoint>/pretrained_model \
  --inference_mode sync --infer_freq 25 \
  --num_episodes 200 --seed 42 --headless
```

Sweep **inference frequency** (Hz values are forwarded as `--infer_freq`):

```bash
python scripts/evaluation/sweep_eval.py \
  --sweep infer_freq \
  --infer_freqs 1 2 5 10 25 \
  --fixed_ctrl_freq 100 \
  --task PickPlace-Conveyor-Franka-DataCollection-v0 \
  --backend local --model_path <path-to-act-checkpoint>/pretrained_model \
  --inference_mode async \
  --num_episodes 200 --seed 42 --headless
```

`sweep_eval.py` forwards all unrecognised flags to `eval.py` as-is.

Results are saved per-run and as `sweep_summary.json` in `--output_dir` (default: `sweep_results/<timestamp>/`).

#### Legacy Scripts

The original standalone evaluation scripts are still available under `scripts/act_training/`:
- `eval_act_async.py` — Async inference with built-in frequency sweep
- `eval_act_sync_chunk.py` — Sync inference with built-in frequency sweep

Both scripts have been migrated to use `DataCollection-v0` as well, so their camera
and reset-event configuration matches `eval.py` and the data-collection pipeline.
They expose a boolean-style video interface: add **`--video`** to enable recording,
optionally **`--video_dir <dir>`** to override the output directory (default under
`scripts/act_training/outputs/<task>/videos/`).

### RL Training

Train a reinforcement learning policy using [skrl](https://skrl.readthedocs.io/):

```bash
python scripts/skrl/train.py --task PickPlace-Conveyor-Franka-v0 --headless --video

python scripts/skrl/train.py \
  --task PickPlace-Conveyor-Franka-v0 \
  --num_envs 2048 \
  --max_iterations 2000 \
  --headless \
  --video \
  --video_interval 5000 \
  --seed 42
```

Play a trained policy:

```bash
python scripts/skrl/play.py \
  --task PickPlace-Conveyor-Franka-Play-v0 \
  --checkpoint <path-to-checkpoint>/agent_XXXXX.pt \
  --phase3_gripper_open
```

### Evaluation (Remote Policy Server)

For VLA or other models served via HTTP (see `POLICY_SERVER.md` for API spec):

```bash
# 1. Start your policy server
python your_policy_server.py   # e.g. listen on http://localhost:8000

# 2. Run evaluation
python scripts/evaluation/eval.py \
  --task PickPlace-Conveyor-Franka-DataCollection-v0 \
  --backend server \
  --server_url http://localhost:8000 \
  --ctrl_freq 100 --infer_freq 10 \
  --inference_mode async \
  --obs_mode vla --control ik_abs \
  --task_description "pick up the object and place it in the box" \
  --num_episodes 50 --output results.json
```

- **`--backend server`**: Use remote HTTP policy server
- **`--server_url`**: Policy server URL (required for `server` backend)
- **`--ctrl_freq`**: Control frequency in Hz (how often an action is consumed)
- **`--infer_freq`**: Inference frequency in Hz (e.g. `10` = one chunk every 100 ms). Default: 20 Hz. Pass `--use_real_latency` to use measured wall-clock time instead
- **`--inference_mode`**: `sync` (freeze-arm during inference period) or `async` (pipelined)
- **`--obs_mode`**: `state` (joint/eef) or `vla` (proprioception + images)
- **`--video_dir <dir>`** / **`--video_cam <names>`** / **`--video_fps <int>`**: Per-episode MP4 recording for all envs (same interface as local backend)

---

## Code Formatting

```bash
pip install pre-commit
pre-commit run --all-files
```

## Troubleshooting

### Pylance Missing Indexing of Extensions

Add the path to your extension in `.vscode/settings.json`:

```json
{
    "python.analysis.extraPaths": [
        "<path-to-ext-repo>/source/EMBench"
    ]
}
```