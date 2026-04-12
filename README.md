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
│   └── evaluation/                    # eval.py, POLICY_SERVER.md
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
  --balanced_y_range='-0.4,0.4' \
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
  --planning_speed 4.0
```

**Whack-a-mole**:

```bash
python scripts/data_collection/collect_vla_data.py \
  --task WhackAMole-Franka-DataCollection-v0 \
  --policy planning \
  --control joint_pos \
  --num_envs 1 \
  --num_episodes 100 \
  --planning_speed 4.0
```

**Toss into box**:

```bash
python scripts/data_collection/collect_vla_data.py \
  --task TossIntoBox-Franka-DataCollection-v0 \
  --policy planning \
  --control joint_pos \
  --num_envs 4 \
  --num_episodes 10 \
  --planning_speed 4.0
```

**Pan flipping**:

```bash
python scripts/data_collection/collect_vla_data.py \
  --task PanFlipping-Franka-DataCollection-v0 \
  --policy planning \
  --control joint_pos \
  --num_envs 4 \
  --num_episodes 10 \
  --planning_speed 1.0
```

**Orange interception**:

```bash
python scripts/data_collection/collect_vla_data.py \
  --task OrangeInterception-Franka-DataCollection-v0 \
  --policy planning \
  --control joint_pos \
  --num_envs 1 \
  --num_episodes 100 \
  --planning_speed 4.0
```

**Rotating disc insertion**:

```bash
python scripts/data_collection/collect_vla_data.py \
  --task RotatingDiscInsertion-Franka-DataCollection-v0 \
  --policy planning \
  --control joint_pos \
  --num_envs 4 \
  --num_episodes 10 \
  --planning_speed 1.0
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

#### Asynchronous Inference

Sweep **control frequency** (fixed inference frequency):

```bash
python scripts/act_training/eval_act_async.py --headless \
  --sweep ctrl_freq \
  --model_path <path-to-act-checkpoint>/pretrained_model \
  --infer_freq 25 \
  --ctrl_freqs 1.56 2.08 2.5 3.125 4.17 5 6.25 8.33 12.5 25 50 75 100 \
  --execution_horizon 8
```

Sweep **inference frequency** (fixed control frequency):

```bash
python scripts/act_training/eval_act_async.py --headless \
  --sweep infer_freq \
  --model_path <path-to-act-checkpoint>/pretrained_model \
  --ctrl_freq 25 \
  --infer_freqs 1.56 2.08 2.5 3.125 4.17 5 6.25 8.33 12.5 25 50 75 100 \
  --execution_horizon 8
```

Optionally add `--video --video_dir <output-video-dir>` to record evaluation videos.

#### Synchronous Inference

Sweep **control frequency** (fixed inference latency):

```bash
python scripts/act_training/eval_act_sync_chunk.py --headless \
  --sweep ctrl_freq \
  --model_path <path-to-act-checkpoint>/pretrained_model \
  --simulated_infer_ms 40 \
  --ctrl_freqs 2.5 5 8.33 12.5 25 50 100 \
  --execution_horizon 8
```

Sweep **inference latency** (fixed control frequency):

```bash
python scripts/act_training/eval_act_sync_chunk.py --headless \
  --sweep infer_latency \
  --model_path <path-to-act-checkpoint>/pretrained_model \
  --ctrl_freq 25 \
  --infer_latencies 10 20 40 80 160 320 640 \
  --execution_horizon 8
```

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

```bash
python scripts/evaluation/eval.py \
  --task PickPlace-Conveyor-Franka-v0 \
  --server_url http://localhost:8000 \
  --inference_mode async --latency 100 \
  --num_episodes 50 --output results.json
```

- **`--latency`**: Inference latency in ms
- **`--ctrl_freq`**: Override robot control frequency (Hz)
- **`--inference_mode`**: `sync` or `async`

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