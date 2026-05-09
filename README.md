# EMBench: Efficient Manipulation Benchmark

EMBench is an Isaac Lab extension for evaluating efficient robot manipulation policies, with shared tooling for RL training, VLA-style data collection, ACT/local-model evaluation, and remote policy-server evaluation.

## Installation

- Install Isaac Lab by following the [installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html). The conda or uv installation is recommended because it simplifies calling Python scripts from the terminal.
- Clone or copy this repository outside the `IsaacLab` directory.
- Install this extension in editable mode with the Python interpreter that has Isaac Lab installed:

    ```bash
    # use 'PATH_TO_isaaclab.sh|bat -p' instead of 'python' if Isaac Lab is not installed in Python venv or conda
    python -m pip install -e source/EMBench
    ```

- Verify the installation:

    ```bash
    python scripts/list_envs.py
    python scripts/zero_agent.py --task <TASK_NAME>
    python scripts/random_agent.py --task <TASK_NAME>
    ```

## Codebase Structure

```
EMBench/
├── source/EMBench/                    # Isaac Lab extension
│   └── EMBench/
│       └── tasks/
│           └── manager_based/         # Manager-based manipulation tasks
├── scripts/
│   ├── list_envs.py
│   ├── zero_agent.py / random_agent.py
│   ├── skrl/ , rsl_rl/                # RL training and play
│   ├── data_collection/               # VLA HDF5 collection and LeRobot conversion
│   └── evaluation/                    # Unified eval, sweeps, policy-server API
├── logs/
└── README.md
```

- Tasks live under `source/EMBench/EMBench/tasks/manager_based/<task_name>/`.
- Scripts assume the repository root as the working directory unless the script itself says otherwise.
- Evaluation task profiles are defined in `scripts/evaluation/task_profiles.py`.

## Supported Tasks

Most task families register the same Franka variants: `-v0`, `-Play-v0`, `-IK-Abs-v0`, `-IK-Rel-v0`, and `-DataCollection-v0`.

| Task family | Gym ID prefix | Description | Eval profile |
|-------------|---------------|-------------|--------------|
| [Pick-place conveyor](source/EMBench/EMBench/tasks/manager_based/pick_place_conveyor/README.md) | `PickPlace-Conveyor-Franka` | Pick an object from a moving conveyor and place it into a bin. | `pick_place_conveyor` |
| [Ball catching](source/EMBench/EMBench/tasks/manager_based/ball_catching/README.md) | `BallCatching-Franka` | Catch a launched ball with the gripper-held container. | `ball_catching` |
| [Whack-a-mole](source/EMBench/EMBench/tasks/manager_based/whack_a_mole/README.md) | `WhackAMole-Franka` | Hit the active mole on a board with the closed gripper. | `whack_a_mole` |
| [Orange interception](source/EMBench/EMBench/tasks/manager_based/orange_interception/README.md) | `OrangeInterception-Franka` | Catch an orange rolling down a ramp with the container. | `orange_interception` |
| [Toss into box](source/EMBench/EMBench/tasks/manager_based/toss_into_box__adjustments_needed/README.md) | `TossIntoBox-Franka` | Grasp and toss an object into a target box. | not yet in `task_profiles.py` |
| [Pan flipping](source/EMBench/EMBench/tasks/manager_based/pan_flipping_adjustments_needed/README.md) | `PanFlipping-Franka` | Flip an object with a pan. | not yet in `task_profiles.py` |
| [Rotating disc insertion](source/EMBench/EMBench/tasks/manager_based/rotating_disc_insertion_adjustments_needed/README.md) | `RotatingDiscInsertion-Franka` | Insert a peg into a hole on a rotating disc. | not yet in `task_profiles.py` |

Use `python scripts/list_envs.py` to see the exact registered task names.

## Control And Representation

The same `--control` setting is used by data collection and evaluation so that the controller, action format, and proprioception format stay aligned.

| Control mode | Task variant / flag | Action format | Action dimension | Default proprioception |
|--------------|---------------------|---------------|------------------|------------------------|
| Joint position | `-v0`, `--control joint_pos` | absolute arm joint positions + gripper | 8 | joint positions + gripper |
| IK absolute pose | `-IK-Abs-v0`, `--control ik_abs` | absolute EEF pose delta target `(x,y,z,roll,pitch,yaw)` + gripper | 7 | EEF position + orientation + gripper |
| IK relative pose | `-IK-Rel-v0`, `--control ik_rel` | relative EEF delta `(dx,dy,dz,roll,pitch,yaw)` + gripper | 7 | EEF position + orientation + gripper |

- EEF orientation in observations/datasets defaults to quaternion `(w, x, y, z)`.
- IK actions use Euler roll-pitch-yaw for orientation.
- In `eval.py`, `--state_format auto` follows the control mode; use `joint`, `eef_pose`, or `both` to override VLA proprioception.

## Time Model (`eval.py`)

Robot stepping and policy-call timing are configured independently:

| Concept | Flag / symbol | Unit | Meaning |
|---------|---------------|------|---------|
| Physics timestep | `sim_dt` | seconds | Duration of one physics sub-step. |
| Simulation frequency | `sim_freq` | Hz | `1 / sim_dt`; physics, rendering, cameras, and task events run here. |
| Control frequency | `--ctrl_freq` | Hz | How often the robot consumes one action per `env.step()` (default **25**). |
| Inference delay | `--latency` | ms | Simulated time between policy calls; converted to physics sub-steps (default **50**). |

Key rules:

1. `--ctrl_freq` changes robot control rate only by adjusting decimation; physics `sim_dt` is unchanged.
2. `--latency` is expressed in ms and converted to sub-steps, so it is independent of `--ctrl_freq` (e.g. 100 ms at 100 Hz sim is always 10 sub-steps).
3. `--use_real_latency` replaces the fixed `--latency` with measured wall-clock inference time per call.
4. `--inference_mode sync` advances sim with a penalty during the delay; `async` replays the previous action chunk during the delay (default **async**).

See `scripts/evaluation/POLICY_SERVER.md` for how action chunks (`action_horizon`) interact with these timings.

## RL Training

Train a policy with skrl:

```bash
python scripts/skrl/train.py --task PickPlace-Conveyor-Franka-v0 --headless --video
```

Play a trained policy:

```bash
python scripts/skrl/play.py --task PickPlace-Conveyor-Franka-Play-v0 --load_run <checkpoint_dir>
```

## Data Collection

Collect VLA-style HDF5 demonstrations with a checkpoint policy:

```bash
python scripts/data_collection/collect_vla_data.py \
  --task PickPlace-Conveyor-Franka-DataCollection-v0 \
  --policy checkpoint \
  --checkpoint logs/skrl/logs/pick_place_conveyor/.../checkpoints/best_agent.pt \
  --control ik_rel \
  --fps 10 \
  --num_episodes 200
```

Useful options:

- `--policy`: `checkpoint`, `random`, `zero`, `planning`, or `teleoperation`.
- `--control`: must match the policy action space: `joint_pos`, `ik_abs`, or `ik_rel`.
- `--fps`: robot control frequency and dataset FPS; physics frequency is unchanged.
- `--prompt`: language instruction stored in the dataset. If omitted, `scripts/data_collection/task_prompts.py` auto-fills a task-specific prompt when available.
- `--balanced_bins` and `--balanced_y_range`: balance successful conveyor samples by initial Y position.
- `--action_scale`: scale arm actions before `env.step`; the scaled controller input is what gets recorded.

### SpaceMouse Teleoperation

SpaceMouse teleoperation uses Isaac Lab's SpaceMouse device, forces `num_envs=1`, and uses `control=ik_rel`.

```bash
# Grant HID access to the spacemouse
sudo chmod 666 /dev/hidraw*

python scripts/data_collection/collect_vla_data.py \
  --task PickPlace-Conveyor-Franka-DataCollection-v0 \
  --policy teleoperation \
  --num_episodes 20 \
  --pos_sensitivity 0.4 \
  --rot_sensitivity 0.8
```

- Move/twist the SpaceMouse to command end-effector delta pose.
- Left button toggles the gripper.
- Right button discards the current episode and resets without saving.

## Evaluation

`scripts/evaluation/eval.py` evaluates against a remote policy server (see `scripts/evaluation/POLICY_SERVER.md`). Prefer the `DataCollection-v0` task variants for VLA/vision evaluation so cameras and reset events match data collection.

**Common CLI defaults:** `--num_episodes` **150**, `--ctrl_freq` **25** Hz (robot control / `env.step` rate), `--num_envs` **4**, `--inference_mode` **async**, `--latency` **50** ms (unless `--use_real_latency`).

### Remote Policy Server

Start a server implementing `scripts/evaluation/POLICY_SERVER.md`, then run:

```bash
python scripts/evaluation/eval.py --headless \
  --task PickPlace-Conveyor-Franka-DataCollection-v0 \
  --server_url http://localhost:8000 \
  --obs_mode vla \
  --control ik_rel \
  --inference_mode async \
  --latency 50 \
  --num_envs 5 \
  --video_dir eval_videos \
  --output results_server.json
```

Omitted flags use defaults (`--num_episodes` 150, `--ctrl_freq` 25 Hz).

Important options:

- `--server_url`: policy server base URL (required).
- `--obs_mode`: `state` or `vla`.
- `--ctrl_freq`: robot control frequency in Hz (default **25**).
- `--latency`: fixed inference delay in ms between policy calls (default **50**); independent of `--ctrl_freq`.
- `--use_real_latency`: use measured wall-clock inference time (ms) instead of `--latency`.
- `--inference_mode`: `sync` or `async` (default **async**).
- `--num_episodes`: total episodes (default **150**).
- `--num_envs`: parallel environments (default **4**).
- `--video_dir`, `--video_cam`, `--video_fps`: per-episode video recording.

For task-specific success metrics used by downstream tooling, see `scripts/evaluation/task_profiles.py` and pass consistent `--task` / naming when integrating sweeps or external runners.

To sweep frequencies or latencies, invoke `eval.py` repeatedly from a shell loop or small driver script with different `--ctrl_freq` / `--latency` values.

## LeRobot Dataset Conversion

Convert collected HDF5 data to a LeRobot dataset:

```bash
python scripts/data_collection/convert_to_lerobot.py \
  --input scripts/data_collection/collected_data/<your_dataset>.hdf5 \
  --output my_lerobot_dataset
```

Optional flags include `--target_fps 10` for downsampling and `--success_only` to keep successful episodes only.

Visualize a LeRobot dataset:

```bash
lerobot-dataset-viz --repo-id <repo-id> --episode-index <episode-index>
```