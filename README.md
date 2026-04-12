# Template for Isaac Lab Projects

## Overview

This project/repository serves as a template for building projects or extensions based on Isaac Lab.
It allows you to develop in an isolated environment, outside of the core Isaac Lab repository.

**Key Features:**

- `Isolation` Work outside the core Isaac Lab repository, ensuring that your development efforts remain self-contained.
- `Flexibility` This template is set up to allow your code to be run as an extension in Omniverse.

**Keywords:** extension, template, isaaclab

## Installation

- Install Isaac Lab by following the [installation guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html).
  We recommend using the conda or uv installation as it simplifies calling Python scripts from the terminal.

- Clone or copy this project/repository separately from the Isaac Lab installation (i.e. outside the `IsaacLab` directory):

- Using a python interpreter that has Isaac Lab installed, install the library in editable mode using:

    ```bash
    # use 'PATH_TO_isaaclab.sh|bat -p' instead of 'python' if Isaac Lab is not installed in Python venv or conda
    python -m pip install -e source/EMBench

- Verify that the extension is correctly installed by:

    - Listing the available tasks:

        Note: It the task name changes, it may be necessary to update the search pattern `"Template-"`
        (in the `scripts/list_envs.py` file) so that it can be listed.

        ```bash
        # use 'FULL_PATH_TO_isaaclab.sh|bat -p' instead of 'python' if Isaac Lab is not installed in Python venv or conda
        python scripts/list_envs.py
        ```

    - Running a task:

        ```bash
        # use 'FULL_PATH_TO_isaaclab.sh|bat -p' instead of 'python' if Isaac Lab is not installed in Python venv or conda
        python scripts/<RL_LIBRARY>/train.py --task=<TASK_NAME>
        ```

    - Running a task with dummy agents:

        These include dummy agents that output zero or random agents. They are useful to ensure that the environments are configured correctly.

        - Zero-action agent

            ```bash
            # use 'FULL_PATH_TO_isaaclab.sh|bat -p' instead of 'python' if Isaac Lab is not installed in Python venv or conda
            python scripts/zero_agent.py --task=<TASK_NAME>
            ```
        - Random-action agent

            ```bash
            # use 'FULL_PATH_TO_isaaclab.sh|bat -p' instead of 'python' if Isaac Lab is not installed in Python venv or conda
            python scripts/random_agent.py --task=<TASK_NAME>
            ```

### Set up IDE (Optional)

To setup the IDE, please follow these instructions:

- Run VSCode Tasks, by pressing `Ctrl+Shift+P`, selecting `Tasks: Run Task` and running the `setup_python_env` in the drop down menu.
  When running this task, you will be prompted to add the absolute path to your Isaac Sim installation.

If everything executes correctly, it should create a file .python.env in the `.vscode` directory.
The file contains the python paths to all the extensions provided by Isaac Sim and Omniverse.
This helps in indexing all the python modules for intelligent suggestions while writing code.

### Setup as Omniverse Extension (Optional)

We provide an example UI extension that will load upon enabling your extension defined in `source/EMBench/EMBench/ui_extension_example.py`.

To enable your extension, follow these steps:

1. **Add the search path of this project/repository** to the extension manager:
    - Navigate to the extension manager using `Window` -> `Extensions`.
    - Click on the **Hamburger Icon**, then go to `Settings`.
    - In the `Extension Search Paths`, enter the absolute path to the `source` directory of this project/repository.
    - If not already present, in the `Extension Search Paths`, enter the path that leads to Isaac Lab's extension directory directory (`IsaacLab/source`)
    - Click on the **Hamburger Icon**, then click `Refresh`.

2. **Search and enable your extension**:
    - Find your extension under the `Third Party` category.
    - Toggle it to enable your extension.

## Usage

### RL Training

Train a reinforcement learning policy using [skrl](https://skrl.readthedocs.io/):

```bash
# Quick start: train with default settings, headless mode, video recording
python scripts/skrl/train.py --task PickPlace-Conveyor-Franka-v0 --headless --video

# Full example: specify GPU, parallel envs, iterations, seed, etc.
CUDA_VISIBLE_DEVICES=0 python scripts/skrl/train.py \
  --task PickPlace-Conveyor-Franka-v0 \
  --num_envs 2048 \
  --max_iterations 2000 \
  --headless \
  --video \
  --video_interval 5000 \
  --seed 42 \
  --distributed \
  --device cuda
```

### Play a Trained Policy

Visualize / evaluate a trained checkpoint:

```bash
python scripts/skrl/play.py \
  --task PickPlace-Conveyor-Franka-Play-v0 \
  --checkpoint <path-to-checkpoint>/agent_XXXXX.pt \
  --phase3_gripper_open
```

### Record Policy Videos

Record a video of a trained policy rolling out:

```bash
python scripts/skrl/play.py \
  --task PickPlace-Conveyor-Franka-Play-v0 \
  --checkpoint <path-to-checkpoint>/agent_XXXXX.pt \
  --num_envs 1 \
  --video --video_length 500 \
  --phase3_gripper_open \
  --headless
```

### Data Collection

Collect VLA-style demonstrations using a trained checkpoint:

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

### LeRobot Dataset Conversion

Convert the collected HDF5 to a [LeRobot](https://github.com/huggingface/lerobot) dataset (requires `pip install lerobot`):

```bash
python scripts/data_collection/convert_to_lerobot.py \
  --input scripts/data_collection/collected_data/<your_dataset>.hdf5 \
  --output scripts/data_collection/lerobot_dataset/<your_dataset>
```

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

Monitor training with TensorBoard:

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

## Code formatting

We have a pre-commit template to automatically format your code.
To install pre-commit:

```bash
pip install pre-commit
```

Then you can run pre-commit with:

```bash
pre-commit run --all-files
```

## Troubleshooting

### Pylance Missing Indexing of Extensions

In some VsCode versions, the indexing of part of the extensions is missing.
In this case, add the path to your extension in `.vscode/settings.json` under the key `"python.analysis.extraPaths"`.

```json
{
    "python.analysis.extraPaths": [
        "<path-to-ext-repo>/source/EMBench"
    ]
}
```

### Pylance Crash

If you encounter a crash in `pylance`, it is probable that too many files are indexed and you run out of memory.
A possible solution is to exclude some of omniverse packages that are not used in your project.
To do so, modify `.vscode/settings.json` and comment out packages under the key `"python.analysis.extraPaths"`
Some examples of packages that can likely be excluded are:

```json
"<path-to-isaac-sim>/extscache/omni.anim.*"         // Animation packages
"<path-to-isaac-sim>/extscache/omni.kit.*"          // Kit UI tools
"<path-to-isaac-sim>/extscache/omni.graph.*"        // Graph UI tools
"<path-to-isaac-sim>/extscache/omni.services.*"     // Services tools
...
```