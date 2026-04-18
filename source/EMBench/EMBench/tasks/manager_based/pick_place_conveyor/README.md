# Pick-place from conveyor (Franka)

Pick object from a moving conveyor belt and place it into a box. Supports joint position control and IK (absolute/relative) control.

## Registered tasks

| Task | Description |
|------|-------------|
| `PickPlace-Conveyor-Franka-v0` | Joint position control (7-DOF + gripper) |
| `PickPlace-Conveyor-Franka-Play-v0` | Same, play/eval variant (fewer envs, no obs noise) |
| `PickPlace-Conveyor-Franka-IK-Abs-v0` | IK absolute pose control |
| `PickPlace-Conveyor-Franka-IK-Rel-v0` | IK relative pose control |
| `PickPlace-Conveyor-Franka-DataCollection-v0` | Same task with fixed + wrist cameras for VLA data collection |


## Task phases and success

The task uses a phased state machine (`task_phase` in `mdp/events.py`):

| Phase | Name | Description |
|-------|------|-------------|
| 0 | Approach | Move EE toward the object on the conveyor |
| 1 | Grasp | EE close to object; close gripper and lift |
| 2 | Transport | Object above lift height (0.25 m); IK moves arm toward box target |
| 3 | Release | Arm at box; delayed gripper open to drop object |
| 4 | Done | Object detected inside box |

**Success (episode termination):**
Defined by **object in box** (env-local coords: x ∈ [−0.2, 0.2], y ∈ [−0.6, −0.3], z ∈ [0.0, 0.08]). `task_completed` uses `object_in_box()` — the same thresholds in events.py, rewards.py, and terminations.py.

**Data collection with planning policy:**  
`planning_policy.py` (cuRobo MotionGen) plans trajectories per phase. The env’s IK override is disabled (`enable_ik_override = False`); the planning policy controls arm and gripper. When the transport trajectory (phase 2) finishes, the policy opens the gripper to release without waiting for phase 3.

## Data collection

From the repo root:

```bash
# Checkpoint policy (e.g. IK relative)
python scripts/data_collection/collect_vla_data.py \
  --task PickPlace-Conveyor-Franka-DataCollection-v0 \
  --policy checkpoint \
  --checkpoint logs/skrl/logs/pick_place_conveyor/.../checkpoints/best_agent.pt \
  --control ik_rel \
  --num_episodes 200
```

- **`--control`**: Must match the policy (`joint_pos`, `ik_abs`, `ik_rel`). Sets action and state format.
- **`--fps`**: Robot control frequency and dataset FPS (Hz). Default: task config (25 Hz).
- **`--policy planning`**: Use cuRobo planning for all phases (no checkpoint).

Output: HDF5 under `scripts/data_collection/collected_data/` (or `--output`).

## Evaluation

Policy served by a remote server (see `scripts/evaluation/POLICY_SERVER.md`):

```bash
python scripts/evaluation/eval.py \
  --task PickPlace-Conveyor-Franka-DataCollection-v0 \
  --server_url http://localhost:8000 \
  --control joint_pos \
  --inference_mode async --infer_freq 10 \
  --num_episodes 50 --output results.json
```

- **`--control`**: Must match the policy (use `--state_format auto` so state follows control).
- **`--infer_freq`**: Inference frequency in Hz (e.g. 10 = one chunk every 100 ms); internally converted to physics sub-steps (see main README Time model).
- **`--ctrl_freq`**: Override robot control frequency (Hz).
