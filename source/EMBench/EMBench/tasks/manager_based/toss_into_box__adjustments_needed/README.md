# Toss into box (Franka)

Grasp an object on the table, swing through a scripted throw motion, release the gripper so the object flies ballistically, and land it inside a target box. Supports joint position control and IK (absolute/relative) control.

Implementation lives under `toss_into_box__adjustments_needed/` (historical folder name; Gym IDs use `TossIntoBox-Franka-*`).

## Registered tasks

| Task | Description |
|------|-------------|
| `TossIntoBox-Franka-v0` | Joint position control (7-DOF + gripper) |
| `TossIntoBox-Franka-Play-v0` | Same, play/eval variant (fewer envs, no obs noise) |
| `TossIntoBox-Franka-IK-Abs-v0` | IK absolute pose control |
| `TossIntoBox-Franka-IK-Rel-v0` | IK relative pose control |
| `TossIntoBox-Franka-DataCollection-v0` | Same task with fixed + wrist cameras for VLA data collection |

## Task phases and success

Phase machine (`task_phase` in `mdp/events.py`):

| Phase | Name | Description |
|-------|------|-------------|
| 0 | Approach | Move end-effector toward the object |
| 1 | Grasp & lift | Close gripper and lift to a safe height |
| 2 | Swing | Execute predefined throw trajectory (gripper closed) |
| 3 | Ballistic | Gripper opens; object in flight / landing |
| 4 | Done | Object inside target box (success) |

**Success:** `task_phase == 4`. Object-in-box uses env-local bounds around `box_target_position` (randomised on reset within a small XY jitter); see `object_in_box()` in `mdp/terminations.py`.

**Collision:** Startup event `fix_box_collision` applies convex decomposition to box meshes so the opening stays open (same pattern as pick-place conveyor).

## Data collection

From the repo root:

```bash
python scripts/data_collection/collect_vla_data.py \
  --task TossIntoBox-Franka-DataCollection-v0 \
  --policy checkpoint \
  --control joint_pos \
  --num_episodes 200
```

- **`--control`**: Must match the policy (`joint_pos`, `ik_abs`, `ik_rel`).
- **`--fps`**: Robot control frequency and dataset FPS (Hz). Default follows task config.

## Evaluation

There is **no** entry in `scripts/evaluation/task_profiles.py` yet for this task; pass an explicit `--task` and align `--control` / observations with your policy.

```bash
python scripts/evaluation/eval.py \
  --task TossIntoBox-Franka-DataCollection-v0 \
  --server_url http://localhost:8000 \
  --control joint_pos \
  --inference_mode async --infer_freq 10 \
  --num_episodes 50 --output results.json
```
