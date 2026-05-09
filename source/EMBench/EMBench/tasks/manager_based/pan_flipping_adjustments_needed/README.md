# Pan flipping (Franka)

Flip a rigid object resting on a pan rigidly coupled to the end-effector: toss it into the air, achieve sufficient rotation, then **re-catch** it on the pan in a stable pose. Supports joint position control and IK (absolute/relative) control.

Implementation lives under `pan_flipping_adjustments_needed/` (historical folder name; Gym IDs use `PanFlipping-Franka-*`).

## Registered tasks

| Task | Description |
|------|-------------|
| `PanFlipping-Franka-v0` | Joint position control (7-DOF + gripper) |
| `PanFlipping-Franka-Play-v0` | Same, play/eval variant (fewer envs, no obs noise) |
| `PanFlipping-Franka-IK-Abs-v0` | IK absolute pose control |
| `PanFlipping-Franka-IK-Rel-v0` | IK relative pose control |
| `PanFlipping-Franka-DataCollection-v0` | Same task with fixed + wrist cameras for VLA data collection |

## Task phases and success

Phase machine (`mdp/events.py`):

| Phase | Name | Description |
|-------|------|-------------|
| 0 | Settle | Object placed on pan; waits until settled |
| 1 | Preload | Short preload before toss (transition timing may be policy-driven) |
| 2 | Toss | Arm motion intended to launch the object |
| 3 | Ballistic / wait | Lift-off detected; flip angle tracked vs initial orientation |
| 4 | Done | Object back on pan with flip angle in `[~140°, ~220°]` and stable for enough steps |

**Success:** `task_phase == 4`. After lift-off, `check_recatch` requires the object to return to the pan region, angular change between initial and current “up” vector within configured bounds, and velocity damping over `stabilize_steps`. Constants are in `check_recatch()` / `check_phase_transitions()` in `mdp/events.py`.

## Data collection

From the repo root:

```bash
python scripts/data_collection/collect_vla_data.py \
  --task PanFlipping-Franka-DataCollection-v0 \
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
  --task PanFlipping-Franka-DataCollection-v0 \
  --server_url http://localhost:8000 \
  --control joint_pos \
  --inference_mode async --infer_freq 10 \
  --num_episodes 50 --output results.json
```
