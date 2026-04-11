"""cuRobo-based planning policy for data collection.

Plans complete trajectories for each task phase using cuRobo MotionGen,
then replays them step-by-step.  Phase 0 uses intercept prediction so
the arm arrives at the grasp position at the same time as the moving
object on the conveyor.

Supports three control modes (``--control``):

- **joint_pos** : cuRobo joint trajectory sent directly to
  ``JointPositionAction``.
- **ik_abs** : FK of each trajectory step → absolute Cartesian pose
  sent to ``DiffIKAction(use_relative_mode=False)``.
- **ik_rel** : FK of target vs. current EE pose → delta sent to
  ``DiffIKAction(use_relative_mode=True)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from curobo.cuda_robot_model.cuda_robot_model import CudaRobotModel
from curobo.types.base import TensorDeviceType
from curobo.types.math import Pose
from curobo.types.robot import JointState, RobotConfig
from curobo.util_file import get_robot_configs_path, join_path, load_yaml
from curobo.wrap.reacher.motion_gen import MotionGen, MotionGenConfig, MotionGenPlanConfig

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.utils.math import subtract_frame_transforms


# ------------------------------------------------------------------ #
#  Helpers
# ------------------------------------------------------------------ #


def _grasp_quat_aligned(obj_quat_wxyz: torch.Tensor, device) -> torch.Tensor:
    """Compute a top-down grasp quaternion (w,x,y,z) aligned with the object's yaw.

    Extracts the object's yaw, snaps it to the nearest 90-degree multiple
    (cube symmetry), then composes: Rz(yaw) * Rx(pi) = hand-down + aligned.
    """
    w, x, y, z = obj_quat_wxyz[0], obj_quat_wxyz[1], obj_quat_wxyz[2], obj_quat_wxyz[3]
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    yaw = torch.round(yaw / (math.pi / 2)) * (math.pi / 2)
    # q_z = Rz(yaw) = (cos(yaw/2), 0, 0, sin(yaw/2))
    # q_down = Rx(pi) = (0, 1, 0, 0)
    # Hamilton product q_z * q_down:
    #   w = cz*0 - 0*1 - 0*0 - sz*0 = 0
    #   x = cz*1 + 0*0 + 0*0 - sz*0 = cz
    #   y = cz*0 - 0*0 + 0*0 + sz*1 = sz
    #   z = cz*0 + 0*0 - 0*1 + sz*0 = 0
    cz = torch.cos(yaw / 2)
    sz = torch.sin(yaw / 2)
    return torch.tensor([0.0, cz.item(), sz.item(), 0.0], device=device, dtype=torch.float32)


def _axis_angle_between(q_from: torch.Tensor, q_to: torch.Tensor) -> torch.Tensor:
    """Compute axis-angle delta from q_from to q_to (both w,x,y,z).

    Returns (3,) axis-angle vector.
    """
    w0, x0, y0, z0 = q_from[0], q_from[1], q_from[2], q_from[3]
    q_from_inv = torch.tensor([w0, -x0, -y0, -z0], device=q_from.device)

    w1, x1, y1, z1 = q_to[0], q_to[1], q_to[2], q_to[3]
    wi, xi, yi, zi = q_from_inv[0], q_from_inv[1], q_from_inv[2], q_from_inv[3]
    dw = wi * w1 - xi * x1 - yi * y1 - zi * z1
    dx = wi * x1 + xi * w1 + yi * z1 - zi * y1
    dy = wi * y1 - xi * z1 + yi * w1 + zi * x1
    dz = wi * z1 + xi * y1 - yi * x1 + zi * w1

    if dw < 0:
        dw, dx, dy, dz = -dw, -dx, -dy, -dz

    angle = 2.0 * torch.acos(torch.clamp(dw, -1.0, 1.0))
    axis = torch.stack([dx, dy, dz])
    norm = torch.norm(axis)
    if norm < 1e-8:
        return torch.zeros(3, device=q_from.device)
    return axis / norm * angle


# ------------------------------------------------------------------ #
#  Per-env trajectory state
# ------------------------------------------------------------------ #


@dataclass
class _EnvState:
    """Mutable per-environment trajectory replay state."""

    joint_traj: torch.Tensor | None = None  # (T, n_joints)
    cart_traj_pos: torch.Tensor | None = None  # (T, 3)  — FK positions
    cart_traj_quat: torch.Tensor | None = None  # (T, 4)  — FK quaternions (w,x,y,z)
    step_idx: int = 0
    last_phase: int = -1
    gripper_open: bool = True
    plan_failed: bool = False
    close_gripper_at: int = -1  # traj step index to start closing gripper (phase 0)
    settle_counter: int = -1  # counts down while waiting for object to settle
    release_wait_counter: int = -1  # countdown before opening gripper above box (-1 = not started)
    # Phase 0 dynamic wait
    waiting_to_start: bool = False  # True = holding at start, checking each step
    intercept_y: float = 0.0  # planned intercept Y
    t_arm: float = 0.0  # arm trajectory execution time (seconds)
    v_y: float = -0.3  # object Y velocity


# ------------------------------------------------------------------ #
#  CuRoboPlanningPolicy
# ------------------------------------------------------------------ #


class CuRoboPlanningPolicy:
    """Full-phase trajectory planner using cuRobo MotionGen.

    Parameters
    ----------
    env : ManagerBasedRLEnv
        The unwrapped Isaac Lab environment.
    ctrl_dt : float
        Duration of one control step (seconds).
    control_mode : str
        One of ``"joint_pos"``, ``"ik_abs"``, ``"ik_rel"``.
    """

    GRASP_QUAT = [0.0, 1.0, 0.0, 0.0]  # hand pointing down (w,x,y,z)
    GRASP_ZONE_Y = (-0.20, 0.15)
    Y_INTERCEPT_DEFAULT = 0.0
    GRASP_X_OFFSET = -0.08  # added to object x when planning grasp target (meters)
    HAND_TO_FINGER_Z = 0.107  # panda_hand → TCP offset along hand z-axis
    TRANSPORT_X_OFFSET = -0.2  # added to box target x (meters)
    TRANSPORT_Y_OFFSET = 0.3  # added to box target y (meters), increase to move further forward
    OBJECT_ON_CONVEYOR_Z = 0.02  # object settled z on conveyor surface
    GRASP_Z = OBJECT_ON_CONVEYOR_Z + HAND_TO_FINGER_Z  # panda_hand target z for grasp
    LIFT_HEIGHT = 0.45 + HAND_TO_FINGER_Z  # panda_hand z so object clears lift_height=0.35
    MAX_PLAN_ITERS = 6
    GRIPPER_PRECLOSE_STEPS = 0  # close gripper N traj steps before arm reaches intercept
    SETTLE_STEPS = 10  # wait for object to fall onto conveyor before planning
    RELEASE_WAIT_STEPS = 5  # wait N control steps above box before opening gripper (reduce inertia fly-out)
    ARRIVAL_LEAD_STEPS = -2  # start trajectory N ctrl_dt earlier to compensate PD tracking lag
    JOINT_NAMES = [
        "panda_joint1",
        "panda_joint2",
        "panda_joint3",
        "panda_joint4",
        "panda_joint5",
        "panda_joint6",
        "panda_joint7",
    ]

    def __init__(
        self,
        env: ManagerBasedRLEnv,
        ctrl_dt: float,
        control_mode: str = "joint_pos",
        speed_scale: float = 1.0,
        active_phases: set[int] | None = None,
    ):
        self.env = env
        self.ctrl_dt = ctrl_dt
        self.control_mode = control_mode
        self.speed_scale = max(0.25, min(4.0, speed_scale))  # clamp for safety
        self.active_phases = active_phases  # None = all phases; set = only these phases
        self.device = env.device
        self.num_envs = env.num_envs

        robot = env.scene["robot"]
        self.arm_joint_ids = robot.find_joints(["panda_joint.*"])[0]
        self.n_arm = len(self.arm_joint_ids)
        self.default_joint_pos = robot.data.default_joint_pos[0, self.arm_joint_ids].clone()

        # joint_pos: 7 arm + 1 gripper = 8
        # ik_abs:   7 (pos+quat) + 1 gripper = 8
        # ik_rel:   6 (delta pos + axis-angle) + 1 gripper = 7
        self._action_dim = 7 if control_mode == "ik_rel" else 8
        self._init_curobo()

        self.states: list[_EnvState] = [_EnvState() for _ in range(self.num_envs)]

    # ------------------------------------------------------------------ #
    #  cuRobo setup
    # ------------------------------------------------------------------ #

    def _init_curobo(self) -> None:
        tensor_args = TensorDeviceType(device=torch.device(self.device))

        world_config = {
            "cuboid": {
                "ground": {
                    "dims": [4.0, 4.0, 0.02],
                    "pose": [0.0, 0.0, -0.01, 1, 0, 0, 0],
                },
            },
        }

        # Always interpolate at ctrl_dt for max resolution; subsample later by speed_scale
        mg_config = MotionGenConfig.load_from_robot_config(
            "franka.yml",
            world_config,
            tensor_args=tensor_args,
            interpolation_dt=self.ctrl_dt,
        )
        self.motion_gen = MotionGen(mg_config)
        self.motion_gen.warmup()

        robot_cfg_dict = load_yaml(
            join_path(get_robot_configs_path(), "franka.yml")
        )["robot_cfg"]
        robot_cfg = RobotConfig.from_dict(robot_cfg_dict, tensor_args)
        self.kin_model = CudaRobotModel(robot_cfg.kinematics)

        print("[PlanningPolicy] cuRobo MotionGen initialised  "
              f"(interpolation_dt={self.ctrl_dt:.4f}s, speed_scale={self.speed_scale:.2f})")

    # ------------------------------------------------------------------ #
    #  FK helper
    # ------------------------------------------------------------------ #

    def _fk(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward kinematics via cuRobo.  q: (n_joints,) -> (pos(3), quat(4 wxyz))."""
        q_batch = q.unsqueeze(0).to(dtype=torch.float32)
        state = self.kin_model.get_state(q_batch)
        return state.ee_position[0], state.ee_quaternion[0]

    def _fk_batch(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """FK for (T, n_joints) -> (T, 3), (T, 4)."""
        state = self.kin_model.get_state(q.to(dtype=torch.float32))
        return state.ee_position, state.ee_quaternion

    def _subsample_traj(self, traj: torch.Tensor) -> torch.Tensor:
        """Subsample trajectory by speed_scale, always keeping the last point.

        With speed_scale=2, takes every 2nd point → half the steps,
        each step's joint delta is ~2x larger → arm moves ~2x faster.
        """
        if self.speed_scale <= 1.0:
            return traj
        stride = max(1, int(self.speed_scale))
        indices = list(range(0, len(traj), stride))
        if indices[-1] != len(traj) - 1:
            indices.append(len(traj) - 1)
        return traj[indices]

    # ------------------------------------------------------------------ #
    #  Planning helpers
    # ------------------------------------------------------------------ #

    def _current_joints(self, eid: int) -> torch.Tensor:
        robot = self.env.scene["robot"]
        return robot.data.joint_pos[eid, self.arm_joint_ids].clone()

    def _obj_pos_base(self, eid: int) -> torch.Tensor:
        """Object position in robot base frame."""
        robot = self.env.scene["robot"]
        obj = self.env.scene["object"]
        r_pos = robot.data.root_pos_w[eid: eid + 1]
        r_quat = robot.data.root_quat_w[eid: eid + 1]
        o_pos = obj.data.root_pos_w[eid: eid + 1, :3]
        p_b, _ = subtract_frame_transforms(r_pos, r_quat, o_pos)
        return p_b[0]

    def _obj_quat_base(self, eid: int) -> torch.Tensor:
        """Object orientation (w,x,y,z) in robot base frame."""
        robot = self.env.scene["robot"]
        obj = self.env.scene["object"]
        r_pos = robot.data.root_pos_w[eid: eid + 1]
        r_quat = robot.data.root_quat_w[eid: eid + 1]
        o_pos = obj.data.root_pos_w[eid: eid + 1, :3]
        o_quat = obj.data.root_quat_w[eid: eid + 1]
        _, q_b = subtract_frame_transforms(r_pos, r_quat, o_pos, o_quat)
        return q_b[0]

    def _ee_pose_base(self, eid: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Current EE pose in robot base frame (pos(3), quat(4 wxyz))."""
        robot = self.env.scene["robot"]
        ee = self.env.scene["ee_frame"]
        r_pos = robot.data.root_pos_w[eid: eid + 1]
        r_quat = robot.data.root_quat_w[eid: eid + 1]
        e_pos = ee.data.target_pos_w[eid: eid + 1, 0, :]
        e_quat = ee.data.target_quat_w[eid: eid + 1, 0, :]
        p_b, q_b = subtract_frame_transforms(r_pos, r_quat, e_pos, e_quat)
        return p_b[0], q_b[0]

    def _plan_to_pose(
        self, eid: int, target_pos: torch.Tensor, target_quat: torch.Tensor,
    ) -> torch.Tensor | None:
        """Plan trajectory from current joints to a Cartesian target.

        Returns joint trajectory (T, 7) or None on failure.
        """
        q_cur = self._current_joints(eid)
        start = JointState.from_position(
            q_cur.unsqueeze(0).to(dtype=torch.float32),
            joint_names=self.JOINT_NAMES,
        )
        goal = Pose(
            target_pos.unsqueeze(0).to(dtype=torch.float32),
            target_quat.unsqueeze(0).to(dtype=torch.float32),
        )
        result = self.motion_gen.plan_single(
            start, goal, MotionGenPlanConfig(max_attempts=10)
        )
        if not result.success.item():
            print(f"    [cuRobo] plan_single FAILED to "
                  f"pos=({target_pos[0]:.3f},{target_pos[1]:.3f},{target_pos[2]:.3f}), "
                  f"status={result.status}")
            return None
        traj = result.get_interpolated_plan()
        return self._subsample_traj(traj.position)  # (T', 7)

    def _plan_to_joints(
        self, eid: int, target_q: torch.Tensor,
    ) -> torch.Tensor | None:
        """Plan trajectory to a joint configuration.  Returns (T,7) or None."""
        q_cur = self._current_joints(eid)
        start = JointState.from_position(
            q_cur.unsqueeze(0).to(dtype=torch.float32),
            joint_names=self.JOINT_NAMES,
        )
        goal = JointState.from_position(
            target_q.unsqueeze(0).to(dtype=torch.float32),
            joint_names=self.JOINT_NAMES,
        )
        result = self.motion_gen.plan_single_js(
            start, goal, MotionGenPlanConfig(max_attempts=10)
        )
        if not result.success.item():
            print(f"    [cuRobo] plan_single_js FAILED, status={result.status}")
            return None
        traj = result.get_interpolated_plan()
        return self._subsample_traj(traj.position)

    def _precompute_fk(self, st: _EnvState) -> None:
        """Fill Cartesian trajectory caches from joint trajectory (ik_abs/ik_rel)."""
        if st.joint_traj is None:
            return
        if self.control_mode == "joint_pos":
            return
        pos, quat = self._fk_batch(st.joint_traj)
        st.cart_traj_pos = pos
        st.cart_traj_quat = quat

    # ------------------------------------------------------------------ #
    #  Phase planners
    # ------------------------------------------------------------------ #

    def _plan_approach(self, eid: int) -> None:
        """Phase 0: plan intercept trajectory so arm & object arrive together.

        Instead of pre-computing wait_steps, we store the trajectory and
        timing parameters.  Each control step, ``compute_action`` reads the
        object's **live** position to decide whether to keep waiting or
        start executing — this eliminates accumulated timing drift.
        """
        st = self.states[eid]
        obj_pos = self._obj_pos_base(eid)
        v_y = self.env.conveyor_random_velocity[eid, 1].item()
        if abs(v_y) < 1e-4:
            v_y = -0.3

        y_min, y_max = self.GRASP_ZONE_Y
        y_intercept = self.Y_INTERCEPT_DEFAULT

        obj_quat = self._obj_quat_base(eid)
        grasp_quat = _grasp_quat_aligned(obj_quat, self.device)
        best_traj = None
        best_y = y_intercept

        # Debug
        obj_w = self.env.scene["object"].data.root_pos_w[eid, :3]
        robot_w = self.env.scene["robot"].data.root_pos_w[eid, :3]
        print(f"  [Plan] env {eid} phase 0:\n"
              f"    obj_base=({obj_pos[0]:.3f}, {obj_pos[1]:.3f}, {obj_pos[2]:.3f})\n"
              f"    obj_world=({obj_w[0]:.3f}, {obj_w[1]:.3f}, {obj_w[2]:.3f})\n"
              f"    robot_world=({robot_w[0]:.3f}, {robot_w[1]:.3f}, {robot_w[2]:.3f})\n"
              f"    v_y={v_y:.3f}, grasp_z={self.GRASP_Z:.3f}\n"
              f"    grasp_quat=({grasp_quat[0]:.3f}, {grasp_quat[1]:.3f}, {grasp_quat[2]:.3f}, {grasp_quat[3]:.3f})")

        for _attempt in range(self.MAX_PLAN_ITERS):
            y_intercept = max(y_min, min(y_max, y_intercept))
            grasp_x = obj_pos[0].item() + self.GRASP_X_OFFSET
            grasp_pos = torch.tensor(
                [grasp_x, y_intercept, self.GRASP_Z], device=self.device,
            )
            traj = self._plan_to_pose(eid, grasp_pos, grasp_quat)
            if traj is None:
                y_intercept += 0.03
                continue

            t_arm = len(traj) * self.ctrl_dt
            t_obj = (obj_pos[1].item() - y_intercept) / abs(v_y)

            if t_obj < 0:
                y_intercept -= 0.05
                continue

            if t_arm <= t_obj:
                best_traj = traj
                best_y = y_intercept
                break

            # Arm is slower — predict where object will be when arm arrives
            y_new = obj_pos[1].item() + v_y * t_arm
            if y_min <= y_new <= y_max:
                y_intercept = y_new
            else:
                y_intercept += 0.04

        if best_traj is None:
            grasp_x = obj_pos[0].item() + self.GRASP_X_OFFSET
            grasp_pos = torch.tensor(
                [grasp_x, y_intercept, self.GRASP_Z], device=self.device,
            )
            traj = self._plan_to_pose(eid, grasp_pos, grasp_quat)
            if traj is not None:
                best_traj = traj
                best_y = y_intercept

        if best_traj is None:
            print(f"  [WARN] env {eid}: approach planning failed, using fallback")
            st.plan_failed = True
            return

        st.joint_traj = best_traj
        st.step_idx = 0
        st.gripper_open = True
        st.close_gripper_at = max(0, len(best_traj) - self.GRIPPER_PRECLOSE_STEPS)
        st.waiting_to_start = True
        st.intercept_y = best_y
        st.t_arm = len(best_traj) * self.ctrl_dt
        st.v_y = v_y
        self._precompute_fk(st)
        print(
            f"  [Plan] env {eid} phase 0: traj={len(best_traj)} steps ({st.t_arm:.2f}s), "
            f"intercept_y={best_y:.3f}, dynamic wait enabled"
        )

    def _plan_lift(self, eid: int) -> None:
        """Phase 1: lift the grasped object straight up."""
        st = self.states[eid]
        ee_pos, _ = self._ee_pose_base(eid)
        lift_pos = torch.tensor(
            [ee_pos[0].item(), ee_pos[1].item(), self.LIFT_HEIGHT],
            device=self.device,
        )
        lift_quat = torch.tensor(self.GRASP_QUAT, device=self.device)
        traj = self._plan_to_pose(eid, lift_pos, lift_quat)
        if traj is None:
            print(f"  [WARN] env {eid}: lift planning failed")
            st.plan_failed = True
            return
        st.joint_traj = traj
        st.step_idx = 0
        st.gripper_open = False
        self._precompute_fk(st)

    def _plan_transport(self, eid: int) -> None:
        """Phase 2: transport object to box target pose."""
        st = self.states[eid]
        box_pose = self.env.box_target_pose[0]
        # box_target_pose is for ee_frame (fingertip); convert to panda_hand
        target_pos = box_pose[:3].clone()
        target_pos[0] += self.TRANSPORT_X_OFFSET
        target_pos[1] += self.TRANSPORT_Y_OFFSET
        target_pos[2] += self.HAND_TO_FINGER_Z
        target_quat = box_pose[3:7]
        traj = self._plan_to_pose(eid, target_pos, target_quat)
        if traj is None:
            print(f"  [WARN] env {eid}: transport planning failed")
            st.plan_failed = True
            return
        st.joint_traj = traj
        st.step_idx = 0
        st.gripper_open = False
        self._precompute_fk(st)

    def _plan_return_home(self, eid: int) -> None:
        """Phase 4: return arm to default joint position."""
        st = self.states[eid]
        traj = self._plan_to_joints(eid, self.default_joint_pos)
        if traj is None:
            print(f"  [WARN] env {eid}: return-home planning failed")
            st.plan_failed = True
            return
        st.joint_traj = traj
        st.step_idx = 0
        st.gripper_open = True
        self._precompute_fk(st)

    # ------------------------------------------------------------------ #
    #  Action formatting
    # ------------------------------------------------------------------ #

    def _format_action_joint(
        self, q_target: torch.Tensor, eid: int
    ) -> torch.Tensor:
        """joint_pos (relative): env_action = (target - current) / scale."""
        current = self._current_joints(eid)
        return (q_target - current) / 0.1  # scale=0.1 from RelativeJointPositionActionCfg

    def _format_action_ik_abs(
        self, pos: torch.Tensor, quat: torch.Tensor, _eid: int
    ) -> torch.Tensor:
        """ik_abs: (x,y,z, qw,qx,qy,qz) — 7D absolute EE pose."""
        return torch.cat([pos, quat])

    def _format_action_ik_rel(
        self, pos_target: torch.Tensor, quat_target: torch.Tensor, eid: int,
    ) -> torch.Tensor:
        """ik_rel: delta from current EE pose."""
        ee_pos, ee_quat = self._ee_pose_base(eid)
        d_pos = pos_target - ee_pos
        d_rot = _axis_angle_between(ee_quat, quat_target)
        return torch.cat([d_pos, d_rot])

    def _hold_action(self, eid: int) -> torch.Tensor:
        """Action that keeps the arm at its current position."""
        if self.control_mode == "joint_pos":
            # Relative control: zero action = stay at current position
            return torch.zeros(7, device=self.device)
        if self.control_mode == "ik_abs":
            pos, quat = self._ee_pose_base(eid)
            return self._format_action_ik_abs(pos, quat, eid)
        # ik_rel: zero delta
        return torch.zeros(6, device=self.device)

    # ------------------------------------------------------------------ #
    #  Main entry point
    # ------------------------------------------------------------------ #

    def compute_action(self) -> torch.Tensor:
        """Compute actions for all envs based on current task phase."""
        arm_dim = self._action_dim - 1  # 7 for joint_pos/ik_abs, 6 for ik_rel
        actions = torch.zeros(self.num_envs, self._action_dim, device=self.device)

        for eid in range(self.num_envs):
            phase = int(self.env.task_phase[eid].item())
            st = self.states[eid]

            # Skip phases not in active_phases (if set)
            phase_active = (self.active_phases is None or phase in self.active_phases)

            if phase != st.last_phase:
                st.joint_traj = None
                st.cart_traj_pos = None
                st.cart_traj_quat = None
                st.step_idx = 0
                st.plan_failed = False
                st.settle_counter = -1
                st.release_wait_counter = -1
                st.waiting_to_start = False
                st.last_phase = phase

                if not phase_active:
                    continue  # track phase but don't plan

                if phase == 0:
                    st.settle_counter = self.SETTLE_STEPS
                elif phase == 1:
                    self._plan_lift(eid)
                elif phase == 2:
                    self._plan_transport(eid)
                elif phase == 3:
                    st.gripper_open = True
                elif phase == 4:
                    self._plan_return_home(eid)

            if not phase_active:
                continue  # leave action as zeros; caller will use RL action

            # Phase 0 settle: count down, then plan with settled object position
            if phase == 0 and st.settle_counter > 0:
                st.settle_counter -= 1
                arm_action = self._hold_action(eid)
                gripper = 1.0
                actions[eid, :arm_dim] = arm_action
                actions[eid, arm_dim] = gripper
                continue
            if phase == 0 and st.settle_counter == 0:
                st.settle_counter = -1
                self._plan_approach(eid)

            # Phase 0 dynamic wait: check live object position each step
            if phase == 0 and st.waiting_to_start and st.joint_traj is not None:
                obj_pos_now = self._obj_pos_base(eid)
                obj_y_now = obj_pos_now[1].item()
                t_obj_now = (obj_y_now - st.intercept_y) / abs(st.v_y)
                # Start early by ARRIVAL_LEAD_STEPS to compensate PD tracking lag
                t_arm_with_lead = st.t_arm + self.ARRIVAL_LEAD_STEPS * self.ctrl_dt
                if t_obj_now <= t_arm_with_lead:
                    st.waiting_to_start = False
                    print(f"  [GO] env {eid}: t_obj_now={t_obj_now:.3f}s, t_arm={st.t_arm:.3f}s, "
                          f"obj_y_now={obj_y_now:.3f}, intercept_y={st.intercept_y:.3f}")
                else:
                    arm_action = self._hold_action(eid)
                    gripper = 1.0
                    actions[eid, :arm_dim] = arm_action
                    actions[eid, arm_dim] = gripper
                    continue

            if phase == 3:
                arm_action = self._hold_action(eid)
                if st.release_wait_counter == -1:
                    st.release_wait_counter = self.RELEASE_WAIT_STEPS
                if st.release_wait_counter > 0:
                    gripper = -1.0
                    st.release_wait_counter -= 1
                else:
                    gripper = 1.0
            elif st.plan_failed or st.joint_traj is None:
                arm_action = self._hold_action(eid)
                gripper = 1.0 if st.gripper_open else -1.0
            elif st.step_idx < len(st.joint_traj):
                idx = st.step_idx
                if self.control_mode == "joint_pos":
                    arm_action = self._format_action_joint(
                        st.joint_traj[idx], eid,
                    )
                elif self.control_mode == "ik_abs":
                    arm_action = self._format_action_ik_abs(
                        st.cart_traj_pos[idx], st.cart_traj_quat[idx], eid,
                    )
                else:
                    arm_action = self._format_action_ik_rel(
                        st.cart_traj_pos[idx], st.cart_traj_quat[idx], eid,
                    )
                # Phase 0: pre-close gripper near end of approach trajectory
                if phase == 0 and st.close_gripper_at >= 0 and idx >= st.close_gripper_at:
                    gripper = -1.0
                else:
                    gripper = 1.0 if st.gripper_open else -1.0
                st.step_idx += 1
            else:
                arm_action = self._hold_action(eid)
                # Phase 0 holding at intercept: keep gripper closed
                if phase == 0:
                    gripper = -1.0
                elif phase == 2:
                    # Transport trajectory finished → arm at box → wait then open gripper
                    if st.release_wait_counter == -1:
                        st.release_wait_counter = self.RELEASE_WAIT_STEPS
                    if st.release_wait_counter > 0:
                        gripper = -1.0
                        st.release_wait_counter -= 1
                    else:
                        gripper = 1.0
                else:
                    gripper = 1.0 if st.gripper_open else -1.0

            actions[eid, :arm_dim] = arm_action
            actions[eid, arm_dim] = gripper

        return actions

    def reset_env(self, eid: int) -> None:
        """Reset per-env state (called when env resets)."""
        self.states[eid] = _EnvState()
