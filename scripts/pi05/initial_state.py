"""Fingerprint physical initialization and task randomization, never prior rewards/dones."""
import hashlib
import json

TASK_RANDOMIZATION = (
    'task_phase','launch_delay','launch_speed','launch_pitch','launch_yaw','launch_timer',
    'conveyor_random_velocity','box_pos_tensor','box_target_pose','box_target_position',
    'ball_lane_y','gate_delay','gate_timer','ramp_exit_pos',
    'popup_durations','popup_mole_ids','popup_start_times','mole_positions_local','mole_heights',
    'disc_angle','disc_angular_velocity','disc_center_local','hole_angle_offset',
)


def initial_state(env):
    robot=env.scene['robot']
    state={'joint_pos':robot.data.joint_pos.cpu().tolist(),
        'joint_vel':robot.data.joint_vel.cpu().tolist(),
        'robot_root_state':robot.data.root_state_w.cpu().tolist(),
        'objects':{name:obj.data.root_state_w.cpu().tolist() for name,obj in env.scene.rigid_objects.items()},
        'task_randomization':{name:getattr(env,name).cpu().tolist()
                              for name in TASK_RANDOMIZATION if hasattr(env,name)}}
    return state,hashlib.sha256(json.dumps(state,sort_keys=True,allow_nan=False).encode()).hexdigest()
