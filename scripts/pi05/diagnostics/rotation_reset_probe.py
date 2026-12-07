"""Native reset regression probe. Diagnostic data only, never a policy score.

Runs against the checked-out native source without monkeypatching its behavior.
The event wrapper records evidence; it does not refresh FK or sensor buffers.
"""
import argparse
import faulthandler
faulthandler.enable(all_threads=True)
import hashlib
import json
import os
from pathlib import Path
import pickle
import random
import sys
import traceback

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--num_envs', type=int, choices=(1, 2), default=1)
parser.add_argument('--expected-protocol', required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args, fast_shutdown=False).app

import gymnasium as gym
import numpy as np
import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab_tasks.utils import parse_env_cfg
import reflexbench.tasks  # noqa: F401

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts/pi05'))
from eval_protocol import identity
from initial_state import initial_state

args.output.parent.mkdir(parents=True, exist_ok=True)
progress = args.output.with_name('progress.jsonl')
report = {'schema': 1, 'diagnostic_only': True, 'num_envs': args.num_envs,
          'job_id': os.environ.get('SLURM_JOB_ID'), 'cases': [], 'event_calls': [], 'checks': {},
          'probe_sha256': {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                           for name in ('rotation_reset_probe.py', 'rotation_reset_probe.sbatch')},
          'configuration': {'task': 'RotatingPegInsertion-Franka-DataCollection-v0', 'control_hz': 25,
                            'render_interval': 1, 'fast_shutdown': False, 'enable_cameras': args.enable_cameras}}
env = None
capture_enabled = False


def mark(name):
    with progress.open('a', buffering=1) as stream:
        stream.write(json.dumps({'event': name}) + '\n')


def fingerprint(value):
    return hashlib.sha256(pickle.dumps(value)).hexdigest()


def invariant(menv):
    return {'sim_time': float(menv.sim.current_time),
            'sim_time_step_index': int(menv.sim.current_time_step_index),
            'sim_step_counter': int(menv._sim_step_counter),
            'common_step_counter': int(menv.common_step_counter),
            'episode_length': menv.episode_length_buf.cpu().tolist(),
            'python_rng': fingerprint(random.getstate()),
            'numpy_rng': fingerprint(np.random.get_state()),
            'torch_rng': hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest(),
            'cuda_rng': hashlib.sha256(torch.cuda.get_rng_state(menv.device).cpu().numpy().tobytes()).hexdigest()}


def selected_state(state, index):
    return {k: selected_state(v, index) if isinstance(v, dict) else v[index] for k, v in state.items()}


def case(name, history=None, *, automatic=False, partial=False):
    menv = env.unwrapped
    robot, frame = menv.scene['robot'], menv.scene['ee_frame']
    ids = torch.tensor([1] if partial else list(range(args.num_envs)), device=menv.device)
    if history is not None:
        q = robot.data.default_joint_pos[ids].clone()
        q[:, 0] += .25 if history == 'A' else -.25
        q[:, 1] += .10 if history == 'A' else -.10
        robot.write_joint_state_to_sim(q, torch.zeros_like(q), env_ids=ids)
        robot.set_joint_position_target(q, env_ids=ids)
        robot.set_joint_velocity_target(torch.zeros_like(q), env_ids=ids)
        menv.scene.write_data_to_sim()
        menv.sim.forward()
        frame.reset(ids)
        history_ee = frame.data.target_pos_w.cpu().tolist()
    else:
        history_ee = None
    before_state, _ = initial_state(menv)
    before_counter = invariant(menv)
    start = len(report['event_calls'])
    mark('before_' + name)
    if automatic:
        menv.seed(20001)
        menv.episode_length_buf[:] = menv.max_episode_length - 1
        action = torch.zeros(env.action_space.shape, device=menv.device)
        action[:, -1] = -1
        _, _, _, trunc, _ = env.step(action)
        assert bool(trunc.all()), 'Test did not reach actual automatic reset'
    elif partial:
        menv.seed(10001)
        menv._reset_idx(ids)
        menv.scene.write_data_to_sim()
        menv.sim.forward()
    else:
        env.reset(seed=10000 if name == 'first_reset' else 10001)
    state, state_sha = initial_state(menv)
    # Observe fresh FK only after freezing the tested state; never move the peg.
    frame.reset(ids)
    ee = frame.data.target_pos_w[:, 0, :].clone()
    expected = ee.clone(); expected[:, 2] -= .045
    peg = menv.scene['peg'].data.root_pos_w
    calls = report['event_calls'][start:]
    item = {'name': name, 'history': history, 'history_ee': history_ee,
            'state': state, 'state_sha256': state_sha, 'ee_after_reset': ee.cpu().tolist(),
            'peg_expected': expected.cpu().tolist(), 'peg_matches_current_ee': bool(torch.equal(peg[ids], expected[ids])),
            'peg_max_abs_error': float((peg[ids] - expected[ids]).abs().max()),
            'before_counter': before_counter, 'after_counter': invariant(menv),
            'event_call_indices': list(range(start, len(report['event_calls']))),
            'instrumented': capture_enabled,
            'event_invariants_unchanged': all(x['before'] == x['after'] for x in calls) if calls else None}
    if partial:
        item['unselected_environment_unchanged'] = selected_state(before_state, 0) == selected_state(state, 0)
        item['selected_state_sha256'] = hashlib.sha256(json.dumps(selected_state(state, 1), sort_keys=True).encode()).hexdigest()
    if automatic:
        item['exactly_one_control_step'] = (
            item['after_counter']['sim_step_counter'] - before_counter['sim_step_counter'] == menv.cfg.decimation)
    report['cases'].append(item)
    mark('after_' + name)
    if name == 'first_reset':
        from PIL import Image
        item['images'] = {}
        for camera in ('fixed_cam', 'wrist_cam'):
            rgb = menv.scene[camera].data.output['rgb'][0, ..., :3].cpu().numpy().astype(np.uint8)
            path = args.output.with_name('first-' + camera + '.png')
            Image.fromarray(rgb).save(path)
            item['images'][camera] = str(path)
    return item


try:
    mark('probe_start')
    protocol = identity()
    assert protocol['protocol_id'] == args.expected_protocol
    report['protocol_id'] = protocol['protocol_id']
    report['native_file_sha256'] = protocol['files']['source/reflexbench/reflexbench/tasks/manager_based/rotating_peg_insertion/mdp/events.py']
    cfg = parse_env_cfg('RotatingPegInsertion-Franka-DataCollection-v0', device=args.device, num_envs=args.num_envs)
    cfg.seed = 10000
    cfg.observations.policy.enable_corruption = False
    cfg.sim.render_interval = 1
    cfg.decimation = max(1, round(1 / (cfg.sim.dt * 25)))
    original = cfg.events.reset_peg_to_gripper.func

    def observed_reset(menv, env_ids, asset_cfg, ee_frame_cfg=SceneEntityCfg('ee_frame'), z_offset=-.045):
        if not capture_enabled:
            return original(menv, env_ids, asset_cfg, ee_frame_cfg, z_offset)
        frame = menv.scene['ee_frame']
        before = invariant(menv)
        entry = {'env_ids': env_ids.cpu().tolist(), 'before': before,
                 'joint_pos_before': menv.scene['robot'].data.joint_pos.cpu().tolist(),
                 'cached_ee_before': frame._data.target_pos_w.cpu().tolist(),
                 'raw_body_transforms_before': frame._frame_physx_view.get_transforms().cpu().tolist()}
        original(menv, env_ids, asset_cfg, ee_frame_cfg, z_offset)
        entry.update(after=invariant(menv), used_ee=frame._data.target_pos_w.cpu().tolist(),
                     peg_after=menv.scene['peg'].data.root_pos_w.cpu().tolist(),
                     raw_body_transforms_after=frame._frame_physx_view.get_transforms().cpu().tolist())
        report['event_calls'].append(entry)

    cfg.events.reset_peg_to_gripper.func = observed_reset
    env = gym.make('RotatingPegInsertion-Franka-DataCollection-v0', cfg=cfg)
    with torch.inference_mode():
        first = case('first_reset')
        bare_a = case('bare_explicit_A', 'A'); bare_b = case('bare_explicit_B', 'B')
        bare_aa = case('bare_automatic_A', 'A', automatic=True); bare_ab = case('bare_automatic_B', 'B', automatic=True)
        if args.num_envs == 2:
            bare_pa = case('bare_partial_A', 'A', partial=True); bare_pb = case('bare_partial_B', 'B', partial=True)
        capture_enabled = True
        a = case('explicit_A', 'A'); b = case('explicit_B', 'B')
        aa = case('automatic_A', 'A', automatic=True); ab = case('automatic_B', 'B', automatic=True)
        checks = {'explicit_histories_paired': bare_a['state_sha256'] == bare_b['state_sha256'],
                  'automatic_histories_paired': bare_aa['state_sha256'] == bare_ab['state_sha256'],
                  'instrumentation_transparent': all(x['state_sha256'] == y['state_sha256'] for x,y in
                      ((bare_a,a),(bare_b,b),(bare_aa,aa),(bare_ab,ab))),
                  'automatic_exactly_one_control_step': all(x['exactly_one_control_step'] for x in (bare_aa,bare_ab,aa,ab))}
        if args.num_envs == 2:
            pa = case('partial_A', 'A', partial=True); pb = case('partial_B', 'B', partial=True)
            checks['partial_histories_paired'] = bare_pa['selected_state_sha256'] == bare_pb['selected_state_sha256']
            checks['partial_instrumentation_transparent'] = all(x['selected_state_sha256'] == y['selected_state_sha256'] for x,y in ((bare_pa,pa),(bare_pb,pb)))
            checks['partial_environment_isolation'] = all(x['unselected_environment_unchanged'] for x in (bare_pa,bare_pb,pa,pb))
        checks['peg_matches_current_ee'] = all(x['peg_matches_current_ee'] for x in report['cases'])
        checks['no_extra_time_steps_or_rng_in_reset_event'] = bool(report['event_calls']) and all(x['before'] == x['after'] for x in report['event_calls'])
        report['checks'] = checks
        report['status'] = 'passed' if all(checks.values()) else 'failed'
except BaseException:
    report.update(status='error', traceback=traceback.format_exc())
    traceback.print_exc()
finally:
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print('ROTATION_RESET_PROBE', report['status'], report.get('checks'), flush=True)
    exit_code = 0 if report['status'] == 'passed' else 1
    report['shutdown'] = {'method': 'explicit_closes_then_os_exit', 'env_close_returned': False, 'app_close_returned': False}
    try:
        try:
            if env is not None:
                mark("before_env_close")
                env.close()
                report["shutdown"]["env_close_returned"] = True
                mark("after_env_close")
        finally:
            mark("before_app_close")
            app.close()
            report["shutdown"]["app_close_returned"] = True
            mark("after_app_close")
    except BaseException:
        report.update(status='error', cleanup_error=traceback.format_exc())
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        traceback.print_exc()
        exit_code = 1
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    # Diagnostic only: bypass interpreter finalization after explicit Kit closes;
    # SIGSEGV was observed after both close calls returned (not fixed here).
    mark("cleanup_finished" if all(report["shutdown"][k] for k in ("env_close_returned", "app_close_returned")) else "cleanup_error")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)
