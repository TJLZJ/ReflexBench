"""Read-only CPU audit of completed cells in the first conveyor formal array."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

base = Path('/shared/public/jianzhongchen/ReflexBench/pi05/evaluations')
pairs, reports = {}, []
for directory in sorted(base.glob('160102_*')):
    if int(directory.name.split('_', 1)[1].split('-', 1)[0]) not in range(81, 88):
        continue  # Freeze the reviewed subset; later cells are outside this audit.
    result = directory / 'results.json'
    if not result.exists():
        continue
    value = json.loads(result.read_text())
    cfg, episodes = value['config'], value['episodes']
    mode, execute, horizon = cfg['inference_mode'], cfg['replan_steps'], cfg['action_horizon']
    assert horizon == 10 and execute in (3, 10)
    assert cfg['delay_steps'] == 2 and cfg['ctrl_freq_hz'] == 25
    assert cfg['action_scale'] == .1 and cfg['gripper_open_threshold'] == .03
    assert cfg['policy_identity']['checkpoint_id'] == '48b39ea42f52fd2f47975b8acdc5faed158ab9121454cc57b8db592eef1e827e'
    assert cfg['policy_identity']['training_step'] == 2000
    protocol = cfg['eval_protocol']
    assert protocol['protocol_id'] == '33864740cc65faade66e8b1fe4dce25fd28c30b059b1c44b46e241ea2c235cb7'
    assert hashlib.sha256(json.dumps({k: v for k, v in protocol.items() if k != 'protocol_id'}, sort_keys=True).encode()).hexdigest() == protocol['protocol_id']
    states = {row['episode_id']: row for row in map(json.loads, (directory/'results.initial_states.jsonl').read_text().splitlines())}
    trace = list(map(json.loads, (directory/'results.trace.jsonl').read_text().splitlines()))
    request_rows = [row for row in trace if row['event'] == 'request']
    assert [row['request_id'] for row in request_rows] == list(range(len(request_rows)))
    assert len(states) == len(episodes) == 50
    for episode in episodes:
        seed = episode['episode_seed']
        state = states[seed]
        digest = hashlib.sha256(json.dumps(state['state'], sort_keys=True, allow_nan=False).encode()).hexdigest()
        assert digest == state['sha256'] == episode['initial_state_sha256']
        group = pairs.setdefault(seed, {'sha256': digest, 'conditions': []})
        assert group['sha256'] == digest
        group['conditions'].append(f'{mode}-e{execute}')
        assert state['state']['task_randomization']['task_phase'] == [0]
    all_actions, absolute_actions, sources = [], [], {}
    requests = raw_outside = nonbinary_raw = 0
    for episode in episodes:
        rows = [row for row in trace if row['episode_id'] == episode['episode_seed']]
        request, position, step, previous_gripper, current_gripper = None, 0, 0, None, None
        for row in rows:
            if row['event'] == 'request':
                assert row['observation_step'] == step and row['ready_step'] == step + 2
                if request is not None:
                    assert position == (execute + 2 if mode == 'sync' else execute)
                assert row['prefix_end'] == (2 if request is None else max(2, horizon-execute))
                request, position = row, 0
                previous_gripper = current_gripper
                current_gripper = np.asarray(row['raw_gripper_targets'])
                assert current_gripper.shape == (horizon,) and np.isfinite(current_gripper).all()
                raw_outside += int(np.sum((current_gripper < 0) | (current_gripper > 1)))
                nonbinary_raw += int(np.sum((current_gripper != 0) & (current_gripper != 1)))
                requests += 1
                continue
            assert row['event'] == 'action' and request is not None
            assert row['request_id'] == request['request_id']
            step += 1
            assert row['step'] == step and math.isclose(row['time_s'], step/25, abs_tol=1e-12)
            source = ('wait' if mode == 'sync' and position < 2 else
                      'new' if mode == 'sync' or position >= 2 else
                      'old' if previous_gripper is not None and position < horizon-execute else 'hold')
            assert row['source'] == source
            sources[source] = sources.get(source, 0) + 1
            action = np.asarray(row['env_action'])
            assert action.shape == (8,) and np.isfinite(action).all() and action[7] in (-1, 1)
            all_actions.append(action)
            if source == 'wait':
                assert row['absolute_target'] is None and np.max(np.abs(action[:7])) == 0
            else:
                target = np.asarray(row['absolute_target'])
                assert target.shape == (8,) and np.isfinite(target).all() and target[7] in (0, 1)
                assert action[7] == 2*target[7]-1
                absolute_actions.append(target)
                if source == 'new':
                    assert target[7] == int(current_gripper[position-2 if mode == 'sync' else position] > .5)
                elif source == 'old':
                    assert target[7] == int(previous_gripper[execute+position] > .5)
                elif previous_gripper is not None:
                    assert target[7] == int(previous_gripper[-1] > .5)
                else:
                    assert target[7] == int(np.mean(states[episode['episode_seed']]['state']['joint_pos'][0][-2:]) > .03)
            position += 1
        assert step == episode['length']
        assert math.isclose(episode['physical_duration_s'], step/25, abs_tol=1e-12)
        if episode['success']:
            assert 0 < episode['first_success_length'] <= step
            assert math.isclose(episode['first_success_time_s'], episode['first_success_length']/25, abs_tol=1e-12)
    actions, targets = np.asarray(all_actions), np.asarray(absolute_actions)
    stats = json.loads((directory/'policy-stats.json').read_text())
    assert stats['errors'] == 0 and stats['resets'] == 50 and stats['predictions'] == requests
    reports.append({'cell': directory.name, 'mode': mode, 'E': execute, 'episodes': 50,
                    'successes': sum(row['success'] for row in episodes), 'requests': requests,
                    'actions': len(actions), 'source_counts': sources,
                    'absolute_min': targets.min(0).tolist(), 'absolute_max': targets.max(0).tolist(),
                    'env_arm_absmax': np.max(np.abs(actions[:, :7]), axis=0).tolist(),
                    'raw_gripper_not_binary': nonbinary_raw, 'raw_gripper_outside01': raw_outside,
                    'hashes_verified': 50, 'server_errors': 0,
                    'source_sha256': {name: hashlib.sha256((directory/name).read_bytes()).hexdigest()
                                      for name in ('results.json', 'results.trace.jsonl', 'results.initial_states.jsonl', 'policy-stats.json')}})
print(json.dumps({'completed_cells_audited': reports,
                  'paired_initial_states': {str(seed): value for seed, value in pairs.items()}}, indent=2))
