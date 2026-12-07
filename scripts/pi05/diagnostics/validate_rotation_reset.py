"""Bind native reset red/green evidence to the exact protocol identities."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

NATIVE = 'source/reflexbench/reflexbench/tasks/manager_based/rotating_peg_insertion/mdp/events.py'


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def without_peg_position(state):
    state = copy.deepcopy(state)
    state['objects']['peg'] = [row[3:] for row in state['objects']['peg']]
    return state


def validate(base, baseline, single, multi):
    paths = {name: base / directory / 'report.json' for name, directory in
             [('baseline_single', baseline), ('candidate_single', single), ('candidate_multi', multi)]}
    reports = {key: read(path) for key, path in paths.items()}
    old, new = read(base / 'baseline-protocol.json'), read(base / 'candidate-protocol.json')
    for protocol in (old, new):
        payload = {k: v for k, v in protocol.items() if k != 'protocol_id'}
        assert hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest() == protocol['protocol_id']
    assert {k: v for k, v in old.items() if k not in ('protocol_id', 'files')} == {
        k: v for k, v in new.items() if k not in ('protocol_id', 'files')}
    changed = sorted(k for k in old['files'].keys() | new['files'].keys()
                     if old['files'].get(k) != new['files'].get(k))
    assert changed == [NATIVE], changed
    assert old['protocol_id'] != new['protocol_id']
    a, b, c = (reports[name] for name in ('baseline_single', 'candidate_single', 'candidate_multi'))
    assert a['protocol_id'] == old['protocol_id']
    assert b['protocol_id'] == c['protocol_id'] == new['protocol_id']
    assert a['probe_sha256'] == b['probe_sha256'] == c['probe_sha256']
    assert a['configuration'] == b['configuration'] == c['configuration']
    assert a['num_envs'] == b['num_envs'] == 1 and c['num_envs'] == 2
    red_keys = ('explicit_histories_paired', 'automatic_histories_paired', 'peg_matches_current_ee')
    required = set(red_keys) | {'instrumentation_transparent', 'automatic_exactly_one_control_step',
                               'no_extra_time_steps_or_rng_in_reset_event'}
    assert set(a['checks']) == set(b['checks']) == required
    assert set(c['checks']) == required | {'partial_histories_paired', 'partial_instrumentation_transparent',
                                         'partial_environment_isolation'}
    assert a['status'] == 'failed' and all(a['checks'][key] is False for key in red_keys)
    assert all(v is True for k, v in a['checks'].items() if k not in red_keys)
    assert all(r['status'] == 'passed' and all(v is True for v in r['checks'].values()) for r in (b, c))
    for report in reports.values():
        protocol = old if report is a else new
        assert report['native_file_sha256'] == protocol['files'][NATIVE]
        assert report['event_calls']
        assert report['shutdown']['env_close_returned'] is True
        assert report['shutdown']['app_close_returned'] is True
        assert report['shutdown']['method'] == 'explicit_closes_then_os_exit'
    first_a, first_b = a['cases'][0], b['cases'][0]
    assert first_a['name'] == first_b['name'] == 'first_reset'
    assert without_peg_position(first_a['state']) == without_peg_position(first_b['state'])
    for report in (a, b, c):
        for item in report['event_calls']:
            assert item['before'] == item['after']
    artifacts = {}
    runs = {}
    for name, path in paths.items():
        directory = path.parent
        watchdog = read(directory / 'watchdog/watchdog-result.json')
        expected = 1 if name == 'baseline_single' else 0
        assert watchdog['returncode'] == expected, watchdog
        assert watchdog['status'] == ('failed' if expected else 'completed')
        progress = [json.loads(line)['event'] for line in (directory / 'progress.jsonl').read_text().splitlines()]
        assert progress[-1] == 'cleanup_finished'
        for artifact in directory.rglob('*'):
            if artifact.is_file():
                artifacts[str(artifact)] = sha(artifact)
        runs[name] = {'job_id': reports[name]['job_id'], 'report': str(path), 'exit_code': expected}
    for name in ('baseline-protocol.json', 'candidate-protocol.json', 'cpu-baseline.log', 'cpu-candidate.log'):
        path = base / name
        artifacts[str(path)] = sha(path)
    artifacts[str(Path(__file__).resolve())] = sha(Path(__file__))
    return {
        'schema': 1, 'status': 'passed', 'baseline_protocol_id': old['protocol_id'],
        'candidate_protocol_id': new['protocol_id'], 'changed_files': changed,
        'file_sha256': {NATIVE: {'baseline': old['files'][NATIVE], 'candidate': new['files'][NATIVE]}},
        'checks': {'native_baseline_red': True, 'native_candidate_green': True,
                   'zero_physics_advance': True, 'rng_unchanged': True,
                   'partial_env_isolation': c['checks']['partial_environment_isolation'],
                   'autoreset_paired': b['checks']['automatic_histories_paired'] and c['checks']['automatic_histories_paired'],
                   'first_reset_nonpeg_fields_unchanged': True,
                   'instrumentation_transparent': all(r['checks']['instrumentation_transparent'] for r in reports.values())
                       and c['checks']['partial_instrumentation_transparent']},
        'runs': runs, 'probe_sha256': a['probe_sha256'], 'artifact_sha256': artifacts,
        'limitations': ['Diagnostic process explicitly exits after both env.close and app.close return; '
                        'the separately observed interpreter-finalization SIGSEGV is not claimed fixed.',
                        'Reset determinism fix does not establish the cause of earlier native step stalls.']}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('base', type=Path)
    parser.add_argument('baseline')
    parser.add_argument('candidate_single')
    parser.add_argument('candidate_multi')
    args = parser.parse_args()
    result = validate(args.base, args.baseline, args.candidate_single, args.candidate_multi)
    target = args.base / 'native-validation.json'
    assert not target.exists(), 'Never overwrite accepted evidence'
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(target, sha(target))
