"""Audited scheduler-only overlay; never changes evaluation semantics.

Only sealed node4 memguard failures from array 202583 receive the existing retry
budget. Placement changes are separate from the frozen benchmark contract.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import time

import recovery_dispatcher as base
import versioned_recovery as v2

CONTRACT_ID = 'bec3295041917778fff266e1f69438aaff469e70c108d6c08a10064861dd143f'
ARRAY = 202583
ORIGINAL_RETRY = base.retry_allowed
ORIGINAL_SUBMIT = base.durable_submit
ORIGINAL_EXECUTE = base.execute


def memguard_row(row):
    return (row['status'] == 'FAILED' and row['exit_code'] == '0:9' and row['node'] == 'node4'
            and re.fullmatch(r'memguard: node memory low \(MemAvailable \d+G\), killed', row['comment']) is not None)


def accounting_snapshot():
    command = ['sacct', '-j', str(ARRAY), '--array', '--allocations', '--noheader', '--parsable2',
               '--format=JobID%64,State%32,ExitCode,NodeList%64,Comment%256']
    raw = ORIGINAL_EXECUTE(command)
    rows = {}
    for line in raw.splitlines():
        job, status, code, node, comment, *_ = line.split('|')
        match = re.fullmatch(r'202583_(\d+)', job.strip())
        if not match:
            raise RuntimeError('Unexpanded or unexpected accounting row: ' + line)
        index = int(match[1]); assert 450 <= index <= 485 and index not in rows
        rows[index] = {'job_id': ARRAY, 'index': index, 'status': status.strip(),
                       'exit_code': code.strip(), 'node': node.strip(), 'comment': comment.strip()}
    assert set(rows) == set(range(450, 486)), 'Accounting is incomplete'
    return {'command': command, 'stdout': raw, 'rows': rows, 'checked_at_unix': time.time()}


def failure_files(folder):
    folder = Path(folder)
    assert folder.is_dir() and not (folder / 'results.json').exists()
    files = {str(p.resolve()): base.sha(p) for p in folder.rglob('*') if p.is_file()}
    assert files, 'Failure output must exist'
    return files


def retry_allowed(profile, index, history, contract):
    if ORIGINAL_RETRY(index, history, contract):
        return True
    if len(history) != 1 or len(history) > contract['max_retries']:
        return False
    attempt = history[-1]
    if attempt.get('imported') or attempt.get('status') != 'failed' or attempt.get('slurm') != ['FAILED', '0:9']:
        return False
    row = profile['failures'].get(f'{attempt["job_id"]}_{index}')
    return bool(row and row['job_id'] == attempt['job_id'] and row['index'] == index and memguard_row(row))


def decorate_submission(profile, intent, command):
    assert command[0] == 'sbatch'
    assert not any(x == '-x' or x.startswith('--exclude') for x in command[1:])
    assert profile['exclude_nodes'] == ['node4']
    command = [command[0], '--exclude=node4', *command[1:]]
    return {**intent, 'placement_profile_id': profile['profile_id'],
            'placement_wrapper_sha256': profile['wrapper_sha256'],
            'placement_exclude_nodes': ['node4'], 'command': command}, command


def profile_valid(profile, path):
    assert profile['schema'] == 1 and profile['contract_id'] == CONTRACT_ID
    assert profile['profile_id'] == base.digest({k: v for k, v in profile.items() if k != 'profile_id'})
    assert profile['exclude_nodes'] == ['node4']
    assert profile['wrapper_sha256'] == base.sha(Path(__file__))
    folder = Path(profile['folder'])
    contract = v2.validate_contract(base.read(folder / 'contract.json'))
    assert contract['contract_id'] == CONTRACT_ID
    assert contract['orchestration_sha256'] == profile['frozen_code_sha256']
    assert profile['profile_file'] == str(Path(path).resolve())
    assert profile['failures']
    for job, row in profile['failures'].items():
        assert job == f'{ARRAY}_{row["index"]}' and row['job_id'] == ARRAY and memguard_row(row)
        assert 450 <= row['index'] <= 485
        assert failure_files(row['output_folder']) == row['output_sha256']
    for name, expected in profile['evidence_sha256'].items():
        assert base.sha(name) == expected, 'Sealed placement evidence changed: ' + name
    return contract


def prepare(folder, profile_path):
    folder, profile_path = Path(folder).resolve(), Path(profile_path).resolve()
    assert not profile_path.exists()
    with (folder / 'dispatcher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        contract = v2.validate_contract(base.read(folder / 'contract.json'))
        assert contract['contract_id'] == CONTRACT_ID
        state = base.read(folder / 'recovery-state.json'); assert state['status'] == 'paused'
        audit = folder / 'node4-memguard-audit'
        held = base.read(audit / 'hold-intent.json')['jobs']
        assert held == [f'{ARRAY}_{i}' for i in range(465, 486)]
        receipt_path = folder / 'submissions/001-receipt.json'
        receipt = base.read(receipt_path); intent_path = folder / 'submissions/001-intent.json'
        assert all(receipt[k] == val for k, val in base.read(intent_path).items())
        assert receipt['job_id'] == ARRAY and receipt['indices'] == list(range(450, 486))
        assert receipt['contract_id'] == CONTRACT_ID
        snapshot = accounting_snapshot(); failures = {}
        for index, row in snapshot['rows'].items():
            if row['status'] == 'FAILED':
                assert memguard_row(row), 'Unreviewed failure signature'
                history = state['routes'][str(index)]
                assert len(history) == 1 and history[0]['job_id'] == ARRAY and history[0]['sequence'] == 1
                output = base.cell_folder(contract, index, history[0])
                failures[f'{ARRAY}_{index}'] = {**row, 'output_folder': str(output),
                                              'output_sha256': failure_files(output)}
            else:
                assert row['status'] in ('RUNNING', 'PENDING', 'COMPLETING', 'COMPLETED'), row
        assert failures
        for job in held:
            info = inspect_job(job); assert_held(info, job)
        profile_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot_path = profile_path.parent / 'accounting.json'
        assert not snapshot_path.exists(); base.save(snapshot_path, snapshot)
        evidence = [folder / 'contract.json', receipt_path, intent_path, snapshot_path,
                    *sorted(audit.glob('*.json'))]
        for row in failures.values():
            evidence.append(base.OUTPUT / 'logs' / f'reflex-v2-{CONTRACT_ID[:12]}-1-{ARRAY}_{row["index"]}.log')
        profile = {'schema': 1, 'folder': str(folder), 'profile_file': str(profile_path),
                   'contract_id': CONTRACT_ID, 'exclude_nodes': ['node4'], 'array': ARRAY,
                   'wrapper_sha256': base.sha(Path(__file__)), 'frozen_code_sha256': v2.code_hashes(),
                   'failures': failures, 'held_jobs': held,
                   'evidence_sha256': {str(p): base.sha(p) for p in evidence},
                   'retry_policy': 'Existing maximum two total attempts; only sealed memguard additions',
                   'created_at_unix': time.time()}
        profile['profile_id'] = base.digest(profile)
        base.save(profile_path, profile)
        profile_valid(profile, profile_path)
        return profile


def inspect_job(job, execute=ORIGINAL_EXECUTE):
    raw = execute(['scontrol', 'show', 'job', job, '--oneliner'])
    fields = dict(re.findall(r'([\w/]+)=([^\s]*)', raw))
    assert fields.get('ArrayJobId') == str(ARRAY)
    assert job == f'{ARRAY}_{fields.get("ArrayTaskId")}'
    assert re.fullmatch(r'[^()]+\(' + str(os.getuid()) + r'\)', fields['UserId']), 'Unexpected job owner'
    expected = {'JobName': f'reflex-v2-{CONTRACT_ID[:12]}-1',
                'Comment': 'reflex-recovery-' + CONTRACT_ID, 'Partition': 'gpu',
                'ArrayTaskThrottle': '4', 'NumCPUs': '8', 'CPUs/Task': '8',
                'TimeLimit': '04:00:00', 'Requeue': '0', 'Restarts': '0',
                'MinMemoryNode': '64G', 'TresPerNode': 'gres/gpu:1',
                'Command': str(base.ROOT / 'scripts/pi05/versioned_recovery_cell.sbatch'),
                'WorkDir': str(base.ROOT)}
    assert all(fields.get(k) == v for k, v in expected.items()), 'Frozen job placement/resource metadata changed'
    tres = dict(item.split('=', 1) for item in fields['ReqTRES'].split(','))
    assert all(tres.get(k) == v for k, v in {'cpu': '8', 'mem': '64G', 'node': '1', 'gres/gpu': '1'}.items())
    assert fields['ExcNodeList'] in ('', '(null)', 'node4'), 'Would overwrite another node exclusion'
    return {'fields': fields, 'raw': raw}


def assert_held(info, job):
    fields = info['fields']
    assert fields['JobState'] == 'PENDING' and fields['Reason'] == 'JobHeldUser', job
    assert fields['Priority'] == '0' and fields['NodeList'] in ('', '(null)'), job


def reviewed(profile, path, review_path):
    profile_valid(profile, path)
    review = base.read(review_path)
    assert review['schema'] == 1 and review['status'] == 'passed'
    assert review['profile_sha256'] == base.sha(path) and review['profile_id'] == profile['profile_id']
    assert review['wrapper_sha256'] == profile['wrapper_sha256']


def operation(journal, key, command, verify, execute=ORIGINAL_EXECUTE, context=None):
    journal = Path(journal)
    ip, rp = journal / (key + '-intent.json'), journal / (key + '-receipt.json')
    if rp.exists():
        receipt = base.read(rp); assert receipt['command'] == command
        assert receipt.get('context') == context
        verify(receipt['readback']); return receipt
    if ip.exists():
        raise RuntimeError('Uncertain placement operation; reconcile before continuing: ' + str(ip))
    base.save(ip, {'command': command, 'context': context, 'time': time.time()})
    output = execute(command)
    info = inspect_job(command[-1].split('=', 1)[-1] if command[1] == 'update' else command[-1], execute)
    verify(info)
    receipt = {'command': command, 'context': context, 'stdout': output, 'readback': info, 'time': time.time()}
    base.save(rp, receipt); return receipt


def update_and_release(profile, journal, execute=ORIGINAL_EXECUTE):
    """Two phases: verify every held exclusion before releasing any held job."""
    jobs = profile['held_jobs']
    context = {'placement_profile_id': profile.get('profile_id'),
               'placement_wrapper_sha256': profile.get('wrapper_sha256')}
    # A lost receipt always blocks, even when live state appears to match.
    for ip in Path(journal).glob('*-intent.json'):
        assert ip.with_name(ip.name.replace('-intent.json', '-receipt.json')).exists(), 'Uncertain placement operation'
    for job in jobs:
        info = inspect_job(job, execute)
        if (Path(journal) / (job + '-release-receipt.json')).exists():
            assert info['fields']['ExcNodeList'] == 'node4'
            assert info['fields']['JobState'] in ('PENDING', 'CONFIGURING', 'RUNNING', 'COMPLETING', 'COMPLETED')
            assert info['fields']['Reason'] != 'JobHeldUser' and info['fields']['NodeList'] != 'node4'
        else:
            assert_held(info, job)
    for job in jobs:
        def verify_update(info, job=job):
            assert_held(info, job); assert info['fields']['ExcNodeList'] == 'node4'
        operation(journal, job + '-exclude', ['scontrol', 'update', 'ExcNodeList=node4', 'JobId=' + job], verify_update, execute, context)
    for job in jobs:
        if not (Path(journal) / (job + '-release-receipt.json')).exists():
            info = inspect_job(job, execute); assert_held(info, job)
            assert info['fields']['ExcNodeList'] == 'node4'
    for job in jobs:
        def verify_release(info):
            fields = info['fields']; assert fields['ExcNodeList'] == 'node4'
            assert fields['JobState'] in ('PENDING', 'CONFIGURING', 'RUNNING', 'COMPLETING', 'COMPLETED')
            assert fields['Reason'] != 'JobHeldUser' and fields['NodeList'] != 'node4'
        operation(journal, job + '-release', ['scontrol', 'release', job], verify_release, execute, context)


def validate_released(profile, journal, execute=ORIGINAL_EXECUTE, accounting=None):
    context = {'placement_profile_id': profile['profile_id'],
               'placement_wrapper_sha256': profile['wrapper_sha256']}
    for job in profile['held_jobs']:
        for phase, command in (
                ('exclude', ['scontrol', 'update', 'ExcNodeList=node4', 'JobId=' + job]),
                ('release', ['scontrol', 'release', job])):
            stem = Path(journal) / (job + '-' + phase)
            intent = base.read(str(stem) + '-intent.json')
            receipt = base.read(str(stem) + '-receipt.json')
            assert intent['command'] == receipt['command'] == command
            assert intent['context'] == receipt['context'] == context
            stored = inspect_job(job, lambda _: receipt['readback']['raw'])
            assert stored == receipt['readback'] and stored['fields']['ExcNodeList'] == 'node4'
            if phase == 'exclude':
                assert_held(stored, job)
            else:
                assert stored['fields']['Reason'] != 'JobHeldUser'
                assert stored['fields']['JobState'] in ('PENDING', 'CONFIGURING', 'RUNNING', 'COMPLETING', 'COMPLETED')
                assert stored['fields']['NodeList'] != 'node4'
        try:
            live = inspect_job(job, execute)['fields']
        except subprocess.CalledProcessError as exc:
            messages = [str(value).strip() for value in (exc.stdout, exc.stderr) if value]
            assert any(message == f'Job {job} not found' or
                       re.fullmatch(r'(?:slurm_load_jobs error: )?Invalid job id specified', message)
                       for message in messages), 'Unknown scheduler error'
            assert accounting is not None
            row = accounting[int(job.split('_')[1])]
            assert row['job_id'] == ARRAY and row['status'] == 'COMPLETED' and row['exit_code'] == '0:0'
            assert row['node'] not in ('node4', '', 'None assigned')
        else:
            assert live['JobState'] in ('PENDING', 'CONFIGURING', 'RUNNING', 'COMPLETING', 'COMPLETED')
            assert live['Reason'] != 'JobHeldUser' and live['NodeList'] != 'node4'
            assert live['ExcNodeList'] == 'node4'


def run(profile, path, review_path):
    reviewed(profile, path, review_path)
    folder = Path(profile['folder'])
    # New failures after sealing require a new review, never an implicit allowance.
    current = accounting_snapshot()['rows']
    assert {f'{ARRAY}_{i}' for i, r in current.items() if r['status'] == 'FAILED'} == set(profile['failures'])
    journal = Path(path).parent / 'placement-operations'
    validate_released(profile, journal, accounting=current)
    v2.activate()
    base.retry_allowed = lambda i, h, c: retry_allowed(profile, i, h, c)
    def submit(folder, intent, command):
        profile_valid(profile, path)
        intent, command = decorate_submission(profile, intent, command)
        return ORIGINAL_SUBMIT(folder, intent, command)
    base.durable_submit = submit
    base.run(folder)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--review', type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true'); mode.add_argument('--place', action='store_true')
    mode.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        assert args.folder; print(json.dumps(prepare(args.folder, args.profile)))
    else:
        profile = base.read(args.profile); assert args.review
        reviewed(profile, args.profile, args.review)
        if args.place:
            with (Path(profile['folder']) / 'dispatcher.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                assert base.read(Path(profile['folder']) / 'recovery-state.json')['status'] == 'paused'
                update_and_release(profile, args.profile.parent / 'placement-operations')
        else:
            run(profile, args.profile, args.review)


if __name__ == '__main__':
    main()
