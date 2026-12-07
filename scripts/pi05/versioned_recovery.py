"""Resume after the rotating-peg reset fix without relabelling accepted results.

The first recovery remains immutable. Ten accepted models retain its protocol;
the two rotating-peg and three whack-a-mole models use the reviewed new protocol.
Scheduling/watchdog/receipt mechanics are reused from recovery_dispatcher.
"""
import argparse
import copy
import csv
import fcntl
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

import recovery_dispatcher as base
from eval_protocol import identity, validate as validate_protocol

PARENT_ID = '6c29d2f0ffc488652b9c6c6794f66e8fd02d4409dd37997416c77517b6bfa8e7'
RESET_PATH = 'source/reflexbench/reflexbench/tasks/manager_based/rotating_peg_insertion/mdp/events.py'
INHERITED = {f'{task}:h{h}' for task, horizons in (
    ('ball_catching', (10, 30, 50)), ('conveyor_belt_pick_and_place', (10, 30, 50)),
    ('ball_throwing', (30, 50)), ('rolling_ball_interception', (30, 50))) for h in horizons}
NEW_MODELS = {'rotating_peg_insertion:h30', 'rotating_peg_insertion:h50',
              'whack_a_mole:h10', 'whack_a_mole:h30', 'whack_a_mole:h50'}
FROZEN = ('versioned_recovery.py', 'versioned_recovery_cell.sbatch',
          'recovery_dispatcher.py', 'progress_watchdog.py', 'summarize.py')
PARENT_FILES = ('contract.json', 'recovery-state.json', 'accepted-routes.json',
                'summary.json', 'summary.csv')
_original_validate_contract = base.validate_contract
_original_validate_cell = base.validate_cell


def code_hashes():
    return {name: base.sha(base.ROOT / 'scripts/pi05' / name) for name in FROZEN}


def protocol_changes(old, new):
    validate_protocol(old); validate_protocol(new)
    assert old['openpi_commit'] == new['openpi_commit']
    assert old['constants'] == new['constants']
    assert old['schema'] == new['schema']
    return sorted(k for k in old['files'].keys() | new['files'].keys()
                  if old['files'].get(k) != new['files'].get(k))


def validate_scope(contract):
    assert set(contract['models']) == INHERITED | NEW_MODELS
    assert set(contract['bootstrap_models']) == INHERITED
    assert set(contract['model_protocols']) == set(contract['models'])
    old = contract['inherited_protocol']['protocol_id']
    new = contract['eval_protocol']['protocol_id']
    assert old != new
    assert contract['model_protocols'] == {k: old if k in INHERITED else new for k in contract['models']}
    # Pairing in summarize.py is across all horizons of a task, not just one model.
    task_protocols = {}
    for k, model in contract['models'].items():
        assert base.key(model) == k
        prior = task_protocols.setdefault(model['task'], contract['model_protocols'][k])
        assert prior == contract['model_protocols'][k], 'A task cannot span protocol revisions'
    assert len(contract['indices']) == 432
    assert contract['indices'] == [i for i, row in enumerate(contract['matrix']['cells'])
                                   if base.key(row) in contract['models']]
    inherited_indices = {i for i in contract['indices']
                         if base.key(contract['matrix']['cells'][i]) in INHERITED}
    assert len(inherited_indices) == 288
    assert {int(i) for i in contract['bootstrap_routes']} == inherited_indices
    assert contract['repair_first'] == []
    assert contract['max_parallel'] == 4 and contract['max_retries'] == 1
    assert contract['startup_timeout_s'] == 1800 and contract['stall_timeout_s'] == 600


def verify_artifacts(attempt):
    path = Path(attempt['result'])
    assert base.sha(path) == attempt['result_sha256'], 'Accepted result changed'
    assert len(attempt['artifact_sha256']) == 54
    for relative, expected in attempt['artifact_sha256'].items():
        part = Path(relative)
        assert not part.is_absolute() and '..' not in part.parts
        assert base.sha(path.parent / part) == expected, 'Accepted artifact changed'


def validate_native_evidence(validation, review, validation_sha, old, new):
    assert validation['schema'] == review['schema'] == 1
    assert validation['status'] == review['status'] == 'passed'
    assert validation['baseline_protocol_id'] == old['protocol_id']
    assert validation['candidate_protocol_id'] == review['candidate_protocol_id'] == new['protocol_id']
    assert review['validation_sha256'] == validation_sha
    assert validation['changed_files'] == [RESET_PATH]
    required = ('native_baseline_red', 'native_candidate_green', 'zero_physics_advance',
                'rng_unchanged', 'partial_env_isolation', 'autoreset_paired',
                'first_reset_nonpeg_fields_unchanged', 'instrumentation_transparent')
    assert all(validation['checks'].get(k) is True for k in required)
    assert validation['file_sha256'][RESET_PATH] == {
        'baseline': old['files'][RESET_PATH], 'candidate': new['files'][RESET_PATH]}
    assert validation['artifact_sha256'], 'Native evidence cannot be empty'


def validate_contract(contract, current=True):
    assert contract['schema'] == 2
    assert contract['contract_id'] == base.digest({k: v for k, v in contract.items() if k != 'contract_id'})
    assert contract['parent_contract_id'] == PARENT_ID
    assert protocol_changes(contract['inherited_protocol'], contract['eval_protocol']) == [RESET_PATH]
    validate_scope(contract)
    validate_native_evidence(contract['native_validation'], contract['native_review'],
                             contract['snapshot_sha256']['native-validation.json'],
                             contract['inherited_protocol'], contract['eval_protocol'])
    if current:
        assert identity() == contract['eval_protocol'], 'Reviewed native protocol changed'
        assert code_hashes() == contract['orchestration_sha256'], 'Frozen recovery code changed'
        assert set(contract['snapshot_sha256']) == {
            *('parent/' + n for n in PARENT_FILES), 'native-validation.json', 'native-review.json',
            'parent-queue.json', 'quarantined-parent-routes.json', *contract['parent_journal_files']}
        for name, expected in contract['snapshot_sha256'].items():
            assert base.sha(Path(contract['folder']) / name) == expected, 'Sealed evidence changed'
        parent = _original_validate_contract(base.read(Path(contract['folder']) / 'parent/contract.json'), current=False)
        assert parent['contract_id'] == PARENT_ID
        assert parent['eval_protocol'] == contract['inherited_protocol']
        for field in ('models', 'matrix', 'indices'):
            assert contract[field] == parent[field], 'Original experiment scope changed'
        accepted = base.read(Path(contract['folder']) / 'parent/accepted-routes.json')
        assert contract['bootstrap_routes'] == accepted['cells'], 'Inherited routing changed'
    return contract


def split_parent(parent, state, accepted):
    assert state['contract_id'] == accepted['contract_id'] == parent['contract_id'] == PARENT_ID
    assert state['status'] == 'paused'
    assert set(state['aggregated_models']) == INHERITED and state['aggregated_episodes'] == 14400
    expected = {str(i) for i in parent['indices'] if base.key(parent['matrix']['cells'][i]) in INHERITED}
    assert len(expected) == 288 and set(accepted['cells']) == expected
    routes = {}
    for index in expected:
        history = state['routes'][index]
        assert history[-1]['status'] == 'complete' and history[-1] == accepted['cells'][index]
        routes[index] = copy.deepcopy(history)
    quarantine = {i: copy.deepcopy(h) for i, h in state['routes'].items() if i not in expected}
    return routes, quarantine


def parent_journal(folder):
    folder = Path(folder) / 'submissions'; jobs, paths = set(), []
    intents = sorted(folder.glob('*-intent.json'))
    receipts = set(folder.glob('*-receipt.json'))
    for path in intents:
        intent = base.read(path); assert intent['contract_id'] == PARENT_ID
        receipt_path = path.with_name(path.name.replace('-intent.json', '-receipt.json'))
        assert receipt_path in receipts, 'Ambiguous parent submission must be reconciled before migration'
        receipt = base.read(receipt_path)
        assert all(receipt[k] == v for k, v in intent.items())
        assert isinstance(receipt['job_id'], int) and receipt['job_id'] > 0
        jobs.add(receipt['job_id']); paths.extend((path, receipt_path)); receipts.remove(receipt_path)
    assert not receipts, 'Orphan parent receipt'
    return jobs, paths


def queue_snapshot(parent_state, journal_jobs=()):
    jobs = {int(a['job_id']) for h in parent_state['routes'].values() for a in h} | set(journal_jobs)
    output = base.execute(['squeue', '--array', '--states=all', '--noheader',
                           '--user=' + os.environ['USER'], '--format=%i|%T'])
    relevant = []
    for line in output.splitlines():
        job, state = line.strip().split('|')
        match = re.match(r'^(\d+)', job)
        if match and int(match[1]) in jobs:
            raise AssertionError('Parent still has a Slurm queue entry: ' + job + ' ' + state)
    return {'checked_at_unix': time.time(), 'historical_jobs': sorted(jobs), 'queue': relevant}


def prepare(folder, parent_folder, validation_path, review_path):
    folder, parent_folder = Path(folder).resolve(), Path(parent_folder).resolve()
    assert folder != parent_folder and parent_folder not in folder.parents and folder not in parent_folder.parents, 'Use a sibling recovery folder'
    if (folder / 'contract.json').exists():
        contract = validate_contract(base.read(folder / 'contract.json'))
        assert contract['parent_folder'] == str(parent_folder)
        assert contract['snapshot_sha256']['native-validation.json'] == base.sha(validation_path)
        assert contract['snapshot_sha256']['native-review.json'] == base.sha(review_path)
        return contract
    assert not list((folder / 'submissions').glob('*-intent.json')), 'Cannot recreate a lost contract after submission'
    if (folder / 'recovery-state.json').exists():
        assert base.read(folder / 'recovery-state.json')['status'] == 'prepared', 'Existing run requires reconciliation'
    folder.mkdir(parents=True, exist_ok=True)
    with (parent_folder / 'dispatcher.lock').open('a') as parent_lock:
        fcntl.flock(parent_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        parent = _original_validate_contract(base.read(parent_folder / 'contract.json'), current=False)
        state = base.read(parent_folder / 'recovery-state.json')
        accepted = base.read(parent_folder / 'accepted-routes.json')
        routes, quarantine = split_parent(parent, state, accepted)
        journal_jobs, journal_paths = parent_journal(parent_folder)
        queue = queue_snapshot(state, journal_jobs)
        old, new = parent['eval_protocol'], identity()
        assert protocol_changes(old, new) == [RESET_PATH]
        validation, review = base.read(validation_path), base.read(review_path)
        validation_sha = base.sha(validation_path)
        validate_native_evidence(validation, review, validation_sha, old, new)
        for path, expected in validation['artifact_sha256'].items():
            assert Path(path).is_absolute() and base.sha(path) == expected
        for index, history in routes.items():
            verify_artifacts(history[-1])
            _original_validate_cell(parent, int(index), history[-1])
        snapshots = {}
        for name in PARENT_FILES:
            target = folder / 'parent' / name; target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(parent_folder / name, target)
            snapshots[str(target.relative_to(folder))] = base.sha(target)
        journal_files = []
        for path in journal_paths:
            target = folder / 'parent/submissions' / path.name
            target.parent.mkdir(parents=True, exist_ok=True); shutil.copyfile(path, target)
            name = str(target.relative_to(folder)); snapshots[name] = base.sha(target); journal_files.append(name)
        for source, name in ((validation_path, 'native-validation.json'), (review_path, 'native-review.json')):
            shutil.copyfile(source, folder / name); snapshots[name] = base.sha(folder / name)
        base.save(folder / 'parent-queue.json', queue)
        base.save(folder / 'quarantined-parent-routes.json', {
            'reason': 'Rotating-peg initial states did not pair; no parent rotation cell is accepted in v2',
            'parent_contract_id': PARENT_ID, 'routes': quarantine})
        for name in ('parent-queue.json', 'quarantined-parent-routes.json'):
            snapshots[name] = base.sha(folder / name)
        contract = {**{k: copy.deepcopy(parent[k]) for k in
            ('models', 'matrix', 'indices', 'max_parallel', 'max_retries', 'startup_timeout_s', 'stall_timeout_s')},
            'schema': 2, 'folder': str(folder), 'parent_folder': str(parent_folder),
            'parent_contract_id': PARENT_ID, 'inherited_protocol': old, 'eval_protocol': new,
            'model_protocols': {k: old['protocol_id'] if k in INHERITED else new['protocol_id'] for k in parent['models']},
            'bootstrap_models': sorted(INHERITED), 'bootstrap_routes': {i: h[-1] for i, h in routes.items()},
            'repair_first': [], 'snapshot_sha256': snapshots,
            'parent_journal_files': sorted(journal_files),
            'native_validation': validation, 'native_review': review,
            'orchestration_sha256': code_hashes()}
        contract['contract_id'] = base.digest(contract)
        validate_contract(contract)
        ready = folder / 'ready-models.json'
        if ready.is_symlink():
            assert ready.resolve() == (parent_folder / 'ready-models.json').resolve()
        else:
            assert not ready.exists()
            ready.symlink_to(parent_folder / 'ready-models.json')
        base.save(folder / 'recovery-state.json', {'schema': 2, 'contract_id': contract['contract_id'],
            'routes': routes, 'verified_models': sorted(INHERITED), 'status': 'prepared'})
        # Publish contract last: interrupted preparation can be repeated; no job was submitted.
        base.save(folder / 'contract.json', contract)
    return contract


def validate_cell(contract, index, attempt):
    model_key = base.key(contract['matrix']['cells'][index])
    protocol = contract['inherited_protocol'] if model_key in INHERITED else contract['eval_protocol']
    assert contract['model_protocols'][model_key] == protocol['protocol_id']
    return _original_validate_cell({**contract, 'eval_protocol': protocol}, index, attempt)


def validate_summary_rows(rows, expected):
    seen = set()
    for row in rows:
        key = (row['task'], row['H'], row['E'], row['mode'])
        assert key in expected and key not in seen, 'Unexpected or duplicate summary condition'
        seen.add(key)
        for field in ('checkpoint_id', 'training_step', 'protocol_id'):
            assert row[field] == expected[key][field], 'Summary identity changed'
        assert row['episodes'] == 150
        seeds = row['per_eval_seed']
        assert sorted(s['seed'] for s in seeds) == [10000, 20000, 30000]
        assert all(s['episodes'] == 50 for s in seeds)
    assert seen == set(expected), 'Missing summary condition'


def write_csv(folder, rows):
    stream = io.StringIO(newline='')
    columns = ['task', 'H', 'E', 'mode', 'episodes', 'successes', 'success_rate',
               'ci95_low', 'ci95_high', 'mean_success_length', 'median_success_length',
               'p90_success_length', 'mean_success_time_s', 'median_success_time_s',
               'p90_success_time_s', 'checkpoint_id', 'training_step', 'protocol_id']
    writer = csv.DictWriter(stream, fieldnames=columns); writer.writeheader()
    for row in rows:
        writer.writerow({**{k: row[k] for k in columns if k in row},
            'ci95_low': row['wilson95'][0], 'ci95_high': row['wilson95'][1],
            **{f'{k}_success_length': v for k, v in row['success_length'].items()},
            **{f'{k}_success_time_s': v for k, v in row['success_time_s'].items()}})
    temp = folder / 'summary.csv.tmp'
    with temp.open('w', newline='') as out:
        out.write(stream.getvalue()); out.flush(); os.fsync(out.fileno())
    temp.replace(folder / 'summary.csv')


def collect(contract, state, folder):
    models, indices = [], []
    for model_key in contract['models']:
        selected = [i for i in contract['indices'] if base.key(contract['matrix']['cells'][i]) == model_key]
        if all(state['routes'].get(str(i), [{}])[-1].get('status') == 'complete' for i in selected):
            models.append(model_key); indices.extend(selected)
    if models == state.get('aggregated_models'):
        assert state['aggregated_episodes'] == len(indices) * 50
        assert set(state['aggregation_snapshot_sha256']) == {
            'summary.json', 'summary.csv', 'accepted-routes.json', 'aggregation-protocols.json'}
        for name, expected in state['aggregation_snapshot_sha256'].items():
            assert base.sha(folder / name) == expected, 'Published aggregation changed'
        return
    if not indices:
        return
    groups, expected, paths = {}, {}, set()
    for index in indices:
        row = contract['matrix']['cells'][index]; model_key = base.key(row)
        attempt = state['routes'][str(index)][-1]
        if model_key in INHERITED:
            assert attempt == contract['bootstrap_routes'][str(index)], 'Inherited route was replaced'
        verified = validate_cell(contract, index, attempt)
        assert verified['result_sha256'] == attempt['result_sha256']
        assert verified['artifact_sha256'] == attempt['artifact_sha256'], 'Accepted artifacts changed'
        path = attempt['result']; assert path not in paths, 'One result cannot fill multiple cells'
        paths.add(path); cfg = base.read(path)['config']
        protocol = contract['model_protocols'][model_key]
        validate_protocol(cfg['eval_protocol'], protocol)
        groups.setdefault(protocol, []).append(path)
        model = contract['models'][model_key]
        condition = (cfg['task'], row['H'], row['E'], row['mode'])
        value = {'checkpoint_id': model['checkpoint_id'], 'training_step': model['validation']['step'],
                 'protocol_id': protocol}
        assert expected.setdefault(condition, value) == value
    merged, group_evidence = [], {}
    for protocol, files in sorted(groups.items()):
        output = folder / 'protocol-groups' / protocol / 'summary.json'
        output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['bash', str(base.ROOT / 'scripts/pi05/run_python.sh'),
            str(base.ROOT / 'scripts/pi05/summarize.py'), *files, '--expected-episodes', '50',
            '--expected-protocol-id', protocol, '--output', str(output)],
            cwd=base.ROOT, check=True, stdout=subprocess.DEVNULL, timeout=600)
        rows = base.read(output); assert all(r['protocol_id'] == protocol for r in rows)
        merged.extend(rows)
        group_evidence[protocol] = {'cells': len(files), 'episodes': len(files) * 50,
                                   'summary': str(output), 'sha256': base.sha(output)}
    validate_summary_rows(merged, expected)
    assert sum(r['episodes'] for r in merged) == len(indices) * 50
    merged.sort(key=lambda r: (r['task'], r['H'], r['E'], r['mode']))
    base.save(folder / 'summary.json', merged); write_csv(folder, merged)
    base.save(folder / 'accepted-routes.json', {'contract_id': contract['contract_id'],
        'parent_contract_id': PARENT_ID,
        'cells': {str(i): state['routes'][str(i)][-1] for i in indices}})
    base.save(folder / 'aggregation-protocols.json', {'schema': 1, 'contract_id': contract['contract_id'],
        'model_protocols': contract['model_protocols'], 'groups': group_evidence,
        'episodes': len(indices) * 50, 'models': models,
        'note': 'Inherited results retain their original protocol. Pairing is strict across all H/mode/E of each task.'})
    state.update(aggregated_models=models, aggregated_episodes=len(indices) * 50,
                 aggregation_snapshot_sha256={name: base.sha(folder / name) for name in
                     ('summary.json', 'summary.csv', 'accepted-routes.json', 'aggregation-protocols.json')})
    print(f'AGGREGATED {len(models)} models {len(indices) * 50} episodes across {len(groups)} protocols', flush=True)


def submit_indices(contract, state, folder, indices):
    assert indices and indices == sorted(set(indices)) and set(indices).issubset(contract['indices'])
    assert all(base.key(contract['matrix']['cells'][i]) in NEW_MODELS for i in indices), 'Never rerun inherited results'
    assert base.pending_cells(indices, state) == indices
    sequence = len(list((folder / 'submissions').glob('*-intent.json')))
    intent = {'sequence': sequence, 'indices': indices, 'contract_id': contract['contract_id'],
              'job_name': f'reflex-v2-{contract["contract_id"][:12]}-{sequence}'}
    ip = folder / 'submissions' / f'{sequence:03d}-intent.json'
    command = ['sbatch', '--parsable', '--no-requeue', '--job-name=' + intent['job_name'],
        '--comment=reflex-recovery-' + contract['contract_id'],
        '--export=ALL,REFLEX_EVAL_PROTOCOL_ID=' + contract['eval_protocol']['protocol_id'],
        '--array=' + ','.join(map(str, indices)) + '%4',
        str(base.ROOT / 'scripts/pi05/versioned_recovery_cell.sbatch'), str(folder / 'contract.json'), str(ip)]
    receipt = base.durable_submit(folder / 'submissions', intent, command)
    base.record_receipt(state, receipt)
    print(f'SUBMITTED {receipt["job_id"]} cells={indices}', flush=True)


def activate():
    # Reuse the already-reviewed pause, accounting, watchdog and durable receipt loop.
    base.validate_contract = validate_contract
    base.validate_cell = validate_cell
    base.collect = collect
    base.submit_indices = submit_indices


def worker(contract_path, intent_path):
    contract_path, intent_path = Path(contract_path), Path(intent_path)
    contract = validate_contract(base.read(contract_path)); intent = base.read(intent_path)
    folder = Path(contract['folder'])
    assert contract_path.resolve().parent == folder
    assert intent_path.resolve() == folder / 'submissions' / f'{intent["sequence"]:03d}-intent.json'
    index = int(os.environ['SLURM_ARRAY_TASK_ID'])
    assert base.key(contract['matrix']['cells'][index]) in NEW_MODELS, 'Never rerun inherited results'
    base.worker(str(contract_path), str(intent_path))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path); parser.add_argument('--parent', type=Path)
    parser.add_argument('--validation', type=Path); parser.add_argument('--review', type=Path)
    parser.add_argument('--prepare', action='store_true'); parser.add_argument('--run', action='store_true')
    parser.add_argument('--worker', nargs=2); parser.add_argument('--reconcile', nargs=2, type=int)
    args = parser.parse_args(); activate()
    if args.worker:
        worker(*args.worker)
    elif args.prepare and all((args.folder, args.parent, args.validation, args.review)):
        print(json.dumps({'contract_id': prepare(args.folder, args.parent, args.validation, args.review)['contract_id']}))
    elif args.folder and args.run:
        assert base.read(args.folder / 'contract.json')['folder'] == str(args.folder.resolve())
        base.run(args.folder)
    elif args.folder and args.reconcile:
        base.reconcile(args.folder, *args.reconcile)
    else:
        parser.error('Choose --worker, --folder --run/--reconcile, or --prepare with parent/validation/review')


if __name__ == '__main__':
    main()
