"""Server-resident recovery; frozen evaluation semantics, explicit cell attempts.

Run in tmux on Slurm dev. Every simulation/inference process uses a GPU Slurm
allocation. Old output directories are immutable inputs, never resume targets.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time

from checkpoint_manifest import verify
from eval_protocol import identity, validate as validate_protocol
from progress_watchdog import run_monitored

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path('/shared/public') / os.environ.get('USER', 'jianzhongchen') / 'ReflexBench/pi05'
ACTIVE = {'PENDING', 'RUNNING', 'CONFIGURING', 'COMPLETING', 'SUSPENDED', 'REQUEUED', 'RESIZING'}
ORCHESTRATION = ('recovery_dispatcher.py', 'progress_watchdog.py', 'recovery_cell.sbatch')


def execute(command, timeout=120):
    result = subprocess.run(command, text=True, capture_output=True, timeout=timeout)
    if result.returncode:
        raise subprocess.CalledProcessError(result.returncode, command, result.stdout, result.stderr)
    return result.stdout.strip()


def read(path):
    return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def sha(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            checksum.update(chunk)
    return checksum.hexdigest()


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    with temp.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    temp.replace(path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def key(row):
    return f'{row["task"]}:h{row["H"]}'


def code_hashes():
    return {name: sha(ROOT / 'scripts/pi05' / name) for name in ORCHESTRATION}


def validate_contract(contract, current=True):
    assert contract['schema'] == 1
    assert contract['contract_id'] == digest({k: v for k, v in contract.items() if k != 'contract_id'})
    validate_protocol(contract['eval_protocol'])
    if current:
        assert identity() == contract['eval_protocol'], 'Frozen evaluation protocol changed'
        assert code_hashes() == contract['orchestration_sha256'], 'Recovery code changed after freezing'
    assert contract['max_parallel'] == 4 and contract['max_retries'] == 1
    assert len(contract['models']) == 15 and len(contract['indices']) == 432
    assert contract['repair_first'] == [141]
    assert contract['indices'] == [i for i, row in enumerate(contract['matrix']['cells'])
                                   if key(row) in contract['models']]
    return contract


def prepare(folder):
    folder = Path(folder).resolve(); path = folder / 'contract.json'
    if path.exists():
        return validate_contract(read(path))
    planned, bootstrap = read(folder / 'planned-models.json'), read(folder / 'state.json')
    models = {key(row): row for row in planned}
    assert len(models) == len(planned) == 15
    matrix = read(ROOT / 'scripts/pi05/evaluation_matrix.json')
    assert matrix == bootstrap['matrix'] and bootstrap['eval_protocol'] == identity()
    imported = {}
    for model_key, entry in bootstrap['models'].items():
        model = models[model_key]
        assert all(entry[k] == model[k] for k in ('checkpoint_id', 'destination'))
        expected = [i for i, row in enumerate(matrix['cells']) if key(row) == model_key]
        assert entry['indices'] == expected and entry.get('job_id')
        for index in expected:
            imported[str(index)] = {'job_id': entry['job_id'], 'status': 'submitted',
                                    'imported': True, 'sequence': None}
    assert len(imported) == 162 and len(bootstrap['models']) == 6
    for model_key, model in models.items():
        assert re.fullmatch(r'[0-9a-f]{64}', model['checkpoint_id'])
        assert Path(model['destination']) == OUTPUT / 'checkpoints/formal' / model['checkpoint_id']
        assert key(model) == model_key
    contract = {'schema': 1, 'models': models, 'matrix': matrix,
        'eval_protocol': bootstrap['eval_protocol'], 'orchestration_sha256': code_hashes(),
        'indices': [i for i, row in enumerate(matrix['cells']) if key(row) in models],
        'bootstrap_routes': imported, 'bootstrap_models': list(bootstrap['models']),
        'bootstrap_sha256': sha(folder / 'state.json'), 'max_parallel': 4, 'max_retries': 1,
        'repair_first': [141], 'startup_timeout_s': 1800, 'stall_timeout_s': 600}
    contract['contract_id'] = digest(contract)
    validate_contract(contract); save(path, contract)
    return contract


def validate_ready(models, ready):
    if ready.get('schema') != 1:
        raise ValueError('Unknown ready registry schema')
    for model_key, item in ready['models'].items():
        if model_key not in models or any(item.get(k) != models[model_key][k]
                for k in ('task', 'H', 'checkpoint_id', 'destination')):
            raise ValueError('Ready registry disagrees with frozen model: ' + model_key)


def pending_cells(indices, state):
    return [i for i in indices if not state['routes'].get(str(i)) or
            state['routes'][str(i)][-1]['status'] == 'failed']


def result_paths(indices, state):
    paths = []
    for index in indices:
        latest = state['routes'][str(index)][-1]
        if latest['status'] != 'complete':
            raise ValueError(f'Cell {index} has no complete selected attempt')
        paths.append(latest['result'])
    return paths


def record_receipt(state, receipt):
    for index in receipt['indices']:
        history = state['routes'].setdefault(str(index), [])
        previous = [a for a in history if a.get('sequence') == receipt['sequence']]
        if previous:
            if len(previous) != 1 or previous[0]['job_id'] != receipt['job_id']:
                raise ValueError('Receipt job identity changed')
            continue
        if history and history[-1]['status'] != 'failed':
            raise ValueError(f'Cannot resubmit complete or active cell {index}')
        history.append({'status': 'submitted', 'job_id': receipt['job_id'],
                        'sequence': receipt['sequence'], 'imported': False})


def durable_submit(folder, intent, command):
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    stem = f'{intent["sequence"]:03d}'
    ip, rp = folder / (stem + '-intent.json'), folder / (stem + '-receipt.json')
    if rp.exists():
        receipt = read(rp); assert all(receipt[k] == v for k, v in intent.items())
        return receipt
    if ip.exists():
        raise RuntimeError(f'Uncertain submission; reconcile {ip} before resuming')
    save(ip, intent)
    job = execute(command, timeout=60).split(';')[0]
    if not job.isdigit():
        raise RuntimeError('Uncertain submission: unrecognized sbatch receipt')
    receipt = {**intent, 'job_id': int(job), 'submitted_at_unix': time.time()}
    save(rp, receipt)
    return receipt


def cell_folder(contract, index, attempt):
    row = contract['matrix']['cells'][index]
    return OUTPUT / 'evaluations' / (f'{attempt["job_id"]}_{index}-'
        f'{row["task"]}-{row["mode"]}-e{row["E"]}-seed{row["seed"]}')


def validate_cell(contract, index, attempt):
    row = contract['matrix']['cells'][index]; model = contract['models'][key(row)]
    folder = cell_folder(contract, index, attempt)
    path = folder / 'results.json'; data, stats = read(path), read(folder / 'policy-stats.json')
    cfg, episodes = data['config'], data['episodes']
    validate_protocol(cfg['eval_protocol'], contract['eval_protocol']['protocol_id'])
    ident = cfg['policy_identity']
    assert (ident['task'], ident['action_horizon'], ident['checkpoint_id'], ident['checkpoint']) == (
        row['task'], row['H'], model['checkpoint_id'], model['destination'])
    assert ident['training_step'] == model['validation']['step']
    assert (cfg['inference_mode'], cfg['replan_steps'], cfg['seed'], cfg['action_horizon']) == (
        row['mode'], row['E'], row['seed'], row['H'])
    assert cfg['timing_protocol'] == 'controlled_steps_v1' and cfg['delay_steps'] == 2
    assert cfg['ctrl_freq_hz'] == 25 and cfg['num_envs'] == 1
    assert len(episodes) == row['episodes'] == data['metrics']['total_episodes'] == 50
    assert [r['episode_seed'] for r in episodes] == list(range(row['seed'], row['seed'] + 50))
    assert stats['errors'] == 0 and stats['resets'] == 50 and stats['checkpoint'] == model['destination']
    videos = list((folder / 'videos').glob('*/*.mp4'))
    assert len(videos) == 50 and all(p.stat().st_size > 0 for p in videos)
    initials = [json.loads(line) for line in (folder / 'results.initial_states.jsonl').read_text().splitlines()]
    assert len(initials) == 50
    assert [(r['episode_id'], r['sha256']) for r in initials] == [
        (r['episode_seed'], r['initial_state_sha256']) for r in episodes]
    artifacts = [path, folder / 'policy-stats.json', folder / 'results.initial_states.jsonl',
                 folder / 'results.trace.jsonl', *sorted(videos)]
    return {'result': str(path), 'result_sha256': sha(path), 'episodes': 50,
            'artifact_sha256': {str(p.relative_to(folder)): sha(p) for p in artifacts},
            'accepted_at_unix': time.time(), 'videos': len(videos)}


def accounting(jobs):
    if not jobs:
        return {}
    output = execute(['sacct', '-j', ','.join(map(str, sorted(jobs))), '--array', '--allocations',
        '--noheader', '--parsable2', '--format=JobID%64,State%32,ExitCode'], timeout=60)
    states = {}
    for line in output.splitlines():
        job, status, code, *_ = line.split('|')
        match = re.fullmatch(r'(\d+)_(\d+)', job)
        if match and int(match[1]) in jobs:
            states[(int(match[1]), int(match[2]))] = (status, code)
        elif any(job.startswith(str(j) + '_') for j in jobs):
            raise RuntimeError('Unexpanded Slurm array accounting: ' + line)
    return states


def refresh(contract, state):
    pending = [(int(i), history[-1]) for i, history in state['routes'].items()
               if history[-1]['status'] == 'submitted']
    states = accounting({a['job_id'] for _, a in pending})
    for index, attempt in pending:
        result = states.get((attempt['job_id'], index))
        if result is None:  # sacct visibility can lag sbatch; never submit again.
            continue
        status, code = result; attempt['slurm'] = [status, code]
        if status in ACTIVE:
            continue
        if status == 'COMPLETED' and code == '0:0':
            attempt.update(validate_cell(contract, index, attempt), status='complete')
        else:
            attempt['status'] = 'failed'
            wp = cell_folder(contract, index, attempt) / 'watchdog/watchdog-result.json'
            attempt['watchdog'] = read(wp) if wp.exists() else None


def retry_allowed(index, history, contract):
    if len(history) > contract['max_retries']:
        return False
    last = history[-1]
    if last.get('imported'):
        return index in contract['repair_first'] and last.get('slurm', [None])[0] == 'TIMEOUT'
    return (last.get('watchdog') or {}).get('status') in ('stalled', 'startup_timeout')


def collect(contract, state, folder):
    complete_models, indices = [], []
    for model_key in contract['models']:
        selected = [i for i in contract['indices'] if key(contract['matrix']['cells'][i]) == model_key]
        if all(state['routes'].get(str(i), [{}])[-1].get('status') == 'complete' for i in selected):
            complete_models.append(model_key); indices.extend(selected)
    if complete_models == state.get('aggregated_models') or not indices:
        return
    files = result_paths(indices, state)
    for index, path in zip(indices, files):
        attempt = state['routes'][str(index)][-1]
        assert sha(path) == attempt['result_sha256']
        for relative, expected in attempt['artifact_sha256'].items():
            assert sha(Path(path).parent / relative) == expected, 'Accepted artifact changed'
    output = folder / 'summary.json'
    command = ['bash', str(ROOT / 'scripts/pi05/run_python.sh'), str(ROOT / 'scripts/pi05/summarize.py'),
        *files, '--expected-episodes', '50', '--expected-protocol-id',
        contract['eval_protocol']['protocol_id'], '--output', str(output)]
    subprocess.run(command, cwd=ROOT, check=True, stdout=subprocess.DEVNULL, timeout=600)
    rows = read(output); assert sum(r['episodes'] for r in rows) == len(indices) * 50
    save(folder / 'accepted-routes.json', {'contract_id': contract['contract_id'],
         'cells': {str(i): state['routes'][str(i)][-1] for i in indices}})
    state.update(aggregated_models=complete_models, aggregated_episodes=len(indices) * 50)
    print(f'AGGREGATED {len(complete_models)} models {len(indices) * 50} episodes', flush=True)


def ingest_receipts(contract, state, folder):
    for path in sorted((folder / 'submissions').glob('*-intent.json')):
        intent = read(path); assert intent['contract_id'] == contract['contract_id']
        rp = path.with_name(path.name.replace('-intent.json', '-receipt.json'))
        if not rp.exists():
            raise RuntimeError('Uncertain submission; reconcile ' + str(path))
        receipt = read(rp); assert all(receipt[k] == v for k, v in intent.items())
        record_receipt(state, receipt)


def submit_indices(contract, state, folder, indices):
    assert indices and indices == sorted(set(indices)) and set(indices).issubset(contract['indices'])
    assert pending_cells(indices, state) == indices, 'Cannot resubmit complete or active cells'
    sequence = len(list((folder / 'submissions').glob('*-intent.json')))
    intent = {'sequence': sequence, 'indices': indices, 'contract_id': contract['contract_id'],
              'job_name': f'reflex-r-{contract["contract_id"][:12]}-{sequence}'}
    ip = folder / 'submissions' / f'{sequence:03d}-intent.json'
    command = ['sbatch', '--parsable', '--no-requeue', '--job-name=' + intent['job_name'],
        '--comment=reflex-recovery-' + contract['contract_id'],
        '--export=ALL,REFLEX_EVAL_PROTOCOL_ID=' + contract['eval_protocol']['protocol_id'],
        '--array=' + ','.join(map(str, indices)) + '%4',
        str(ROOT / 'scripts/pi05/recovery_cell.sbatch'), str(folder / 'contract.json'), str(ip)]
    receipt = durable_submit(folder / 'submissions', intent, command)
    record_receipt(state, receipt)
    print(f'SUBMITTED {receipt["job_id"]} cells={indices}', flush=True)


def run(folder):
    assert os.environ.get('TMUX'), 'Run the dispatcher inside remote tmux'
    folder = Path(folder).resolve(); contract = validate_contract(read(folder / 'contract.json'))
    lock = (folder / 'dispatcher.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    path = folder / 'recovery-state.json'
    state = read(path) if path.exists() else {'schema': 1, 'contract_id': contract['contract_id'],
        'routes': {i: [dict(a)] for i, a in contract['bootstrap_routes'].items()}, 'verified_models': []}
    assert state['contract_id'] == contract['contract_id']
    cancelled = False
    def cancel(_signal, _frame):
        nonlocal cancelled
        cancelled = True
    handlers = {sig: signal.signal(sig, cancel) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        while True:
            if cancelled:
                state.update(status='paused', updated_at_unix=time.time(),
                             pause_note='Dispatcher stopped; existing Slurm attempts remain tracked')
                save(path, state); return
            validate_contract(contract); ingest_receipts(contract, state, folder)
            try:
                refresh(contract, state)
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
                state.update(status='waiting_accounting', error=str(exc), updated_at_unix=time.time())
                save(path, state); time.sleep(30); continue
            state.pop('error', None); collect(contract, state, folder)
            if len(state.get('aggregated_models', [])) == len(contract['models']):
                state.update(status='complete', updated_at_unix=time.time()); save(path, state); return
            rp = folder / 'ready-models.json'
            ready = read(rp) if rp.exists() else {'schema': 1, 'models': {}}
            validate_ready(contract['models'], ready)
            ready_keys = set(contract['bootstrap_models']) | set(ready['models'])
            busy = any(a[-1]['status'] == 'submitted' for a in state['routes'].values())
            selected = []
            if not busy:
                selected = pending_cells(contract['repair_first'], state)
                if not selected:
                    for model_key in contract['models']:
                        if model_key in ready_keys:
                            cells = [i for i in contract['indices'] if key(contract['matrix']['cells'][i]) == model_key]
                            selected = pending_cells(cells, state)
                            if selected:
                                break
                for index in selected:
                    history = state['routes'].get(str(index), [])
                    if history and not retry_allowed(index, history, contract):
                        raise RuntimeError(f'Cell {index} requires inspection after failed attempt: {history[-1]}')
                if selected:
                    model_key = key(contract['matrix']['cells'][selected[0]])
                    if model_key not in state['verified_models']:
                        model = contract['models'][model_key]; info = verify(model['destination'])
                        assert info['checkpoint_id'] == model['checkpoint_id']
                        assert info['training_step'] == model['validation']['step']
                        state['verified_models'].append(model_key); save(path, state)
                    if not cancelled:
                        submit_indices(contract, state, folder, selected)
            state.update(status='evaluating' if busy or selected else 'waiting_checkpoints', updated_at_unix=time.time())
            save(path, state); time.sleep(30)
    except BaseException as exc:
        state.update(status='needs_attention', error=str(exc), updated_at_unix=time.time())
        save(path, state); raise
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)


def worker(contract_path, intent_path):
    contract, intent = validate_contract(read(contract_path)), read(intent_path)
    assert intent['contract_id'] == contract['contract_id']
    assert os.environ['SLURM_JOB_NAME'] == intent['job_name']
    index = int(os.environ['SLURM_ARRAY_TASK_ID'])
    assert index in intent['indices'] and index in contract['indices']
    row = contract['matrix']['cells'][index]; model = contract['models'][key(row)]
    attempt = {'job_id': int(os.environ['SLURM_ARRAY_JOB_ID'])}
    folder = cell_folder(contract, index, attempt)
    assert not folder.exists(), 'A new attempt must never overwrite an old output directory'
    folder.mkdir(parents=True)
    command = ['bash', str(ROOT / 'scripts/pi05/evaluate.sbatch'), model['destination'],
               row['mode'], str(row['E']), str(row['seed']), str(row['episodes'])]
    result = run_monitored(command, folder / 'results.trace.jsonl', folder / 'watchdog',
        startup_timeout=contract['startup_timeout_s'], stall_timeout=contract['stall_timeout_s'])
    if result['status'] == 'completed':
        save(folder / 'recovery-acceptance.json', validate_cell(contract, index, attempt)); return
    raise SystemExit(124 if result['status'] in ('stalled', 'startup_timeout') else 1)


def reconcile(folder, sequence, job):
    folder = Path(folder).resolve(); contract = validate_contract(read(folder / 'contract.json'))
    lock = (folder / 'dispatcher.lock').open('a'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    intent = read(folder / 'submissions' / f'{sequence:03d}-intent.json')
    rp = folder / 'submissions' / f'{sequence:03d}-receipt.json'
    assert not rp.exists() and intent['contract_id'] == contract['contract_id']
    output = execute(['sacct', '-j', str(job), '--array', '--allocations', '--noheader', '--parsable2',
                      '--format=JobID%64,JobName%128,Comment%128'])
    indices = []
    for line in output.splitlines():
        jid, name, comment, *_ = line.split('|'); match = re.fullmatch(str(job) + r'_(\d+)', jid)
        if match:
            assert name == intent['job_name'] and comment == 'reflex-recovery-' + contract['contract_id']
            indices.append(int(match[1]))
    assert sorted(indices) == intent['indices']
    save(rp, {**intent, 'job_id': job, 'reconciled_at_unix': time.time()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--worker', nargs=2, metavar=('CONTRACT', 'INTENT'))
    parser.add_argument('--reconcile', nargs=2, type=int, metavar=('SEQUENCE', 'JOB'))
    args = parser.parse_args()
    if args.worker:
        worker(*args.worker)
    elif args.folder and args.prepare:
        print(json.dumps({'contract_id': prepare(args.folder)['contract_id']}))
    elif args.folder and args.reconcile:
        reconcile(args.folder, *args.reconcile)
    elif args.folder and args.run:
        run(args.folder)
    else:
        parser.error('Choose --worker, or --folder with --prepare/--run/--reconcile')


if __name__ == '__main__':
    main()
