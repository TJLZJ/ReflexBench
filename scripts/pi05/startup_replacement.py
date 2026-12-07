"""Explicit, reviewed replacement of one allocation that never entered evaluation.

The original contract and failures remain immutable. Only cell454 may have three
submissions, of which at most two entered evaluation. This is an explicit budget
supplement, not a reinterpretation of the original two-submission limit.
"""
import argparse
import copy
import fcntl
from pathlib import Path
import re
import signal
import time

import memguard_recovery as placement

base, v2 = placement.base, placement.v2
TARGET = 454
WHACK = {'whack_a_mole:h10', 'whack_a_mole:h30', 'whack_a_mole:h50'}


class SubmissionCancelled(RuntimeError):
    pass


class CancellationSignals:
    """Observe the handlers installed by the frozen loop without editing it."""
    SIGTERM, SIGINT = signal.SIGTERM, signal.SIGINT

    def __init__(self):
        self.cancelled = False

    def signal(self, number, handler):
        if callable(handler):
            def observed(sig, frame):
                self.cancelled = True
                handler(sig, frame)
            return signal.signal(number, observed)
        return signal.signal(number, handler)


def exact_history(history):
    assert len(history) == 2
    for attempt, job, sequence, code in zip(history, (202583, 204843), (1, 2), ('0:9', '124:0')):
        assert attempt['job_id'] == job and attempt['sequence'] == sequence
        assert attempt['status'] == 'failed' and attempt['slurm'] == ['FAILED', code]
        assert attempt['imported'] is False
    assert history[0]['watchdog'] is None
    assert history[1]['watchdog']['status'] == 'stalled'


def retry_allowed(profile, index, history, contract):
    if placement.retry_allowed(profile['placement_profile'], index, history, contract):
        return True
    if index != TARGET or profile['target_index'] != TARGET or len(history) != 2:
        return False
    try:
        exact_history(history)
    except (AssertionError, KeyError, TypeError):
        return False
    return history == profile['expected_history']


def decorate_submission(profile, intent, command):
    intent, command = placement.decorate_submission(profile['placement_profile'], intent, command)
    applies = TARGET in intent['indices']
    if applies:
        assert intent['indices'] == [TARGET], 'Never combine a budget exception with other cells'
        command = ['--exclude=node2,node4' if x == '--exclude=node4' else x for x in command]
        intent.update(startup_replacement_id=profile['profile_id'],
                      placement_profile_id=profile['profile_id'],
                      parent_placement_profile_id=profile['placement_profile']['profile_id'],
                      placement_wrapper_sha256=profile['wrapper_sha256'],
                      placement_exclude_nodes=['node2', 'node4'],
                      budget_supplement={'index': TARGET, 'max_submissions': 3, 'max_effective_evaluations': 2})
    intent.update(recovery_supplement_id=profile['profile_id'],
                  recovery_supplement_wrapper_sha256=profile['wrapper_sha256'], command=command)
    return intent, command


def accounting():
    command = ['sacct', '-j', '202583,204843', '--array', '--allocations', '--noheader', '--parsable2',
               '--format=JobID%64,State%32,ExitCode,NodeList%64,Elapsed,Comment%256']
    raw = placement.ORIGINAL_EXECUTE(command); records = {}
    for line in raw.splitlines():
        job, status, code, node, elapsed, comment, *_ = line.split('|')
        assert re.fullmatch(r'(202583|204843)_\d+', job)
        assert job not in records
        records[job] = {'job': job, 'status': status, 'exit_code': code, 'node': node,
                        'elapsed': elapsed, 'comment': comment.strip()}
    expected = {f'202583_{i}' for i in range(450, 486)} | {f'204843_{i}' for i in (*range(452, 464), 481)}
    assert set(records) == expected, 'Incomplete or ambiguous accounting'
    assert all(row['status'] not in base.ACTIVE for row in records.values()), 'Wait until all allocations are terminal'
    for i in (*range(452, 464), 481):
        row = records[f'204843_{i}']
        assert (row['status'], row['exit_code']) == (('FAILED', '124:0') if i == TARGET else ('COMPLETED', '0:0')), row
    first = records['202583_454']
    assert placement.memguard_row({**first, 'index': TARGET, 'job_id': 202583})
    return {'command': command, 'stdout': raw, 'records': records, 'checked_at_unix': time.time()}


def zero_start(contract, parent_profile):
    evidence = parent_profile['failures']['202583_454']
    folder = Path(evidence['output_folder'])
    assert placement.failure_files(folder) == evidence['output_sha256']
    inventory = {str(p.relative_to(folder)) for p in folder.rglob('*') if p.is_file()}
    assert inventory == {'server.log', 'watchdog/resource-samples.jsonl'}
    assert (folder / 'server.log').stat().st_size == 0
    absent = ['server-ready.json', 'policy-info.json', 'results.initial_states.jsonl',
              'results.trace.jsonl', 'results.json', 'policy-stats.json', 'videos']
    assert all(not (folder / name).exists() for name in absent)
    log = base.OUTPUT / 'logs' / f'reflex-v2-{placement.CONTRACT_ID[:12]}-1-202583_454.log'
    assert log.stat().st_size == 0
    import json
    samples = [json.loads(line) for line in (folder / 'watchdog/resource-samples.jsonl').read_text().splitlines()]
    assert len(samples) == 2
    assert all(sample['gpu']['returncode'] == 0 and
               sample['gpu']['stdout'].strip().split(', ')[1:] == ['1 MiB', '49140 MiB', '0 %'] for sample in samples)
    gates = {name: contract['eval_protocol']['files'][name] for name in
             ('scripts/pi05/evaluate.sbatch', 'scripts/pi05/policy_server.py')}
    assert all(base.sha(base.ROOT / name) == checksum for name, checksum in gates.items())
    return {'status': 'verified_zero_start', 'absent_paths': absent,
            'inventory_sha256': evidence['output_sha256'], 'slurm_log_sha256': base.sha(log),
            'frozen_gate_sha256': gates,
            'basis': 'Frozen evaluator invokes run-sim6 only after persistent server-ready.json and validated /info. '
                     'Server prints READY with flush then writes that sentinel; neither path deletes it. '
                     'Both are absent, both logs empty, and both GPU samples show 1MiB/0%.'}


def validate_profile(profile, path):
    assert profile['schema'] == 1 and profile['contract_id'] == placement.CONTRACT_ID
    assert profile['profile_id'] == base.digest({k: v for k, v in profile.items() if k != 'profile_id'})
    assert profile['profile_file'] == str(Path(path).resolve())
    assert profile['wrapper_sha256'] == base.sha(Path(__file__))
    assert profile['target_index'] == TARGET and profile['max_submissions'] == 3
    assert profile['max_effective_evaluations'] == 2 and profile['replacement_exclude_nodes'] == ['node2', 'node4']
    assert profile['default_exclude_nodes'] == ['node4']
    assert profile['original_contract_max_retries_unchanged'] == 1
    assert set(profile['preserved_h50_cells']) == {str(i) for i in range(450, 486) if i != TARGET}
    exact_history(profile['expected_history'])
    contract = v2.validate_contract(base.read(Path(profile['folder']) / 'contract.json'))
    assert contract['max_retries'] == 1
    placement.reviewed(profile['placement_profile'], Path(profile['placement_profile_path']), Path(profile['placement_review_path']))
    assert zero_start(contract, profile['placement_profile']) == profile['zero_start_proof']
    for file, checksum in profile['evidence_sha256'].items():
        assert base.sha(file) == checksum, 'Sealed replacement evidence changed: ' + file
    for index, attempt in profile['preserved_h50_cells'].items():
        v2.verify_artifacts(attempt)
    return contract


def prepare(folder, profile_path, placement_path, placement_review):
    folder, profile_path = Path(folder).resolve(), Path(profile_path).resolve()
    assert not profile_path.exists()
    with (folder / 'dispatcher.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        contract = v2.validate_contract(base.read(folder / 'contract.json'))
        state = base.read(folder / 'recovery-state.json')
        assert state['status'] in ('needs_attention', 'paused')
        assert not any(h[-1]['status'] == 'submitted' for h in state['routes'].values())
        snapshot = accounting()  # All of 204843 must be terminal before sealing.
        history = state['routes'][str(TARGET)]; exact_history(history)
        assert all(len(h) <= 2 for h in state['routes'].values())
        model = 'rotating_peg_insertion:h50'
        indices = [i for i in contract['indices'] if base.key(contract['matrix']['cells'][i]) == model]
        assert indices == list(range(450, 486))
        preserved = {str(i): copy.deepcopy(state['routes'][str(i)][-1]) for i in indices if i != TARGET}
        assert all(a['status'] == 'complete' for a in preserved.values())
        for index, attempt in preserved.items():
            row = snapshot['records'][f'{attempt["job_id"]}_{index}']
            assert (row['status'], row['exit_code']) == ('COMPLETED', '0:0')
            v2.verify_artifacts(attempt); v2.validate_cell(contract, int(index), attempt)
        assert not any(state['routes'].get(str(i)) for i in contract['indices']
                       if base.key(contract['matrix']['cells'][i]) in WHACK)
        parent = base.read(placement_path); placement.reviewed(parent, placement_path, placement_review)
        proof = zero_start(contract, parent)
        second_folder = base.cell_folder(contract, TARGET, history[1])
        second_files = placement.failure_files(second_folder)
        assert (second_folder / 'results.initial_states.jsonl').is_file()
        profile_path.parent.mkdir(parents=True, exist_ok=True)
        snapshots = {}
        for name in ('recovery-state.json', 'accepted-routes.json', 'summary.json', 'aggregation-protocols.json'):
            dest = profile_path.parent / ('before-' + name); assert not dest.exists()
            dest.write_bytes((folder / name).read_bytes()); snapshots[str(dest)] = base.sha(dest)
        snap_path = profile_path.parent / 'terminal-accounting.json'; assert not snap_path.exists()
        base.save(snap_path, snapshot); snapshots[str(snap_path)] = base.sha(snap_path)
        for path in (Path(placement_path), Path(placement_review), folder / 'contract.json',
                     folder / 'submissions/001-intent.json', folder / 'submissions/001-receipt.json',
                     folder / 'submissions/002-intent.json', folder / 'submissions/002-receipt.json'):
            snapshots[str(path.resolve())] = base.sha(path)
        snapshots.update(second_files)
        profile = {'schema': 1, 'folder': str(folder), 'profile_file': str(profile_path),
                   'contract_id': contract['contract_id'], 'target_index': TARGET,
                   'max_submissions': 3, 'max_effective_evaluations': 2,
                   'original_contract_max_retries_unchanged': contract['max_retries'],
                   'replacement_exclude_nodes': ['node2', 'node4'], 'default_exclude_nodes': ['node4'],
                   'wrapper_sha256': base.sha(Path(__file__)), 'expected_history': copy.deepcopy(history),
                   'placement_profile': parent, 'placement_profile_path': str(Path(placement_path).resolve()),
                   'placement_review_path': str(Path(placement_review).resolve()),
                   'zero_start_proof': proof, 'preserved_h50_cells': preserved,
                   'evidence_sha256': snapshots, 'created_at_unix': time.time(),
                   'disclosure': 'Cell454 alone may have three total submissions and at most two effective evaluations. '
                                 'Its original FAILED0:9 and FAILED124:0 records remain unchanged. '
                                 'This explicitly supplements, rather than rewrites, the original budget.'}
        profile['profile_id'] = base.digest(profile); base.save(profile_path, profile)
        validate_profile(profile, profile_path); return profile


def audit_budget(profile, state):
    history = state['routes'][str(TARGET)]
    assert len(history) in (2, 3) and history[:2] == profile['expected_history']
    for index, items in state['routes'].items():
        if int(index) != TARGET:
            assert len(items) <= 2, 'Another cell exceeded its original budget'
    return {'schema': 1, 'contract_id': profile['contract_id'], 'supplement_id': profile['profile_id'],
            'target_index': TARGET, 'total_submissions': len(history),
            'effective_evaluation_attempts_upper_bound': len(history) - 1,
            'zero_start_allocation': '202583_454', 'other_cells_with_more_than_two_submissions': [],
            'selected_attempt': copy.deepcopy(history[-1]), 'history': copy.deepcopy(history)}


def reviewed(profile, path, review_path):
    contract = validate_profile(profile, path); review = base.read(review_path)
    assert review['schema'] == 1 and review['status'] == 'passed'
    assert review['profile_sha256'] == base.sha(path) and review['profile_id'] == profile['profile_id']
    assert review['wrapper_sha256'] == profile['wrapper_sha256']
    return contract


def run(profile, path, review_path):
    contract = reviewed(profile, path, review_path); folder = Path(profile['folder'])
    supplement_sha, review_sha = base.sha(path), base.sha(review_path)
    state = base.read(folder / 'recovery-state.json')
    base.ingest_receipts(contract, state, folder)  # Missing/uncertain receipts fail closed before execution.
    audit_budget(profile, state)
    if len(state['routes'][str(TARGET)]) == 3:
        attempt = state['routes'][str(TARGET)][-1]
        receipt = base.read(folder / 'submissions' / f'{attempt["sequence"]:03d}-receipt.json')
        assert receipt['job_id'] == attempt['job_id'] and receipt['indices'] == [TARGET]
        assert receipt['startup_replacement_id'] == profile['profile_id']
        assert receipt['placement_profile_id'] == profile['profile_id']
        assert receipt['placement_wrapper_sha256'] == profile['wrapper_sha256']
        assert receipt['recovery_supplement_sha256'] == supplement_sha
        assert receipt['recovery_supplement_review_sha256'] == review_sha
        assert receipt['budget_supplement'] == {'index': TARGET, 'max_submissions': 3, 'max_effective_evaluations': 2}
        assert '--exclude=node2,node4' in receipt['command'] and '--array=454%4' in receipt['command']
    v2.activate()
    cancellation = CancellationSignals()
    old_signal_module, old_execute = base.signal, base.execute
    old_handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGTERM, signal.SIGINT)}
    base.signal = cancellation
    def guarded_execute(command, timeout=120):
        if command[0] == 'sbatch' and cancellation.cancelled:
            raise SubmissionCancelled('Cancelled before sbatch; an existing intent requires reconciliation')
        return old_execute(command, timeout=timeout)
    base.execute = guarded_execute
    base.retry_allowed = lambda i, h, c: retry_allowed(profile, i, h, c)
    def submit(directory, intent, command):
        validate_profile(profile, path)
        if cancellation.cancelled:
            raise SubmissionCancelled('Cancelled during evidence validation; no new allocation submitted')
        live = base.read(folder / 'recovery-state.json'); audit_budget(profile, live)
        # v2 selects only the target or later whack models. The exception never applies to others.
        assert intent['indices'] == [TARGET] or all(
            base.key(contract['matrix']['cells'][i]) in WHACK for i in intent['indices'])
        if intent['indices'] == [TARGET]:
            assert live['routes'][str(TARGET)] == profile['expected_history'], 'Replacement already used'
        intent, command = decorate_submission(profile, intent, command)
        intent.update(recovery_supplement_sha256=supplement_sha,
                      recovery_supplement_review_sha256=review_sha)
        return placement.ORIGINAL_SUBMIT(directory, intent, command)
    base.durable_submit = submit
    try:
        base.run(folder)
    except SubmissionCancelled as exc:
        current = base.read(folder / 'recovery-state.json')
        current.update(status='paused', pause_note=str(exc), updated_at_unix=time.time())
        base.save(folder / 'recovery-state.json', current)
    finally:
        base.signal, base.execute = old_signal_module, old_execute
        for sig, handler in old_handlers.items():
            signal.signal(sig, handler)
        current = base.read(folder / 'recovery-state.json')
        try:
            base.ingest_receipts(contract, current, folder)
        except RuntimeError as exc:
            report = {'schema': 1, 'status': 'uncertain_submission', 'error': str(exc),
                      'contract_id': profile['contract_id'], 'supplement_id': profile['profile_id']}
        else:
            report = {**audit_budget(profile, current), 'status': 'verified'}
        report.update(state_status=current['status'], state_sha256=base.sha(folder / 'recovery-state.json'),
                      supplement_sha256=base.sha(path), review_sha256=base.sha(review_path))
        base.save(folder / 'startup-replacement-budget.json', report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--folder', type=Path)
    parser.add_argument('--placement-profile', type=Path); parser.add_argument('--placement-review', type=Path)
    parser.add_argument('--review', type=Path)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--prepare', action='store_true'); choice.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if args.prepare:
        assert args.folder and args.placement_profile and args.placement_review
        print(prepare(args.folder, args.profile, args.placement_profile, args.placement_review)['profile_id'])
    else:
        assert args.review; run(base.read(args.profile), args.profile, args.review)


if __name__ == '__main__':
    main()
