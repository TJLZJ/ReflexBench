"""Fail-closed migration tests; real result files, no simulator or Slurm mutations."""
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import subprocess
import unittest
from unittest.mock import patch

import recovery_dispatcher as base
import versioned_recovery as versioned


def protocol(marker):
    value = {'schema': 1, 'openpi_commit': 'fixed', 'constants': {'delay_steps': 2},
             'files': {versioned.RESET_PATH: marker * 64, 'unchanged.py': 'c' * 64}}
    return {**value, 'protocol_id': base.digest(value)}


def fixture():
    matrix = base.read(base.ROOT / 'scripts/pi05/evaluation_matrix.json')
    models = {}
    for key in sorted(versioned.INHERITED | versioned.NEW_MODELS):
        task, horizon = key.split(':h'); cid = hashlib.sha256(key.encode()).hexdigest()
        models[key] = {'task': task, 'H': int(horizon), 'checkpoint_id': cid,
                       'destination': '/checkpoints/' + cid, 'validation': {'step': 1000}}
    indices = [i for i, row in enumerate(matrix['cells']) if base.key(row) in models]
    inherited = [i for i in indices if base.key(matrix['cells'][i]) in versioned.INHERITED]
    old, new = protocol('a'), protocol('b')
    contract = {'schema': 2, 'parent_contract_id': versioned.PARENT_ID, 'models': models,
        'matrix': matrix, 'indices': indices, 'bootstrap_models': sorted(versioned.INHERITED),
        'bootstrap_routes': {str(i): {'status': 'complete', 'job_id': 7, 'result': f'/old/{i}/results.json'} for i in inherited},
        'repair_first': [], 'max_parallel': 4, 'max_retries': 1,
        'startup_timeout_s': 1800, 'stall_timeout_s': 600,
        'inherited_protocol': old, 'eval_protocol': new,
        'model_protocols': {k: old['protocol_id'] if k in versioned.INHERITED else new['protocol_id'] for k in models}}
    return contract


def make_cell(contract, index, directory):
    row = contract['matrix']['cells'][index]; key = base.key(row); model = contract['models'][key]
    attempt = {'job_id': 77}
    folder = base.cell_folder(contract, index, attempt); folder.mkdir(parents=True)
    proto = contract['inherited_protocol'] if key in versioned.INHERITED else contract['eval_protocol']
    cfg = {'task': row['task'], 'eval_protocol': proto, 'policy_identity': {
        'task': row['task'], 'action_horizon': row['H'], 'checkpoint_id': model['checkpoint_id'],
        'checkpoint': model['destination'], 'training_step': 1000},
        'inference_mode': row['mode'], 'replan_steps': row['E'], 'seed': row['seed'],
        'action_horizon': row['H'], 'timing_protocol': 'controlled_steps_v1',
        'delay_steps': 2, 'ctrl_freq_hz': 25, 'num_envs': 1}
    episodes = [{'episode_seed': s, 'initial_state_sha256': f'initial-{s}',
                 'success': False, 'first_success_length': None, 'length': 2,
                 'physical_duration_s': .08, 'end_reason': 'timeout'}
                for s in range(row['seed'], row['seed'] + 50)]
    base.save(folder / 'results.json', {'config': cfg, 'episodes': episodes, 'metrics': {'total_episodes': 50}})
    base.save(folder / 'policy-stats.json', {'errors': 0, 'resets': 50, 'checkpoint': model['destination']})
    (folder / 'results.initial_states.jsonl').write_text(''.join(json.dumps({
        'episode_id': e['episode_seed'], 'sha256': e['initial_state_sha256']}) + '\n' for e in episodes))
    (folder / 'results.trace.jsonl').write_text('recorded-actions\n')
    for i in range(50):
        path = folder / 'videos' / str(i) / 'recording.mp4'
        path.parent.mkdir(parents=True); path.write_bytes(b'nonempty-test-video')
    return attempt, folder


class VersionedTests(unittest.TestCase):
    def test_scope_cannot_move_one_horizon_or_an_inherited_model_to_new_protocol(self):
        contract = fixture(); versioned.validate_scope(contract)
        contract['model_protocols']['ball_catching:h30'] = contract['eval_protocol']['protocol_id']
        with self.assertRaises(AssertionError): versioned.validate_scope(contract)

    def test_only_the_reviewed_reset_file_may_change(self):
        old, new = protocol('a'), protocol('b')
        self.assertEqual(versioned.protocol_changes(old, new), [versioned.RESET_PATH])
        new['constants']['delay_steps'] = 3
        new['protocol_id'] = base.digest({k: v for k, v in new.items() if k != 'protocol_id'})
        with self.assertRaises(AssertionError): versioned.protocol_changes(old, new)

    def test_real_old_and_new_cells_keep_distinct_protocols_and_sha(self):
        contract = fixture()
        old_index = next(i for i in contract['indices'] if base.key(contract['matrix']['cells'][i]) in versioned.INHERITED)
        new_index = next(i for i in contract['indices'] if base.key(contract['matrix']['cells'][i]) in versioned.NEW_MODELS)
        with tempfile.TemporaryDirectory() as temp, patch.object(base, 'OUTPUT', Path(temp)):
            old_attempt, old_folder = make_cell(contract, old_index, temp)
            new_attempt, _ = make_cell(contract, new_index, temp)
            accepted = versioned.validate_cell(contract, old_index, old_attempt)
            versioned.verify_artifacts(accepted)
            versioned.validate_cell(contract, new_index, new_attempt)
            # A broad 'new protocol for every result' is exactly what migration must reject.
            data = base.read(old_folder / 'results.json')
            data['config']['eval_protocol'] = contract['eval_protocol']
            base.save(old_folder / 'results.json', data)
            with self.assertRaises(ValueError): versioned.validate_cell(contract, old_index, old_attempt)
            with self.assertRaisesRegex(AssertionError, 'changed'): versioned.verify_artifacts(accepted)

    def test_partial_new_cell_and_modified_old_video_fail_acceptance(self):
        contract = fixture(); index = contract['indices'][0]
        with tempfile.TemporaryDirectory() as temp, patch.object(base, 'OUTPUT', Path(temp)):
            attempt, folder = make_cell(contract, index, temp)
            accepted = versioned.validate_cell(contract, index, attempt)
            (folder / 'videos/0/recording.mp4').write_bytes(b'changed')
            with self.assertRaisesRegex(AssertionError, 'artifact changed'): versioned.verify_artifacts(accepted)
            data = base.read(folder / 'results.json'); data['episodes'].pop()
            base.save(folder / 'results.json', data)
            with self.assertRaises(AssertionError): versioned.validate_cell(contract, index, attempt)

    def test_parent_rotation_is_quarantined_not_reused_and_old_history_survives(self):
        contract = fixture()
        parent = {**contract, 'contract_id': versioned.PARENT_ID}
        routes = {i: [copy.deepcopy(a)] for i, a in contract['bootstrap_routes'].items()}
        first = next(iter(routes)); routes[first].insert(0, {'status': 'failed', 'job_id': 6, 'slurm': ['TIMEOUT', '0:0']})
        rotation = next(i for i in contract['indices'] if contract['matrix']['cells'][i]['task'] == 'rotating_peg_insertion')
        routes[str(rotation)] = [{'status': 'complete', 'job_id': 198938, 'result': '/invalid/rotation'}]
        state = {'contract_id': versioned.PARENT_ID, 'status': 'paused', 'routes': routes,
                 'aggregated_models': sorted(versioned.INHERITED), 'aggregated_episodes': 14400}
        accepted = {'contract_id': versioned.PARENT_ID, 'cells': copy.deepcopy(contract['bootstrap_routes'])}
        before = copy.deepcopy(state)
        inherited, quarantine = versioned.split_parent(parent, state, accepted)
        self.assertEqual(len(inherited), 288)
        self.assertNotIn(str(rotation), inherited)
        self.assertEqual(quarantine[str(rotation)][0]['job_id'], 198938)
        self.assertEqual(len(inherited[first]), 2)
        self.assertEqual(state, before)
        state['routes'][first][-1]['job_id'] = 99
        with self.assertRaises(AssertionError): versioned.split_parent(parent, state, accepted)

    def test_inherited_results_cannot_be_resubmitted_even_if_state_is_missing(self):
        contract = fixture(); index = contract['indices'][0]
        with tempfile.TemporaryDirectory() as temp, patch.object(base, 'durable_submit') as submit:
            with self.assertRaisesRegex(AssertionError, 'Never rerun'):
                versioned.submit_indices(contract, {'routes': {}}, Path(temp), [index])
            submit.assert_not_called()

    def test_lost_contract_cannot_discard_submitted_attempts(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / 'new'; parent = Path(temp) / 'old'
            (folder / 'submissions').mkdir(parents=True)
            (folder / 'submissions/000-intent.json').write_text('{}')
            with self.assertRaisesRegex(AssertionError, 'lost contract'):
                versioned.prepare(folder, parent, '/missing/validation', '/missing/review')

    def test_queue_guard_rejects_parent_running_job_but_not_other_benchmark(self):
        state = {'routes': {'1': [{'job_id': 123}]}}
        with patch.object(base, 'execute', return_value='123_1|RUNNING\n456_2|RUNNING'):
            with self.assertRaisesRegex(AssertionError, 'queue entry'): versioned.queue_snapshot(state)
        with patch.object(base, 'execute', return_value='789_[1-3]|UNRECOGNIZED'):
            with self.assertRaisesRegex(AssertionError, 'queue entry'): versioned.queue_snapshot(state, {789})
        with patch.object(base, 'execute', return_value='456_2|RUNNING'):
            self.assertEqual(versioned.queue_snapshot(state)['queue'], [])

    def test_ambiguous_parent_receipt_blocks_migration(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp); (folder / 'submissions').mkdir()
            intent = {'contract_id': versioned.PARENT_ID, 'sequence': 0, 'indices': [423]}
            base.save(folder / 'submissions/000-intent.json', intent)
            with self.assertRaisesRegex(AssertionError, 'Ambiguous'): versioned.parent_journal(folder)
            base.save(folder / 'submissions/000-receipt.json', {**intent, 'job_id': 789})
            jobs, paths = versioned.parent_journal(folder)
            self.assertEqual(jobs, {789}); self.assertEqual(len(paths), 2)

    def test_summary_gate_rejects_protocol_relabelling_missing_or_duplicate_conditions(self):
        expected = {('Old', 10, 3, 'sync'): {'checkpoint_id': 'old', 'training_step': 1, 'protocol_id': 'old-proto'},
                    ('New', 30, 3, 'sync'): {'checkpoint_id': 'new', 'training_step': 2, 'protocol_id': 'new-proto'}}
        rows = [{**dict(zip(('task', 'H', 'E', 'mode'), k)), **v, 'episodes': 150,
                 'per_eval_seed': [{'seed': s, 'episodes': 50} for s in (10000, 20000, 30000)]}
                for k, v in expected.items()]
        versioned.validate_summary_rows(rows, expected)
        for invalid in (rows[:1], rows + rows[:1], [{**rows[0], 'protocol_id': 'new-proto'}, rows[1]]):
            with self.assertRaises(AssertionError): versioned.validate_summary_rows(invalid, expected)

    def test_native_review_must_bind_exact_passed_validation(self):
        old, new = protocol('a'), protocol('b')
        checks = {k: True for k in ('native_baseline_red', 'native_candidate_green', 'zero_physics_advance',
                  'rng_unchanged', 'partial_env_isolation', 'autoreset_paired', 'first_reset_nonpeg_fields_unchanged',
                  'instrumentation_transparent')}
        validation = {'schema': 1, 'status': 'passed', 'baseline_protocol_id': old['protocol_id'],
            'candidate_protocol_id': new['protocol_id'], 'changed_files': [versioned.RESET_PATH],
            'file_sha256': {versioned.RESET_PATH: {'baseline': 'a' * 64, 'candidate': 'b' * 64}},
            'checks': checks, 'artifact_sha256': {'/proof/native.json': 'd' * 64}}
        review = {'schema': 1, 'status': 'passed', 'validation_sha256': 'exact', 'candidate_protocol_id': new['protocol_id']}
        versioned.validate_native_evidence(validation, review, 'exact', old, new)
        with self.assertRaises(AssertionError): versioned.validate_native_evidence(validation, review, 'stale', old, new)
        validation['checks']['native_candidate_green'] = False
        with self.assertRaises(AssertionError): versioned.validate_native_evidence(validation, review, 'exact', old, new)

    @unittest.skipUnless((base.ROOT / '.pi05-venv/bin/python').exists(), 'Requires the project Linux runtime for real summarize.py')
    def test_real_two_protocol_aggregation_and_failed_pairing_do_not_publish_partial_merge(self):
        contract = fixture()
        chosen = {'ball_catching:h10', 'whack_a_mole:h10'}
        selected = [i for i in contract['indices'] if base.key(contract['matrix']['cells'][i]) in chosen]
        with tempfile.TemporaryDirectory() as temp, patch.object(base, 'OUTPUT', Path(temp) / 'artifacts'):
            folder = Path(temp) / 'merge'; folder.mkdir()
            state = {'routes': {}}; folders = {}
            for i in selected:
                attempt, cell = make_cell(contract, i, temp); folders[i] = cell
                attempt.update(versioned.validate_cell(contract, i, attempt), status='complete')
                state['routes'][str(i)] = [attempt]
                if base.key(contract['matrix']['cells'][i]) in versioned.INHERITED:
                    contract['bootstrap_routes'][str(i)] = copy.deepcopy(attempt)
            contract['contract_id'] = 'test-migration'
            versioned.collect(contract, state, folder)
            rows = base.read(folder / 'summary.json')
            self.assertEqual(len(rows), 12); self.assertEqual(state['aggregated_episodes'], 1800)
            self.assertEqual({r['protocol_id'] for r in rows}, {
                contract['inherited_protocol']['protocol_id'], contract['eval_protocol']['protocol_id']})
            self.assertIn('protocol_id', (folder / 'summary.csv').read_text().splitlines()[0])
            versioned.collect(contract, state, folder)  # The no-change fast path checks published hashes.
            before = base.sha(folder / 'summary.json')
            index = next(i for i in selected if base.key(contract['matrix']['cells'][i]) == 'whack_a_mole:h10')
            path = folders[index] / 'results.json'; data = base.read(path)
            data['episodes'][0]['initial_state_sha256'] = 'different-initial-state'
            base.save(path, data)
            path = folders[index] / 'results.initial_states.jsonl'
            initials = [json.loads(line) for line in path.read_text().splitlines()]
            initials[0]['sha256'] = 'different-initial-state'
            path.write_text(''.join(json.dumps(row) + '\n' for row in initials))
            state['routes'][str(index)][-1].update(versioned.validate_cell(contract, index, state['routes'][str(index)][-1]))
            state.pop('aggregated_models')
            with self.assertRaises(subprocess.CalledProcessError): versioned.collect(contract, state, folder)
            self.assertEqual(base.sha(folder / 'summary.json'), before)

    def test_prepare_interruption_before_contract_publication_is_resumable_without_submission(self):
        contract = fixture(); old, new = contract['inherited_protocol'], contract['eval_protocol']
        parent = {**contract, 'contract_id': versioned.PARENT_ID, 'eval_protocol': old}
        state = {'contract_id': versioned.PARENT_ID, 'status': 'paused',
                 'aggregated_models': sorted(versioned.INHERITED), 'aggregated_episodes': 14400,
                 'routes': {i: [copy.deepcopy(a)] for i, a in contract['bootstrap_routes'].items()}}
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve(); parent_folder = root / 'old'; parent_folder.mkdir(); folder = root / 'new'
            base.save(parent_folder / 'contract.json', parent)
            base.save(parent_folder / 'recovery-state.json', state)
            base.save(parent_folder / 'accepted-routes.json', {'contract_id': versioned.PARENT_ID, 'cells': contract['bootstrap_routes']})
            base.save(parent_folder / 'summary.json', [])
            (parent_folder / 'summary.csv').write_text('parent snapshot\n')
            base.save(parent_folder / 'ready-models.json', {'schema': 1, 'models': {}})
            artifact = root / 'native-report.json'; artifact.write_text('observed native evidence\n')
            checks = {k: True for k in ('native_baseline_red', 'native_candidate_green', 'zero_physics_advance',
                      'rng_unchanged', 'partial_env_isolation', 'autoreset_paired',
                      'first_reset_nonpeg_fields_unchanged', 'instrumentation_transparent')}
            validation = {'schema': 1, 'status': 'passed', 'baseline_protocol_id': old['protocol_id'],
                'candidate_protocol_id': new['protocol_id'], 'changed_files': [versioned.RESET_PATH],
                'file_sha256': {versioned.RESET_PATH: {'baseline': 'a' * 64, 'candidate': 'b' * 64}},
                'checks': checks, 'artifact_sha256': {str(artifact): base.sha(artifact)}}
            validation_path = root / 'validation.json'; base.save(validation_path, validation)
            review_path = root / 'review.json'; base.save(review_path, {'schema': 1, 'status': 'passed',
                'candidate_protocol_id': new['protocol_id'], 'validation_sha256': base.sha(validation_path)})
            real_save = base.save
            def interrupted_save(path, value):
                if Path(path) == folder / 'contract.json': raise RuntimeError('simulated preparation interruption')
                real_save(path, value)
            with patch.object(versioned, '_original_validate_contract', side_effect=lambda value, **_: value), \
                 patch.object(versioned, '_original_validate_cell'), patch.object(versioned, 'verify_artifacts'), \
                 patch.object(versioned, 'identity', return_value=new), \
                 patch.object(versioned, 'queue_snapshot', return_value={'queue': []}), \
                 patch.object(base, 'durable_submit') as submit:
                with patch.object(base, 'save', side_effect=interrupted_save):
                    with self.assertRaisesRegex(RuntimeError, 'interruption'):
                        versioned.prepare(folder, parent_folder, validation_path, review_path)
                self.assertFalse((folder / 'contract.json').exists())
                self.assertEqual(base.read(folder / 'recovery-state.json')['status'], 'prepared')
                result = versioned.prepare(folder, parent_folder, validation_path, review_path)
                self.assertEqual(result['schema'], 2)
                self.assertEqual(len(result['bootstrap_routes']), 288)
                submit.assert_not_called()


if __name__ == '__main__':
    unittest.main()
