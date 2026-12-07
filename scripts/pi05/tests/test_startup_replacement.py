import copy
import contextlib
import signal
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import startup_replacement as r


class ReplacementTests(unittest.TestCase):
    def setUp(self):
        self.history = [
            {'job_id': 202583, 'sequence': 1, 'imported': False, 'status': 'failed', 'slurm': ['FAILED', '0:9'], 'watchdog': None},
            {'job_id': 204843, 'sequence': 2, 'imported': False, 'status': 'failed', 'slurm': ['FAILED', '124:0'], 'watchdog': {'status': 'stalled'}}]
        self.profile = {'profile_id': 'amendment', 'wrapper_sha256': 'newcode', 'target_index': 454,
                        'expected_history': copy.deepcopy(self.history),
                        'placement_profile': {'profile_id': 'placement', 'wrapper_sha256': 'oldcode',
                                              'exclude_nodes': ['node4'], 'failures': {}}}
        self.contract = {'max_retries': 1}

    def test_explicit_exact_zero_start_history_gets_one_replacement(self):
        self.assertTrue(r.retry_allowed(self.profile, 454, self.history, self.contract))
        self.assertEqual(self.contract['max_retries'], 1)

    def test_replacement_exclusion_and_agreement_are_in_actual_command_and_intent(self):
        intent, command = r.decorate_submission(self.profile, {'sequence': 3, 'indices': [454]},
                                                ['sbatch', '--array=454%4', 'job.sbatch'])
        self.assertIn('--exclude=node2,node4', command)
        self.assertEqual(intent['startup_replacement_id'], 'amendment')
        self.assertEqual(intent['command'], command)

    def test_fourth_attempt_other_exhausted_cell_and_altered_history_are_refused(self):
        self.assertFalse(r.retry_allowed(self.profile, 454, self.history + [self.history[-1]], self.contract))
        self.assertFalse(r.retry_allowed(self.profile, 481, self.history, self.contract))
        for field, value in [('job_id', 999), ('status', 'complete'), ('slurm', ['CANCELLED', '0:15'])]:
            altered = copy.deepcopy(self.history); altered[-1][field] = value
            self.assertFalse(r.retry_allowed(self.profile, 454, altered, self.contract))

    def test_no_mixed_exception_submission_and_whack_keeps_node4_only(self):
        with self.assertRaises(AssertionError):
            r.decorate_submission(self.profile, {'sequence': 3, 'indices': [454, 481]}, ['sbatch', 'job.sbatch'])
        intent, command = r.decorate_submission(self.profile, {'sequence': 4, 'indices': [162, 163]}, ['sbatch', 'job.sbatch'])
        self.assertIn('--exclude=node4', command)
        self.assertNotIn('--exclude=node2,node4', command)
        self.assertNotIn('budget_supplement', intent)

    def test_lost_submission_receipt_never_executes_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            intent, command = r.decorate_submission(self.profile, {'sequence': 3, 'indices': [454]}, ['sbatch', 'job.sbatch'])
            r.base.save(Path(tmp) / '003-intent.json', intent)
            with patch.object(r.base, 'execute') as execute:
                with self.assertRaisesRegex(RuntimeError, 'Uncertain submission'):
                    r.placement.ORIGINAL_SUBMIT(tmp, intent, command)
                execute.assert_not_called()

    def test_budget_audit_reports_three_raw_and_two_effective_without_rewriting_history(self):
        self.profile['contract_id'] = 'contract'
        history = self.history + [{'job_id': 999999, 'status': 'complete'}]
        state = {'routes': {'454': history, '481': self.history}}
        result = r.audit_budget(self.profile, state)
        self.assertEqual((result['total_submissions'], result['effective_evaluation_attempts_upper_bound']), (3, 2))
        self.assertEqual(history[:2], self.history)
        state['routes']['481'] = self.history + [{}]
        with self.assertRaises(AssertionError): r.audit_budget(self.profile, state)


class EvidenceTests(unittest.TestCase):
    def test_unfinished_or_other_failed_second_array_is_not_sealed(self):
        lines = []
        for job, indices in ((202583, range(450, 486)), (204843, [*range(452, 464), 481])):
            for index in indices:
                state, code, comment = 'COMPLETED', '0:0', ''
                if job == 202583 and index == 454:
                    state, code, comment = 'FAILED', '0:9', 'memguard: node memory low (MemAvailable 63G), killed'
                if job == 204843 and index == 454: state, code = 'FAILED', '124:0'
                lines.append(f'{job}_{index}|{state}|{code}|node4|00:00:17|{comment}')
        raw = '\n'.join(lines)
        with patch.object(r.placement, 'ORIGINAL_EXECUTE', return_value=raw): r.accounting()
        for replacement in ('RUNNING|0:0', 'FAILED|124:0', 'CANCELLED|0:15'):
            changed = raw.replace('204843_481|COMPLETED|0:0', '204843_481|' + replacement)
            with patch.object(r.placement, 'ORIGINAL_EXECUTE', return_value=changed):
                with self.assertRaises(AssertionError): r.accounting()

    def test_any_ready_marker_or_nonempty_startup_log_disqualifies_zero_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp); (folder / 'watchdog').mkdir(); (folder / 'server.log').write_text('')
            (folder / 'watchdog/resource-samples.jsonl').write_text('{}\n')
            parent = {'failures': {'202583_454': {'output_folder': str(folder), 'output_sha256': {}}}}
            with patch.object(r.placement, 'failure_files', return_value={}):
                (folder / 'server-ready.json').write_text('{}')
                with self.assertRaises(AssertionError): r.zero_start({}, parent)

                (folder / 'server-ready.json').unlink(); (folder / 'server.log').write_text('PI05_SERVER_READY')
                with self.assertRaises(AssertionError): r.zero_start({}, parent)


class RunBoundaryTests(unittest.TestCase):
    setUp = ReplacementTests.setUp

    def exercise(self, cancellation_stage=None, restart=False):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp); profile = {**self.profile, 'folder': tmp, 'contract_id': 'contract'}
            profile_path, review_path = folder / 'profile.json', folder / 'review.json'
            r.base.save(profile_path, profile); r.base.save(review_path, {'test': True})
            state = {'contract_id': 'contract', 'status': 'needs_attention', 'routes': {'454': copy.deepcopy(self.history)}}
            r.base.save(folder / 'recovery-state.json', state)
            contract = {'contract_id': 'contract', 'matrix': {'cells': []}}
            original_save = r.base.save
            submitted = []
            calls = []
            def execute(command, timeout=120):
                calls.append(command); return '999999'
            def validate(*_):
                if cancellation_stage == 'validation': signal.raise_signal(signal.SIGTERM)
                return contract
            def save(path, value):
                original_save(path, value)
                if cancellation_stage == 'intent' and Path(path).name == '003-intent.json':
                    signal.raise_signal(signal.SIGTERM)
            def frozen_loop_seam(_folder):
                # Match the actual base loop's signal-registration interface.
                prior = r.base.signal.signal(signal.SIGTERM, lambda *_: None)
                try:
                    if submitted: return
                    receipt = r.base.durable_submit(folder / 'submissions',
                        {'sequence': 3, 'indices': [454], 'contract_id': 'contract', 'job_name': 'test'},
                        ['sbatch', '--array=454%4', 'job.sbatch'])
                    submitted.append(receipt)
                    live = r.base.read(folder / 'recovery-state.json')
                    r.base.record_receipt(live, receipt); live['status'] = 'paused'
                    original_save(folder / 'recovery-state.json', live)
                finally:
                    r.base.signal.signal(signal.SIGTERM, prior)
            with contextlib.ExitStack() as stack:
                for target, attribute, value in (
                        (r, 'reviewed', lambda *_: contract), (r, 'validate_profile', validate),
                        (r.v2, 'activate', lambda: None), (r.base, 'run', frozen_loop_seam),
                        (r.base, 'execute', execute), (r.base, 'save', save),
                        (r.base, 'durable_submit', r.base.durable_submit),
                        (r.base, 'retry_allowed', r.base.retry_allowed)):
                    stack.enter_context(patch.object(target, attribute, value))
                r.run(profile, profile_path, review_path)
                result = r.base.read(folder / 'recovery-state.json')
                audit = r.base.read(folder / 'startup-replacement-budget.json')
                if cancellation_stage:
                    self.assertEqual(result['status'], 'paused')
                    self.assertEqual(calls, [])
                    self.assertEqual(audit['status'], 'uncertain_submission' if cancellation_stage == 'intent' else 'verified')
                    if cancellation_stage == 'intent':
                        with self.assertRaisesRegex(RuntimeError, 'Uncertain submission'):
                            r.run(profile, profile_path, review_path)
                        self.assertEqual(calls, [])
                elif restart:
                    self.assertEqual(submitted[0]['recovery_supplement_sha256'], r.base.sha(profile_path))
                    self.assertEqual(submitted[0]['recovery_supplement_review_sha256'], r.base.sha(review_path))
                    r.run(profile, profile_path, review_path)
                    self.assertEqual(len(calls), 1)
                    self.assertEqual(len(r.base.read(folder / 'recovery-state.json')['routes']['454']), 3)
                    self.assertEqual(audit['total_submissions'], 3)

    def test_sigterm_during_long_validation_causes_zero_sbatch_and_persisted_pause(self):
        self.exercise('validation')

    def test_sigterm_after_durable_intent_causes_zero_sbatch_and_uncertainty_on_restart(self):
        self.exercise('intent')

    def test_receipt_replay_on_wrapper_restart_does_not_submit_twice(self):
        self.exercise(restart=True)


if __name__ == '__main__':
    unittest.main()
