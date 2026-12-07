import unittest
from pathlib import Path
import tempfile
import os
import subprocess
from unittest.mock import patch
import memguard_recovery as m


class MemguardTests(unittest.TestCase):
    def setUp(self):
        self.profile = {'profile_id': 'profile', 'exclude_nodes': ['node4'], 'wrapper_sha256': 'code',
                        'failures': {'202583_452': {'index': 452, 'job_id': 202583,
                            'status': 'FAILED', 'exit_code': '0:9', 'node': 'node4',
                            'comment': 'memguard: node memory low (MemAvailable 63G), killed'}}}
        self.history = [{'job_id': 202583, 'status': 'failed', 'slurm': ['FAILED', '0:9'],
                         'watchdog': None, 'imported': False}]
        self.contract = {'max_retries': 1}

    def test_sealed_memguard_failure_is_retryable_without_fake_watchdog(self):
        self.assertTrue(m.retry_allowed(self.profile, 452, self.history, self.contract))
        self.assertIsNone(self.history[0]['watchdog'])

    def test_actual_sbatch_placement_is_bound_to_intent(self):
        intent, command = m.decorate_submission(self.profile, {'sequence': 2}, ['sbatch', '--parsable', 'job.sbatch'])
        self.assertEqual(command[1], '--exclude=node4')
        self.assertEqual(intent['placement_profile_id'], 'profile')
        self.assertEqual(intent['placement_wrapper_sha256'], 'code')
        self.assertEqual(intent['command'], command)

    def test_cancel_wrong_node_unknown_or_second_failure_has_no_allowance(self):
        self.assertFalse(m.retry_allowed(self.profile, 453, self.history, self.contract))
        self.assertFalse(m.retry_allowed(self.profile, 452, self.history * 2, self.contract))
        self.history[0]['slurm'] = ['CANCELLED', '0:15']
        self.assertFalse(m.retry_allowed(self.profile, 452, self.history, self.contract))
        self.history[0]['slurm'] = ['FAILED', '0:9']
        for key, value in [('node', 'node3'), ('comment', 'CUDA device lost'), ('exit_code', '1:0')]:
            prior = self.profile['failures']['202583_452'][key]
            self.profile['failures']['202583_452'][key] = value
            self.assertFalse(m.retry_allowed(self.profile, 452, self.history, self.contract))
            self.profile['failures']['202583_452'][key] = prior

    def test_lost_submission_receipt_does_not_submit_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            intent, command = m.decorate_submission(self.profile, {'sequence': 2}, ['sbatch', 'job.sbatch'])
            m.base.save(Path(tmp) / '002-intent.json', intent)
            with patch.object(m.base, 'execute') as execute:
                with self.assertRaisesRegex(RuntimeError, 'Uncertain submission'):
                    m.ORIGINAL_SUBMIT(tmp, intent, command)
                execute.assert_not_called()


class Scheduler:
    def __init__(self):
        self.states = {f'202583_{i}': {'state': 'PENDING', 'exclude': '(null)', 'held': True}
                       for i in (465, 466)}
        self.actions = []
        self.fail_update = None
        self.lose_release = False
        self.owner = os.getuid()
        self.cpus = 8

    def __call__(self, command):
        if command[1] == 'show':
            job = command[3]; row = self.states[job]
            return (f'ArrayJobId=202583 ArrayTaskId={job.split("_")[1]} JobState={row["state"]} '
                    f'Reason={"JobHeldUser" if row["held"] else "Resources"} '
                    f'Priority={0 if row["held"] else 100} NodeList= ExcNodeList={row["exclude"]} '
                    f'UserId=test({self.owner}) JobName=reflex-v2-{m.CONTRACT_ID[:12]}-1 '
                    f'Comment=reflex-recovery-{m.CONTRACT_ID} Partition=gpu ArrayTaskThrottle=4 '
                    f'NumCPUs={self.cpus} CPUs/Task=8 TimeLimit=04:00:00 Requeue=0 Restarts=0 '
                    f'MinMemoryNode=64G TresPerNode=gres/gpu:1 ReqTRES=cpu=8,mem=64G,node=1,gres/gpu=1 '
                    f'Command={m.base.ROOT}/scripts/pi05/versioned_recovery_cell.sbatch WorkDir={m.base.ROOT}')
        job = command[-1].split('=', 1)[-1]; self.actions.append(command)
        if command[1] == 'update':
            if job != self.fail_update:
                self.states[job]['exclude'] = 'node4'
        elif command[1] == 'release':
            self.states[job]['held'] = False
            if self.lose_release:
                raise KeyboardInterrupt('Interrupted after remote mutation, before receipt')
        return ''


class PlacementTests(unittest.TestCase):
    def test_resume_checks_exact_receipt_commands_and_live_placement(self):
        scheduler = Scheduler()
        profile = {'held_jobs': list(scheduler.states), 'profile_id': 'p', 'wrapper_sha256': 'c'}
        with tempfile.TemporaryDirectory() as tmp:
            m.update_and_release(profile, tmp, scheduler)
            m.validate_released(profile, tmp, scheduler)
            receipt = Path(tmp) / '202583_465-release-receipt.json'
            saved = m.base.read(receipt); saved['command'][-1] = '202583_999'; m.base.save(receipt, saved)
            with self.assertRaises(AssertionError):
                m.validate_released(profile, tmp, scheduler)

    def test_missing_scontrol_requires_exact_successful_terminal_accounting(self):
        scheduler = Scheduler()
        profile = {'held_jobs': list(scheduler.states), 'profile_id': 'p', 'wrapper_sha256': 'c'}
        def missing(command):
            raise subprocess.CalledProcessError(1, command, stderr='Invalid job id specified')
        rows = {i: {'job_id': 202583, 'status': 'COMPLETED', 'exit_code': '0:0', 'node': 'node3'}
                for i in (465, 466)}
        with tempfile.TemporaryDirectory() as tmp:
            m.update_and_release(profile, tmp, scheduler)
            m.validate_released(profile, tmp, missing, rows)
            def actual_missing(command):
                raise subprocess.CalledProcessError(1, command, output=f'Job {command[3]} not found\n')
            m.validate_released(profile, tmp, actual_missing, rows)
            def unknown_error(command):
                raise subprocess.CalledProcessError(1, command, stderr='Unable to contact slurm controller')
            with self.assertRaisesRegex(AssertionError, 'Unknown scheduler error'):
                m.validate_released(profile, tmp, unknown_error, rows)
            rows[465]['status'] = 'CANCELLED'
            with self.assertRaises(AssertionError):
                m.validate_released(profile, tmp, missing, rows)

    def test_other_exclusion_owner_or_resource_mismatch_causes_zero_mutations(self):
        for kind in ('exclude', 'owner', 'cpus'):
            scheduler = Scheduler()
            if kind == 'exclude': scheduler.states['202583_465']['exclude'] = 'node2'
            elif kind == 'owner': scheduler.owner += 1
            else: scheduler.cpus = 16
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(AssertionError):
                    m.update_and_release({'held_jobs': list(scheduler.states)}, tmp, scheduler)
                self.assertEqual(scheduler.actions, [])

    def test_all_exclusions_are_verified_before_first_release_and_resume_is_idempotent(self):
        scheduler = Scheduler(); profile = {'held_jobs': list(scheduler.states)}
        with tempfile.TemporaryDirectory() as tmp:
            m.update_and_release(profile, tmp, scheduler)
            self.assertEqual([a[1] for a in scheduler.actions], ['update', 'update', 'release', 'release'])
            m.update_and_release(profile, tmp, scheduler)
            self.assertEqual(len(scheduler.actions), 4)

    def test_failed_readback_prevents_any_release(self):
        scheduler = Scheduler(); scheduler.fail_update = '202583_466'
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(AssertionError):
                m.update_and_release({'held_jobs': list(scheduler.states)}, tmp, scheduler)
            self.assertFalse(any(a[1] == 'release' for a in scheduler.actions))

    def test_running_or_cancelled_is_never_changed(self):
        for state in ('RUNNING', 'CANCELLED'):
            scheduler = Scheduler(); scheduler.states['202583_465']['state'] = state
            with tempfile.TemporaryDirectory() as tmp:
                with self.assertRaises(AssertionError):
                    m.update_and_release({'held_jobs': list(scheduler.states)}, tmp, scheduler)
                self.assertEqual(scheduler.actions, [])

    def test_cancel_after_mutation_lost_receipt_blocks_remaining_releases_and_replay(self):
        scheduler = Scheduler(); scheduler.lose_release = True
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(KeyboardInterrupt):
                m.update_and_release({'held_jobs': list(scheduler.states)}, tmp, scheduler)
            before = len(scheduler.actions)
            with self.assertRaisesRegex(AssertionError, 'Uncertain placement'):
                m.update_and_release({'held_jobs': list(scheduler.states)}, tmp, scheduler)
            self.assertEqual(len(scheduler.actions), before)
            self.assertTrue(scheduler.states['202583_466']['held'])


if __name__ == '__main__':
    unittest.main()
