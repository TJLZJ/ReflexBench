"""CPU contract tests for recovery orchestration; never launches a GPU job."""
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import progress_watchdog as watchdog
import recovery_dispatcher as recovery


class RoutingTests(unittest.TestCase):
    def test_replay_old_receipts_after_a_retry_is_idempotent(self):
        state = {'routes': {}}
        first = {'indices': [1], 'job_id': 7, 'sequence': 0, 'contract_id': 'frozen'}
        second = {'indices': [1], 'job_id': 8, 'sequence': 1, 'contract_id': 'frozen'}
        recovery.record_receipt(state, first)
        state['routes']['1'][-1]['status'] = 'failed'
        recovery.record_receipt(state, second)
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            for receipt in (first, second):
                stem = folder / 'submissions' / f'{receipt["sequence"]:03d}'
                recovery.save(str(stem) + '-intent.json',
                              {k: v for k, v in receipt.items() if k != 'job_id'})
                recovery.save(str(stem) + '-receipt.json', receipt)
            recovery.ingest_receipts({'contract_id': 'frozen'}, state, folder)
            recovery.ingest_receipts({'contract_id': 'frozen'}, state, folder)
        self.assertEqual(len(state['routes']['1']), 2)
        self.assertEqual(state['routes']['1'][-1]['job_id'], 8)

    def test_successful_cell_is_reused_and_failed_retry_is_explicit(self):
        state = {'routes': {'0': [{'status': 'complete', 'result': '/old/0/results.json'}],
                            '1': [{'status': 'failed', 'job_id': 7}]}}
        self.assertEqual(recovery.pending_cells([0, 1], state), [1])
        recovery.record_receipt(state, {'indices': [1], 'job_id': 8, 'sequence': 1})
        self.assertEqual(state['routes']['1'][0]['job_id'], 7)
        self.assertEqual(state['routes']['1'][-1]['job_id'], 8)
        state['routes']['1'][-1].update(status='complete', result='/retry/1/results.json')
        self.assertEqual(recovery.result_paths([0, 1], state),
                         ['/old/0/results.json', '/retry/1/results.json'])
        with self.assertRaisesRegex(ValueError, 'complete'):
            recovery.record_receipt(state, {'indices': [0], 'job_id': 9, 'sequence': 2})

    def test_lost_sbatch_receipt_never_resubmits(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            command = ['sbatch', '--parsable']
            with patch.object(recovery, 'execute', side_effect=subprocess.TimeoutExpired(command, 60)) as runner:
                with self.assertRaises(subprocess.TimeoutExpired):
                    recovery.durable_submit(path, {'indices': [1], 'sequence': 0}, command)
                with self.assertRaisesRegex(RuntimeError, 'Uncertain'):
                    recovery.durable_submit(path, {'indices': [1], 'sequence': 0}, command)
                self.assertEqual(runner.call_count, 1)
            self.assertTrue((path / '000-intent.json').exists())
            self.assertFalse((path / '000-receipt.json').exists())

    def test_ready_signal_cannot_change_frozen_model_identity(self):
        model = {'task': 'x', 'H': 30, 'checkpoint_id': 'a' * 64, 'destination': '/target/a'}
        recovery.validate_ready({'x:h30': model}, {'schema': 1, 'models': {'x:h30': model}})
        for change in ({'checkpoint_id': 'b' * 64}, {'destination': '/other'}):
            with self.assertRaises(ValueError):
                recovery.validate_ready({'x:h30': model},
                    {'schema': 1, 'models': {'x:h30': {**model, **change}}})


class WatchdogTests(unittest.TestCase):
    def test_cancellation_during_real_popen_registration_cleans_child(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = subprocess.Popen
            children = []
            def spawn(*args, **kwargs):
                proc = original(*args, **kwargs)
                if kwargs.get('start_new_session'):
                    children.append(proc)
                    os.kill(os.getpid(), signal.SIGTERM)
                return proc
            with patch.object(watchdog.subprocess, 'Popen', side_effect=spawn):
                result = watchdog.run_monitored([sys.executable, '-c', 'import time;time.sleep(30)'],
                    root / 'trace', root, startup_timeout=1, stall_timeout=.1,
                    poll=.02, grace=.05, sample_resources=False)
            self.assertEqual(result['status'], 'cancelled')
            self.assertIsNotNone(children[0].poll())

    def test_startup_grace_allows_first_trace_after_stall_threshold(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); trace = root / 'trace'
            code = ('import pathlib,sys,time;time.sleep(.3);'
                    'pathlib.Path(sys.argv[1]).write_text("step\\n");time.sleep(.04)')
            result = watchdog.run_monitored([sys.executable, '-c', code, str(trace)],
                trace, root, startup_timeout=1, stall_timeout=.15, poll=.02,
                grace=.05, sample_resources=False)
            self.assertEqual(result['status'], 'completed')

    def test_stalled_real_process_and_term_ignoring_descendant_are_reaped(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trace, pidfile = root / 'trace', root / 'child.pid'
            child = 'import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(30)'
            parent = ('import pathlib,subprocess,sys,time;'
                      'p=subprocess.Popen([sys.executable,"-c",sys.argv[3]]);'
                      'pathlib.Path(sys.argv[2]).write_text(str(p.pid));'
                      'pathlib.Path(sys.argv[1]).write_text("progress\\n");time.sleep(30)')
            result = watchdog.run_monitored(
                [sys.executable, '-c', parent, str(trace), str(pidfile), child],
                trace, root, startup_timeout=1, stall_timeout=.15, poll=.02,
                grace=.05, sample_resources=False)
            self.assertEqual(result['status'], 'stalled')
            pid = int(pidfile.read_text())
            for _ in range(40):
                state = subprocess.run(['ps', '-p', str(pid), '-o', 'stat='],
                                       text=True, capture_output=True).stdout.strip()
                if not state or state.startswith('Z'):
                    break
                time.sleep(.025)
            self.assertTrue(not state or state.startswith('Z'), state)
            self.assertTrue((root / 'failure-diagnostics.json').exists())

    def test_growing_trace_keeps_real_process_alive(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); trace = root / 'trace'
            code = ('import pathlib,sys,time;p=pathlib.Path(sys.argv[1]);'
                    '[(p.open("a").write("step\\n"),time.sleep(.05)) for _ in range(8)]')
            result = watchdog.run_monitored([sys.executable, '-c', code, str(trace)],
                trace, root, startup_timeout=1, stall_timeout=.2, poll=.02,
                grace=.05, sample_resources=False)
            self.assertEqual(result['status'], 'completed')
            self.assertEqual(result['returncode'], 0)

    def test_touching_trace_does_not_mask_stall(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); trace = root / 'trace'
            code = ('import pathlib,sys,time;p=pathlib.Path(sys.argv[1]);p.write_text("step\\n");'
                    '[(p.touch(),time.sleep(.02)) for _ in range(100)]')
            result = watchdog.run_monitored([sys.executable, '-c', code, str(trace)],
                trace, root, startup_timeout=1, stall_timeout=.15, poll=.02,
                grace=.05, sample_resources=False)
            self.assertEqual(result['status'], 'stalled')


if __name__ == '__main__':
    unittest.main()
