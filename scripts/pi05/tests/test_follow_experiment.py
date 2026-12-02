import json
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys
import time
import hashlib
from unittest.mock import patch

import follow_experiment as follow


class FollowTests(unittest.TestCase):
    def test_timed_out_transfer_reaps_process_group(self):
        with tempfile.TemporaryDirectory() as directory:
            pidfile=Path(directory)/'pid'
            child='import signal,time;signal.signal(signal.SIGTERM,signal.SIG_IGN);time.sleep(30)'
            parent='import subprocess,sys,time,pathlib;p=subprocess.Popen([sys.executable,"-c",sys.argv[2]]);pathlib.Path(sys.argv[1]).write_text(str(p.pid));time.sleep(30)'
            with self.assertRaises(subprocess.TimeoutExpired):
                follow.execute_group([sys.executable,'-c',parent,str(pidfile),child],timeout=.5)
            pid=pidfile.read_text()
            for _ in range(20):
                result=subprocess.run(['ps','-p',pid,'-o','stat='],capture_output=True,text=True)
                if not result.stdout.strip() or result.stdout.strip().startswith('Z'):break
                time.sleep(.05)
            self.assertTrue(not result.stdout.strip() or result.stdout.strip().startswith('Z'),result.stdout)

    def test_accounting_expands_arrays_and_detects_cancelled_cells(self):
        with patch.object(follow,'execute',return_value='42_0|CANCELLED by 1|0:0|\n42_1|PENDING|0:0|') as execute:
            states=follow.array_states(42)
            self.assertIn('--array',execute.call_args.args[0][-1])
            with self.assertRaises(RuntimeError):follow.require_success(states,[0,1])
        with patch.object(follow,'execute',return_value='42_[0-1]|CANCELLED|0:0|'):
            with self.assertRaises(RuntimeError):follow.array_states(42)

    def test_only_full_target_is_ready(self):
        self.assertFalse(follow.completed_model({'step':10000}))
        self.assertFalse(follow.completed_model({'completed':{'steps':500}}))
        self.assertTrue(follow.completed_model({'completed':{'steps':10000}}))

    def test_array_requires_all_successful_cells(self):
        self.assertFalse(follow.require_success({},[1,2]))
        self.assertFalse(follow.require_success({1:('COMPLETED','0:0')},[1,2]))
        self.assertFalse(follow.require_success({1:('RUNNING','0:0')},[1]))
        self.assertTrue(follow.require_success({1:('COMPLETED','0:0')},[1]))
        for row in [('FAILED','1:0'),('COMPLETED','1:0'),('TIMEOUT','0:0')]:
            with self.assertRaises(RuntimeError):follow.require_success({1:row},[1])

    def test_validation_failure_remains_retryable_not_complete(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'state.json';entry={'status':'evaluating','job_id':42}
            state={'models':{'ball_catching:h10':entry}}
            with patch.object(follow,'aggregate',side_effect=ValueError('paired states differ')):
                with self.assertRaises(ValueError):follow.finish_validation('ball_catching:h10',entry,state,path)
            restored=json.loads(path.read_text());entry=restored['models']['ball_catching:h10']
            self.assertEqual(entry['status'],'validating')
            with patch.object(follow,'aggregate') as aggregate:
                follow.finish_validation('ball_catching:h10',entry,restored,path)
                aggregate.assert_called_once_with(restored)
            self.assertEqual(json.loads(path.read_text())['models']['ball_catching:h10']['status'],'complete')

    def test_lost_submission_receipt_stays_uncertain(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'state.json'
            entry={'status':'exported','destination':'/checkpoint','checkpoint_id':'x'}
            state={'models':{'ball_catching:h10':entry}}
            payload={'schema':1,'files':{'eval.py':'version'}}
            protocol={**payload,'protocol_id':hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()}
            state['eval_protocol']=protocol
            with patch.object(follow,'current_protocol',return_value=protocol),patch.object(follow,'remote'),patch.object(follow,'execute',side_effect=TimeoutError('no receipt')):
                with self.assertRaises(TimeoutError):follow.submit('ball_catching:h10',entry,state,path)
            restored=json.loads(path.read_text())['models']['ball_catching:h10']
            self.assertEqual(restored['status'],'submitting')
            self.assertEqual(len(restored['indices']),18)
            self.assertNotIn('job_id',restored)


if __name__=='__main__':unittest.main()
