import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import eval_protocol
from follow_experiment import freeze_protocol


class ProtocolTests(unittest.TestCase):
    def protocol(self,version):
        value={'schema':1,'files':{'evaluate.py':version}}
        return {**value,'protocol_id':hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()}

    def test_freeze_rejects_changed_or_unversioned_existing_experiment(self):
        state={'models':{}}
        freeze_protocol(state,self.protocol('a'))
        state['models']['task:h10']={'status':'exported'}
        freeze_protocol(state,self.protocol('a'))
        with self.assertRaises(ValueError):freeze_protocol(state,self.protocol('b'))
        with self.assertRaises(ValueError):freeze_protocol({'models':{'task:h10':{}}},self.protocol('a'))

    def test_tampered_payload_is_rejected(self):
        value=self.protocol('a');value['files']['evaluate.py']='b'
        with self.assertRaises(ValueError):eval_protocol.validate(value)

    def test_semantic_files_change_identity_but_controller_does_not(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for name in ('scripts/evaluation/eval.py','scripts/evaluation/controlled.py',
                         'scripts/pi05/eval_protocol.py','scripts/pi05/schedule.py','scripts/pi05/rtc.py',
                         'scripts/pi05/initial_state.py','scripts/pi05/policy_server.py','scripts/pi05/reflex_config.py',
                         'scripts/pi05/evaluate.sbatch','scripts/pi05/run_python.sh','run-sim6.sh','scripts/sim6_gpu.py',
                         'source/reflexbench/task.py','scripts/pi05/follow_experiment.py'):
                p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text('initial')
            with patch.object(eval_protocol.subprocess,'check_output',return_value=eval_protocol.OPENPI_COMMIT),patch.object(eval_protocol.subprocess,'run'):
                first=eval_protocol.identity(root)
                (root/'scripts/pi05/follow_experiment.py').write_text('transfer only')
                self.assertEqual(first,eval_protocol.identity(root))
                (root/'source/reflexbench/task.py').write_text('changed native task')
                self.assertNotEqual(first['protocol_id'],eval_protocol.identity(root)['protocol_id'])


if __name__=='__main__':unittest.main()
