import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
import hashlib
import torch
from initial_state import initial_state
from summarize import summary


class MetricsTests(unittest.TestCase):
    def test_previous_episode_termination_does_not_change_initial_state(self):
        robot=SimpleNamespace(data=SimpleNamespace(joint_pos=torch.zeros(1,9),joint_vel=torch.zeros(1,9),root_state_w=torch.zeros(1,13)))
        class Scene(dict): pass
        scene=Scene(robot=robot);scene.rigid_objects={}
        env=SimpleNamespace(scene=scene,launch_speed=torch.tensor([2.]),reset_buf=torch.tensor([True]),reward_buf=torch.tensor([1.]))
        first=initial_state(env)[1]
        env.reset_buf[:]=False;env.reward_buf[:]=-1
        self.assertEqual(first,initial_state(env)[1])
        env.launch_speed[:]=3
        self.assertNotEqual(first,initial_state(env)[1])

    def test_success_length_excludes_failure_timeout(self):
        rows=[{'success':True,'first_success_length':10,'end_reason':'success'},
              {'success':False,'first_success_length':None,'end_reason':'timeout'}]
        result=summary(rows)
        self.assertEqual(result['success_rate'],.5)
        self.assertEqual(result['success_length']['mean'],10)
        self.assertEqual(result['success_time_s']['mean'],.4)
        self.assertEqual(result['timeouts'],1)

    def test_aggregation_rejects_mixed_weights_and_unpaired_states(self):
        row={'success':True,'first_success_length':10,'end_reason':'success','length':10,
             'physical_duration_s':.4,'episode_seed':1000,'initial_state_sha256':'paired'}
        cfg={'task':'catch','action_horizon':10,'replan_steps':3,'inference_mode':'sync',
             'timing_protocol':'controlled_steps_v1','delay_steps':2,'seed':1000,
             'policy_identity':{'checkpoint_id':'weights-a','training_step':100}}
        protocol={'schema':1,'files':{'eval.py':'first'}}
        cfg['eval_protocol']={**protocol,'protocol_id':hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            for case in ('valid','weights','state','protocol','missing_protocol'):
                a={'config':cfg,'episodes':[row],'metrics':{'total_episodes':1}}
                b=json.loads(json.dumps(a));b['config']['inference_mode']='async'
                if case=='weights': b['config']['policy_identity']['checkpoint_id']='weights-b'
                if case=='state': b['episodes'][0]['initial_state_sha256']='different'
                if case=='protocol':
                    changed={'schema':1,'files':{'eval.py':'changed'}}
                    b['config']['eval_protocol']={**changed,'protocol_id':hashlib.sha256(json.dumps(changed,sort_keys=True).encode()).hexdigest()}
                if case=='missing_protocol':del b['config']['eval_protocol']
                (root/'a.json').write_text(json.dumps(a));(root/'b.json').write_text(json.dumps(b))
                proc=subprocess.run([sys.executable,str(Path(__file__).resolve().parents[1]/'summarize.py'),
                    str(root/'a.json'),str(root/'b.json'),'--expected-episodes','1','--output',str(root/'out.json')],capture_output=True,text=True)
                self.assertEqual(proc.returncode==0,case=='valid',proc.stderr)
                if case=='valid': self.assertTrue((root/'out.csv').exists())


if __name__=='__main__': unittest.main()
