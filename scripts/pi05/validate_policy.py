"""Reload a real checkpoint and verify serving/RTC on held-out observations."""
import argparse
import base64
import io
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from policy_server import Runtime
from reflex_config import ReflexDataset


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--checkpoint',required=True)
    p.add_argument('--data',required=True)
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args()
    runtime=Runtime(args.checkpoint)
    sample=ReflexDataset(args.data,runtime.task,runtime.horizon,'val')[0]
    images={}
    for camera in ('fixed_cam','wrist_cam'):
        buffer=io.BytesIO()
        Image.fromarray(sample[camera]).save(buffer,format='PNG')
        images[camera]=[base64.b64encode(buffer.getvalue()).decode()]
    payload={'control_mode':'joint_pos','num_envs':1,'episode_id':1000,'observation_step':0,
        'proprioception':{'joint_positions':[sample['state'][:7].tolist()],
                         'gripper_state':[[float(sample['state'][7])]]},
        'images':images,'task_description':runtime.prompt,'action_prefix':sample['actions'].tolist(),
        'delay_steps':0,'prefix_end':0}
    runtime.reset(1000)
    results={}
    actions={}
    for request,mode in enumerate(('sync','async','rtc')):
        result=runtime.predict({**payload,'request_id':request,'inference_mode':mode})
        actions[mode]=np.asarray(result['actions'])
        results[mode+'_wall_s']=result['latency_s']
        results[mode+'_model_s']=result['model_s']
    np.testing.assert_array_equal(actions['sync'],actions['async'])
    # Both samplers use BF16 network arithmetic. Slight compiler/time-grid
    # differences are measured explicitly before accepting no-guidance parity.
    results['rtc_zero_prefix_max_abs_error']=float(np.max(np.abs(actions['sync']-actions['rtc'])))
    np.testing.assert_allclose(actions['sync'],actions['rtc'],atol=0.01,rtol=0.01)
    guided=runtime.predict({**payload,'request_id':3,'inference_mode':'rtc',
                           'delay_steps':2,'prefix_end':max(2,runtime.horizon-3)})
    assert np.isfinite(guided['actions']).all()
    results['guided_wall_s']=guided['latency_s']
    for bad in ({'episode_id':999,'request_id':4},{'request_id':3}):
        try:
            runtime.predict({**payload,'request_id':4,'inference_mode':'sync',**bad})
        except ValueError:
            pass
        else:
            raise AssertionError('Stale episode/request accepted')
    runtime.reset(1000)
    replay=runtime.predict({**payload,'request_id':0,'inference_mode':'sync'})
    np.testing.assert_array_equal(actions['sync'],replay['actions'])
    results.update(checkpoint=args.checkpoint,task=runtime.task,horizon=runtime.horizon,
        finite_shape=list(actions['sync'].shape),reset_deterministic=True,stale_rejected=True,
        sync_async_equal=True,passed=True,timestamp=time.time())
    args.output.write_text(json.dumps(results,indent=2,allow_nan=False))
    print(json.dumps(results),flush=True)


if __name__=='__main__': main()
