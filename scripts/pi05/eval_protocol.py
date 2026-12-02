"""Content identity for evaluation semantics, independent of training/controller commits."""
import hashlib
import json
import os
from pathlib import Path
import subprocess

OPENPI_COMMIT = 'd711565315886bb571dfcb12a1288a99cfee1857'


def validate(protocol, expected=None):
    payload = {k:v for k,v in protocol.items() if k != 'protocol_id'}
    digest = hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    if protocol.get('protocol_id') != digest or (expected is not None and digest != expected):
        raise ValueError('Evaluation protocol identity mismatch')
    return digest


def identity(root=None):
    root = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    paths = list((root/'scripts/evaluation').glob('*.py'))
    paths += [root/'scripts/pi05'/name for name in (
        'eval_protocol.py','schedule.py','rtc.py','initial_state.py','policy_server.py',
        'reflex_config.py','evaluate.sbatch','run_python.sh')]
    paths += [root/'run-sim6.sh',root/'scripts/sim6_gpu.py']
    paths += [p for p in (root/'source/reflexbench').rglob('*')
              if p.is_file() and p.suffix in ('.py','.json','.yaml','.yml','.toml')]
    dependency = root/'external/openpi'
    if not dependency.exists(): dependency = root.parent/'openpi'
    revision = subprocess.check_output(['git','-C',str(dependency),'rev-parse','HEAD'],text=True).strip()
    if revision != OPENPI_COMMIT: raise ValueError('Unexpected OpenPI revision')
    for args in (['diff','--quiet'],['diff','--cached','--quiet']):
        subprocess.run(['git','-C',str(dependency),*args],check=True)
    payload = {'schema':1,'openpi_commit':revision,
        'files':{str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(set(paths))},
        'constants':{'timing_protocol':'controlled_steps_v1','control_hz':25,'delay_steps':2,
                     'state_gripper_threshold_m':0.03,'image_format':'png'}}
    protocol = {**payload,'protocol_id':hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()}
    validate(protocol,os.environ.get('REFLEX_EVAL_PROTOCOL_ID'))
    return protocol
