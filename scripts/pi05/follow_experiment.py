"""Local, restartable train -> verified export -> bounded Slurm evaluation driver.

Run on the SSH client, never on a GPU host. It does not write cloud documents.
Uncertain submissions stop for reconciliation instead of risking duplicate jobs.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import sys
import time
import uuid
from eval_protocol import validate as validate_protocol

ROOT = Path(__file__).resolve().parents[2]
TRAIN_ROOT = '/root/Projects/ReflexBench'
RUNS = '/mnt/public/jzc/ReflexBench/runs/v1'
OUTPUT = '/shared/public/jianzhongchen/ReflexBench/pi05'
MATRIX = json.loads((ROOT/'scripts/pi05/evaluation_matrix.json').read_text())
MODELS = list(dict.fromkeys((r['task'], r['H']) for r in MATRIX['cells']))


def execute(args, **kwargs):
    return subprocess.run(args, check=True, text=True, capture_output=True, **kwargs).stdout.strip()


def execute_group(args, **kwargs):
    """Reap this command's process group on timeout, interrupt, or other failure."""
    timeout=kwargs.pop('timeout',None)
    termination_grace=kwargs.pop('termination_grace',5)
    proc=subprocess.Popen(args,start_new_session=True,text=True,stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE,**kwargs)
    try:
        out,err=proc.communicate(timeout=timeout)
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode,args,out,err)
        return out.strip()
    except BaseException:
        try:os.killpg(proc.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        try:proc.wait(timeout=termination_grace)
        except subprocess.TimeoutExpired:
            try:os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            proc.wait()
        # The parent can exit on TERM while a descendant ignores it.
        try:os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        raise
    finally:
        proc.stdout.close()
        proc.stderr.close()


def remote(host, code, *args, timeout=180):
    cmd = 'python3 -c ' + shlex.quote(code)
    if args:
        cmd += ' ' + shlex.join([str(x) for x in args])
    return execute(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', host, cmd], timeout=timeout)


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)


def snapshot(paused_training_horizons=()):
    paused = sorted(set(paused_training_horizons))
    if not set(paused).issubset({10, 30, 50}):
        raise ValueError('Unknown paused training horizon')
    return json.loads(remote('wuwen-2', r'''
import json,sys,subprocess,re
from pathlib import Path
paused=set(json.loads(sys.argv[3]))
out=[]
for task,h in json.loads(sys.argv[1]):
 p=Path(sys.argv[2])/f'pi05_reflex_{task}_h{h}'/'seed42'
 row={'task':task,'H':h,'step':0,'training_paused':False}
 if (p/'metrics.jsonl').exists():
  with (p/'metrics.jsonl').open('rb') as f:
   f.seek(max(0,f.seek(0,2)-16384));lines=f.read().splitlines()
  for line in reversed(lines):
   try: metric=json.loads(line)
   except ValueError: continue
   if 'step' in metric: row['step']=metric['step'];break
 for name in ('best','completed'):
  if (p/f'{name}.json').exists(): row[name]=json.loads((p/f'{name}.json').read_text())
 out.append(row)
processes=subprocess.run(['pgrep','-af','^bash scripts/pi05/train_matrix.sh'],capture_output=True,text=True).stdout
for shard,horizon in enumerate((10,30,50)):
 unfinished=any(r['H']==horizon and r.get('completed',{}).get('steps')!=10000 for r in out)
 if unfinished and not re.search(r'train_matrix\.sh \S+ '+str(shard)+r' 3 ',processes):
  # Completion can be published between the earlier file read and pgrep.
  for row in out:
   if row['H']!=horizon or row.get('completed',{}).get('steps')==10000:continue
   marker=Path(sys.argv[2])/f'pi05_reflex_{row["task"]}_h{horizon}'/'seed42/completed.json'
   if marker.exists():row['completed']=json.loads(marker.read_text())
  if any(r['H']==horizon and r.get('completed',{}).get('steps')!=10000 for r in out):
   if horizon not in paused:
    raise RuntimeError(f'Training shard {shard} (H={horizon}) stopped before all six runs completed')
   for row in out:
    if row['H']==horizon and row.get('completed',{}).get('steps')!=10000:
     row['training_paused']=True
print(json.dumps(out))
''', json.dumps(MODELS), RUNS, json.dumps(paused)))


def completed_model(row):
    complete = row.get('completed')
    return complete is not None and complete['steps'] == 10000


def current_protocol():
    return json.loads(remote('4090-40ka', '''
import json,sys
from pathlib import Path
sys.path.insert(0,str(Path.home()/'Projects/ReflexBench/scripts/pi05'))
from eval_protocol import identity
print(json.dumps(identity()))
'''))


def freeze_protocol(state, protocol):
    expected=state.get('eval_protocol',{}).get('protocol_id')
    if expected is None and state['models']:
        raise ValueError('Existing experiment lacks a frozen evaluation protocol')
    validate_protocol(protocol,expected)
    state['eval_protocol']=protocol


def validate_source(row):
    return json.loads(remote('wuwen-2', '''
import json,sys
from pathlib import Path
root=Path(sys.argv[1]);sys.path.insert(0,str(root/'scripts/pi05'))
from checkpoint_manifest import verify
from provenance import fingerprints,validate_resume
task,h=sys.argv[2],int(sys.argv[3])
run=Path(sys.argv[4])/f'pi05_reflex_{task}_h{h}'/'seed42'
complete=json.loads((run/'completed.json').read_text())
meta=json.loads((run/'run.json').read_text())
assert complete['steps']==meta['requested_steps']==10000
assert (meta['task'],meta['horizon'])==(task,h)
validate_resume(meta,{**meta,**fingerprints(root,Path(meta['data']),task,meta['openpi_commit'])})
best=Path(complete['best']['checkpoint']).resolve()
assert best.parent==run.resolve() and best.name.startswith('best-step-')
identity=verify(best)
validate_resume(json.loads((best/'run.json').read_text()),meta)
assert identity['training_step']==complete['best']['step']<=10000
print(json.dumps({'path':str(best),'checkpoint_id':identity['checkpoint_id'],
                 'training_step':identity['training_step'],'validation':complete['best']}))
''', TRAIN_ROOT, row['task'], row['H'], RUNS, timeout=600))


def transfer(source, known_hosts, identity):
    """Resume byte-exact relay through existing local SSH host aliases."""
    checkpoint_id = source['checkpoint_id']
    if not re.fullmatch('[0-9a-f]{64}', checkpoint_id):
        raise ValueError('Invalid checkpoint identity')
    destination = f'{OUTPUT}/checkpoints/formal/{checkpoint_id}'
    verifier = """
import sys
from pathlib import Path
sys.path.insert(0,str(Path.home()/'Projects/ReflexBench/scripts/pi05'))
from checkpoint_manifest import verify
p=Path(sys.argv[1])
if p.exists():
 assert verify(p)['checkpoint_id']==sys.argv[2]
 print('verified')
"""
    if remote('4090-40ka',verifier,destination,checkpoint_id,timeout=600)=='verified':
        return destination
    # Kept as API-compatible arguments for old controller launch commands.
    # Relay uses normal SSH config; no forwarded agent or private-key copies.
    del known_hosts, identity
    state = ROOT/'.tmp/formal-follow/transfers'/f'{checkpoint_id}.json'
    transcript = execute_group([sys.executable,str(ROOT/'scripts/pi05/transfer_checkpoint.py'),
        '--source-host','wuwen-2','--source',source['path'],
        '--target-host','4090-40ka','--destination-root',OUTPUT+'/checkpoints/formal',
        '--checkpoint-id',checkpoint_id,'--state',str(state),'--workers','8'],timeout=21600,termination_grace=60)
    state.with_suffix('.log').write_text(transcript+'\n')
    receipt=json.loads(state.read_text())
    assert receipt['checkpoint_id']==checkpoint_id and receipt['destination']==destination
    assert remote('4090-40ka',verifier,destination,checkpoint_id,timeout=600)=='verified'
    return destination


def array_states(job):
    text = execute(['ssh','4090-40ka',
        shlex.join(['sacct','-j',str(job),'--array','--allocations','--noheader','--parsable2',
                    '--format=JobID%64,State%32,ExitCode'])],timeout=60)
    states = {}
    for line in text.splitlines():
        job_id, state, code, *_ = line.split('|')
        if re.fullmatch(str(job)+r'_\d+', job_id):
            states[int(job_id.split('_')[1])] = (state, code)
        elif job_id.startswith(str(job)+'_'):
            raise RuntimeError('Unexpanded or unexpected array accounting row: '+line)
    return states


def require_success(states, indices):
    active = {'PENDING','RUNNING','CONFIGURING','COMPLETING','SUSPENDED','REQUEUED','RESIZING'}
    for index, (status, code) in states.items():
        if status not in active and (status != 'COMPLETED' or code != '0:0'):
            raise RuntimeError(f'Array cell {index}: {status} {code}; inspect before retrying')
    return set(states) == set(indices) and all(s == ('COMPLETED','0:0') for s in states.values())


def finish_validation(key, entry, state, state_path):
    # Persist the recovery point BEFORE validating; failure must never persist complete.
    entry['status']='validating';save(state_path,state)
    aggregate(state)
    entry['status']='complete';save(state_path,state)
    print(f'EVALUATED {key} job={entry["job_id"]}',flush=True)


def submit(key, entry, state, state_path):
    freeze_protocol(state,current_protocol())
    rows = [(i,r) for i,r in enumerate(MATRIX['cells']) if f'{r["task"]}:h{r["H"]}' == key]
    frozen = json.dumps({'schema':1,'matrix':MATRIX,'eval_protocol':state['eval_protocol'],'registry':{
        key:{'path':entry['destination'],'checkpoint_id':entry['checkpoint_id']}}},sort_keys=True,indent=2)
    token = hashlib.sha256(frozen.encode()).hexdigest()[:16]
    snapshot_path = f'{OUTPUT}/formal/submitted-{token}.json'
    remote('4090-40ka', '''
from pathlib import Path
import sys
p=Path(sys.argv[1]);p.parent.mkdir(parents=True,exist_ok=True)
if p.exists(): assert p.read_text()==sys.argv[2]
else:
 with p.open('x') as f:f.write(sys.argv[2])
''',snapshot_path,frozen)
    entry.update(status='submitting',submission_token=token,indices=[i for i,_ in rows])
    save(state_path,state)  # A missing receipt is deliberately not auto-resubmitted.
    cmd = ['sbatch','--parsable','--job-name=pi05-'+token,
           '--export=ALL,REFLEX_EVAL_PROTOCOL_ID='+state['eval_protocol']['protocol_id'],
           '--array='+','.join(str(i) for i,_ in rows)+'%4',
           '/shared/home/jianzhongchen/Projects/ReflexBench/scripts/pi05/evaluate_matrix.sbatch',snapshot_path]
    receipt = execute(['ssh','4090-40ka',shlex.join(cmd)],timeout=60).split(';')[0]
    if not receipt.isdigit(): raise RuntimeError('Unknown sbatch receipt: '+receipt)
    entry.update(status='evaluating',job_id=int(receipt),snapshot=snapshot_path)
    save(state_path,state)


def aggregate(state):
    files=[]
    for key,entry in state['models'].items():
        if entry['status'] not in ('complete','validating'):continue
        for index in entry['indices']:
            row=MATRIX['cells'][index]
            files.append(f'{OUTPUT}/evaluations/{entry["job_id"]}_{index}-{row["task"]}-{row["mode"]}-e{row["E"]}-seed{row["seed"]}/results.json')
    remote('4090-40ka', '''
import json,sys,subprocess
from pathlib import Path
files=json.loads(sys.argv[1]);root=Path.home()/'Projects/ReflexBench'
sys.path.insert(0,str(root/'scripts/pi05'))
from eval_protocol import validate
for name in files:
 p=Path(name);data=json.loads(p.read_text());stats=json.loads((p.parent/'policy-stats.json').read_text())
 validate(data['config']['eval_protocol'],sys.argv[3])
 assert len(data['episodes'])==50 and stats['errors']==0 and stats['resets']==50
 assert len(list((p.parent/'videos').glob('*/*.mp4')))==50
subprocess.run(['bash','scripts/pi05/run_python.sh','scripts/pi05/summarize.py',*files,
 '--expected-episodes','50','--expected-protocol-id',sys.argv[3],'--output',sys.argv[2]],cwd=root,check=True,stdout=subprocess.DEVNULL)
print(json.dumps({'cells':len(files),'episodes':len(files)*50}))
''',json.dumps(files),OUTPUT+'/formal/summary.json',state['eval_protocol']['protocol_id'],timeout=600)


def main():
    def terminate(signum,frame):raise SystemExit('Controller terminated')
    signal.signal(signal.SIGTERM,terminate)
    parser=argparse.ArgumentParser()
    parser.add_argument('--state',type=Path,required=True)
    parser.add_argument('--known-hosts',type=Path)
    parser.add_argument('--identity',type=Path,default=Path.home()/'.ssh/id_ed25519')
    parser.add_argument('--run',action='store_true',help='Without this flag only inspect training progress')
    parser.add_argument('--paused-training-horizons',type=int,nargs='+',choices=(10,30,50),default=[],
                        help='Explicitly allow missing training queues for these horizons; does not restart training')
    args=parser.parse_args()
    if not args.run:
        print(json.dumps(snapshot(args.paused_training_horizons),indent=2));return
    args.state.parent.mkdir(parents=True,exist_ok=True)
    lock=args.state.with_suffix('.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=json.loads(args.state.read_text()) if args.state.exists() else {'schema':1,'models':{},'matrix':MATRIX}
    if state.get('matrix')!=MATRIX:
        raise ValueError('Experiment matrix changed since controller state was created')
    if not set(state['models']).issubset({f'{task}:h{h}' for task,h in MODELS}):
        raise ValueError('Unknown models in controller state')
    freeze_protocol(state,current_protocol())
    if state.get('error'):
        state.setdefault('error_history',[]).append({'error':state.pop('error'),'resumed_at_unix':time.time()})
    state['status']='following'
    state['paused_training_horizons']=sorted(set(args.paused_training_horizons))
    save(args.state,state)
    try:
        while True:
            progress=snapshot(args.paused_training_horizons);state['training']=progress;state['updated_at_unix']=time.time()
            save(args.state,state)
            active=False
            for key,entry in state['models'].items():
                if entry['status']=='submitting':
                    raise RuntimeError(f'Uncertain submission {key}, token {entry["submission_token"]}; reconcile sacct before resuming')
                if entry['status']=='evaluating':
                    states=array_states(entry['job_id']);entry['cell_states']={str(i):s for i,s in states.items()}
                    if require_success(states,entry['indices']):
                        entry['status']='validating';save(args.state,state)
                    else:active=True
                if entry['status']=='validating':
                    finish_validation(key,entry,state,args.state)
            if not active:
                for row in progress:
                    key=f'{row["task"]}:h{row["H"]}'
                    if key in state['models'] and state['models'][key]['status']=='complete':continue
                    if not completed_model(row):continue
                    if key not in state['models']:
                        print('EXPORTING '+key,flush=True)
                        source=validate_source(row)
                        destination=transfer(source,args.known_hosts.resolve() if args.known_hosts else None,args.identity.resolve())
                        state['models'][key]={**source,'destination':destination,'status':'exported'}
                        save(args.state,state)
                    submit(key,state['models'][key],state,args.state)
                    print(f'SUBMITTED {key} job={state["models"][key]["job_id"]}',flush=True)
                    break
            save(args.state,state)
            if len(state['models'])==18 and all(e['status']=='complete' for e in state['models'].values()):
                aggregate(state)
                state['status']='complete';save(args.state,state);print('FORMAL_MATRIX_COMPLETE 24300 episodes',flush=True);return
            time.sleep(60)
    except BaseException as exc:
        state['status']='needs_attention';state['error']=str(exc);save(args.state,state)
        raise


if __name__=='__main__':main()
