"""Validate available checkpoint registrations and submit a bounded Slurm array."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


def selected_cells(matrix,registry):
    allowed={f'{r["task"]}:h{r["H"]}':(r['task'],r['H']) for r in matrix['cells']}
    models={}
    for key,entry in registry.items():
        if key not in allowed:
            raise ValueError(f'Unknown task/H registry key: {key}')
        checkpoint=Path(entry if isinstance(entry,str) else entry['path']).resolve()
        meta=json.loads((checkpoint/'run.json').read_text())
        identity=json.loads((checkpoint/'checkpoint-manifest.json').read_text())
        if (meta['task'],meta['horizon'])!=allowed[key] or not identity.get('checkpoint_id'):
            raise ValueError(f'Checkpoint registration mismatch: {key}')
        if isinstance(entry,dict) and identity['checkpoint_id']!=entry['checkpoint_id']:
            raise ValueError(f'Submitted checkpoint changed: {key}')
        models[key]=checkpoint
    selected=[]
    for index,row in enumerate(matrix['cells']):
        key=f'{row["task"]}:h{row["H"]}'
        if key not in registry:
            continue
        selected.append((index,row,models[key]))
    if not selected:
        raise ValueError('No registered checkpoints match the matrix')
    return selected


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--registry',required=True,type=Path,help='JSON {"task:hH":"exported checkpoint directory"}')
    p.add_argument('--submit',action='store_true',help='Without this flag only print the validated job selection')
    p.add_argument('--worker',action='store_true')
    p.add_argument('--concurrency',type=int,default=4)
    args=p.parse_args()
    if args.concurrency<1: p.error('Concurrency must be positive')
    root=Path(__file__).resolve().parents[2]
    source=json.loads(args.registry.read_text())
    if args.worker:
        if source.get('schema')!=1: raise ValueError('Worker requires an immutable submission snapshot')
        matrix,registry=source['matrix'],source['registry']
    else:
        matrix=json.loads((root/'scripts/pi05/evaluation_matrix.json').read_text())
        registry=source
    cells=selected_cells(matrix,registry)
    if args.worker:
        index=int(os.environ['SLURM_ARRAY_TASK_ID'])
        _,row,checkpoint=next(item for item in cells if item[0]==index)
        subprocess.run(['bash',str(root/'scripts/pi05/evaluate.sbatch'),str(checkpoint),row['mode'],
                        str(row['E']),str(row['seed']),str(row['episodes'])],check=True,cwd=root)
    else:
        selection=','.join(str(i) for i,_,_ in cells)+f'%{args.concurrency}'
        print(json.dumps({'registered_models':len(registry),'cells':len(cells),
                          'episodes':sum(row['episodes'] for _,row,_ in cells),'array':selection}))
        if args.submit:
            frozen={}
            for _,row,path in cells:
                key=f'{row["task"]}:h{row["H"]}'
                if key not in frozen:
                    identity=json.loads((path/'checkpoint-manifest.json').read_text())
                    frozen[key]={'path':str(path),'checkpoint_id':identity['checkpoint_id']}
            content=json.dumps({'schema':1,'registry':frozen,'matrix':matrix},sort_keys=True,indent=2)
            snapshot=args.registry.resolve().parent/f'submitted-{hashlib.sha256(content.encode()).hexdigest()[:16]}.json'
            if snapshot.exists():
                if snapshot.read_text()!=content: raise ValueError('Registry snapshot collision')
            else:
                with snapshot.open('x') as stream: stream.write(content)
            subprocess.run(['sbatch',f'--array={selection}',str(root/'scripts/pi05/evaluate_matrix.sbatch'),
                            str(snapshot)],check=True,cwd=root)


if __name__=='__main__': main()
