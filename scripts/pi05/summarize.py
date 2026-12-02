"""Aggregate completed evaluation cells; unsuccessful episodes never become lengths."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
from eval_protocol import validate as validate_protocol


def wilson(k,n):
    if not n: return [None,None]
    z=1.959963984540054; p=k/n; den=1+z*z/n
    center=(p+z*z/(2*n))/den
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [center-half,center+half]


def summary(rows):
    ok=[r for r in rows if r["success"]]
    lengths=[r["first_success_length"] for r in ok]
    if any(x is None for x in lengths): raise ValueError("Successful episode missing first-success length")
    lengths_summary={name:float(fn(lengths)) if lengths else None for name,fn in
            (("mean",np.mean),("median",np.median),("p90",lambda x:np.percentile(x,90)))}
    return {"episodes":len(rows),"successes":len(ok),"success_rate":len(ok)/len(rows),
        "wilson95":wilson(len(ok),len(rows)),"failures":len(rows)-len(ok),
        "timeouts":sum(r["end_reason"]=="timeout" for r in rows),
        "success_length":lengths_summary,
        "success_time_s":{name:None if value is None else value/25 for name,value in lengths_summary.items()}}


def main():
    p=argparse.ArgumentParser();p.add_argument("results",nargs="+",type=Path)
    p.add_argument("--output",required=True,type=Path);p.add_argument("--expected-episodes",type=int,default=50)
    p.add_argument('--expected-protocol-id')
    a=p.parse_args();cells={};paired={};per_seed={};identities={};protocol_id=a.expected_protocol_id
    for path in a.results:
        data=json.loads(path.read_text());cfg=data["config"];rows=data["episodes"]
        current_protocol=validate_protocol(cfg['eval_protocol'],protocol_id)
        protocol_id=current_protocol
        assert cfg["timing_protocol"]=="controlled_steps_v1" and cfg["delay_steps"]==2
        assert len(rows)==a.expected_episodes==data["metrics"]["total_episodes"]
        key=(cfg["task"],cfg["action_horizon"],cfg["replan_steps"],cfg["inference_mode"])
        identity=cfg.get('policy_identity')
        if not identity or not identity.get('checkpoint_id'):
            raise ValueError(f'Missing checkpoint identity: {path}')
        model_key=key[:2]
        prior_identity=identities.setdefault(model_key,identity)
        if prior_identity['checkpoint_id']!=identity['checkpoint_id']:
            raise ValueError(f'Mixed checkpoints for task/H: {model_key}')
        cells.setdefault(key,[]).extend(rows)
        per_seed.setdefault(key,[]).append({"seed":cfg["seed"],**summary(rows)})
        for row in rows:
            assert row["length"]>0 and np.isclose(row["physical_duration_s"],row["length"]/25)
            pair=(cfg["task"],row["episode_seed"])
            prior=paired.setdefault(pair,row["initial_state_sha256"])
            if prior != row["initial_state_sha256"]:
                raise ValueError(f"Paired initial state mismatch: {pair}")
    result=[]
    for key,rows in cells.items():
        ids=[r["episode_seed"] for r in rows]
        if len(ids)!=len(set(ids)): raise ValueError(f"Duplicate episodes: {key}")
        result.append({"task":key[0],"H":key[1],"E":key[2],"mode":key[3],**summary(rows),
                       "per_eval_seed":per_seed[key],"checkpoint_id":identities[key[:2]]['checkpoint_id'],
                       "training_step":identities[key[:2]]['training_step'],"protocol_id":protocol_id})
    a.output.write_text(json.dumps(result,indent=2,allow_nan=False));print(json.dumps(result))
    with a.output.with_suffix(".csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["task","H","E","mode","episodes","successes","success_rate",
                                          "ci95_low","ci95_high","mean_success_length","median_success_length","p90_success_length",
                                          "mean_success_time_s","median_success_time_s","p90_success_time_s","checkpoint_id","training_step"])
        writer.writeheader()
        for row in result:
            writer.writerow({**{k:row[k] for k in ("task","H","E","mode","episodes","successes","success_rate","checkpoint_id","training_step")},
                "ci95_low":row["wilson95"][0],"ci95_high":row["wilson95"][1],
                **{f"{k}_success_length":v for k,v in row["success_length"].items()},
                **{f"{k}_success_time_s":v for k,v in row["success_time_s"].items()}})

if __name__=="__main__": main()
