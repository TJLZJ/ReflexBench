"""Audit prepared inputs, normalization round-trip, and action episode boundaries."""
import argparse
import json
from pathlib import Path
import numpy as np
from openpi import transforms
from reflex_config import TASKS,ReflexDataset,make_config


def main():
    p=argparse.ArgumentParser();p.add_argument("--data",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True);a=p.parse_args();report={}
    manifest=json.loads((a.data/"manifest.json").read_text())
    for task in TASKS:
        train=ReflexDataset(a.data,task,50,"train");val=ReflexDataset(a.data,task,50,"val")
        assert not set(train.indices).intersection(val.indices)
        assert len(train.indices)+len(val.indices)==sum(np.load(a.data/"task.npy",mmap_mode="r")==TASKS.index(task))
        cfg=make_config(task,50,a.data);dc=cfg.data.create(cfg.assets_dirs,cfg.model)
        norm=transforms.Normalize(dc.norm_stats,use_quantiles=True)
        inverse=transforms.Unnormalize(dc.norm_stats,use_quantiles=True)
        max_error=0.
        for dataset in (train,val):
            for k in (0,len(dataset)//2,len(dataset)-1):
                sample=dataset[k]
                roundtrip=inverse(norm({"state":sample["state"].copy(),"actions":sample["actions"].copy()}))
                for key in ("state","actions"):
                    err=float(np.abs(roundtrip[key]-sample[key]).max());max_error=max(max_error,err)
                    np.testing.assert_allclose(roundtrip[key],sample[key],atol=2e-5)
                converted=dc.data_transforms.inputs[0](sample)
                assert not converted["image_mask"]["right_wrist_0_rgb"]
                assert converted["image_mask"]["base_0_rgb"] and converted["image_mask"]["left_wrist_0_rgb"]
                assert sample["fixed_cam"].std()>1 and sample["wrist_cam"].std()>1
        # End-of-episode actions must repeat the same episode's final target.
        boundaries=np.flatnonzero(train.indices+1==train.arrays["episode_end"][train.indices])
        for k in boundaries:
            sample=train[int(k)]
            np.testing.assert_array_equal(sample["actions"],np.repeat(sample["actions"][:1],50,axis=0))
        report[task]={"train_episodes":len(manifest["tasks"][task]["train"]),
                      "val_episodes":len(manifest["tasks"][task]["val"]),"train_frames":len(train),"val_frames":len(val),
                      "normalization_roundtrip_max_abs_error":max_error,"episode_boundary_checks":len(boundaries)}
    a.output.write_text(json.dumps(report,indent=2));print(json.dumps(report))

if __name__=="__main__":main()
