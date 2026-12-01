"""Paired offline check on five time points in every held-out episode."""
import json
from pathlib import Path

import numpy as np
import torch
from train import CAMERA, RUNS, HORIZON, Data, load_policy, save_json


def run(mode, model, data, ids):
    preds=[]
    model.eval()
    for ix in range(0,len(ids),4):
        batch=data.batch(ids[ix:ix+4],training=False)
        if mode.endswith("_blank"):
            batch[CAMERA].zero_()
        torch.manual_seed(7131+ix)
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
            preds.append(model.predict_action_chunk(batch).float().cpu())
    metrics,pred=data.metrics(torch.cat(preds),ids)
    p=data.rows[ids,None]+np.arange(HORIZON)
    mask=p<data.meta[ids,1,None]
    y=data.action[np.minimum(p,data.meta[ids,1,None]-1),30][mask].astype(bool)
    yhat=(pred[...,30][mask]>=.5)
    assert metrics["all_finite"]
    metrics["grasp_balanced_accuracy"] = float((yhat[y].mean()+(~yhat[~y]).mean())/2)
    print(mode,metrics,flush=True)
    return metrics


if __name__=="__main__":
    d=Data("cuda")
    m=load_policy()
    episodes=np.unique(d.meta[d.val,0])
    ids=[]
    for k in episodes:
        candidates=d.val[d.meta[d.val,0]==k]
        ids.extend(candidates[np.round(np.array([.06,.24,.42,.60,.80])*(len(candidates)-1)).astype(int)])
    ids=np.asarray(ids)
    assert len(ids)==200 and len(episodes)==40
    results={"episodes":episodes.tolist(),"evaluation_ids":ids.tolist(),"windows_per_episode":5,
             "note":"Offline labels on the same simulation data family. Blank RGB is an input perturbation, not a separate trained state-only baseline."}
    results["untuned"]=run("untuned",m,d,ids)
    for name in ("smoke80","pilot400"):
        ckpt=torch.load(RUNS/name/"checkpoint.pt",weights_only=True,map_location="cpu")
        params={k:v for k,v in m.named_parameters() if v.requires_grad}
        assert params.keys()==ckpt["trainable"].keys()
        for k,v in ckpt["trainable"].items():
            params[k].data.copy_(v)
        results[name]=run(name,m,d,ids)
    results["pilot400_blank"]=run("pilot400_blank",m,d,ids)
    save_json(RUNS/"holdout40_report.json",results)
