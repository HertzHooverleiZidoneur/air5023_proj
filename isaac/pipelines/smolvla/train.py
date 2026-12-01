#!/usr/bin/env python3
"""Offline SmolVLA fine-tuning and checkpoint readback for the simulated G1 bottle task."""
import argparse
import json
import os
import time
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import torch

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
ROOT = Path(os.environ.get("G1_DATASET", PROJECT / "runtime/datasets/g1_grasp_bottle_200"))
RUNS = PROJECT / "runtime/runs"
CAMERA = "observation.images.replay"
PREFIX = f"videos/{CAMERA}"
FPS = 24
HORIZON = 16
STRIDE = 8
WIDTH, HEIGHT = 256, 144
BASE = Path(os.environ.get("HF_HOME", PROJECT / "runtime/hf")) / "hub/models--lerobot--smolvla_base/snapshots/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6"
VLM = Path(os.environ.get("HF_HOME", PROJECT / "runtime/hf")) / "hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct/snapshots/4cde9d208e19519c36917aa170fffc7e381aa0ad"
CACHE = PROJECT / "runtime/frame_cache"


def save_json(path, d):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def cache_data():
    CACHE.mkdir(parents=True, exist_ok=True)
    if (CACHE / "manifest.json").exists():
        return
    info = json.loads((ROOT / "meta/info.json").read_text())
    assert info["fps"] == FPS and info["total_tasks"] == 1
    rows = pq.read_table(ROOT / "data/chunk-000/file-000.parquet")
    episodes = pq.read_table(ROOT / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
    taskrows = pq.read_table(ROOT / "meta/tasks.parquet").to_pylist()
    first = taskrows[0]
    task = first.get("task") or first.get("__index_level_0__")
    if not isinstance(task, str) or not task.strip():
        raise ValueError(f"Missing task text. Task row columns: {list(first)}")
    assert len(rows) == info["total_frames"]
    state = np.array(rows["observation.state"].to_pylist(), np.float32)
    action = np.array(rows["action"].to_pylist(), np.float32)
    assert state.shape == (86600,29) and action.shape == (86600,31)
    assert np.isfinite(state).all() and np.isfinite(action).all()
    assert set(np.unique(action[:, -2:])).issubset({0.,1.})
    ep_idx = np.array(rows["episode_index"].to_pylist())
    f_idx = np.array(rows["frame_index"].to_pylist())
    timestamps = np.array(rows["timestamp"].to_pylist())
    order = np.random.default_rng(21).permutation(200)
    heldout = set(order[:40].tolist())
    frames, queries, meta = [], {}, []
    for entry in sorted(episodes, key=lambda e: e["episode_index"]):
        ep = int(entry["episode_index"])
        start, end = int(entry["dataset_from_index"]), int(entry["dataset_to_index"])
        assert np.all(ep_idx[start:end] == ep)
        assert np.array_equal(f_idx[start:end],np.arange(end-start))
        assert np.allclose(timestamps[start:end],np.arange(end-start)/FPS,atol=2e-6)
        assert (entry[f"{PREFIX}/chunk_index"], entry[f"{PREFIX}/file_index"]) == (0,0)
        first_sec = entry[f"{PREFIX}/from_timestamp"]
        for f in range(0,end-start,STRIDE):
            t = first_sec + f/FPS
            key = round(t*FPS)
            assert key not in queries and abs(key/FPS-t)<.0001
            queries[key] = (len(frames), t)
            frames.append(min(start+f,end-1))
            meta.append((ep,end,ep in heldout))
    assert len(episodes)==200 and len(queries)==len(frames)
    print(f"Decoding {len(frames)} RGB anchors across {len(episodes)} episodes...",flush=True)
    rgb = np.lib.format.open_memmap(CACHE / "rgb.npy",mode="w+",dtype=np.uint8,
                                   shape=(len(frames), HEIGHT, WIDTH,3))
    mp4 = ROOT / PREFIX / "chunk-000/file-000.mp4"
    count = 0
    with av.open(str(mp4)) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        stream.thread_count = 4
        for frame in container.decode(stream):
            t = float(frame.pts * frame.time_base)
            match = queries.pop(round(t*FPS), None)
            if match is None:
                continue
            i, expected = match
            assert abs(t-expected)<.0001,(t,expected)
            rgb[i] = frame.reformat(width=WIDTH,height=HEIGHT,format="rgb24").to_ndarray()
            count += 1
            if count%2000==0: print("RGB",count,flush=True)
            if not queries:
                break
    rgb.flush()
    assert not queries and count==len(frames)
    np.savez(CACHE / "arrays.npz",state=state,action=action,rows=frames,meta=np.asarray(meta))
    save_json(CACHE / "manifest.json", {"task":task,"anchors":len(frames),"fps":FPS,
        "stride":STRIDE,"holdout_episodes":sorted(heldout),"train_episodes":sorted(set(range(200))-heldout),
        "state_names":info["features"]["observation.state"]["names"],
        "action_names":info["features"]["action"]["names"]})
    print("RGB cache verified",count,"holdout",len(heldout),flush=True)


class Data:
    def __init__(self, device):
        from transformers import AutoTokenizer
        from lerobot.utils.constants import OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK
        self.device = device
        self.manifest = json.loads((CACHE / "manifest.json").read_text())
        with np.load(CACHE / "arrays.npz") as a:
            self.state, self.action, self.rows, self.meta = [a[k] for k in ("state","action","rows","meta")]
        self.rgb = np.load(CACHE / "rgb.npy",mmap_mode="r")
        self.train = np.flatnonzero(self.meta[:,2]==0)
        self.val = np.flatnonzero(self.meta[:,2]==1)
        # Compute normalization on training episodes only, using all 24 Hz frame rows.
        starts = self.rows[np.r_[True,self.meta[1:,0]!=self.meta[:-1,0]]]
        cuts = self.meta[np.r_[True,self.meta[1:,0]!=self.meta[:-1,0]]]
        train_frames = np.concatenate([np.arange(s,e) for s,(_,e,v) in zip(starts,cuts) if not v])
        self.stats = [x for a in (self.state,self.action)
                      for x in (a[train_frames].mean(0), a[train_frames].std(0).clip(.01))]
        self.tokens = AutoTokenizer.from_pretrained(str(VLM),local_files_only=True)(
            self.manifest["task"].rstrip()+"\n",return_tensors="pt",max_length=48,truncation=True)
        self.lang, self.lang_mask = OBS_LANGUAGE_TOKENS, OBS_LANGUAGE_ATTENTION_MASK

    def batch(self, ids, training=True):
        ids = np.atleast_1d(ids)
        s, e = self.rows[ids], self.meta[ids,1]
        action_rows = s[:,None] + np.arange(HORIZON)
        to_device = lambda a: torch.as_tensor(a,device=self.device)
        sm, ss, am, ast = self.stats
        out = {CAMERA:to_device(self.rgb[ids]).permute(0,3,1,2).float()/255.,
               "observation.state":to_device((self.state[s]-sm)/ss),
               self.lang:self.tokens.input_ids.to(self.device).expand(len(ids),-1),
               self.lang_mask:self.tokens.attention_mask.to(self.device,dtype=torch.bool).expand(len(ids),-1)}
        if training:
            out.update(action=to_device((self.action[np.minimum(action_rows,e[:,None]-1)]-am)/ast),
                       actions_id_pad=to_device(action_rows>=e[:,None]))
        return out

    def metrics(self, prediction, ids):
        am, ast = self.stats[2:]
        pred = prediction.float().cpu().numpy()*ast+am
        s, e = self.rows[ids], self.meta[ids,1]
        positions = s[:,None]+np.arange(HORIZON)
        mask = positions<e[:,None]
        real = self.action[np.minimum(positions,e[:,None]-1)]
        mate = [(pred[...,29+i][mask]>=.5)==(real[...,29+i][mask]>=.5) for i in range(2)]
        return {"shape":list(pred.shape),"all_finite":bool(np.isfinite(pred).all()),
                "right_arm_mae_rad":float(np.abs(pred[...,22:29]-real[...,22:29])[mask].mean()),
                "right_grasp_accuracy":float(mate[1].mean()),
                "right_grasp_positive_fraction":float(real[...,30][mask].mean())}, pred


def load_policy(clock=False):
    from lerobot.configs.types import FeatureType, PolicyFeature
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from safetensors.torch import load_model
    cfg = PreTrainedConfig.from_pretrained(str(BASE),local_files_only=True)
    assert isinstance(cfg, SmolVLAConfig)
    cfg.vlm_model_name = str(VLM)
    cfg.load_vlm_weights = False  # Full policy weights below include its VLM; do not download twice.
    cfg.device = "cuda"
    cfg.input_features = {"observation.state":PolicyFeature(FeatureType.STATE,(32 if clock else 29,)),
                          CAMERA:PolicyFeature(FeatureType.VISUAL,(3,HEIGHT,WIDTH))}
    cfg.output_features = {"action":PolicyFeature(FeatureType.ACTION,(31,))}
    cfg.chunk_size = HORIZON
    cfg.n_action_steps = 8
    cfg.resize_imgs_with_padding = (256,256)
    cfg.freeze_vision_encoder = cfg.train_expert_only = cfg.train_state_proj = True
    policy = SmolVLAPolicy(cfg)
    load_model(policy,str(BASE / "model.safetensors"),strict=True)
    return policy.to("cuda")


def evaluate(model,d,seed):
    val_rng = np.random.default_rng(513)
    ids = val_rng.choice(d.val,16,replace=False)
    model.eval()
    usec=[]
    outputs=[]
    for i in ids:
        torch.manual_seed(seed+int(i))
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
            pred = model.predict_action_chunk(d.batch([int(i)],training=False))
        torch.cuda.synchronize()
        usec.append(time.perf_counter()-t)
        outputs.append(pred.float().cpu())
    vals, pred_np = d.metrics(torch.cat(outputs),ids)
    vals["median_chunk_ms"] = 1000*float(np.median(usec[1:]))
    return vals,pred_np


def run(args):
    assert torch.cuda.is_available(), "CUDA unavailable"
    torch.manual_seed(17)
    torch.set_float32_matmul_precision("high")
    d = Data("cuda")
    model = load_policy()
    trainable = {n:p for n,p in model.named_parameters() if p.requires_grad}
    assert trainable and not any("vlm_with_expert.vlm." in k for k in trainable)
    optim = torch.optim.AdamW(trainable.values(),lr=args.lr)
    torch.cuda.reset_peak_memory_stats()
    nparams = sum(p.numel() for p in model.parameters())
    ntrain = sum(p.numel() for p in trainable.values())
    print("GPU",torch.cuda.get_device_name(),"params",nparams,"trainable",ntrain,
          "train anchors",len(d.train),"val anchors",len(d.val),"task",d.manifest["task"],flush=True)
    target = RUNS / args.run
    RUNS.mkdir(parents=True, exist_ok=True)
    target.mkdir(exist_ok=True)
    if (target/"report.json").exists(): raise RuntimeError("Run already completed: "+str(target))
    start_at = 0
    all_loss = []
    if args.resume:
        ckpt = torch.load(args.resume,map_location="cpu",weights_only=True)
        assert trainable.keys()==ckpt["trainable"].keys()
        for k,v in ckpt["trainable"].items():
            trainable[k].data.copy_(v)
        optim.load_state_dict(ckpt["optimizer"])
        start_at = ckpt["steps"]
        all_loss = ckpt["losses"]
    baseline,_ = evaluate(model,d,29)
    print("Before",baseline,flush=True)
    model.train()
    begin = time.perf_counter()
    for n in range(start_at,args.steps):
        rng=np.random.default_rng(7145+n)
        torch.manual_seed(40000+n)
        ids=rng.choice(d.train,size=args.batch,replace=False)
        optim.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss,_ = model(d.batch(ids))
        if not torch.isfinite(loss): raise ValueError(f"nonfinite loss at {n}")
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(trainable.values(),10,error_if_nonfinite=True)
        optim.step()
        all_loss.append(float(loss.detach()))
        if n==start_at or (n+1)%5==0:
            print(f"step={n+1} loss={float(loss.detach()):.5f} grad={float(gn):.4f} peak_GiB={torch.cuda.max_memory_reserved()/2**30:.2f}",flush=True)
    assert args.steps > start_at
    train_sec=time.perf_counter()-begin
    checkpoint = target/"checkpoint.pt"
    torch.save({"trainable":{k:v.detach().cpu() for k,v in trainable.items()},
                "optimizer":optim.state_dict(),"steps":args.steps,"losses":all_loss,
                "stats":[torch.from_numpy(x) for x in d.stats],"base_revision":BASE.name,
                "vlm_revision":VLM.name,"horizon":HORIZON,"task":d.manifest["task"]},target/"checkpoint.tmp")
    (target/"checkpoint.tmp").replace(checkpoint)
    del optim, trainable, model
    torch.cuda.empty_cache()
    reloaded = load_policy()
    result = torch.load(checkpoint,map_location="cpu",weights_only=True)
    reloaded_params = {k:v for k,v in reloaded.named_parameters() if v.requires_grad}
    assert reloaded_params.keys() == result["trainable"].keys()
    for k,v in result["trainable"].items():
        reloaded_params[k].data.copy_(v)
    after,pred=evaluate(reloaded,d,29)
    assert after["all_finite"] and after["shape"] == [16,HORIZON,31]
    np.save(target/"holdout_pred_actions.npy",pred)
    report={"base_revision":BASE.name,"steps":args.steps,"batch":args.batch,"gpu":torch.cuda.get_device_name(),
            "trainable":ntrain,"params":nparams,"train_seconds":train_sec,
            "max_reserved_GiB":torch.cuda.max_memory_reserved()/2**30,
            "initial_5_loss":float(np.mean(all_loss[:5])),"final_5_loss":float(np.mean(all_loss[-5:])),
            "baseline":baseline,"reloaded_checkpoint":after,"train_episodes":160,"holdout_episodes":40,
            "train_anchors":len(d.train),"holdout_anchors":len(d.val),
            "checkpoint":str(checkpoint),"evaluation":"offline held-out replay, not closed-loop success"}
    save_json(target/"report.json",report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--prepare",action="store_true")
    p.add_argument("--steps",type=int,default=80)
    p.add_argument("--batch",type=int,default=4)
    p.add_argument("--lr",type=float,default=1e-4)
    p.add_argument("--run",default="smoke80")
    p.add_argument("--resume")
    args=p.parse_args()
    if args.prepare: cache_data()
    else: run(args)
