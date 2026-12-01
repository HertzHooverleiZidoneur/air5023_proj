#!/usr/bin/env python3
"""Run the G1 bottle checkpoint on one RGB/state sample; output commands only to a file."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from train import BASE, CAMERA, CACHE, HORIZON, VLM, Data, load_policy, save_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--state", type=Path, help="JSON array of 29 joint angles in dataset order")
    parser.add_argument("--task", help="Instruction, default: bottle task in the checkpoint")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if bool(args.image) != bool(args.state):
        parser.error("--image and --state must be supplied together")
    if args.output.exists():
        parser.error("--output already exists")
    manifest = json.loads((CACHE/"manifest.json").read_text())
    ckpt = torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    assert ckpt["base_revision"] == BASE.name and ckpt["vlm_revision"] == VLM.name
    assert ckpt["horizon"] == HORIZON
    sm, ss, am, ast = [t.to("cuda") for t in ckpt["stats"]]
    model = load_policy().eval()
    params = {k:v for k,v in model.named_parameters() if v.requires_grad}
    assert params.keys() == ckpt["trainable"].keys()
    for k, v in ckpt["trainable"].items():
        params[k].data.copy_(v)
    task = (args.task or ckpt["task"]).rstrip()
    if args.image:
        with Image.open(args.image) as f:
            rgb = np.asarray(f.convert("RGB")).copy()
        state = np.asarray(json.loads(args.state.read_text()),dtype=np.float32)
        origin = {"image":str(args.image)}
    else:
        d=Data("cuda")
        i=int(d.val[len(d.val)//2])
        rgb = np.asarray(d.rgb[i]).copy()
        state = d.state[d.rows[i]]
        origin = {"holdout_episode":int(d.meta[i,0]),"dataset_row":int(d.rows[i])}
    if state.shape != (29,) or not np.isfinite(state).all():
        parser.error("Invalid joint state, expected 29 finite numbers")
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    from transformers import AutoTokenizer
    tokens = AutoTokenizer.from_pretrained(str(VLM),local_files_only=True)(
        task+"\n",return_tensors="pt",truncation=True,max_length=48)
    batch = {CAMERA:torch.as_tensor(rgb,device="cuda").permute(2,0,1)[None].float()/255.,
             "observation.state":(torch.as_tensor(state,device="cuda")[None]-sm)/ss,
             OBS_LANGUAGE_TOKENS:tokens.input_ids.to("cuda"),
             OBS_LANGUAGE_ATTENTION_MASK:tokens.attention_mask.to("cuda",dtype=torch.bool)}
    torch.manual_seed(args.seed)
    torch.cuda.synchronize()
    t=time.perf_counter()
    with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16):
        pred=model.predict_action_chunk(batch).float()[0]*ast+am
    torch.cuda.synchronize()
    actions=pred.cpu().numpy()
    assert actions.shape == (HORIZON,31) and np.isfinite(actions).all()
    save_json(args.output,{"source":origin,"model_step":ckpt["steps"],"task":task,"fps":24,
                           "chunk_shape":list(actions.shape),
                           "first_chunk_ms":(time.perf_counter()-t)*1000,
                           "action_names":manifest["action_names"],
                           "hand_threshold_spot_check":(actions[:,-2:]>=0.5).astype(int).tolist(),
                           "raw_commands_simulation_only":actions.tolist()})
    print("saved",args.output, list(actions.shape), origin, flush=True)


if __name__=="__main__":
    main()
