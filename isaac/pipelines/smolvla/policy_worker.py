import argparse,time
from pathlib import Path
import numpy as np
import torch
from train import load_policy, BASE, VLM, HORIZON, CAMERA
from render_live import wait, atomic_array
from phase_features import add_clock

def main():
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS
    from transformers import AutoTokenizer
    p=argparse.ArgumentParser()
    p.add_argument('--bridge',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--seed',type=int,default=17)
    a=p.parse_args()
    torch.set_float32_matmul_precision('high')
    ckpt=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    assert ckpt['base_revision']==BASE.name and ckpt['vlm_revision']==VLM.name
    assert ckpt['horizon']==HORIZON
    stats=[x.to('cuda') for x in ckpt['stats']]
    sm,ss,am,ast=stats
    model=load_policy(clock=ckpt.get('clock',False)).eval()
    params={k:v for k,v in model.named_parameters() if v.requires_grad}
    assert params.keys()==ckpt['trainable'].keys()
    for k,v in ckpt['trainable'].items(): params[k].data.copy_(v)
    tokens=AutoTokenizer.from_pretrained(str(VLM),local_files_only=True)(ckpt['task'].rstrip()+'\n',
                                                                        return_tensors='pt',max_length=48,truncation=True)
    txt={OBS_LANGUAGE_TOKENS:tokens.input_ids.to('cuda'),
         OBS_LANGUAGE_ATTENTION_MASK:tokens.attention_mask.to('cuda',dtype=torch.bool)}
    print("loaded",a.checkpoint,flush=True)
    for i in range(1,500):
        p=a.bridge/f'rgb.{i}.npy'
        if not wait(p): break
        rgb=np.load(p,allow_pickle=False)
        with np.load(a.bridge/f'request.{i}.npz',allow_pickle=False) as r:
            q=r['state']
            elapsed=float(r['frame'])/24 if ckpt.get('clock',False) else 0.
        assert rgb.shape==(144,256,3) and q.shape==(29,) and np.isfinite(q).all()
        batch=txt|{CAMERA:torch.as_tensor(rgb,device='cuda').permute(2,0,1)[None].float()/255,
                   'observation.state':(torch.as_tensor(q,device='cuda')[None]-sm)/ss}
        if ckpt.get('clock',False): batch['observation.state']=add_clock(batch['observation.state'],[elapsed])
        torch.manual_seed(a.seed+i)
        t=time.monotonic()
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            pred=model.predict_action_chunk(batch).float()[0]*ast+am
        result=pred.cpu().numpy()
        assert result.shape==(16,31) and np.isfinite(result).all()
        atomic_array(a.bridge/f'action.{i}.npy',result)
        if i%10==1: print('inference',i,f'{1000*(time.monotonic()-t):.0f} ms',flush=True)

if __name__=='__main__': main()
