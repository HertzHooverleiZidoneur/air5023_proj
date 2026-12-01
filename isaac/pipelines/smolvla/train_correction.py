import argparse, json, time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from train import PROJECT, RUNS, BASE, VLM, HORIZON, CAMERA, Data, load_policy, save_json
from phase_features import add_clock

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--steps',type=int,default=450)
    ap.add_argument('--batch',type=int,default=12)
    ap.add_argument('--lr',type=float,default=3e-5)
    ap.add_argument('--name',default='correction450')
    ap.add_argument('--checkpoint',type=Path,default=RUNS/'full3ep_clock/epoch3.pt')
    a=ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    target=RUNS/a.name
    target.mkdir()
    torch.manual_seed(41)
    torch.set_float32_matmul_precision('high')
    d=Data('cuda')
    model=load_policy(clock=True)
    state=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    params={k:v for k,v in model.named_parameters() if v.requires_grad}
    assert params.keys()==state['trainable'].keys() and state['clock']
    for k,v in state['trainable'].items(): params[k].data.copy_(v)
    model.train()
    sm,ss,am,ast=[t.numpy() for t in state['stats']]
    optim=torch.optim.AdamW(params.values(),lr=a.lr,fused=True)
    data=[]
    for p in sorted((PROJECT/'runtime/corrections').glob('b*')):
        if not (p/'rgb/render.json').exists(): continue
        assert json.loads((p/'acceptance.json').read_text())['success']
        assert not json.loads((p/'left_contacts.json').read_text())['other_shape_tick_counts']
        rows=list(map(json.loads,(p/'trajectory.jsonl').read_text().splitlines()))
        q=np.array([r['body_measured_sim_rad'] for r in rows],np.float32)
        cmd=np.array([r['body_reference_rad']+[r['left_grasp_cmd'],r['right_grasp_cmd']] for r in rows],np.float32)
        rgb=[]
        for i in range(0,len(rows),3):
            with Image.open(p/'rgb/frames'/f'frame-{i:06d}.png') as f:
                rgb.append(np.asarray(f.convert('RGB').resize((256,144),Image.Resampling.BILINEAR)))
        assert len(rows)==433 and q.shape==(433,29) and cmd.shape==(433,31)
        data.append((p.name,q,cmd,np.stack(rgb)))
    if not data: raise RuntimeError('No verified corrective demonstrations')
    print('corrections', [x[0] for x in data],flush=True)
    rng=np.random.default_rng(2231)
    aweight=torch.ones(32,device='cuda')
    aweight[22:29]=5.
    aweight[30]=3.
    aweight[32-1]=0.
    aweight[:22]=1.5
    losses=[]
    def tensor(x): return torch.as_tensor(x,device='cuda')
    begin=time.monotonic()
    for k in range(a.steps):
        ep=rng.integers(len(data),size=a.batch)
        # Whole nominal trajectory, with extra anchors across lift, lowering and release.
        t=rng.integers(0,432,size=a.batch)
        t[:a.batch//3]=rng.integers(224,359,size=a.batch//3)
        t=t//3*3
        q=np.stack([data[j][1][i] for j,i in zip(ep,t)])
        cam=np.stack([data[j][3][i//3] for j,i in zip(ep,t)])
        ticks=t[:,None]+1+np.arange(HORIZON)
        cmd=np.stack([data[j][2][np.minimum(i,432)] for j,i in zip(ep,ticks)])
        # Milliradian observation perturbations around the real simulated trajectory.
        q+=rng.normal(0,.003,q.shape).astype(np.float32)
        obs={CAMERA:tensor(cam).permute(0,3,1,2).float()/255.,
             'observation.state':add_clock(tensor((q-sm)/ss),t/24.),
             d.lang:d.tokens.input_ids.to('cuda').expand(a.batch,-1),
             d.lang_mask:d.tokens.attention_mask.to('cuda',dtype=torch.bool).expand(a.batch,-1),
             'action':tensor((cmd-am)/ast)}
        optim.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            images,masks=model.prepare_images(obs)
            raw=model.model.forward(images,masks,obs[d.lang],obs[d.lang_mask],
                   model.prepare_state(obs),model.prepare_action(obs),None,None)
            loss=(raw*aweight*tensor(ticks<=432).unsqueeze(-1)).mean()
        loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(params.values(),10,error_if_nonfinite=True)
        optim.step()
        losses.append(float(loss.detach()))
        if k==0 or (k+1)%50==0: print(k+1,round(float(np.mean(losses[-25:])),6),float(gn),flush=True)
    name=target/'checkpoint.pt'
    output={k:state[k] for k in ('base_revision','vlm_revision','horizon','task','stats','clock')}
    output.update(trainable={k:v.detach().cpu() for k,v in params.items()},steps=state['steps']+a.steps,
                  corrective_steps=a.steps)
    torch.save(output,name.with_suffix('.tmp'))
    name.with_suffix('.tmp').replace(name)
    save_json(target/'report.json',{'corrections':[x[0] for x in data],'steps':a.steps,'lr':a.lr,
              'initial25':float(np.mean(losses[:25])),'final25':float(np.mean(losses[-25:])),
              'seconds':time.monotonic()-begin,'checkpoint':str(name)})
if __name__=='__main__': main()
