import argparse, json, math, time
from pathlib import Path
import numpy as np
import torch
from train import RUNS, BASE, VLM, HORIZON, CACHE, FPS, STRIDE, Data, load_policy, save_json
from phase_features import add_clock

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--batch',type=int,default=16)
    ap.add_argument('--resume',type=Path)
    ap.add_argument('--clock',action='store_true')
    args=ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    dest=RUNS/('full3ep_clock' if args.clock else 'full3ep')
    dest.mkdir(exist_ok=True)
    assert not (dest/'report.json').exists(), 'run already complete'
    torch.manual_seed(17)
    torch.set_float32_matmul_precision('high')
    d=Data('cuda')
    assert len(np.unique(d.meta[:,0]))==200 and len(d.rows)==11000
    d.stats=[x for a in (d.state,d.action) for x in (a.mean(0),a.std(0).clip(.01))]
    model=load_policy(clock=args.clock)
    model.train()
    trainable={k:p for k,p in model.named_parameters() if p.requires_grad}
    optim=torch.optim.AdamW(trainable.values(),lr=1e-4,fused=True)
    logs=[]
    start=0
    if args.resume:
        c=torch.load(args.resume,map_location='cpu',weights_only=True)
        assert c['batch']==args.batch and c['base_revision']==BASE.name
        for k,v in c['trainable'].items(): trainable[k].data.copy_(v)
        optim.load_state_dict(c['optimizer'])
        start=c['epochs']
        logs=c['history']
    torch.cuda.reset_peak_memory_stats()
    step_each=math.ceil(len(d.rows)/args.batch)
    episode_first = dict(zip(d.meta[np.r_[True,d.meta[1:,0]!=d.meta[:-1,0]],0],
                           d.rows[np.r_[True,d.meta[1:,0]!=d.meta[:-1,0]]],strict=True))
    def training_batch(ids):
        batch=d.batch(ids)
        if args.clock:
            elapsed=np.array([int(d.rows[i])-episode_first[d.meta[i,0]] for i in ids],np.float32)/FPS
            batch['observation.state']=add_clock(batch['observation.state'],elapsed)
        return batch
    print('Full dataset:',len(d.rows),'anchors, 200 episodes; batch',args.batch,'steps/epoch',step_each,flush=True)
    for epoch in range(start,3):
        begin=time.monotonic()
        order=np.random.default_rng(821+epoch).permutation(len(d.rows))
        assert len(set(order))==len(d.rows)
        vals=[]
        for ib,off in enumerate(range(0,len(order),args.batch),1):
            ids=order[off:off+args.batch]
            optim.zero_grad(set_to_none=True)
            with torch.autocast('cuda',dtype=torch.bfloat16):
                loss,_=model(training_batch(ids))
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_(trainable.values(),10,error_if_nonfinite=True)
            optim.step()
            lv=float(loss.detach())
            if not math.isfinite(lv): raise RuntimeError('nonfinite loss')
            vals.append((lv,len(ids)))
            if ib==1 or ib%100==0:
                print(f'epoch={epoch+1} batch={ib}/{step_each} loss={lv:.5f} grad={float(norm):.4f} peak_GiB={torch.cuda.max_memory_reserved()/2**30:.2f}',flush=True)
        logs.append({'epoch':epoch+1,'anchors':sum(n for _,n in vals),'batches':len(vals),
                     'loss':sum(l*n for l,n in vals)/len(order),'seconds':time.monotonic()-begin})
        checkpoint=dest/f'epoch{epoch+1}.pt'
        if checkpoint.exists(): raise FileExistsError(checkpoint)
        torch.save({'trainable':{k:v.detach().cpu() for k,v in trainable.items()},
                    'clock':args.clock,'optimizer':optim.state_dict(),'batch':args.batch,'epochs':epoch+1,'history':logs,
                    'stats':[torch.from_numpy(x) for x in d.stats],'base_revision':BASE.name,
                    'vlm_revision':VLM.name,'steps':(epoch+1)*step_each,'horizon':HORIZON,
                    'task':d.manifest['task']},checkpoint.with_suffix('.tmp'))
        checkpoint.with_suffix('.tmp').replace(checkpoint)
        print('EPOCH DONE',json.dumps(logs[-1]),flush=True)
    save_json(dest/'report.json',{'episodes':200,'epochs':3,'history':logs,'steps':3*step_each,'batch':args.batch,
               'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30,'base_revision':BASE.name,
               'vision_language_frozen':True,'elapsed_sim_time_input':args.clock,'checkpoint':str(dest/'epoch3.pt')})

if __name__=='__main__': main()
