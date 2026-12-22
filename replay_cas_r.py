"""Replay only updates skipped by the official AMP scaler. Keep the primary numbers immutable."""
import csv
import gc
import json
import math
import time
from types import SimpleNamespace

if __name__ == '__main__':
    from cas_r_logging import keep_worker_logs
    keep_worker_logs()

import cas_imagenet_r as main
import torch
import numpy as np

class LowerScale(main.TPT):
    def pre_adaptation(self,args):
        super().pre_adaptation(args)
        self.scaler=torch.amp.GradScaler('cuda',init_scale=float(args.scale))

def replay(ds,arch):
    folder=main.RESULTS/arch
    with np.load(folder/'resume.npz',allow_pickle=False) as f:
        cfg=json.loads(f['config'].item())
        a=f['stats']
    assert len(a)==30000 and cfg['arch']==arch
    ids=np.where(a[:,8]!=0)[0].tolist()
    if not ids: return []
    print(arch,'checking',len(ids),'AMP skips from saved augmentation states',flush=True)
    main.set_random_seed(cfg['seed'])
    path=main.ROOT/'weights'/(arch+'.pt')
    assert main.digest(path)==cfg['weight_sha256']
    model=main.get_coop(str(path),[main.imagenet_classes[i] for i in main.IDS],
                        0,4,'a_photo_of_a').cuda(0).eval().requires_grad_(False)
    model.prompt_learner.ctx.requires_grad_(True)
    args=SimpleNamespace(gpu=0,load=None,lr=.005,tta_steps=1,selection_p=.1,metric='cas')
    reference=main.TPT(model,args)
    retry=LowerScale(model,args)
    rows=[]
    for i in ids:
        state=torch.from_numpy(np.load(folder/'amp_rng'/f'{i}.npy',allow_pickle=False))
        _,cpu,y,_=main.prefetch(ds,i,state)
        assert y==a[i,1]
        xs=cpu.cuda(non_blocking=True)
        orig=reference.adaptation_process(xs[:1],xs,args)
        # Check the replayed classifications and record any score rounding differences.
        for scale in (125.,15.625,1.,.125):
            args.scale=scale
            alt=retry.adaptation_process(xs[:1],xs,args)
            if retry.scaler.get_scale()>=scale: break
        else: raise FloatingPointError(f'AMP retry failed on {arch} {i}')
        if alt['zs_pred']!=orig['zs_pred'] or (alt['metric']!=orig['metric'] and math.isfinite(orig['metric'])):
            raise RuntimeError('Nondeterministic predictions on replay')
        rows.append(dict(arch=arch,index=i,label=y,original_zs=int(a[i,2]),original_tpt=int(a[i,3]),
            original_cas=float(a[i,4]),replay_zs=orig['zs_pred'],replay_tpt=orig['tta_pred'],
            replay_cas=orig['metric'],replay_amp_skip=int(reference.scaler.get_scale()<1000),
            retry_scale=scale,retry_tpt=alt['tta_pred']))
        print(arch,i,'original, replay, new',int(a[i,3]),orig['tta_pred'],alt['tta_pred'],
              'replay CAS error',round(abs(orig['metric']-a[i,4]),7),flush=True)
    return rows

def save(name,rows):
    with (main.RESULTS/name).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def summarize(rows):
    result=[]
    for arch in main.WEIGHTS:
        with (main.RESULTS/arch/'cas_decisions.csv').open('r',newline='',encoding='utf-8-sig') as f:
            ds=list(csv.DictReader(f))
        assert len(ds)==main.N
        changes={r['index']:r for r in rows if r['arch']==arch}
        assert len(changes)==sum(int(r['amp_skip']) for r in ds)
        for b in [10,30,50,70,100]:
            mask=[True if b==100 else bool(int(r['adapt_'+str(b)])) for r in ds]
            assert sum(mask)==300*b
            before=after=0
            for i,r in enumerate(ds):
                y=int(r['label'])
                p=int(r['tta_pred'] if mask[i] else r['zs_pred'])
                v=changes[i]['retry_tpt'] if mask[i] and i in changes else p
                before+=int(y==p)
                after+=int(y==v)
            result.append(dict(arch=arch,budget_pct=b,selected=sum(mask),scaler_retries=sum(mask[i] for i in changes),
                 published_code_correct=before,retried_correct=after,original_top1_pct=round(before*100/main.N,6),
                 retry_top1_pct=round(after*100/main.N,6),delta_pp=round((after-before)*100/main.N,6)))
    save('amp_sensitivity.csv',result)
    print(json.dumps(result,indent=1))

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark=True
    ds=main.dataset()
    rows=[]
    for arch in main.WEIGHTS:
        rows+=replay(ds,arch)
        if rows: save('amp_replay.csv',rows)
        gc.collect()
        torch.cuda.empty_cache()
    summarize(rows)
