"""Full ImageNet-R, CLIP and TPT. Resume at an image boundary, evaluate all four selectors from identical outputs."""
import argparse
import csv
import ctypes
import gc
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

if __name__ == '__main__':
    from cas_r_logging import keep_worker_logs
    keep_worker_logs()

ROOT = Path(__file__).resolve().parent
REV = '370f4e4a4280d7e345e44a1e0f125db9bc6687e3'
SRC = ROOT / 'upstream' / ('selective-adaptation-' + REV)
sys.path.insert(0, str(SRC))
import torch
import numpy as np
import torchvision
from torchvision import transforms as T
from torchvision.datasets import ImageFolder
from data.datautils import AugMixAugmenter
from data.imagnet_prompts import imagenet_classes
from prepare_cas_r import IDS, CLASSES
from clip.custom_clip import get_coop
from utils.tools import set_random_seed
from instance_method.tpt_metric import (TPT, select_confident_samples, compute_energy_metric,
    compute_mcm_metric, compute_random_metric, compute_cas)

WEIGHTS = {'ViT-B-16':'5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f',
           'RN50':'afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762'}
N = 30000
DATA = ROOT / 'data' / 'imagenet-r'
RESULTS = ROOT / 'results' / 'cas_imagenet_r'
COLS = ('index','label','zs_pred','tta_pred','cas','energy','mcm','random','amp_skip','cas_fp32')
SEED = 1

def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def now():
    return datetime.now().astimezone().isoformat(timespec='seconds')

def move(src,dest):
    for i in range(8):
        try:
            src.replace(dest)
            return
        except PermissionError:
            if i==7: raise
            time.sleep(.2)

def save_json(path, data):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf8')
    move(tmp,path)

def dataset():
    base=T.Compose([T.Resize(224,interpolation=T.InterpolationMode.BICUBIC),T.CenterCrop(224)])
    pre=T.Compose([T.ToTensor(),T.Normalize([.48145466,.4578275,.40821073],[.26862954,.26130258,.27577711])])
    ds=ImageFolder(DATA,AugMixAugmenter(base,pre,n_views=63,augmix=False))
    if ds.classes != CLASSES or len(ds)!=N or len(ds.classes)!=200:
        raise ValueError("Unexpected dataset or class mapping")
    return ds

def prefetch(ds, i, state):
    # The public data loader assigns its 4 worker RNG streams round-robin.
    # Only this one reader thread draws CPU random numbers after model creation.
    torch.set_rng_state(state)
    views,label=ds[i]
    after=torch.get_rng_state().clone()
    return i, torch.stack(views).pin_memory(),label,after

def dump(dest,ds,rows,states,cfg,elapsed,start):
    saved=dest/'resume.npz'
    tmp=dest/'resume.partial'
    with tmp.open('wb') as out:
        np.savez(out, stats=np.array(rows,dtype=np.float64), states=torch.stack(states).numpy(),
                 config=json.dumps(cfg),elapsed=elapsed,start=start)
    move(tmp,saved)
    done=len(rows)
    if done==N:
        tmp=dest/'predictions.csv.tmp'
        with tmp.open('w',newline='',encoding='utf8') as out:
            w=csv.writer(out)
            w.writerow([*COLS,'file'])
            for r,(f,t) in zip(rows,ds.samples):
                if r[1]!=t: raise ValueError('class order mismatch')
                w.writerow([*r,Path(f).relative_to(DATA).as_posix()])
        move(tmp,dest/'predictions.csv')
    a=np.array(rows)
    status=dict(config=cfg,done=done,total=N,complete=done==N,started=start,updated=now(),
        elapsed_seconds=round(elapsed,3),peak_allocated_gib=round(torch.cuda.max_memory_allocated()/2**30,3),
        peak_reserved_gib=round(torch.cuda.max_memory_reserved()/2**30,3),
        amp_skips=int(a[:,8].sum()),cas_fp32=int(a[:,9].sum()),
        zs_correct=int((a[:,1]==a[:,2]).sum()),tta_correct=int((a[:,1]==a[:,3]).sum()))
    save_json(dest/'progress.json',status)
    rate=elapsed/done
    print(f"{now()} {cfg['arch']} {done}/{N} {rate:.3f}s/image {rate*(N-done)/60:.1f}min left | AMP skips {status['amp_skips']} CAS fallback {status['cas_fp32']}",flush=True)

def load_checkpoint(saved,cfg,targets,metric_rng):
    rows=[]
    with np.load(saved,allow_pickle=False) as f:
        if json.loads(f['config'].item())!=cfg: raise ValueError('Different checkpoint configuration')
        states=[torch.from_numpy(s.copy()) for s in f['states']]
        elapsed=float(f['elapsed'])
        start=f['start'].item()
        for i,row in enumerate(f['stats'].tolist()):
            ix,y,z,t,c,e,m,r,a,fb=row
            if ix!=i or y!=targets[i] or compute_random_metric(metric_rng)!=r: raise ValueError('bad checkpoint')
            rows.append((int(ix),int(y),int(z),int(t),c,e,m,r,int(a),int(fb)))
    return rows,states,elapsed,start

def run(arch,ds,resume_published=False):
    set_random_seed(SEED)
    ckpt=ROOT/'weights'/(arch+'.pt')
    if digest(ckpt)!=WEIGHTS[arch]: raise ValueError('Unexpected weights')
    dest=RESULTS/arch
    names=[imagenet_classes[j] for j in IDS]
    print(now(),'loading',arch,flush=True)
    model=get_coop(str(ckpt),names,0,4,'a_photo_of_a').cuda(0).eval().requires_grad_(False)
    model.prompt_learner.ctx.requires_grad_(True)
    args=SimpleNamespace(gpu=0,load=None,lr=.005,tta_steps=1,selection_p=.1,metric='cas')
    trainer=TPT(model,args)
    # Same draw as _BaseDataLoaderIter when constructed after get_coop.
    base=int(torch.empty((),dtype=torch.int64).random_().item())
    states=[torch.Generator().manual_seed(base+j).get_state() for j in range(4)]
    cfg=dict(arch=arch,seed=SEED,worker_seed=base,workers_simulated=4,shuffle=False,
        prompt='a photo of a',tta_steps=1,optimizer='AdamW',lr=.005,views=64,selection_p=.1,
        augmentation='1 center + 63 random resized crop/flip, augmix=False (R)',
        random_selector_seed=0,weight_sha256=WEIGHTS[arch],commit=REV,
        dataset='ImageNet-R',n_classes=len(names),torch=torch.__version__,
        torchvision=torchvision.__version__,numpy=np.__version__,device=torch.cuda.get_device_name(0),
        manifest_sha256=hashlib.sha256(json.dumps([(Path(f).relative_to(DATA).as_posix(),y) for f,y in ds.samples]).encode()).hexdigest())
    audit=json.loads((RESULTS/'audit.json').read_text(encoding='utf8'))
    if audit['manifest_sha256']!=cfg['manifest_sha256'] or audit['images']!=N or audit['source_commit']!=REV:
        raise ValueError('The data order or upstream revision differs from the audit')
    cfg['data_sha256']=audit['archive_sha256']
    rows=[]
    elapsed=0.
    start=now()
    saved=dest/'resume.npz'
    if resume_published and arch=='ViT-B-16' and not saved.exists():
        from published_cas_r import restore
        restore(dest,cfg,ds.targets)
    rng_dir=dest/'amp_rng'
    rng_dir.mkdir(exist_ok=True,parents=True)
    if saved.exists():
        rows,states,elapsed,start=load_checkpoint(saved,cfg,ds.targets,trainer.metric_rng)
        print(now(),arch,'loaded',len(rows),'of',N,'images from checkpoint',flush=True)
    if len(rows)==N:
        if not (dest/'predictions.csv').is_file() or not (dest/'progress.json').is_file() or not json.loads((dest/'progress.json').read_text(encoding='utf8'))['complete']:
            dump(dest,ds,rows,states,cfg,elapsed,start)
        print(now(), arch, 'already complete',flush=True)
        return
    # The actual adaptation and CAS score are evaluated by the released TPT class.
    captures=[]
    def grab(mod,inputs,output):
        captures.append(output.detach())
    hook=model.register_forward_hook(grab)
    torch.cuda.reset_peak_memory_stats()
    start_clock=time.monotonic()
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending={}
        for j in range(len(rows),min(len(rows)+3,N)):
            pending[j]=pool.submit(prefetch,ds,j,states[j%4])
        for i in range(len(rows),N):
            ix,cpu,y,new_state=pending.pop(i).result()
            if ix!=i or y!=ds.targets[i]: raise ValueError('out of order')
            initial_state=states[i%4]
            states[i%4]=new_state
            j=i+3
            if j<N: pending[j]=pool.submit(prefetch,ds,j,states[j%4])
            imgs=cpu.cuda(non_blocking=True)
            captures.clear()
            res=trainer.adaptation_process(imgs[:1],imgs,args)
            first,final=captures
            if first.shape!=(64,200) or final.shape!=(1,200): raise ValueError('output shape')
            if not (torch.isfinite(first).all() & torch.isfinite(final).all()).item():
                raise FloatingPointError(f'Invalid CLIP logits on {i}')
            _,sel=select_confident_samples(first,.1)
            cas=float(res['metric'])
            fallback=int(not math.isfinite(cas))
            if fallback: cas=compute_cas(first.float(),sel)
            e=compute_energy_metric(first,sel)
            m=compute_mcm_metric(first,sel)
            r=compute_random_metric(trainer.metric_rng)
            if not all(math.isfinite(x) for x in (cas,e,m,r)): raise FloatingPointError(i)
            skip=int(trainer.scaler.get_scale()<1000)
            if skip:
                np.save(rng_dir/f'{i}.npy',initial_state.numpy(),allow_pickle=False)
            rows.append((i,y,res['zs_pred'],res['tta_pred'],cas,e,m,r,skip,fallback))
            del imgs,cpu
            if i+1 in (1,8,20,N) or (i+1)%50==0:
                dump(dest,ds,rows,states,cfg,elapsed+time.monotonic()-start_clock,start)
    hook.remove()

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--models',nargs='+',choices=list(WEIGHTS),default=list(WEIGHTS))
    ap.add_argument('--resume-published',action='store_true',
                    help='Seed a fresh ViT-B-16 run from the verified 11,250-image snapshot.')
    opts=ap.parse_args()
    if opts.resume_published and 'ViT-B-16' not in opts.models:
        ap.error('--resume-published requires ViT-B-16')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cudnn.benchmark=True
    ds=dataset()
    print(now(),'input verified',len(ds),torch.cuda.get_device_name(0),flush=True)
    if sys.platform=='win32':
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        for arch in opts.models:
            run(arch,ds,opts.resume_published)
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        if sys.platform=='win32':
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
    print(now(),'Evaluation complete',flush=True)

if __name__=='__main__': main()
