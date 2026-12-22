"""Validate the two ImageNet-R runs, recompute the published skip rule, and export four budgets."""
import argparse
import csv
import importlib.util
import json
import os
from pathlib import Path
import sys

if __name__ == '__main__':
    from cas_r_logging import keep_worker_logs
    keep_worker_logs()

os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
os.environ.setdefault("MKL_NUM_THREADS","1")
import numpy as np
import sklearn

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'results'/'cas_imagenet_r'
OUT=ROOT/'output'/'cas_imagenet_r'
REV='370f4e4a4280d7e345e44a1e0f125db9bc6687e3'
REF=ROOT/'upstream'/('selective-adaptation-'+REV)/'utils'/'metric.py'
spec=importlib.util.spec_from_file_location('jiang_metrics',REF)
official=importlib.util.module_from_spec(spec)
spec.loader.exec_module(official)
ARCHS={'ViT-B-16':'ViT-B/16','RN50':'RN50'}
BUDGETS=(10,30,50,70)
SCORES={'CAS':4,'Random':7,'Energy':5,'MCM':6}
N=30000

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))

def save(path,records):
    tmp=path.with_suffix('.partial')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    tmp.replace(path)

def validate(arch,manifest,audit):
    run=RUN/arch
    status=read(run/'progress.json')
    if not status['complete'] or status['done']!=N: raise ValueError('incomplete run for '+arch)
    cfg=status['config']
    assert cfg['manifest_sha256']==audit['manifest_sha256']
    assert cfg['dataset']=='ImageNet-R' and cfg['data_sha256']==audit['archive_sha256']
    assert cfg['arch']==arch and cfg['commit']==REV and cfg['seed']==1
    assert cfg['views']==64 and cfg['selection_p']==.1 and cfg['tta_steps']==1
    assert cfg['lr']==.005 and cfg['n_classes']==200
    with np.load(run/'resume.npz',allow_pickle=False) as ck:
        a=ck['stats'].copy()
        assert json.loads(ck['config'].item())==cfg
        assert abs(float(ck['elapsed'])-status['elapsed_seconds'])<.001
    csvrows=rows(run/'predictions.csv')
    assert len(csvrows)==len(manifest)==N and a.shape==(N,10) and np.isfinite(a).all()
    cols=['index','label','zs_pred','tta_pred','cas','energy','mcm','random','amp_skip','cas_fp32']
    assert np.array_equal(a,[[float(row[c]) for c in cols] for row in csvrows])
    for i,(r,m) in enumerate(zip(csvrows,manifest)):
        assert int(m['index'])==i==a[i,0] and int(m['label'])==a[i,1]
        assert r['file']==m['file'] and r['file'].split('/')[0]==m['wnid']
    assert (a[:,1:4]==a[:,1:4].astype(int)).all() and ((0<=a[:,1:4]) & (a[:,1:4]<200)).all()
    assert ((a[:,4]>=0)&(a[:,4]<=1.003)).all() and ((a[:,6]>=0)&(a[:,6]<=1)).all()
    assert np.array_equal(a[:,7],np.random.RandomState(0).rand(N))
    assert status['amp_skips']==a[:,8].sum() and status['cas_fp32']==a[:,9].sum()
    assert status['zs_correct']==(a[:,1]==a[:,2]).sum()
    assert status['tta_correct']==(a[:,1]==a[:,3]).sum()
    return status,a,csvrows

def evaluate(arch,status,a,csvrows):
    title=ARCHS[arch]
    y,z,t=a[:,1:4].astype(int).T
    zs=int((z==y).sum())
    full=int((t==y).sum())
    def summarize(strategy,budget,mask):
        prediction=np.where(mask,t,z)
        correct=int((prediction==y).sum())
        added=int(np.sum(mask & (z!=y) & (t==y)))
        lost=int(np.sum(mask & (z==y) & (t!=y)))
        skipped=mask & (a[:,8]>0)
        fallbacks=int(np.sum(mask & (a[:,9]>0)))
        assert correct==zs+added-lost and int(mask.sum())==N*budget//100
        return dict(dataset='ImageNet-R',model=title,seed=1,strategy=strategy,budget_pct=budget,
            skip_pct=100-budget,n=N,adapted=int(mask.sum()),correct=correct,top1_pct=round(correct*100/N,6),
            delta_zs_pp=round((correct-zs)*100/N,6),delta_full_pp=round((correct-full)*100/N,6),
            wrong_to_correct=added,correct_to_wrong=lost,amp_skips_in_budget=int(skipped.sum()),
            amp_skips_pred_changed=int(np.sum(skipped & (z!=t))),cas_fp32_in_budget=fallbacks)
    result=[summarize('Zero-shot CLIP',0,np.zeros(N,dtype=bool))]
    metrics=[]
    ties=[]
    for selector,col in SCORES.items():
        score=a[:,col]
        samples=[dict(metric=float(s),target=int(label),zs_pred=int(zero),tta_pred=int(tta))
                 for s,label,zero,tta in zip(score,y,z,t)]
        reference=official.compute_skip_metrics(samples)
        assert abs(zs*100/N-reference['zs_acc'])<1e-8 and abs(full*100/N-reference['tta_acc'])<1e-8
        metrics.append(dict(model=title,strategy=selector,auc_pct=round(float(reference['auc'])*100,6),
                            aep_pct=round(float(reference['aep']),6)))
        # Official skip mask sorts descending. Independently verify by accumulating the gain in ascending score order.
        order=np.argsort(score)
        gain=((t==y).astype(int)-(z==y).astype(int))
        gains=np.cumsum(gain[order])
        prev=np.zeros(N,dtype=bool)
        for b in BUDGETS:
            k=N*b//100
            mask=np.zeros(N,dtype=bool)
            mask[order[:k]]=True
            assert not (prev & ~mask).any()
            prev=mask
            point=summarize(selector,b,mask)
            assert point['correct']==zs+int(gains[k-1])
            raw=official.compute_acc_at_skip_rate(samples,(100-b)/100)
            assert abs(raw-point['correct']*100/N)<1e-8
            assert abs(raw-reference['skip_accs'][(100-b)//5])<1e-8
            boundary=score[order[k-1]]
            tied=np.where(score==boundary)[0]
            take=int(mask[tied].sum())
            tied_gains=sorted(gain[tied].tolist())
            fixed=point['correct']-int(gain[tied][mask[tied]].sum())
            ties.append(dict(model=title,strategy=selector,budget_pct=b,cutoff=float(boundary),
                n_at_cutoff=len(tied),chosen_at_cutoff=take,
                tied_order_mean_top1=round((fixed+take*np.mean(tied_gains))*100/N,6),
                primary_top1=point['top1_pct']))
            result.append(point)
            if selector=='CAS':
                for i,r in enumerate(csvrows):
                    r['adapt_'+str(b)]=int(mask[i])
                    r['pred_'+str(b)]=int(t[i] if mask[i] else z[i])
    result.append(summarize('Full TPT',100,np.ones(N,dtype=bool)))
    return result,metrics,ties

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--one',choices=list(ARCHS))
    args=parser.parse_args()
    if np.__version__!='1.24.3' or sklearn.__version__!='1.3.2':
        raise RuntimeError('Use .cas-metrics with the published NumPy and scikit-learn versions')
    if not __debug__: raise RuntimeError('Run with assertions enabled')
    manifest=rows(RUN/'manifest.csv')
    audit=read(RUN/'audit.json')
    assert len(manifest)==len(set(m['file'] for m in manifest))==N
    assert len(set(m['wnid'] for m in manifest))==200 and audit['images']==N
    assert audit['source_commit']==REV
    summary,checks,ties=[],[],[]
    runs=[]
    for arch in [args.one] if args.one else ARCHS:
        status,a,individual=validate(arch,manifest,audit)
        result,metrics,diag=evaluate(arch,status,a,individual)
        save(RUN/arch/'cas_decisions.csv',individual)
        save(RUN/arch/'top1.csv',result)
        save(RUN/arch/'selectors.csv',metrics)
        save(RUN/arch/'tie_check.csv',diag)
        runs.append(status)
        summary+=result
        checks+=metrics
        ties+=diag
        print(arch,[(r['strategy'],r['budget_pct'],r['correct'],r['top1_pct']) for r in result])
    if not args.one:
        assert len(summary)==36 and len(ties)==32
        OUT.mkdir(exist_ok=True,parents=True)
        save(OUT/'ImageNet-R_CAS_Top1.csv',summary)
        save(OUT/'selector_metrics.csv',checks)
        save(OUT/'score_ties.csv',ties)
        verification=dict(audit=audit,runs=runs,validated_budget_points=len(ties),numpy=np.__version__,
            sklearn=sklearn.__version__,rank_rule='np.argsort(scores)[::-1], skip first round(s*n)',commit=REV)
        (OUT/'verification.json').write_text(json.dumps(verification,indent=2,ensure_ascii=False),encoding='utf8')
        print('Verified',len(ties),'budget points against the released script.')

if __name__=='__main__': main()
