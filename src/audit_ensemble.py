"""Fixed equal-weight probability ensembles; validation only, no training.
Run from project root: python src/audit_ensemble.py
"""
import argparse
from pathlib import Path
import numpy as np
import torch
from model import UNet
from audit_thresholds import measure, average, write_csv, NAMES, METRICS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', default='data/processed.npz')
    p.add_argument('--baseline', default='results/boundary_40epochs/baseline_best.pt')
    p.add_argument('--boundary', default='results/boundary_40epochs/boundary_best.pt')
    p.add_argument('--tversky', default='results/tversky_40epochs/tversky_best.pt')
    p.add_argument('--out', default='results/ensemble_audit')
    p.add_argument('--bs', type=int, default=4)
    p.add_argument('--device', choices=['auto','cpu','mps','cuda'], default='auto')
    a = p.parse_args()
    if a.bs < 1: p.error('batch size must be positive')
    out = Path(a.out)
    if out.exists(): p.error('Output folder exists; choose a new --out')
    with np.load(a.data, allow_pickle=False) as d:
        split, pid, labels = d['split'], d['pid'], d['label']
        for patient in np.unique(pid):
            if len(np.unique(split[pid==patient])) != 1 or len(np.unique(labels[pid==patient])) != 1:
                raise ValueError('Patient split overlap or inconsistent labels')
        keep = split == 'val'
        X,Y,L,P = (d[k][keep] for k in ('X','Y','label','pid'))
    if not len(X) or not np.isin(Y,[0,1]).all() or not Y.reshape(len(Y),-1).any(axis=1).all():
        raise ValueError('Expected tumor-positive binary validation masks')
    dev = a.device if a.device != 'auto' else ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f'Device: {dev}; {len(X)} validation slices; no training', flush=True)
    distribution = []
    for s in ('train','val','test'):
        for label,name in NAMES.items():
            mask = (split==s)&(labels==label)
            distribution.append(dict(split=s,type=name,n_patients=len(np.unique(pid[mask])),n_slices=int(mask.sum())))
            print(distribution[-1], flush=True)
    probs = {}
    # Only one model on the GPU at a time, to reduce memory use on Macs.
    for name,path in [('baseline',a.baseline),('boundary',a.boundary),('tversky',a.tversky)]:
        m=UNet().to(dev)
        m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        m.eval()
        pr=np.empty(Y.shape,dtype=np.float32)
        with torch.inference_mode():
            for i in range(0,len(X),a.bs):
                x=torch.from_numpy(X[i:i+a.bs].astype(np.float32)[:,None]).to(dev)
                pr[i:i+len(x)]=torch.sigmoid(m(x))[:,0].cpu().numpy()
                if (i//a.bs)%25==0: print(f'{name}: {min(i+a.bs,len(X))}/{len(X)}',flush=True)
        if not np.isfinite(pr).all(): raise ValueError('Nonfinite predictions')
        probs[name]=pr
        del m
        if dev=='mps': torch.mps.empty_cache()
        elif dev=='cuda': torch.cuda.empty_cache()
    specs={'baseline':('baseline',),'boundary':('boundary',),'tversky':('tversky',),
           'ensemble_2':('baseline','boundary'),'ensemble_3':('baseline','boundary','tversky')}
    patients=[]; summary=[]
    for name,members in specs.items():
        rows=[]
        for i,y in enumerate(Y):
            prob=sum(probs[m][i] for m in members)/len(members)
            rows.append(dict(pid=str(P[i]),type=NAMES[int(L[i])],**measure(prob,y,.5)))
        pp=[]
        for patient in sorted({r['pid'] for r in rows}):
            rr=[r for r in rows if r['pid']==patient]
            pp.append(dict(model=name,pid=patient,type=rr[0]['type'],n_slices=len(rr),**average(rr)))
        patients.extend(pp)
        for group in ('all',*NAMES.values()):
            rr=[r for r in pp if group=='all' or r['type']==group]
            if rr:
                summary.append(dict(model=name,type=group,n_patients=len(rr),**average(rr)))
                if group in ('all','glioma'):
                    print(f'{name} {group}: Dice={summary[-1]["dice"]:.4f} recall={summary[-1]["recall"]:.4f} precision={summary[-1]["precision"]:.4f}',flush=True)
    paired=[]
    rng=np.random.default_rng(42)
    baseline={r['pid']:r for r in patients if r['model']=='baseline'}
    for name in specs:
        if name=='baseline': continue
        for group in ('all',*NAMES.values()):
            rr=[r for r in patients if r['model']==name and (group=='all' or r['type']==group)]
            if not rr: continue
            for metric in ('dice','recall','precision'):
                delta=np.array([r[metric]-baseline[r['pid']][metric] for r in rr])
                lo,hi=np.quantile(rng.choice(delta,size=(20000,len(delta)),replace=True).mean(1),[.025,.975])
                paired.append(dict(model=name,type=group,metric=metric,n_patients=len(delta),mean_delta=float(delta.mean()),ci_low=float(lo),ci_high=float(hi),n_improved=int((delta>1e-8).sum()),n_worse=int((delta< -1e-8).sum())))
    out.mkdir(parents=True,exist_ok=False)
    for filename,rows in [('training_distribution.csv',distribution),('ensemble_patients.csv',patients),('ensemble_summary.csv',summary),('ensemble_paired.csv',paired)]:
        write_csv(out/filename,rows)
    (out/'notes.txt').write_text('Exploratory validation only; selected checkpoints from seed 42; fixed equal-weight probability average; threshold 0.50 for all models and tumor types. Patient means of slice metrics; bootstrap intervals resample patients, not training runs; no multiplicity adjustment. No tumor-free scans. No training or checkpoint modification. Distribution uses labels from existing split; test predictions are not evaluated.\n')
    print(f'Saved outputs to {out}',flush=True)

if __name__=='__main__': main()
