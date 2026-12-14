"""Paired validation audit of saved U-Net checkpoints. No training; research only.
Run from repo root: python src/compare_boundaries.py
"""
import argparse
from pathlib import Path
import numpy as np
import cv2
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from analyze_failures import measure, mean, write_csv, spearman, bootstrap_ci
from model import UNet

NAMES = {1:'meningioma',2:'glioma',3:'pituitary'}
METRICS = ('dice','boundary_f1','missed_tumor_fraction')
FEATURES = ('boundary_contrast','shape_irregularity','area_fraction')

def edge(mask):
    m = mask.astype(np.uint8)
    return (m != 0) & (cv2.erode(m, np.ones((3,3),np.uint8), borderType=cv2.BORDER_CONSTANT,borderValue=0)==0)

def boundary_f1(truth,pred,tolerance=2):
    """Symmetric contour precision/recall within tolerance in resized pixels."""
    a,b=edge(truth),edge(pred)
    if not a.any(): raise ValueError('Empty reference contour')
    if not b.any(): return 0.0
    da=cv2.distanceTransform((~a).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    db=cv2.distanceTransform((~b).astype(np.uint8),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
    precision=float((da[b]<=tolerance).mean()); recall=float((db[a]<=tolerance).mean())
    return 2*precision*recall/(precision+recall) if precision+recall else 0.0

def evaluate(x,y,pa,pb):
    a,b=measure(x,y,pa),measure(x,y,pb)
    a['boundary_f1']=boundary_f1(y,pa); b['boundary_f1']=boundary_f1(y,pb)
    out={k:a[k] for k in FEATURES}
    for k in METRICS:
        out[k+'_baseline']=a[k]; out[k+'_boundary']=b[k]; out[k+'_delta']=b[k]-a[k]
    return out

def aggregate(rows):
    patients=[]
    for pid in sorted({r['pid'] for r in rows}):
        rr=[r for r in rows if r['pid']==pid]
        if len({r['type'] for r in rr})!=1: raise ValueError('Mixed patient labels')
        patients.append(dict(pid=pid,type=rr[0]['type'],n_slices=len(rr),**{k:mean([r[k] for r in rr]) for k in rr[0] if k not in ('pid','type','slice_index')}))
    return patients

def summaries(patients):
    rng=np.random.default_rng(42); summary=[]; corr=[]
    for group in ['all',*NAMES.values()]:
        rr=[r for r in patients if group=='all' or r['type']==group]
        if not rr: continue
        for k in METRICS:
            delta=[r[k+'_delta'] for r in rr]; lo,hi=bootstrap_ci(delta,rng,n_boot=20000)
            summary.append(dict(type=group,n_patients=len(rr),metric=k,baseline=mean([r[k+'_baseline'] for r in rr]),boundary=mean([r[k+'_boundary'] for r in rr]),delta=mean(delta),ci_low=lo,ci_high=hi))
            for f in FEATURES:
                n,rho=spearman([r[f] for r in rr],delta)
                corr.append(dict(type=group,metric=k,feature=f,n=n,spearman_rho=rho))
    return summary,corr

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default='data/processed.npz'); p.add_argument('--baseline',default='results/boundary_40epochs/baseline_best.pt'); p.add_argument('--boundary',default='results/boundary_40epochs/boundary_best.pt'); p.add_argument('--out',default='results/boundary_paired_audit'); p.add_argument('--bs',type=int,default=4)
    args=p.parse_args()
    if args.bs<1: p.error('batch size must be positive')
    out=Path(args.out); out.mkdir(parents=True,exist_ok=False)
    with np.load(args.data,allow_pickle=False) as d:
        split=d['split']; pid=d['pid']; keep=split=='val'
        for a,b in [('train','val'),('train','test'),('val','test')]:
            if np.intersect1d(pid[split==a],pid[split==b]).size: raise ValueError('Patient leakage')
        X,Y,L,P=[d[k][keep] for k in ('X','Y','label','pid')]
    if not len(X) or not np.isin(Y,[0,1]).all() or not Y.reshape(len(Y),-1).any(axis=1).all(): raise ValueError('Expected nonempty validation set of tumor-positive binary masks')
    dev='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f'Device: {dev}; {len(X)} validation slices; no training',flush=True)
    models=[]
    for path in [args.baseline,args.boundary]:
        m=UNet().to(dev); m.load_state_dict(torch.load(path,map_location=dev,weights_only=True)); m.eval(); models.append(m)
    rows=[]; predictions=[]
    with torch.inference_mode():
        for i in range(0,len(X),args.bs):
            xx=X[i:i+args.bs].astype(np.float32); inp=torch.from_numpy(xx[:,None]).to(dev)
            a,b=[(torch.sigmoid(m(inp))[:,0]>.5).cpu().numpy() for m in models]
            for j,(pa,pb) in enumerate(zip(a,b)):
                q=i+j; rows.append(dict(pid=str(P[q]),type=NAMES[int(L[q])],slice_index=q,**evaluate(xx[j],Y[q],pa,pb))); predictions.append((pa,pb))
    patients=aggregate(rows); summary,corr=summaries(patients)
    write_csv(out/'paired_slices.csv',rows); write_csv(out/'paired_patients.csv',patients); write_csv(out/'paired_summary.csv',summary); write_csv(out/'feature_correlations.csv',corr)
    # For the three worst patient-level glioma changes, show each patient's worst changed slice.
    worst=sorted([r for r in patients if r['type']=='glioma'],key=lambda r:r['dice_delta'])[:3]
    if worst:
        fig,axs=plt.subplots(len(worst),4,figsize=(11,3*len(worst)),squeeze=False)
        for i,patient in enumerate(worst):
            r=min((r for r in rows if r['pid']==patient['pid']),key=lambda r:r['dice_delta']); q=r['slice_index']; a,b=predictions[q]
            for ax,mask,title in zip(axs[i],[None,Y[q],a,b],['MRI','Reference',f'Baseline Dice {r["dice_baseline"]:.2f}',f'Boundary Dice {r["dice_boundary"]:.2f}']):
                ax.imshow(X[q].astype(float),cmap='gray',vmin=0,vmax=1)
                if mask is not None and np.any(mask): ax.contour(mask.astype(float),levels=[.5],colors=['orange'],linewidths=1)
                ax.set_title(title); ax.axis('off')
        fig.tight_layout(); fig.savefig(out/'glioma_failure_examples.png',dpi=180); plt.close(fig)
    (out/'notes.txt').write_text('Exploratory validation only; selected checkpoints; single training seed. Patient means of slice metrics. Boundary F1 uses 2 resized pixels (not mm), zero for empty predictions. Delta = boundary minus baseline; negative missed-tumor delta is favorable. Bootstrap intervals resample patients, not training seeds. Feature correlations are descriptive, unadjusted; not causal. Failure examples intentionally selected, not representative.\n')
    for r in summary: print(f"{r['type']:12} {r['metric']:24} delta={r['delta']*100:+.2f} pp")
    print(f'Saved {out}')

if __name__=='__main__': main()
