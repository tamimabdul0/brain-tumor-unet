"""Compare fixed probability thresholds on existing U-Net checkpoints; validation only.
Run from repo root: python src/audit_thresholds.py
"""
import argparse
import csv
from pathlib import Path
import numpy as np
import torch
from model import UNet

THRESHOLDS = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)
NAMES = {1:'meningioma', 2:'glioma', 3:'pituitary'}
METRICS = ('dice','recall','precision','missed_tumor_fraction','false_positive_fraction','empty_prediction_rate')

def measure(prob, mask, threshold):
    y = np.asarray(mask, dtype=bool)
    pred = np.asarray(prob) > threshold
    tp = np.count_nonzero(pred & y); fp = np.count_nonzero(pred & ~y)
    fn = np.count_nonzero(~pred & y); tn = np.count_nonzero(~pred & ~y)
    if tp + fn == 0: raise ValueError('Expected tumor-positive reference masks')
    return dict(dice=2*tp/(2*tp+fp+fn), recall=tp/(tp+fn),
                precision=tp/(tp+fp) if tp+fp else 0., missed_tumor_fraction=fn/(tp+fn),
                false_positive_fraction=fp/(fp+tn) if fp+tn else float('nan'),
                empty_prediction_rate=float(tp+fp==0))

def average(rows):
    out={}
    for k in METRICS:
        v=np.array([r[k] for r in rows],dtype=float); v=v[np.isfinite(v)]
        out[k]=float(v.mean()) if len(v) else float('nan')
    return out

def write_csv(path, rows):
    with path.open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data',default='data/processed.npz')
    ap.add_argument('--baseline',default='results/boundary_40epochs/baseline_best.pt')
    ap.add_argument('--boundary',default='results/boundary_40epochs/boundary_best.pt')
    ap.add_argument('--out',default='results/threshold_audit')
    ap.add_argument('--bs',type=int,default=4)
    ap.add_argument('--device',choices=['auto','cpu','mps','cuda'],default='auto')
    args=ap.parse_args()
    if args.bs<1: ap.error('batch size must be positive')
    with np.load(args.data,allow_pickle=False) as d:
        split,pid=d['split'],d['pid']; keep=split=='val'
        for a,b in [('train','val'),('train','test'),('val','test')]:
            if np.intersect1d(pid[split==a],pid[split==b]).size: raise ValueError('Patient split overlap')
        X,Y,L,P=[d[k][keep] for k in ('X','Y','label','pid')]
    if not len(X) or not np.isin(Y,[0,1]).all() or not Y.reshape(len(Y),-1).any(axis=1).all():
        raise ValueError('Expected nonempty validation set of tumor-positive binary masks')
    for pid in np.unique(P):
        if len(np.unique(L[P==pid]))!=1: raise ValueError('Mixed patient labels')
    out=Path(args.out); out.mkdir(parents=True,exist_ok=False)
    dev=args.device if args.device!='auto' else ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    print(f'Device: {dev}; {len(X)} validation slices; no training',flush=True)
    patients=[]; summary=[]
    for name,path in [('baseline',args.baseline),('boundary',args.boundary)]:
        m=UNet().to(dev); m.load_state_dict(torch.load(path,map_location=dev,weights_only=True)); m.eval()
        rows={t:[] for t in THRESHOLDS}
        with torch.inference_mode():
            for i in range(0,len(X),args.bs):
                inp=torch.from_numpy(X[i:i+args.bs].astype(np.float32)[:,None]).to(dev)
                prob=torch.sigmoid(m(inp))[:,0].cpu().numpy()
                if not np.isfinite(prob).all(): raise ValueError('Nonfinite probabilities')
                for j,pr in enumerate(prob):
                    q=i+j
                    for t in THRESHOLDS:
                        rows[t].append(dict(pid=str(P[q]),type=NAMES[int(L[q])],**measure(pr,Y[q],t)))
                if (i//args.bs)%25==0: print(f'{name}: {min(i+args.bs,len(X))}/{len(X)} slices',flush=True)
        for t,rr in rows.items():
            pp=[]
            for pid in sorted({r['pid'] for r in rr}):
                r=[x for x in rr if x['pid']==pid]
                pp.append(dict(model=name,threshold=t,pid=pid,type=r[0]['type'],n_slices=len(r),**average(r)))
            patients.extend(pp)
            for group in ('all',*NAMES.values()):
                r=[x for x in pp if group=='all' or x['type']==group]
                if r: summary.append(dict(model=name,threshold=t,type=group,n_patients=len(r),**average(r)))
        del m
    write_csv(out/'threshold_patients.csv',patients); write_csv(out/'threshold_summary.csv',summary)
    (out/'notes.txt').write_text('Exploratory validation only, one training seed. Same global threshold for each model across all tumor types; subgroup results are evaluation only. Patient means of slice metrics, equally weighted. Empty prediction precision convention: zero. False-positive fraction is FP/(FP+TN) on tumor-positive images only. No tumor-free scans; not a detection specificity estimate. Thresholds are uncalibrated probability cutoffs; selecting a threshold here requires fresh evaluation. No training or checkpoint modification.\n')
    for r in summary:
        if r['type']=='glioma': print(f"{r['model']:8} threshold={r['threshold']:.2f} glioma Dice={r['dice']:.4f} recall={r['recall']:.4f} precision={r['precision']:.4f}")
    print(f'Saved {out}')

if __name__=='__main__': main()
