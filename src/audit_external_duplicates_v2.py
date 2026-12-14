"""Numerically revised duplicate screen (float64); not the version used for the reported results.
Run from repo root: python src/audit_external_duplicates.py
A screen is not proof of patient identity; thresholds are heuristic.
"""
import argparse
import csv
import json
import tarfile
import tempfile
from pathlib import Path
import numpy as np
import evaluate_external as ev


def correlation(a,b):
    a=np.asarray(a,dtype=np.float64).ravel().copy()
    b=np.asarray(b,dtype=np.float64).ravel().copy()
    a-=a.mean(); b-=b.mean()
    den=float(np.linalg.norm(a))*float(np.linalg.norm(b))
    return float(np.clip(np.dot(a,b)/den,-1,1)) if den>0 else 0.0


def feature(x):
    # Fixed sample grid in the canonical, model-input image stack.
    f=x[::4,::8,::8].ravel().astype(np.float64)
    f-=f.mean(); n=np.linalg.norm(f)
    return f/n if n>0 else f


def mask_dice(a,b):
    den=int(a.sum()+b.sum())
    return float(2*np.count_nonzero(a&b)/den) if den else float('nan')


def components(names,edges):
    parent={n:n for n in names}
    def root(n):
        while parent[n]!=n:
            parent[n]=parent[parent[n]]; n=parent[n]
        return n
    for a,b in edges: parent[root(b)]=root(a)
    groups={}
    for n in names: groups.setdefault(root(n),[]).append(n)
    return list(groups.values())


def write(path, fields, rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)


def sensitivity(paired,groups):
    mapping={n:g[0] for g in groups for n in g}
    cells={}
    with paired.open(newline='') as f:
        for r in csv.DictReader(f):
            if r['region']!='core' or r['metric']!='positive_slice_dice': continue
            n=r['case']; vals=[float(r[k]) for k in ('baseline','boundary','delta')]
            if n not in mapping: raise ValueError('Unrecognized case '+n)
            cells[n]=vals
    if set(cells)!=set(mapping): raise ValueError('Primary endpoint rows do not match archive')
    allvals=np.array(list(cells.values())); clustered=np.array([np.mean([cells[n] for n in g],axis=0) for g in groups]); rows=[]
    for name,a in [('all_labeled_cases',allvals),('candidate_cluster_equal_weight',clustered)]:
        rng=np.random.default_rng(20261213)
        means=np.concatenate([a[rng.integers(0,len(a),(500,len(a))),2].mean(axis=1) for _ in range(40)])
        rows.append(dict(analysis=name,n=len(a),baseline=float(a[:,0].mean()),boundary=float(a[:,1].mean()),delta=float(a[:,2].mean()),ci_low=float(np.quantile(means,.025)),ci_high=float(np.quantile(means,.975))))
    return rows


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--protocol',default='results/external_msd/protocol.json'); ap.add_argument('--out',default='results/external_duplicate_audit_v2'); args=ap.parse_args()
    pp=Path(args.protocol); cfg=json.loads(pp.read_text()); archive=Path(cfg['archive']); out=Path(args.out)
    if cfg['protocol']!='msd_frozen_v1' or cfg['limit'] is not None: raise ValueError('Unexpected protocol')
    if ev.sha(Path(ev.__file__))!=cfg['script_sha256']: raise ValueError('Original evaluation script has changed')
    if archive.stat().st_size!=cfg['archive_size'] or archive.stat().st_mtime_ns!=cfg['archive_mtime_ns']: raise ValueError('Archive metadata has changed')
    out.mkdir(parents=True,exist_ok=False)
    with tarfile.open(str(archive),'r:') as tar, tempfile.TemporaryDirectory(prefix='msd_duplicate_') as tmp:
        meta,cases=ev.index_archive(tar)
        if meta['modality']!=cfg['modality'] or meta['labels']!=cfg['labels']: raise ValueError('Dataset definitions changed')
        names=[c[0] for c in cases]; features=[]; signatures=[]
        for i,(name,im,lab) in enumerate(cases,1):
            x,y=ev.read_case(tar,im,lab,tmp)
            features.append(feature(x))
            core=np.isin(y,ev.REGIONS['core']); enh=y==3
            signatures.append((int(core.sum()),int(enh.sum()),int(core.any(axis=(1,2)).sum())))
            del x,y,core,enh
            if i%20==0 or i==len(cases): print(f'Screening {i}/{len(cases)}',flush=True)
        f=np.stack(features); sim=np.clip(f@f.T,-1,1)
        candidates=[(i,j) for i in range(len(names)) for j in range(i+1,len(names)) if sim[i,j]>=.99 or signatures[i]==signatures[j]]
        print('Candidate pairs:',len(candidates),flush=True); rows=[]; edges=[]
        for k,(i,j) in enumerate(candidates,1):
            _,im,lab=cases[i]; a,ya=ev.read_case(tar,im,lab,tmp)
            _,im,lab=cases[j]; b,yb=ev.read_case(tar,im,lab,tmp)
            fg=(a>0)|(b>0); corr=correlation(a[fg],b[fg]); core=mask_dice(np.isin(ya,ev.REGIONS['core']),np.isin(yb,ev.REGIONS['core'])); enh=mask_dice(ya==3,yb==3)
            flagged=bool(corr>=.995 and core>=.98)
            if flagged: edges.append((names[i],names[j]))
            rows.append(dict(case_a=names[i],case_b=names[j],screen_correlation=float(sim[i,j]),foreground_correlation=corr,core_mask_dice=core,enhancing_mask_dice=enh,high_similarity_flag=flagged))
            del a,b,ya,yb,fg
            if k%10==0 or k==len(candidates): print(f'Verified {k}/{len(candidates)} candidates',flush=True)
    groups=components(names,edges)
    write(out/'candidate_pairs.csv',['case_a','case_b','screen_correlation','foreground_correlation','core_mask_dice','enhancing_mask_dice','high_similarity_flag'],rows)
    write(out/'case_clusters.csv',['case','cluster','cluster_size'],[dict(case=n,cluster=g[0],cluster_size=len(g)) for g in groups for n in g])
    ss=sensitivity(pp.parent/'external_paired_patients.csv',groups)
    write(out/'sensitivity_summary.csv',list(ss[0]),ss)
    (out/'notes.txt').write_text('Post-hoc exploratory sensitivity analysis. Candidates screened by downsampled normalized T1gd correlation >=0.99 or matching core/enhancing pixel counts and core-positive slice count. High-similarity flag requires full resized foreground Pearson correlation >=0.995 and core mask Dice >=0.98. Connected components collapsed by equal-weight averaging case endpoints; cluster bootstrap resamples components. These heuristic thresholds do not establish patient identity, detect all repeated patients, or exclude source-target overlap. Original results preserved; no model tuning, retraining or inference.\n')
    print(f'{len(names)} cases; {len(groups)} candidate clusters; {len(edges)} flagged pairs. Saved {out}',flush=True)

if __name__=='__main__': main()
