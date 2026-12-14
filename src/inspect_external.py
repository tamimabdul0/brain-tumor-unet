"""Visual QC of six frozen MSD models; no training or threshold selection.
Run from repository root: python src/inspect_external.py
"""
import argparse
import csv
import json
from pathlib import Path
import tarfile
import tempfile
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import evaluate_external as ev


def pick_slices(X,Y,rng):
    core=np.isin(Y,ev.REGIONS['core'])
    areas=core.sum(axis=(1,2))
    choices=[]
    if areas.max()>0:
        largest=int(areas.argmax()); choices.append(('largest core',largest))
        other=np.flatnonzero((areas>0)&(np.arange(len(areas))!=largest))
        if len(other): choices.append(('random core-positive',int(rng.choice(other))))
    neg=np.flatnonzero((areas==0)&((X>0).mean(axis=(1,2))>.10))
    if len(neg): choices.append(('random core-negative',int(rng.choice(neg))))
    return choices


def show_mask(ax,im,mask,title):
    ax.imshow(im,cmap='gray',vmin=0,vmax=1,origin='upper')
    if mask.any():
        ax.imshow(np.ma.masked_where(~mask,mask),cmap='autumn',vmin=0,vmax=1,alpha=.48,origin='upper')
    ax.set_title(title,fontsize=9); ax.axis('off')


def draw_case(path,name,X,Y,choices,preds):
    keys=list(preds); core=np.isin(Y,ev.REGIONS['core']); rows=[]
    fig,axs=plt.subplots(len(choices),2+len(keys),figsize=(18,2.8*len(choices)),squeeze=False)
    for i,(kind,z) in enumerate(choices):
        im=X[z]; ref=core[z]; axs[i,0].imshow(im,cmap='gray',vmin=0,vmax=1,origin='upper'); axs[i,0].set_title(f'{kind}\nz={z}'); axs[i,0].axis('off')
        show_mask(axs[i,1],im,ref,'Reference core')
        for j,(seed,model) in enumerate(keys):
            p=preds[seed,model][i]; denom=int(p.sum()+ref.sum()); dice=float(2*(p&ref).sum()/denom) if ref.any() else None
            title=f'{seed} {model}\n'+(f'Dice {dice:.3f}' if dice is not None else f'Pred pixels {p.sum()}')
            show_mask(axs[i,j+2],im,p,title)
            rows.append(dict(case=name,slice=z,selection=kind,seed=seed,model=model,core_pixels=int(ref.sum()),prediction_pixels=int(p.sum()),dice=dice))
    fig.suptitle(f'{name} | T1gd | red overlay: reference or predicted tumor | threshold 0.50',fontsize=12)
    fig.tight_layout(); fig.savefig(path,dpi=150,bbox_inches='tight'); plt.close(fig)
    return rows


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--protocol',default='results/external_msd/protocol.json'); ap.add_argument('--out',default='results/external_visual_qc'); args=ap.parse_args()
    cfg=json.loads(Path(args.protocol).read_text()); out=Path(args.out)
    archive=Path(cfg['archive']); paths=ev.model_paths(); dev=cfg['device']
    if cfg['protocol']!='msd_frozen_v1' or cfg['threshold']!=.5 or cfg['limit'] is not None: raise ValueError('Unexpected evaluation protocol')
    if ev.sha(Path(ev.__file__))!=cfg['script_sha256'] or ev.sha(Path(ev.__file__).with_name('model.py'))!=cfg['model_code_sha256']: raise ValueError('Evaluation or model code changed')
    if archive.stat().st_size!=cfg['archive_size'] or archive.stat().st_mtime_ns!=cfg['archive_mtime_ns']: raise ValueError('Archive metadata changed')
    for (s,m),p in paths.items():
        if ev.sha(p)!=cfg['checkpoint_sha256'][f'{s}_{m}']: raise ValueError(f'Checkpoint changed: {p}')
    with tarfile.open(str(archive),'r:') as tar:
        meta,cases=ev.index_archive(tar)
        if meta['modality']!=cfg['modality'] or meta['labels']!=cfg['labels']: raise ValueError('Archive metadata differs')
        rng=np.random.default_rng(20261213)
        # Selection is independent of performance scores.
        picked=[cases[i] for i in sorted(rng.choice(len(cases),size=6,replace=False))]
        out.mkdir(parents=True,exist_ok=False)
        models=ev.load_models(paths,dev); rows=[]
        with tempfile.TemporaryDirectory(prefix='msd_qc_') as temp:
            for name,im,lab in picked:
                X,Y=ev.read_case(tar,im,lab,temp); choices=pick_slices(X,Y,rng)
                if not choices: raise ValueError(f'No usable slices: {name}')
                xs=X[[z for _,z in choices]]
                preds={k:ev.predict(net,xs,cfg['batch_size'],dev) for k,net in models.items()}
                rows.extend(draw_case(out/(name.replace('.nii.gz','')+'.png'),name,X,Y,choices,preds))
                print(f'{name}: QC image saved',flush=True)
        ev.write_csv(out/'visual_qc_slices.csv',rows)
        (out/'notes.txt').write_text('Six uniformly sampled cases, fixed random seed 20261213, independent of performance. Largest tumor-core slice plus randomly selected other core-positive and reference-negative brain-containing slices when available. All predictions frozen at 0.50. Reference-negative core slices are not necessarily tumor-free. Visual QA only; no tuning or representative performance claims.\n')
    print('Saved',out,flush=True)

if __name__=='__main__': main()
