"""Frozen 2D U-Net cross-dataset evaluation on MSD Task01. Run from repo root."""
import argparse, csv, hashlib, json, math, os, shutil, tarfile, tempfile
from pathlib import Path, PurePosixPath
import cv2
import numpy as np
import torch
from model import UNet

SEEDS=(42,43,44)
REGIONS={'core':(2,3),'enhancing':(3,), 'whole':(1,2,3)}
METRICS=('positive_slice_dice','positive_slice_recall','positive_slice_precision','boundary_f1_2px','volume_dice','volume_recall','volume_precision','negative_slice_fp_rate','negative_slice_fp_pixels')

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def atomic_json(path,obj):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,indent=2,allow_nan=False)); os.replace(temp,path)

def write_csv(path,rows):
    if not rows: return
    temp=path.with_suffix('.tmp')
    with temp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    os.replace(temp,path)

def index_archive(tar):
    members={m.name.lstrip('./'):m for m in tar.getmembers() if m.isfile() and not PurePosixPath(m.name).name.startswith('._')}
    meta=[m for k,m in members.items() if PurePosixPath(k).name=='dataset.json']
    if len(meta)!=1: raise ValueError('Expected exactly one dataset.json')
    d=json.load(tar.extractfile(meta[0]))
    mods=d.get('modality',{})
    def norm(s): return ''.join(c for c in str(s).lower() if c.isalnum())
    if norm(mods.get('2','')) not in ('t1gd','t1ce','t1gadolinium','t1wgd','t1postcontrast','t1wpostcontrast'):
        raise ValueError('Unexpected contrast-enhanced T1 modality: '+str(mods))
    labels=d.get('labels',{})
    if not ('edema' in norm(labels.get('1','')) and 'nonenhancing' in norm(labels.get('2','')) and 'enhancing' in norm(labels.get('3','')) and 'nonenhancing' not in norm(labels.get('3',''))):
        raise ValueError('Unexpected label mapping: '+str(labels))
    images={PurePosixPath(k).name:m for k,m in members.items() if PurePosixPath(k).parent.name=='imagesTr' and k.endswith('.nii.gz')}
    masks={PurePosixPath(k).name:m for k,m in members.items() if PurePosixPath(k).parent.name=='labelsTr' and k.endswith('.nii.gz')}
    if set(images)!=set(masks) or len(images)!=484 or int(d.get('numTraining',-1))!=484:
        raise ValueError(f'Expected 484 matching labeled cases; got {len(images)} images, {len(masks)} masks')
    return d,[(k,images[k],masks[k]) for k in sorted(images)]

def read_case(tar,im,lab,temp):
    import nibabel as nib
    paths=[Path(temp)/'image.nii.gz',Path(temp)/'label.nii.gz']
    for m,p in zip((im,lab),paths):
        with tar.extractfile(m) as src,p.open('wb') as dst: shutil.copyfileobj(src,dst)
    a=nib.as_closest_canonical(nib.load(str(paths[0])))
    b=nib.as_closest_canonical(nib.load(str(paths[1])))
    if len(a.shape)!=4 or a.shape[3]!=4 or a.shape[:3]!=b.shape or not np.allclose(a.affine,b.affine,atol=1e-4):
        raise ValueError('Image/label shape or affine mismatch')
    vol=np.asarray(a.dataobj[:,:,:,2],dtype=np.float32)
    raw=np.asarray(b.dataobj)
    if not np.isfinite(vol).all() or not np.isin(raw,[0,1,2,3]).all(): raise ValueError('Invalid voxel data')
    raw=raw.astype(np.uint8)
    X=[]; Y=[]
    for z in range(vol.shape[2]):
        x=vol[:,:,z].T
        hi=float(np.percentile(x,99.5))
        x=np.clip(x,0,hi)/(hi+1e-8) if hi>0 else np.zeros_like(x)
        # Match original float16 storage quantization followed by float32 loading.
        X.append(cv2.resize(x,(256,256),interpolation=cv2.INTER_LINEAR).astype(np.float16).astype(np.float32))
        Y.append(cv2.resize(raw[:,:,z].T,(256,256),interpolation=cv2.INTER_NEAREST))
    return np.stack(X),np.stack(Y)

def ratio(a,b): return float(a/b) if b else None

def boundary_f1(p,y):
    if not p.any(): return 0.0
    k=np.ones((3,3),np.uint8); tol=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5))
    p=p.astype(np.uint8); y=y.astype(np.uint8)
    pb=p-cv2.erode(p,k,borderType=cv2.BORDER_CONSTANT,borderValue=0)
    yb=y-cv2.erode(y,k,borderType=cv2.BORDER_CONSTANT,borderValue=0)
    pr=(pb & cv2.dilate(yb,tol)).sum()/max(1,pb.sum())
    re=(yb & cv2.dilate(pb,tol)).sum()/max(1,yb.sum())
    return float(2*pr*re/(pr+re)) if pr+re else 0.0

def metrics(p,y):
    tp=(p&y).sum((1,2)); ps=p.sum((1,2)); ys=y.sum((1,2)); pos=ys>0; neg=~pos
    result={'positive_slices':int(pos.sum()),'negative_slices':int(neg.sum()),'reference_pixels':int(ys.sum()),'predicted_pixels':int(ps.sum())}
    if pos.any():
        result.update(positive_slice_dice=float(np.mean(2*tp[pos]/(ps[pos]+ys[pos]))),positive_slice_recall=float(np.mean(tp[pos]/ys[pos])),positive_slice_precision=float(np.mean(tp[pos]/np.maximum(ps[pos],1))),boundary_f1_2px=float(np.mean([boundary_f1(p[i],y[i]) for i in np.flatnonzero(pos)])))
    else: result.update({m:None for m in METRICS[:4]})
    result.update(volume_dice=ratio(2*tp.sum(),ps.sum()+ys.sum()) if pos.any() else None,volume_recall=ratio(tp.sum(),ys.sum()),volume_precision=ratio(tp.sum(),ps.sum()) if ps.sum() else (0.0 if pos.any() else None),negative_slice_fp_rate=float(np.mean(ps[neg]>0)) if neg.any() else None,negative_slice_fp_pixels=float(np.mean(ps[neg])) if neg.any() else None)
    return result

def model_paths():
    return {(s,m):Path('results')/('boundary_40epochs' if s==42 else f'boundary_seed{s}')/f'{m}_best.pt' for s in SEEDS for m in ('baseline','boundary')}

def load_models(paths,device):
    models={}
    for key,p in paths.items():
        net=UNet(); net.load_state_dict(torch.load(str(p),map_location='cpu',weights_only=True),strict=True)
        models[key]=net.to(device).eval()
    return models

@torch.inference_mode()
def predict(net,X,bs,device):
    return np.concatenate([(torch.sigmoid(net(torch.from_numpy(X[i:i+bs,None]).to(device)))[:,0]>0.5).cpu().numpy() for i in range(0,len(X),bs)])

def describe(vals):
    a=np.asarray(vals,dtype=float)
    return {'n':len(a),'mean':float(a.mean()) if len(a) else None,'sd':float(a.std(ddof=1)) if len(a)>1 else None}

def paired_stats(vals):
    d=describe(vals); a=np.asarray(vals,dtype=float)
    if len(a):
        rng=np.random.default_rng(2026); means=np.concatenate([a[rng.integers(0,len(a),(1000,len(a)))].mean(axis=1) for _ in range(10)])
        d.update(ci_low=float(np.quantile(means,.025)),ci_high=float(np.quantile(means,.975)),improved=int((a>0).sum()),worsened=int((a<0).sum()))
    else: d.update(ci_low=None,ci_high=None,improved=0,worsened=0)
    return d

def summarize(out,rows):
    write_csv(out/'external_patients.csv',rows)
    lookup={(r['case'],r['seed'],r['model'],r['region']):r for r in rows}; cases=sorted({r['case'] for r in rows})
    summary=[]; pairs=[]; pair_summary=[]
    for reg in REGIONS:
        for met in METRICS:
            for s in SEEDS:
                for model in ('baseline','boundary'):
                    vals=[lookup[c,s,model,reg][met] for c in cases if lookup[c,s,model,reg][met] is not None]
                    summary.append(dict(region=reg,metric=met,seed=s,model=model,**describe(vals)))
            for c in cases:
                a=[lookup[c,s,'baseline',reg][met] for s in SEEDS]; b=[lookup[c,s,'boundary',reg][met] for s in SEEDS]
                if any(v is None for v in a+b): continue
                pairs.append(dict(case=c,region=reg,metric=met,baseline=float(np.mean(a)),boundary=float(np.mean(b)),delta=float(np.mean(b)-np.mean(a))))
            for s in (*SEEDS,'seed_mean'):
                if s=='seed_mean': vals=[p['delta'] for p in pairs if p['region']==reg and p['metric']==met]
                else:
                    vals=[lookup[c,s,'boundary',reg][met]-lookup[c,s,'baseline',reg][met] for c in cases if lookup[c,s,'boundary',reg][met] is not None and lookup[c,s,'baseline',reg][met] is not None]
                pair_summary.append(dict(region=reg,metric=met,seed=s,**paired_stats(vals)))
    write_csv(out/'external_summary.csv',summary); write_csv(out/'external_paired_patients.csv',pairs); write_csv(out/'external_paired_summary.csv',pair_summary)
    for r in pair_summary:
        if r['region']=='core' and r['metric']=='positive_slice_dice' and r['seed']=='seed_mean': print('Primary paired result (boundary minus baseline; Dice units):',r,flush=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--archive',default='~/Downloads/Task01_BrainTumour.tar'); ap.add_argument('--out',default='results/external_msd'); ap.add_argument('--bs',type=int,default=8); ap.add_argument('--device',choices=['auto','cpu','mps','cuda'],default='auto'); ap.add_argument('--inspect',action='store_true'); ap.add_argument('--limit',type=int); args=ap.parse_args()
    if args.bs<1 or (args.limit is not None and not 1<=args.limit<=484): ap.error('Invalid batch size or limit')
    archive=Path(args.archive).expanduser().resolve(); out=Path(args.out); dev=args.device if args.device!='auto' else ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    with tarfile.open(str(archive),'r:') as tar:
        meta,cases=index_archive(tar); print('Verified metadata:',meta['modality'],meta['labels'],flush=True); print('Labeled cases:',len(cases),flush=True)
        if args.inspect: return
        paths=model_paths(); config={'protocol':'msd_frozen_v1','archive':str(archive),'archive_size':archive.stat().st_size,'archive_mtime_ns':archive.stat().st_mtime_ns,'checkpoint_sha256':{f'{s}_{m}':sha(p) for (s,m),p in paths.items()},'script_sha256':sha(Path(__file__)),'model_code_sha256':sha(Path(__file__).with_name('model.py')),'device':dev,'batch_size':args.bs,'limit':args.limit,'threshold':0.5,'primary':'case mean of core-positive axial slice Dice, average of paired differences across three seeds','modality':meta['modality'],'labels':meta['labels']}
        out.mkdir(parents=True,exist_ok=True); config_path=out/'protocol.json'
        if config_path.exists():
            if json.loads(config_path.read_text())!=config: raise ValueError('Protocol mismatch; use original command or a new output folder')
        elif any(out.iterdir()): raise ValueError('Output folder not empty and lacks protocol.json')
        else: atomic_json(config_path,config)
        (out/'cases').mkdir(exist_ok=True)
        cases=cases[:args.limit]; rows=[]; models=load_models(paths,dev); print(f'Device {dev}; {len(cases)} cases; six frozen checkpoints',flush=True)
        try:
            with tempfile.TemporaryDirectory(prefix='msd_case_') as temp:
                for i,(name,im,lab) in enumerate(cases,1):
                    path=out/'cases'/f'{name}.json'
                    if path.exists(): rows.extend(json.loads(path.read_text())); continue
                    X,Y=read_case(tar,im,lab,temp); current=[]
                    refs={reg:np.isin(Y,labs) for reg,labs in REGIONS.items()}
                    for (s,m),net in models.items():
                        p=predict(net,X,args.bs,dev)
                        for reg,y in refs.items(): current.append(dict(case=name,seed=s,model=m,region=reg,axial_slices=len(X),**metrics(p,y)))
                    atomic_json(path,current); rows.extend(current)
                    print(f'[{i}/{len(cases)}] {name} complete',flush=True)
        finally:
            if rows: summarize(out,rows)
        print(f'Finished {len(rows)//18}/{len(cases)} cases. Results: {out}',flush=True)

if __name__=='__main__': main()
