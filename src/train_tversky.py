"""Controlled baseline vs Tversky + BCE experiment; validation only.
Run from repository root: python src/train_tversky.py --epochs 40 --bs 4 --mode tversky
"""
import argparse
import csv
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from model import UNet
from train import loss_fn


class Slices(Dataset):
    def __init__(self, x, y, augment=False):
        self.x, self.y, self.augment = x, y, augment
    def __len__(self):
        return len(self.x)
    def __getitem__(self, i):
        x = torch.from_numpy(self.x[i].astype(np.float32))[None]
        y = torch.from_numpy(self.y[i].astype(np.float32))[None]
        if self.augment:
            if torch.rand(1) < .5:
                x, y = x.flip(-1), y.flip(-1)
            if torch.rand(1) < .5:
                x, y = x.flip(-2), y.flip(-2)
        return x, y


def tversky_loss(logits, y, alpha=0.3, beta=0.7, eps=1e-6):
    """Replace soft Dice with Tversky; retain unweighted BCE.
    alpha weights false positives; beta weights false negatives.
    alpha=beta=0.5 recovers soft Dice (up to epsilon).
    """
    p = torch.sigmoid(logits)
    dims = (1, 2, 3)
    tp = (p * y).sum(dims)
    fp = (p * (1 - y)).sum(dims)
    fn = ((1 - p) * y).sum(dims)
    overlap = (tp + eps/2) / (tp + alpha*fp + beta*fn + eps/2)
    return (1 - overlap).mean() + F.binary_cross_entropy_with_logits(logits, y)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, 'mps') and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def write_csv(path, rows):
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def evaluate(model, loader, dev, pid, labels):
    model.eval()
    scores, recalls, precisions = [], [], []
    for x, y in loader:
        y = y.to(dev)
        p = (torch.sigmoid(model(x.to(dev))) > .5).float()
        dims = (1, 2, 3)
        dice = (2 * (p*y).sum(dims) + 1e-6) / (p.sum(dims) + y.sum(dims) + 1e-6)
        scores.extend(dice.cpu().tolist())
        tp = (p*y).sum(dims)
        recalls.extend(torch.where(y.sum(dims)>0, tp/y.sum(dims).clamp_min(1), float("nan")).cpu().tolist())
        precisions.extend((tp/p.sum(dims).clamp_min(1)).cpu().tolist())
    scores, recalls, precisions = map(np.asarray, (scores, recalls, precisions))
    rows = []
    for patient in np.unique(pid):
        idx = pid == patient
        kinds = np.unique(labels[idx])
        if len(kinds) != 1:
            raise ValueError('Patient has inconsistent tumor labels')
        rows.append(dict(pid=str(patient), label=int(kinds[0]), n_slices=int(idx.sum()), dice=float(scores[idx].mean()), recall=float(np.nanmean(recalls[idx])), precision=float(precisions[idx].mean()), missed_tumor_fraction=float(1-np.nanmean(recalls[idx]))))
    return rows, float(scores.mean())


def summarize(rows, slice_dice):
    result = {'all': float(np.mean([r['dice'] for r in rows])), 'slice_dice': slice_dice}
    for label, name in [(1,'meningioma'),(2,'glioma'),(3,'pituitary')]:
        vals = [r['dice'] for r in rows if r['label'] == label]
        result[name] = float(np.mean(vals)) if vals else float('nan')
    for metric in ['recall','precision','missed_tumor_fraction']:
        result[metric] = float(np.nanmean([r[metric] for r in rows]))
        for label, name in [(1,'meningioma'),(2,'glioma'),(3,'pituitary')]:
            vals = [r[metric] for r in rows if r['label'] == label]
            result[f'{name}_{metric}'] = float(np.nanmean(vals)) if vals else float('nan')
    return result


def run(mode, args, data, dev, out):
    seed_all(args.seed)
    train_x, train_y, val_x, val_y, pid, labels = data
    train = Slices(train_x, train_y, True)
    val = Slices(val_x, val_y)
    gen = torch.Generator().manual_seed(args.seed)
    tl = DataLoader(train, batch_size=args.bs, shuffle=True, generator=gen)
    vl = DataLoader(val, batch_size=args.bs, shuffle=False)
    model = UNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    best = -1.0
    history = []
    checkpoint = out / f'{mode}_best.pt'
    for ep in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x,y in tl:
            x,y = x.to(dev),y.to(dev)
            opt.zero_grad()
            logits = model(x)
            loss = (tversky_loss(logits, y, args.alpha, args.beta)
                    if mode == "tversky" else loss_fn(logits, y))
            loss.backward()
            opt.step()
            total += loss.item()*len(x)
        rows, slice_dice = evaluate(model,vl,dev,pid,labels)
        metrics = summarize(rows,slice_dice)
        history.append(dict(epoch=ep, train_loss=total/len(train), **metrics))
        print(f'{mode} epoch {ep:2d}/{args.epochs} loss={total/len(train):.4f} val patient Dice={metrics["all"]:.4f} glioma={metrics["glioma"]:.4f} glioma recall={metrics["glioma_recall"]:.4f}',flush=True)
        if metrics['all'] > best:
            best = metrics['all']
            torch.save(model.state_dict(),checkpoint)
            write_csv(out / f'{mode}_patients.csv',rows)
            best_summary = dict(mode=mode, seed=args.seed, best_epoch=ep, **metrics)
        write_csv(out / f'{mode}_history.csv',history)
    return best_summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', default='data/processed.npz')
    p.add_argument('--epochs',type=int,default=40)
    p.add_argument('--bs',type=int,default=16)
    p.add_argument('--lr',type=float,default=.001)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--out',default='results/tversky_experiment')
    p.add_argument('--mode',choices=['both','baseline','tversky'],default='tversky')
    p.add_argument('--device',choices=['auto','cpu','mps','cuda'],default='auto')
    p.add_argument('--alpha', type=float, default=.3)
    p.add_argument('--beta', type=float, default=.7)
    args=p.parse_args()
    if not (0 < args.alpha < 1 and 0 < args.beta < 1 and abs(args.alpha+args.beta-1)<1e-6): p.error('alpha and beta must be positive and sum to one')
    if args.epochs<1 or args.bs<1: p.error('epochs and bs must be positive')
    dev=args.device if args.device!='auto' else ('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    with np.load(args.data,allow_pickle=False) as d:
        split=d['split']; pid=d['pid']; labels=d['label']; x=d['X']; y=d['Y']
    t=split=='train'; v=split=='val'
    if not t.any() or not v.any(): raise ValueError('Missing training or validation split')
    for a,b in [('train','val'),('train','test'),('val','test')]:
        if np.intersect1d(pid[split==a],pid[split==b]).size: raise ValueError('Patient split overlap')
    if not np.isin(y,[0,1]).all(): raise ValueError('Masks must be binary 0/1')
    data=x[t],y[t],x[v],y[v],pid[v],labels[v]
    del x,y
    out=Path(args.out)
    out.mkdir(parents=True,exist_ok=False) # refuse to overwrite any previous run
    (out/'settings.txt').write_text(str(vars(args))+'\nDevice: '+dev+'\nValidation only; exploratory. Best checkpoint by mean patient Dice. Tversky replaces soft Dice; BCE unchanged. Alpha weights false positives and beta weights false negatives. Threshold fixed at 0.5. Alpha and beta specified before training. Single seed does not quantify training variation.\n')
    print(f'Device: {dev}; train {t.sum()} slices; validation {v.sum()} slices',flush=True)
    modes=['baseline','tversky'] if args.mode=='both' else [args.mode]
    results=[]
    for mode in modes:
        results.append(run(mode,args,data,dev,out))
        write_csv(out/'comparison.csv',results)
    if len(results)==2:
        print('Tversky minus matched baseline (percentage points):')
        for k in ['all','meningioma','glioma','pituitary']:
            print(f'{k}: {100*(results[1][k]-results[0][k]):+.2f}')
    print(f'Saved outputs to {out}',flush=True)


if __name__=='__main__':
    main()
