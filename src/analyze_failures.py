"""Exploratory patient-level tumor segmentation audit for brain-tumor-unet.
Place in src/ alongside model.py. Uses existing repository dependencies.
Run from repo root: python src/analyze_failures.py
This is research code, not a clinical tool.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
import cv2
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

NAMES = {1: 'meningioma', 2: 'glioma', 3: 'pituitary'}
FEATURES = ['area_fraction', 'shape_irregularity', 'boundary_contrast']
METRICS = ['dice', 'area_fraction', 'shape_irregularity', 'boundary_contrast',
           'missed_tumor_fraction', 'false_discovery_fraction', 'failure']


def mean(values):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) else float('nan')


def measure(image, truth, pred):
    g, p = truth.astype(bool), pred.astype(bool)
    area, predicted = int(g.sum()), int(p.sum())
    tp = int((g & p).sum())
    if not area:
        raise ValueError('Empty reference mask: this audit expects tumor-positive slices.')
    # Four-neighbor exposed pixel edges; orientation and resolution affect this proxy.
    padded = np.pad(g.astype(np.int16), 1)
    perimeter = np.abs(np.diff(padded, axis=0)).sum() + np.abs(np.diff(padded, axis=1)).sum()
    irregularity = float(perimeter**2 / (4 * np.pi * area))
    # Local inside/outside rings (2 pixels at processed image resolution).
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    gm = g.astype(np.uint8)
    eroded = cv2.erode(gm, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    dilated = cv2.dilate(gm, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)
    inner = g & ~eroded
    outer = dilated & ~g & (image > 0)
    contrast = abs(float(image[inner].mean()) - float(image[outer].mean())) if inner.any() and outer.any() else float('nan')
    dice = 2 * tp / (area + predicted)
    return dict(dice=dice, area_fraction=area / g.size, shape_irregularity=irregularity,
                boundary_contrast=contrast, missed_tumor_fraction=(area-tp)/area,
                false_discovery_fraction=(predicted-tp)/predicted if predicted else float('nan'),
                failure=float(dice < 0.5))


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def patient_rows(rows):
    groups = {}
    for r in rows:
        groups.setdefault(r['pid'], []).append(r)
    out = []
    for pid, items in sorted(groups.items()):
        types = {r['type'] for r in items}
        if len(types) != 1:
            raise ValueError(f'Patient {pid} has inconsistent tumor labels')
        out.append(dict(pid=pid, type=items[0]['type'], n_slices=len(items),
                        **{k: mean([r[k] for r in items]) for k in METRICS}))
    return out


def bootstrap_ci(values, rng, n_boot=5000):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) < 2:
        return (float('nan'), float('nan'))
    means = rng.choice(a, size=(n_boot, len(a)), replace=True).mean(axis=1)
    return tuple(np.quantile(means, [0.025, 0.975]))


def ranks(a):
    _, inverse, counts = np.unique(a, return_inverse=True, return_counts=True)
    midranks = np.cumsum(counts) - (counts-1)/2
    return midranks[inverse]


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = a[keep], b[keep]
    if len(a) < 3 or len(np.unique(a)) < 2 or len(np.unique(b)) < 2:
        return len(a), float('nan')
    return len(a), float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def summarize(rows, patients, out):
    rng = np.random.default_rng(2026)
    summary, correlations = [], []
    groups = ['all'] + [t for t in NAMES.values() if any(r['type'] == t for r in patients)]
    for group in groups:
        pr = [r for r in patients if group == 'all' or r['type'] == group]
        sr = [r for r in rows if group == 'all' or r['type'] == group]
        lo, hi = bootstrap_ci([r['dice'] for r in pr], rng)
        summary.append(dict(type=group, patients=len(pr), slices=len(sr),
                            slice_mean_dice=mean([r['dice'] for r in sr]),
                            patient_mean_dice=mean([r['dice'] for r in pr]),
                            patient_mean_dice_ci_low=lo, patient_mean_dice_ci_high=hi,
                            **{k:mean([r[k] for r in pr]) for k in METRICS if k != 'dice'}))
        for feature in FEATURES:
            n, rho = spearman([r[feature] for r in pr], [r['dice'] for r in pr])
            correlations.append(dict(type=group, feature=feature, patients_with_data=n, spearman_rho=rho))
    write_csv(out/'summary.csv', summary)
    write_csv(out/'patient_correlations.csv', correlations)
    for r in summary:
        print(f"{r['type']:12} patients={r['patients']:3} slices={r['slices']:4} "
              f"patient Dice={r['patient_mean_dice']:.3f} "
              f"CI=[{r['patient_mean_dice_ci_low']:.3f}, {r['patient_mean_dice_ci_high']:.3f}]")
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, group in enumerate(groups[1:]):
        values = [r['dice'] for r in patients if r['type'] == group]
        ax.scatter(i + rng.uniform(-.10, .10, len(values)), values, alpha=.75)
    ax.set_xticks(range(len(groups)-1), groups[1:]); ax.set_ylim(-.03, 1.03)
    ax.set_ylabel('Mean Dice per patient'); ax.set_title('Patient-level segmentation performance')
    fig.tight_layout(); fig.savefig(out/'dice_by_patient.png', dpi=180); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
    for ax, feature in zip(axes, FEATURES):
        for group in groups[1:]:
            pr = [r for r in patients if r['type'] == group]
            ax.scatter([r[feature] for r in pr], [r['dice'] for r in pr], label=group, alpha=.75)
        ax.set_xlabel(feature.replace('_', ' ')); ax.set_ylim(-.03, 1.03)
    axes[0].set_ylabel('Mean Dice per patient'); axes[-1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out/'feature_associations.png', dpi=180); plt.close(fig)


def main():
    from model import UNet
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', default='data/processed.npz')
    ap.add_argument('--ckpt', default='checkpoints/best.pt')
    ap.add_argument('--split', choices=['val', 'test'], default='test')
    ap.add_argument('--out_dir', default='results/failure_audit')
    ap.add_argument('--bs', type=int, default=4)
    args = ap.parse_args()
    if args.bs < 1:
        ap.error('--bs must be positive')
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    with np.load(args.data) as d:
        splits, all_pid = d['split'], d['pid']
        sets = [set(all_pid[splits == s]) for s in ['train', 'val', 'test']]
        if any(sets[i] & sets[j] for i,j in [(0,1),(0,2),(1,2)]):
            raise ValueError('Patient leakage across data splits detected')
        keep = splits == args.split
        X,Y,L,P = (d[k][keep] for k in ['X','Y','label','pid'])
    if not len(X):
        raise ValueError('Selected split contains no slices')
    if not np.isin(Y, [0,1]).all():
        raise ValueError('Reference masks must be binary (0/1)')
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    model = UNet().to(device)
    model.load_state_dict(torch.load(args.ckpt, map_location=device, weights_only=True))
    model.eval()
    rows = []
    with torch.inference_mode():
        for start in range(0, len(X), args.bs):
            xb = X[start:start+args.bs].astype(np.float32)
            p = (torch.sigmoid(model(torch.from_numpy(xb)[:,None].to(device)))[:,0] > .5).cpu().numpy()
            for j, pred in enumerate(p):
                i = start+j
                rows.append(dict(pid=str(P[i]), type=NAMES[int(L[i])], slice_index=i,
                                 **measure(xb[j], Y[i], pred)))
    patients = patient_rows(rows)
    write_csv(out/'per_slice_features.csv', rows)
    write_csv(out/'per_patient.csv', patients)
    summarize(rows, patients, out)
    (out/'analysis_notes.txt').write_text(
        f'Split: {args.split}\nThreshold: 0.5\nCheckpoint: {args.ckpt}\n'
        'Exploratory only. Patient metrics are means of slice-level metrics, not volumetric Dice.\n'
        'Bootstrap CIs resample patients within tumor type and do not capture training variability.\n'
        'Associations are descriptive, unadjusted Spearman correlations; no causal claims.\n'
        'Shape irregularity uses a grid-edge perimeter proxy; boundary contrast uses normalized '
        'intensity difference between 2-pixel rings, excluding zero-valued outside pixels.\n'
        'Undefined values are NaN and omitted from averages. Failure means slice Dice < 0.5.\n'
        'Original test data were already examined; do not use these results as independent confirmation.\n')
    print(f'Saved audit in {out}')


if __name__ == '__main__':
    main()
