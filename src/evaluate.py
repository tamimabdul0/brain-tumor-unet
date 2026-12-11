"""Detailed evaluation on the held-out test patients.

Produces, in results/:
  per_slice.csv        Dice for every test slice (model and simple baseline)
  dice_by_type.png     Dice per tumor type, model vs baseline
  dice_vs_size.png     Dice against tumor size (shows small tumors are harder)
  worst_cases.png      The 6 slices the model did worst on

Usage: python src/evaluate.py --data data/processed.npz --ckpt checkpoints/best.pt
"""
import argparse
import csv
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from model import UNet

NAMES = {1: "meningioma", 2: "glioma", 3: "pituitary"}


def dice(p, g, eps=1e-6):
    inter = (p * g).sum()
    return float((2 * inter + eps) / (p.sum() + g.sum() + eps))


def otsu_baseline(img):
    """Naive baseline: bright-pixel threshold (Otsu). No learning involved."""
    img8 = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    _, m = cv2.threshold(img8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return (m > 0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed.npz")
    ap.add_argument("--ckpt", default="checkpoints/best.pt")
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    d = np.load(args.data)
    keep = d["split"] == "test"
    X, Y, L, P = d["X"][keep], d["Y"][keep].astype(np.float32), d["label"][keep], d["pid"][keep]

    model = UNet().to(dev)
    model.load_state_dict(torch.load(args.ckpt, map_location=dev))
    model.eval()

    preds = []
    with torch.no_grad():
        for i in range(0, len(X), 8):
            x = torch.from_numpy(X[i:i + 8].astype(np.float32))[:, None].to(dev)
            preds.append((torch.sigmoid(model(x))[:, 0] > 0.5).cpu().numpy().astype(np.float32))
    preds = np.concatenate(preds)

    rows = []
    for i in range(len(X)):
        img = X[i].astype(np.float32)
        rows.append({
            "pid": P[i], "type": NAMES[int(L[i])],
            "tumor_frac": float(Y[i].mean()),
            "dice_model": dice(preds[i], Y[i]),
            "dice_baseline": dice(otsu_baseline(img), Y[i]),
        })
    with open(os.path.join(args.out_dir, "per_slice.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    m = np.array([r["dice_model"] for r in rows])
    b = np.array([r["dice_baseline"] for r in rows])
    types = np.array([r["type"] for r in rows])
    size = np.array([r["tumor_frac"] for r in rows])

    print(f"\nTest slices: {len(rows)}   patients: {len(set(P))}")
    print(f"Overall  model Dice {m.mean():.3f}   baseline (Otsu) Dice {b.mean():.3f}")
    print(f"Median model Dice {np.median(m):.3f}   slices with Dice < 0.5: {(m < 0.5).mean() * 100:.1f}%")
    print("\nBy tumor type:")
    for t in NAMES.values():
        s = types == t
        if s.any():
            print(f"  {t:11s} n={s.sum():4d}  model {m[s].mean():.3f}  baseline {b[s].mean():.3f}")

    # Dice per tumor type
    present = [t for t in NAMES.values() if (types == t).any()]
    xs = np.arange(len(present))
    plt.figure(figsize=(6, 4))
    plt.bar(xs - 0.2, [m[types == t].mean() for t in present], 0.4, label="U-Net")
    plt.bar(xs + 0.2, [b[types == t].mean() for t in present], 0.4, label="Otsu baseline")
    plt.xticks(xs, present); plt.ylabel("Mean Dice"); plt.ylim(0, 1); plt.legend()
    plt.title("Dice by tumor type (held-out patients)")
    plt.tight_layout(); plt.savefig(os.path.join(args.out_dir, "dice_by_type.png"), dpi=150); plt.close()

    # Dice vs tumor size
    plt.figure(figsize=(6, 4))
    plt.scatter(size * 100, m, s=8, alpha=0.5)
    plt.xlabel("Tumor size (% of slice)"); plt.ylabel("Dice")
    plt.title("Smaller tumors are harder")
    plt.tight_layout(); plt.savefig(os.path.join(args.out_dir, "dice_vs_size.png"), dpi=150); plt.close()
    small = size < np.median(size)
    print(f"\nSmaller half of tumors: Dice {m[small].mean():.3f}   larger half: {m[~small].mean():.3f}")

    # Worst cases
    worst = np.argsort(m)[:6]
    fig, axes = plt.subplots(1, 6, figsize=(18, 3.4))
    for ax, i in zip(axes, worst):
        ax.imshow(X[i].astype(np.float32), cmap="gray")
        if Y[i].any():
            ax.contour(Y[i], levels=[0.5], colors="lime", linewidths=1.2)
        if preds[i].any():
            ax.contour(preds[i], levels=[0.5], colors="red", linewidths=1.2)
        ax.set_title(f"{rows[i]['type']}  Dice {m[i]:.2f}", fontsize=9)
        ax.axis("off")
    plt.tight_layout(); plt.savefig(os.path.join(args.out_dir, "worst_cases.png"), dpi=150); plt.close()
    print(f"\nSaved plots and per_slice.csv to {args.out_dir}/")


if __name__ == "__main__":
    main()
