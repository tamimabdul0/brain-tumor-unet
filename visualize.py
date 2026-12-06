"""Plot the scan with the expert outline (green) next to the model outline (red).

Usage: python src/visualize.py --data data/processed.npz --ckpt checkpoints/best.pt --n 6
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from model import UNet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed.npz")
    ap.add_argument("--ckpt", default="checkpoints/best.pt")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--out", default="results/predictions.png")
    args = ap.parse_args()

    d = np.load(args.data)
    idx = np.where(d["split"] == "test")[0]
    idx = np.random.default_rng(0).choice(idx, args.n, replace=False)

    model = UNet()
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    model.eval()

    fig, axes = plt.subplots(2, args.n, figsize=(3 * args.n, 6))
    for j, i in enumerate(idx):
        x = torch.from_numpy(d["X"][i].astype(np.float32))[None, None]
        with torch.no_grad():
            pred = (torch.sigmoid(model(x))[0, 0] > 0.5).numpy().astype(float)
        gt = d["Y"][i].astype(float)
        inter = (pred * gt).sum()
        dice = (2 * inter + 1e-6) / (pred.sum() + gt.sum() + 1e-6)
        img = d["X"][i].astype(np.float32)
        for row, (mask, color, title) in enumerate([(gt, "lime", "Expert"), (pred, "red", f"Model (Dice {dice:.2f})")]):
            ax = axes[row, j]
            ax.imshow(img, cmap="gray")
            if mask.any():
                ax.contour(mask, levels=[0.5], colors=color, linewidths=1.5)
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    print("Saved", args.out)


if __name__ == "__main__":
    main()
