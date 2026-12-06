"""Train the U-Net with Dice + BCE loss and report Dice on held-out patients.

Usage: python src/train.py --data data/processed.npz --epochs 40
"""
import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from model import UNet


class Slices(Dataset):
    def __init__(self, X, Y, augment=False):
        self.X, self.Y, self.augment = X, Y, augment

    def __len__(self):
        return len(self.X)

    def __getitem__(self, i):
        x = torch.from_numpy(self.X[i].astype(np.float32))[None]
        y = torch.from_numpy(self.Y[i].astype(np.float32))[None]
        if self.augment:
            if torch.rand(1) < 0.5:
                x, y = x.flip(-1), y.flip(-1)
            if torch.rand(1) < 0.5:
                x, y = x.flip(-2), y.flip(-2)
        return x, y


def dice_score(logits, y, eps=1e-6):
    p = (torch.sigmoid(logits) > 0.5).float()
    inter = (p * y).sum((1, 2, 3))
    return ((2 * inter + eps) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + eps)).mean().item()


def loss_fn(logits, y, eps=1e-6):
    p = torch.sigmoid(logits)
    inter = (p * y).sum((1, 2, 3))
    dice = 1 - (2 * inter + eps) / (p.sum((1, 2, 3)) + y.sum((1, 2, 3)) + eps)
    return dice.mean() + F.binary_cross_entropy_with_logits(logits, y)


@torch.no_grad()
def evaluate(model, loader, dev):
    model.eval()
    scores = [dice_score(model(x.to(dev)), y.to(dev)) * len(x) for x, y in loader]
    return sum(scores) / len(loader.dataset)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed.npz")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="checkpoints/best.pt")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    print("device:", dev)
    d = np.load(args.data)
    sets = {s: Slices(d["X"][d["split"] == s], d["Y"][d["split"] == s], augment=(s == "train"))
            for s in ("train", "val", "test")}
    loaders = {s: DataLoader(ds, batch_size=args.bs, shuffle=(s == "train")) for s, ds in sets.items()}

    model = UNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    best = 0.0
    for ep in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, y in loaders["train"]:
            x, y = x.to(dev), y.to(dev)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
        val = evaluate(model, loaders["val"], dev)
        print(f"epoch {ep:3d}  train loss {total / len(sets['train']):.4f}  val dice {val:.4f}")
        if val > best:
            best = val
            torch.save(model.state_dict(), args.out)

    model.load_state_dict(torch.load(args.out, map_location=dev))
    print(f"TEST Dice on held-out patients: {evaluate(model, loaders['test'], dev):.4f}")


if __name__ == "__main__":
    main()
