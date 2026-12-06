"""Convert the Cheng .mat files into one compressed .npz, split by patient.

Usage: python src/preprocess.py --data_dir path/to/mat_files --out data/processed.npz
"""
import argparse
import glob
import os

import cv2
import h5py
import numpy as np


def load_mat(path):
    # Cheng files are MATLAB v7.3 (HDF5). h5py returns arrays transposed vs MATLAB.
    with h5py.File(path, "r") as f:
        d = f["cjdata"]
        img = np.array(d["image"]).T.astype(np.float32)
        mask = np.array(d["tumorMask"]).T.astype(np.uint8)
        label = int(np.array(d["label"]).flatten()[0])  # 1 meningioma, 2 glioma, 3 pituitary
        pid = "".join(chr(int(c)) for c in np.array(d["PID"]).flatten())
    return img, mask, label, pid


def normalize(img):
    hi = np.percentile(img, 99.5)
    img = np.clip(img, 0, hi)
    return img / (hi + 1e-8)  # scale to [0, 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", default="data/processed.npz")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    paths = sorted(glob.glob(os.path.join(args.data_dir, "**", "*.mat"), recursive=True))
    print(f"Found {len(paths)} .mat files")
    X, Y, L, P = [], [], [], []
    for p in paths:
        img, mask, label, pid = load_mat(p)
        img = cv2.resize(normalize(img), (args.size, args.size), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (args.size, args.size), interpolation=cv2.INTER_NEAREST)
        X.append(img.astype(np.float16)); Y.append(mask); L.append(label); P.append(pid)
    X, Y, L, P = np.stack(X), np.stack(Y), np.array(L), np.array(P)

    # Split by PATIENT so slices from one person never land in both train and test.
    rng = np.random.default_rng(args.seed)
    pids = rng.permutation(np.unique(P))
    n = len(pids)
    test_p = set(pids[: int(0.15 * n)])
    val_p = set(pids[int(0.15 * n): int(0.30 * n)])
    split = np.array(["test" if p in test_p else "val" if p in val_p else "train" for p in P])
    for s in ("train", "val", "test"):
        print(s, (split == s).sum(), "slices,", len(set(P[split == s])), "patients")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, X=X, Y=Y, label=L, pid=P, split=split)
    print("Saved", args.out)


if __name__ == "__main__":
    main()
