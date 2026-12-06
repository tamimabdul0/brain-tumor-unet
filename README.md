# Brain Tumor Segmentation with a U-Net

A U-Net that outlines brain tumors in MRI slices pixel by pixel, trained on the
Cheng dataset (3,064 slices, 233 patients, hand-drawn tumor masks).
**A learning project, not a medical device.**

## Pipeline
1. `src/preprocess.py` reads the `.mat` files, resizes to 256x256, normalizes, and splits **by patient** (70/15/15).
2. `src/model.py` is a 4-level U-Net with skip connections.
3. `src/train.py` trains with Dice + BCE loss and reports Dice on held-out patients.
4. `src/visualize.py` plots the expert outline (green) beside the predicted outline (red).

## Run
```bash
pip install -r requirements.txt
python src/preprocess.py --data_dir /path/to/cheng_mat_files --out data/processed.npz
python src/train.py --data data/processed.npz --epochs 40
python src/visualize.py
```

## Results
| Split | Dice |
|-------|------|
| Held-out test patients |0.72|

![predictions](results/predictions.png)

## Dataset
Cheng, J. et al., brain tumor dataset (figshare). Download it yourself; the data is not in this repo.

## Ideas to extend
3D segmentation with BraTS, per-pixel uncertainty (MC dropout), per-tumor-type Dice.
