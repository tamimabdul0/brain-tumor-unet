# Brain Tumor Segmentation with a U-Net

A U-Net that outlines brain tumors in MRI slices pixel by pixel, trained on the
Cheng dataset (3,064 slices, 233 patients, hand-drawn tumor masks).
**A learning project, not a medical device.**

## Pipeline
1. `src/preprocess.py` reads the `.mat` files, resizes to 256x256, normalizes, and splits **by patient** (70/15/15).
2. `src/model.py` is a 4-level U-Net with skip connections.
3. `src/train.py` trains with Dice + BCE loss and reports Dice on held-out patients.
4. `src/visualize.py` plots the expert outline (green) beside the predicted outline (red).
5. `src/evaluate.py` reports Dice by tumor type and compares against a simple baseline.

## Run
```bash
pip install -r requirements.txt
python src/preprocess.py --data_dir /path/to/cheng_mat_files
python src/train.py --epochs 40 --bs 4
python src/visualize.py
python src/evaluate.py
```

## Results

Evaluated on 520 slices from 34 held-out patients (patients never seen in training).

| Method | Mean Dice |
|--------|-----------|
| Otsu threshold baseline (no learning) | 0.075 |
| **U-Net** | **0.722** |

The median Dice is 0.831, and 16.7% of slices score below 0.5. Most slices are segmented well, and a minority of failures lowers the average.

![predictions](predictions.png)

### By tumor type

| Tumor type | Test slices | Dice |
|------------|-------------|------|
| Meningioma | 109 | 0.878 |
| Pituitary | 156 | 0.798 |
| Glioma | 255 | 0.608 |

Glioma was the hardest type. I haven't tested why.

### Tumor size

Tumor size had little effect: Dice was 0.728 on the smaller half of tumors and 0.715 on the larger half.

### Limitations
- One dataset, 2D slices, one training run, 34 test patients, so small differences between groups are not conclusive.
- Scores are per slice, not per patient.
- Not validated clinically. This is a learning project, not a medical device.

## Dataset
Cheng, J. et al., brain tumor dataset (figshare). Download it yourself; the data is not in this repo.
