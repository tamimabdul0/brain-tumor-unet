# Reproducing the experiments

Run all commands from the repository root. The original experimental scripts are preserved as executed (including historical output conventions); the numerical duplicate-screen revision is separate. Do not delete prior results or change the frozen evaluation threshold. Use new output folders for exploratory trials.

## Environment

Python 3.9 was used on an Apple Mac with PyTorch MPS. NumPy 2.0.2 and nibabel 5.3.3 were observed. A complete environment lock for the original runs was not recorded; exact versions and OS/chip details should be recovered from the original environment before final reporting. Install requirements in a virtual environment and record `python -m pip freeze` locally. GPU reproducibility is not guaranteed across platforms.

## Data preparation

Download the original [Cheng dataset](https://doi.org/10.6084/m9.figshare.1512427) and [MSD Task01 BrainTumour](https://medicaldecathlon.com/) separately; do not commit raw datasets.

```bash
python src/preprocess.py --data_dir /path/to/cheng_mat_files --out data/processed.npz --size 256 --seed 42
```

Preprocessing clips at the 99.5th image percentile, scales intensities to [0,1], resizes images bilinearly and masks by nearest neighbor, and stores images as float16. The train/validation/test split is by patient; validation and test each comprise approximately 15% of patient IDs.

## Original model and exploratory analysis

```bash
python src/train.py --epochs 40 --bs 4
python src/analyze_failures.py
python src/analyze_failures.py --split val --out_dir results/validation_audit
python src/train_contrast.py --epochs 10 --bs 4 --seed 42 --out results/contrast_10epochs
```

The original checkpoint is separate from the matched baseline. These audits are exploratory because their results were used to guide later experiments.

## Matched 40-epoch experiments

```bash
python src/train_boundary.py --epochs 40 --bs 4 --seed 42 --mode both --out results/boundary_40epochs
python src/train_boundary.py --epochs 40 --bs 4 --seed 43 --mode both --out results/boundary_seed43
python src/train_boundary.py --epochs 40 --bs 4 --seed 44 --mode both --out results/boundary_seed44
python src/train_tversky.py --epochs 40 --bs 4 --seed 42 --mode tversky --out results/tversky_40epochs
python src/compare_boundaries.py
python src/audit_thresholds.py
python src/audit_ensemble.py
```

The four-level U-Net uses base width 32, AdamW (learning rate 0.001), horizontal/vertical flips and batch size 4. Boundary weighting multiplies BCE weights by 3 within a two-pixel morphological band, normalized per image, while retaining soft Dice. Tversky uses alpha 0.3 for false positives and beta 0.7 for false negatives. Checkpoints are selected by mean validation patient Dice; 0.50 is the standard cutoff.

## Frozen external test

Keep all six checkpoint files at these exact paths:

| Seed | Folder |
|---|---|
| 42 | results/boundary_40epochs |
| 43 | results/boundary_seed43 |
| 44 | results/boundary_seed44 |

Each folder must contain baseline_best.pt and boundary_best.pt. The original frozen protocol records SHA-256 for all six checkpoints, model code, and evaluator; the full local protocol contains a machine-specific path and is not published. The archive contains 484 labeled volumes (not necessarily 484 unique individuals).

```bash
python src/evaluate_external.py --archive /path/to/Task01_BrainTumour.tar --inspect
python src/evaluate_external.py --archive /path/to/Task01_BrainTumour.tar --bs 8
python src/inspect_external.py
python src/audit_external_duplicates.py
```

MSD channel 2 is T1gd. Core = labels 2 and 3; enhancing = 3; whole = 1, 2 and 3. Canonical orientation and image/mask affine and shape checks are applied before axial slicing and resizing. The primary external endpoint is mean Dice over reference-core-positive axial slices per case, then mean paired difference across seeds. Report volumetric Dice (resized stack), recall, boundary F1 (2 resized pixels) and false positives on reference-negative slices separately. Core-negative slices are not necessarily tumor-free scans. No external tuning or retraining.

The original duplicate screen downsampled normalized images, screened at correlation >=0.99 or matched mask-size signatures, then flagged full foreground correlation >=0.995 and core-mask Dice >=0.98. Group connected components and average cases within each group; bootstrap groups. It is a heuristic post-hoc sensitivity analysis, not verification of patient identity. Some float32 correlation estimates exceeded 1 slightly. `audit_external_duplicates_v2.py` uses float64 and clips correlation to its mathematical range; run separately if reviewing this issue. The published-in-repository summaries remain the original observed results, not revised results.

## Outputs and verification

Each training run writes history, per-patient scores, comparison CSV, and checkpoints. External evaluation saves per-case JSON and aggregate CSV and can resume with matching protocol. The `research_results/` directory stores aggregate CSVs from completed runs, not the full raw per-case outputs or checkpoints. Keep those locally, and review data-use permissions before sharing. A new run may not be bitwise identical. All paths in this guide are relative to the project root except dataset locations.
