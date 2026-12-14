# Brain tumor segmentation beyond internal validation

**Tumor-specific failure modes, boundary-weighted learning, and cross-dataset generalization in brain MRI**

An independent, exploratory medical imaging AI research project. A 2D PyTorch U-Net is evaluated with patient-disjoint source splits, matched loss-function experiments, three training seeds, and frozen cross-dataset testing on 484 labeled MRI cases.

> **Research only. Not a clinical tool or medical device.** External performance is poor; the models are not suitable for diagnosis, treatment planning, or clinical deployment. This is an unpublished study undergoing methodological review.

![Internal and external Dice comparison](docs/results.svg)

## Research question

Does emphasizing tumor boundaries improve segmentation consistently across tumor types, training seeds, and an unfamiliar dataset? Does a better aggregate Dice score imply better glioma coverage?

## Main findings

| Outcome | Standard Dice + BCE | Boundary-weighted BCE + Dice | Difference |
|---|---:|---:|---:|
| Internal validation, all tumor types (3 seeds) | 74.80% | 77.09% | +2.29 pp |
| Internal validation, glioma (3 seeds) | 63.29% | 63.64% | +0.36 pp |
| External tumor-core positive-slice Dice (3 seeds) | 16.08% | 19.28% | +3.20 pp |
| External, near-duplicate cluster sensitivity | 15.76% | 19.07% | +3.31 pp |

Internal scores are means of per-patient slice Dice. External scores are case means on core-positive axial slices, averaged across three frozen models per method. These datasets have different annotation definitions and preprocessing, so the absolute scores are not directly comparable. pp = percentage points.

Boundary weighting improved overall internal Dice in all three observed runs, but glioma benefit was limited. External performance improved in two of three seeds and remained poor in absolute terms. Twenty highly similar MRI pairs were flagged in a post-hoc duplicate screen; grouping them did not materially change the primary contrast. This does not verify unique patient identities.

### Source-data development

The Cheng dataset contains 3,064 contrast-enhanced T1 MRI slices from 233 patients: 2,112 training slices (164 patients), 432 validation slices (35 patients), and 520 original test slices (34 patients). Patient IDs determine splits, not individual images. The original U-Net achieved 0.722 mean slice Dice on the original test split versus 0.075 for Otsu thresholding; the original test was subsequently explored and is not a pristine confirmatory set.

![Example predictions from the original model](predictions.png)

### Experiments

- Tumor-specific failure analysis, shape irregularity, and boundary contrast.
- Matched 10-epoch CLAHE comparison; no improvement for gliomas at the selected checkpoints.
- Matched 40-epoch boundary-weighted BCE comparison with seeds 42, 43, and 44.
- Tversky loss (alpha 0.3, beta 0.7) and global threshold sensitivity.
- Probability averaging of two and three models (seed 42): best exploratory internal all-tumor Dice 78.48%.
- Frozen external testing on MSD Task01 using T1gd and a fixed threshold of 0.50.
- Post-hoc near-duplicate sensitivity analysis.

The boundary-weighted method changes the loss, not the U-Net architecture. It is not claimed to be a novel boundary-loss algorithm.

## Repository guide

| Location | Purpose |
|---|---|
| `src/model.py`, `preprocess.py`, `train.py` | Original architecture, data pipeline, training |
| `src/train_boundary.py`, `train_contrast.py`, `train_tversky.py` | Controlled experiments |
| `src/analyze_failures.py`, `compare_boundaries.py` | Patient-level failure and boundary analyses |
| `src/audit_thresholds.py`, `audit_ensemble.py` | Threshold and ensemble analyses |
| `src/evaluate_external.py`, `inspect_external.py` | Frozen external evaluation and visual QC |
| `src/audit_external_duplicates.py` | Original post-hoc duplicate screening |
| `src/audit_external_duplicates_v2.py` | Numerical correction, not yet rerun on the full archive |
| [research_results/](research_results/) | Aggregated experiment outputs, no patient IDs |
| [Reproducibility guide](docs/reproducibility.md) | Commands, checkpoint paths, evaluation protocol |
| [Manuscript draft](docs/manuscript.md) | Preliminary paper for faculty review |
| [Review checklist](docs/review_checklist.md) | Unresolved methodological and reporting issues |

## Getting started

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/preprocess.py --data_dir /path/to/cheng_mat_files
python src/train_boundary.py --epochs 40 --bs 4 --seed 42 --mode both --out results/boundary_40epochs
```

See the reproducibility guide for the complete experiment. Data and model weights are not distributed here. Obtain datasets from their official providers, observe their terms, and preserve local checkpoints. Existing output directories must not be overwritten.

## Sources and reporting

- [Cheng brain tumor dataset (Figshare)](https://doi.org/10.6084/m9.figshare.1512427)
- [Medical Segmentation Decathlon](https://doi.org/10.1038/s41467-022-30695-9)
- [U-Net (Ronneberger et al., 2015)](https://arxiv.org/abs/1505.04597)
- [Boundary loss (Kervadec et al., 2019)](https://proceedings.mlr.press/v102/kervadec19a.html)
- [Tversky loss (Salehi et al., 2017)](https://arxiv.org/abs/1706.05721)
- [CLAIM 2024 reporting guideline](https://doi.org/10.1148/ryai.240300)

## Limitations

Small, repeatedly used internal validation cohort; only three training seeds; post-hoc subgroup and duplicate analyses; possible differences in reference standards, image orientation, skull stripping and slice selection; unknown overlap/provenance at the individual level; no clinical evaluation or external test of non-glioma tumors. Case-bootstrap intervals are conditional on the trained models and do not quantify between-run uncertainty. No claim of clinical reliability or publication acceptance.

**Status:** computational experiments completed; draft and code undergoing review. Authorship, affiliation, ethics determination, funding, competing interests, license and any AI-use disclosures must be finalized by the investigator before submission.
