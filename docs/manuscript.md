# Beyond internal validation: tumor-specific failure modes and cross-dataset generalization of boundary-weighted U-Net brain tumor segmentation

**Working manuscript — not peer reviewed or submitted**

Author list, affiliation, ethics determination, funding, conflicts, contributor roles and AI-assistance disclosures to be confirmed by the investigator and faculty reviewer before submission.

## Abstract

**Background:** Aggregate segmentation scores can obscure tumor-specific errors and performance degradation in unfamiliar MRI datasets. We investigated whether boundary-weighted training improves a conventional two-dimensional U-Net across tumor types and training runs.

**Methods:** We used 3,064 contrast-enhanced T1 MRI slices from the Cheng dataset (233 patients) and patient-disjoint training, validation and original test splits. A baseline combining soft Dice and binary cross-entropy (BCE) was compared with a boundary-weighted BCE variant using matched settings across three seeds. Exploratory analyses assessed morphology, contrast, alternative preprocessing and loss functions, thresholds and ensembles. Six frozen checkpoints were evaluated on 484 labeled Medical Segmentation Decathlon (MSD) glioma MRI cases. The primary external outcome was mean Dice on reference-tumor-core-positive axial slices per case, with paired differences averaged across seeds. A post-hoc similarity screen assessed sensitivity to potential duplicated scans.

**Results:** Mean internal validation Dice was 0.7480 (cross-seed SD 0.0226) for the baseline and 0.7709 (SD 0.0063) for boundary weighting. The paired improvement averaged over seeds was 0.0229 (patient-bootstrap 95% CI 0.0068–0.0405). Glioma Dice improved by only 0.0036 (95% CI −0.0173 to 0.0196). On MSD, mean external tumor-core slice Dice was 0.1608 and 0.1928 respectively (difference 0.0320, case-bootstrap 95% CI 0.0252–0.0387). Boundary weighting improved external performance in two of three seeds. Twenty highly similar case pairs were flagged; equal weighting of 464 heuristic clusters yielded a difference of 0.0331 (95% CI 0.0264–0.0400).

**Conclusions:** Boundary weighting improved aggregate internal scores across the observed runs but did not consistently improve glioma segmentation. Both methods performed poorly on the external task. The findings emphasize tumor-stratified evaluation, cross-dataset testing and case-provenance checks rather than reliance on a single aggregate metric. These exploratory results do not establish clinical validity or general training stability.

## Introduction

Brain tumor delineation is a medical imaging task in which both missed reference tissue and incorrect predictions matter. U-Net uses an encoder–decoder with skip connections and is a widely established segmentation architecture [1]. Boundary-based objectives and asymmetric overlap losses have previously been studied [2,3]; we do not propose their concepts as novel. Rather, we ask how a simple boundary-weighted BCE modification behaves across tumor types and under cross-dataset transfer. The Medical Segmentation Decathlon provides a useful external benchmark, but its MRI preprocessing and tumor-subregion definitions differ from those in the Cheng dataset [4,5].

Our study asks three questions: (1) Are tumor morphology and boundary contrast associated with the original model's segmentation failures? (2) Does boundary weighting yield consistent aggregate and tumor-specific improvements across matched training seeds? (3) Do these differences persist in a frozen external evaluation and after grouping highly similar external scans?

## Methods

### Source cohort and preprocessing

The Cheng collection comprises 3,064 contrast-enhanced T1 MRI slices from 233 patients with meningioma, glioma or pituitary tumor [4]. The implemented patient-ID split (seed 42) produced 2,112 training slices from 164 patients, 432 validation slices from 35 patients and 520 original test slices from 34 patients. The validation group comprised 14 meningioma, 14 glioma and 7 pituitary patients. Intensities were clipped at the 99.5th percentile and normalized per image. Images and reference masks were resized to 256 × 256 using bilinear and nearest-neighbor interpolation respectively. Images were stored at float16 then converted to float32 for inference/training.

The original test results were inspected during development, and validation results informed later experiments. Neither source subset is an untouched confirmatory test for the modifications.

### Models and training

The 2D U-Net has four downsampling levels, initial width 32, convolution–batch normalization–ReLU blocks and skip connections. The matched baseline uses soft Dice loss plus BCE. The experimental variant replaces BCE with normalized, per-image weighted BCE, retaining the same soft Dice loss. A morphological band derived from the training reference mask (radius 2 resized pixels) receives weight 3; all other pixels receive weight 1. No reference mask is needed at inference. This is a boundary-weighted BCE implementation, distinct from the contour-distance objective of Kervadec et al. [2].

Both methods were trained from scratch for 40 epochs with AdamW, learning rate 0.001, batch size 4, random horizontal/vertical flips, matched data split and seeds 42, 43 and 44. The highest mean validation patient Dice selected each checkpoint. Binary masks used sigmoid probabilities greater than 0.50. Experiments ran using Apple MPS. Exact package versions and hardware specifications remain to be documented.

### Exploratory analyses

Original-model patient-level Dice was associated descriptively with area fraction, a grid-edge perimeter-based irregularity measure, and local boundary intensity contrast estimated from two-pixel rings. Spearman correlations were unadjusted. CLAHE was tested with matched ten-epoch training. Tversky loss (false-positive weight 0.3, false-negative weight 0.7) was tested for 40 epochs with the same seed 42 training setup [3]. Thresholds 0.15–0.70 and equal-weight probability ensembles were explored on the validation cohort. These were not confirmatory comparisons.

### External evaluation

All 484 labeled cases from MSD Task01 BrainTumour were used for testing only [5]. The dataset contains multimodal volumes from BraTS; the remaining 266 challenge test cases do not have public reference masks. Contrast-enhanced T1 (channel 2) was selected; image/label arrays were reoriented canonically and checked for affine and shape agreement. Axial slices were normalized and resized as above. Tumor core comprised non-enhancing and enhancing tumor labels (2,3); secondary regions were enhancing tumor (3) and whole tumor (1,2,3). These targets are not identical to Cheng annotations.

The six selected checkpoints were frozen, with recorded fingerprints, and evaluated at a fixed cutoff of 0.50 without external tuning. The primary endpoint was case mean Dice over reference-core-positive slices; secondary metrics included Dice over the resized stack, recall, precision and boundary F1 at two resized pixels. Reference-negative slice predictions were analyzed separately. No clinical specificity estimate is possible from these tumor-case data.

### Statistical analysis and integrity screening

Patient scores weight individuals equally rather than weighting by number of slices. For internal comparison, we computed each patient's boundary-minus-baseline Dice averaged over three seeds and resampled patients (100,000 bootstrap draws; percentile 95% intervals). Paired Wilcoxon signed-rank tests were exploratory. For external comparison, we averaged each case's paired differences across seeds and resampled cases (10,000 draws). These intervals are conditional on the trained models; the same patients/cases recur across seeds. Three seeds are insufficient for reliable between-training-run inference.

After visual review revealed a pair of highly similar scans, we screened downsampled normalized image stacks with correlation >=0.99 or matching tumor-pixel/slice-count signatures. Candidate pairs were flagged at foreground correlation >=0.995 and core-mask Dice >=0.98. Equal weighting of connected-component clusters and a cluster-bootstrap (20,000 draws) evaluated sensitivity. This screen does not establish patient identity or exclude all duplicates or source–target overlap. Original correlation estimates slightly above 1 were flagged as a numerical limitation; the corrected float64 implementation is available but its full-dataset output has not been generated.

## Results

### Source failures

The original U-Net achieved mean slice Dice 0.7219 and patient-averaged Dice 0.7246 on the 34-patient original test split. Patient means were 0.8474 for meningioma, 0.5695 for glioma and 0.7963 for pituitary tumors. Overall Spearman correlations with patient Dice were −0.175 (area), −0.470 (shape irregularity) and +0.661 (boundary contrast). Within glioma, the contrast correlation was +0.418 on the original test split and +0.565 on validation. These associations are descriptive, not causal.

### Matched internal comparison

| Seed | Baseline Dice | Boundary Dice | Difference (pp) |
|---|---:|---:|---:|
| 42 | 0.7643 | 0.7766 | +1.23 |
| 43 | 0.7221 | 0.7641 | +4.20 |
| 44 | 0.7576 | 0.7720 | +1.45 |
| Mean | 0.7480 | 0.7709 | +2.29 |

Across three seeds, mean glioma Dice was 0.6329 versus 0.6364; meningioma 0.8676 versus 0.8967; pituitary 0.7390 versus 0.7884. Twenty-six of 35 patients improved on average. The conditional overall patient-bootstrap interval was +0.68 to +4.05 pp (Wilcoxon p=0.0021); glioma improvement was +0.36 pp (−1.73 to +1.96 pp). The cross-seed SDs were 0.0226 and 0.0063, respectively. This describes observed variability, not proof of a general stability effect.

For seed 42, boundary F1 increased from 0.6966 to 0.7152 overall. Glioma recall declined from 0.7129 to 0.6527; the missed reference-tumor fraction increased by 6.02 pp (95% CI +0.92 to +11.73). Selected visual failures showed fragmented and absent predictions.

### Additional exploratory comparisons

At ten epochs, CLAHE raised best-overall-checkpoint Dice from 0.5933 to 0.6203, but glioma Dice changed from 0.4568 to 0.4512. Tversky at its best overall 40-epoch checkpoint yielded 0.7526 overall and 0.6018 glioma Dice. Seed 42 two-model and three-model ensembles achieved 0.7820 and 0.7848 overall; their glioma Dice was 0.6572 and 0.6509. Ensembles improved precision but reduced glioma recall relative to the matched baseline. These exploratory results were not externally tested.

### Frozen external test

| Seed | Baseline core Dice | Boundary core Dice | Difference (pp) |
|---|---:|---:|---:|
| 42 | 0.1469 | 0.2006 | +5.37 |
| 43 | 0.0523 | 0.2112 | +15.89 |
| 44 | 0.2832 | 0.1665 | −11.67 |
| Mean | 0.1608 | 0.1928 | +3.20 |

All 484 labeled cases were evaluated (75,020 axial slices before model replication). The primary paired difference was +3.20 pp (95% CI +2.52 to +3.87); 287 cases improved, 179 worsened and 18 were unchanged. The enhancing-positive-slice Dice difference was +2.84 pp (472 cases); whole-tumor difference was +0.59 pp. Core volumetric Dice difference was +5.60 pp. External performance was low despite the relative benefit. Selected QC images show missed cores and false-positive predictions outside annotated cores.

### Duplicate sensitivity

Of 187 screened candidate pairs, 20 were flagged as highly similar. Their resized core-mask Dice ranged from approximately 0.99977 to 1.0. Forty cases formed 20 pairs, leaving 464 heuristic clusters. Equal cluster weighting gave mean core Dice 0.1576 versus 0.1907, difference +3.31 pp (95% CI +2.64 to +4.00). The direction and approximate size of the main comparison were insensitive to this grouping.

## Discussion

The central observation is a divergence between aggregate internal improvement and limited glioma-specific benefit. Boundary weighting changed the loss without changing architecture. Its observed internal gains were strongest for pituitary and meningioma cases, whereas selected glioma predictions missed more tissue. Overall Dice alone therefore provides an incomplete description of segmentation error.

The external experiment showed a pronounced absolute performance deficit and seed-dependent relative effects. Possible explanations include skull stripping, acquisition, anatomy coverage, source slice selection, orientation, intensity distributions and differing reference standards. The study was not designed to isolate these causes. A tumor-positive-slice model is also not equivalent to a volumetric detector. Because source and target reference definitions differ, absolute scores cannot be interpreted as a controlled estimate of dataset shift alone.

The duplicate screen illustrates why case provenance matters in evaluation; the main difference survived a heuristic grouping analysis. It does not establish new patient identities or claim discovery of a previously unknown dataset defect. Further independent datasets with compatible annotation definitions, robust preprocessing and comparison to a strong modern benchmark would be necessary to strengthen conclusions.

### Limitations

The study uses a small and repeatedly inspected source validation group, one source split, three training seeds, simple 2D architecture and one external glioma dataset. Exploratory tests and intervals do not correct for all analytical selection or account for retraining uncertainty. External absolute performance is poor; annotation mismatch and unresolved provenance limit interpretation. Duplicate screening is heuristic and retrospective. The corrected correlation script has not been rerun. No prospective clinical evaluation, inter-reader analysis or clinical utility assessment was performed. No claim of clinical readiness or methodological novelty is made.

## Conclusion

Boundary-weighted BCE improved aggregate internal segmentation in three observed runs but offered limited glioma benefit and did not resolve poor cross-dataset performance. Tumor-specific error analysis, independent case evaluation and transparent sensitivity analyses provide a more informative assessment than aggregate Dice alone.

## Data and code availability

Public source datasets: Cheng Figshare and MSD. The repository contains original and experimental scripts, aggregated outputs and reproduction instructions. Raw images, per-patient records and checkpoints are not redistributed. The original study environment and remaining provenance details should be verified before submission.

## References

1. Ronneberger O, Fischer P, Brox T. U-Net: Convolutional Networks for Biomedical Image Segmentation. 2015. https://arxiv.org/abs/1505.04597
2. Kervadec H, et al. Boundary loss for highly unbalanced segmentation. PMLR 102:285–296, 2019. https://proceedings.mlr.press/v102/kervadec19a.html
3. Salehi SSM, Erdogmus D, Gholipour A. Tversky loss function for image segmentation using 3D fully convolutional deep networks. 2017. https://arxiv.org/abs/1706.05721
4. Cheng J. Brain tumor dataset. Figshare. https://doi.org/10.6084/m9.figshare.1512427
5. Antonelli M, et al. The Medical Segmentation Decathlon. Nature Communications, 2022. https://doi.org/10.1038/s41467-022-30695-9
6. Tejani AS, et al. Checklist for Artificial Intelligence in Medical Imaging (CLAIM): 2024 Update. Radiology: Artificial Intelligence, 2024. https://doi.org/10.1148/ryai.240300

**Editorial note:** This is a first draft based on the recorded experiments and verified foundational references, not a comprehensive literature review. Check novelty, reporting checklist, all metric definitions, exact environment and authorship before submission.
