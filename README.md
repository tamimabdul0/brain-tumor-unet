## Results

Evaluated on 520 slices from 34 held-out patients (patients never seen in training).

| Method | Mean Dice |
|--------|-----------|
| Otsu threshold baseline (no learning) | 0.075 |
| **U-Net** | **0.722** |

The median Dice is 0.831, and 16.7% of slices score below 0.5. Most slices are segmented well, and a minority of failures lowers the average.

### By tumor type

| Tumor type | Test slices | Dice |
|------------|-------------|------|
| Meningioma | 109 | 0.878 |
| Pituitary | 156 | 0.798 |
| Glioma | 255 | 0.608 |

Glioma was the hardest type. I haven't tested why. One possibility is that gliomas have less sharply defined boundaries.

### Tumor size

Tumor size had little effect: Dice was 0.728 on the smaller half of tumors and 0.715 on the larger half.

### Limitations
- One dataset, 2D slices, one training run, 34 test patients, so small differences between groups are not conclusive.
- Scores are per slice, not per patient.
- Not validated clinically. This is a learning project, not a medical device.
