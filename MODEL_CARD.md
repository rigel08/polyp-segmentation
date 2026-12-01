# Model card: PolypShift (ResNet34 U-Net)

## Model

- U-Net decoder on an ImageNet-pretrained ResNet34 encoder, 24.4 M parameters, one output per pixel.
- Input resized to 256 × 256; average over four flips; threshold 0.40, chosen on validation.
- Trained 30 epochs, Dice + binary cross-entropy, AdamW, seed 42. Best epoch and model chosen on
  validation. Built with PyTorch and segmentation-models-pytorch.

## Intended use

Learning, research discussion and a portfolio demonstration: outlining polyps in still colonoscopy
images that are already known to contain one.

**Out of scope:** any clinical or patient-care use, screening or ruling out polyps, video guidance
during a procedure, measuring physical size, and commercial use.

## Data

- Training 800, validation 100, test 100 images from Kvasir-SEG (Norway), research and education use.
  Visually repeated views are kept in one split; there are no patient IDs.
- Outside tests, never used for training or choices: ETIS-Larib, CVC-ColonDB, a 62-image
  CVC-ClinicDB subset and CVC-300 (all inside ColonDB), from the PraNet authors' re-release.
- Patient age, sex and ethnicity are not available, so performance across groups is unknown.

## Metrics

Mean of per-image Dice and IoU at original resolution; pixel precision and recall pooled over pixels;
95% bootstrap intervals over images.

| Images | n | Dice (95% CI) | IoU | Pixel precision | Pixel recall | Dice < 0.5 |
|---|---:|---|---:|---:|---:|---:|
| Kvasir test | 100 | 0.894 (0.862–0.920) | 0.832 | 0.927 | 0.894 | 3 |
| ETIS-Larib | 196 | 0.649 (0.598–0.699) | 0.574 | 0.681 | 0.867 | 53 |
| CVC-ColonDB | 380 | 0.754 (0.726–0.781) | 0.665 | 0.821 | 0.635 | 55 |
| CVC-ClinicDB (62) | 62 | 0.806 (0.740–0.865) | 0.732 | 0.874 | 0.764 | 7 |
| CVC-300 (subset of ColonDB) | 60 | 0.872 (0.827–0.910) | 0.800 | 0.842 | 0.950 | 4 |

## Limitations

- Much weaker outside its training source; the cause is not established.
- Small polyps (ETIS) and large ones (ColonDB) are weak spots in different datasets.
- Never evaluated on images without a polyp, so false alarms are unmeasured.
- Still images only; one training seed; possible patient overlap between splits.
- Probabilities are not calibrated. No clinician review, clinical validation or regulatory approval.

## Not for clinical use

Do not use this model to diagnose, screen, guide a procedure or make any decision about a person.
