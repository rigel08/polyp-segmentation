# PolypShift: how far does a polyp segmenter travel?

**A U-Net that scores 0.89 Dice on its home dataset and 0.65 on a dataset it never saw.**

PolypShift marks which pixels of a colonoscopy image belong to a polyp, then tests the finished model,
unchanged, on images from other sources. It compares a small U-Net written from scratch with an
ImageNet-pretrained ResNet34 U-Net, reports 95% confidence intervals and studies the failures.

> **Not a medical device.** This is a research and learning project. Do not use it for any
> medical decision.

![Dice on the home test set and on four outside sets, and by polyp size](results/figures/external_validation.png)

| Shipped model, no retraining | Images | Dice (95% CI) | IoU |
|---|---:|---|---:|
| Kvasir-SEG held-out test (same source as training) | 100 | **0.894** (0.862 to 0.920) | 0.832 |
| ETIS-Larib (other source) | 196 | **0.649** (0.598 to 0.699) | 0.574 |
| CVC-ColonDB (other source) | 380 | **0.754** (0.726 to 0.781) | 0.665 |
| CVC-ClinicDB, 62-image subset | 62 | **0.806** (0.740 to 0.865) | 0.732 |

**The finding:** the drop on ETIS is concentrated in small polyps (up to 7.1% of the image: 0.588,
against 0.871 for that size at home), but size is not the whole story, since CVC-ColonDB does worst on
large ones. Two quick fixes gave no clear gain. One training seed; details in
[External validation](#external-validation).

[Model card](MODEL_CARD.md) · [Decisions](DECISIONS.md) ·
[Guided walkthrough](LEARN.md) · [Interview questions](INTERVIEW.md)

## Demo

![The web demo outlining a polyp in an openly licensed example photo](docs/demo.png)

```bash
./demo.sh
```

Opens a local Gradio app: upload a colonoscopy frame or pick an example, and see the predicted mask.
It needs the trained model in `checkpoints/`, which is not stored in git (see [How to run](#how-to-run));
the script installs the pinned packages on first use. Example photo: Stephen Holland, M.D.,
[CC BY 2.5](https://creativecommons.org/licenses/by/2.5/) ([credits](space/examples/ATTRIBUTION.md)).

## The problem

Most colorectal cancers start as polyps, and removing polyps during colonoscopy helps prevent
cancer. Polyps can be missed, especially small or flat ones. Software that outlines suspicious
tissue could act as a second pair of eyes and help describe a polyp's extent.

**Segmentation** (a label per pixel) gives an outline and relative size, not just "polyp present".
This project does not test detection in video, use by clinicians, or any effect on patients.

## Data

[Kvasir-SEG](https://datasets.simula.no/kvasir-seg/): 1,000 colonoscopy images that each contain at
least one polyp, with pixel masks. Research and educational use only; commercial use needs written
permission. The images are not included in this repository.

| Split | Images | Median polyp area | Images with 2+ polyps |
|---|---:|---:|---:|
| Train | 800 | 11.4% | 34 |
| Validation | 100 | 12.8% | 5 |
| Test | 100 | 10.5% | 9 |

- Image sizes vary from 332 to 1920 pixels wide and 352 to 1072 high.
- Polyp area ranges from 0.5% to 81% of the image.
- **Repeat views.** The dataset has no patient IDs, and some images show the same polyp moments
  apart. `src/duplicates.py` matches image features (ORB + RANSAC) and keeps linked images in one
  split: 41 pairs, forming 27 groups with 65 images. Weak links also chain a few unrelated images
  together (the two largest groups, 8 and 6 images, mix scenes). That is the cheap kind of mistake.
- The split is seeded and saved in `splits/split.json`.

![Images and masks](results/figures/data_check.png)

## Method

| Choice | What and why |
|---|---|
| Small U-Net | Written in `src/models.py`: four levels, 32 base channels, skip connections. 7.8 M parameters. |
| Pretrained U-Net | ResNet34 encoder with ImageNet weights, U-Net decoder ([segmentation-models-pytorch](https://github.com/qubvel-org/segmentation_models.pytorch)). 24.4 M parameters. |
| Control | The same ResNet34 U-Net with random weights, to separate "bigger network" from "pretraining". |
| Input | 256 × 256, ImageNet normalisation. Small enough to train in under 30 minutes on an 8 GB laptop; the cost is lost detail on tiny polyps. |
| Augmentation | Flips, 90° rotations, scale/shift/rotate (image and mask together); colour jitter, blur, noise (image only). |
| Loss | Binary cross-entropy + soft Dice. BCE alone is dominated by background when the polyp is small. |
| Training | AdamW, lr 3e-4, weight decay 1e-4, cosine schedule, batch 8, 30 epochs, seed 42; identical for all three. Best epoch by validation Dice. |
| Threshold | Chosen per model on **validation** (best mean Dice over 0.05 to 0.95). |
| Scoring | At each image's **original resolution**. Mean of per-image Dice and IoU; pixel precision and recall pooled over all pixels. |
| Uncertainty | 95% percentile bootstrap over test images (10,000 resamples); paired bootstrap for differences. |
| Model choice | The headline model is the one with the highest **validation** Dice. The test set chooses nothing. |

## Results

| Model | Threshold (val) | Val Dice | Test Dice (95% CI) | Test IoU (95% CI) | Pixel precision | Pixel recall | Dice < 0.5 |
|---|---:|---:|---|---|---:|---:|---:|
| Small U-Net (from scratch) | 0.35 | 0.808 | 0.776 (0.730 to 0.818) | 0.679 (0.630 to 0.726) | 0.834 | 0.805 | 12 / 100 |
| Small U-Net (from scratch) + TTA | 0.50 | 0.827 | 0.788 (0.741 to 0.831) | 0.696 (0.647 to 0.743) | 0.874 | 0.779 | 11 / 100 |
| ResNet34 U-Net (ImageNet) | 0.40 | 0.908 | 0.872 (0.834 to 0.906) | 0.807 (0.764 to 0.846) | 0.899 | 0.846 | 6 / 100 |
| ResNet34 U-Net (ImageNet) + TTA | 0.40 | 0.911 | 0.894 (0.862 to 0.920) | 0.832 (0.794 to 0.864) | 0.927 | 0.894 | 3 / 100 |
| ResNet34 U-Net (random init) | 0.45 | 0.868 | 0.804 (0.756 to 0.848) | 0.722 (0.670 to 0.771) | 0.794 | 0.854 | 9 / 100 |
| ResNet34 U-Net (random init) + TTA | 0.50 | 0.872 | 0.806 (0.758 to 0.850) | 0.726 (0.674 to 0.775) | 0.794 | 0.843 | 11 / 100 |

"+ TTA" averages the predictions for the image and its three flipped versions. The shipped model is
**ResNet34 U-Net (ImageNet) + TTA** (validation Dice 0.911, against 0.908 without TTA: a very small
margin). On test it has Dice of at least 0.9 on 73 of 100 images, median 0.944, and misses one polyp
completely. Its predicted polyp area is off by 0.66 percentage points of the image at the median
(2.17 on average).

**Paired differences in test Dice** (same images, so more sensitive than comparing two intervals):

| Comparison | Difference | 95% CI | Reading |
|---|---:|---|---|
| ImageNet ResNet34 − small U-Net | +0.097 | +0.054 to +0.141 | clear gain |
| ImageNet ResNet34 − same network, random start | +0.069 | +0.031 to +0.110 | pretraining helps |
| Random-start ResNet34 − small U-Net | +0.028 | −0.002 to +0.059 | size alone: not established |
| TTA − no TTA (ImageNet ResNet34) | +0.022 | +0.003 to +0.045 | small gain |
| TTA − no TTA (small U-Net) | +0.012 | −0.001 to +0.025 | not established |

Five comparisons on 100 images from **one training run each**: treat the smaller ones with caution.
The small U-Net reached its best epoch at 28 of 30 with its curve nearly flat; longer training was
not tried. Training took 27.8 min (small U-Net), 17.6 min (pretrained) and 17.7 min (random start).

![Training curves](results/figures/training_curves.png)

The averages hide a long tail: most images score high and a few fail badly.

![Dice distribution](results/figures/dice_distribution.png)

![Threshold sweep](results/figures/threshold_sweep.png)

## Failure analysis

Done on the shipped model after every choice was fixed.

![Worst test cases](results/figures/worst_cases.png)

| Test subgroup | Images | Mean Dice (95% CI) |
|---|---:|---|
| Small polyps (0.7% to 7.1% of image) | 34 | 0.871 (0.800 to 0.926) |
| Medium (7.1% to 17.0%) | 33 | 0.916 (0.884 to 0.943) |
| Large (17.5% to 61%) | 33 | 0.895 (0.841 to 0.938) |
| One polyp | 91 | 0.901 (0.870 to 0.927) |
| Two or more | 9 | 0.824 (0.692 to 0.932) |
| Cut off by the frame | 8 | 0.873 (0.727 to 0.958) |

- **No subgroup difference is established**: the intervals overlap widely and some groups are tiny.
- Leads worth testing on more data: recall is lower with several polyps (0.80 vs 0.92) and on large
  polyps (0.86); precision is lower on small ones (0.84).
- A glare measure showed no link with Dice (rank correlation 0.01). Colour contrast with the
  surrounding tissue showed a weak one (0.20). Both are rough proxies, and "flat polyp" cannot be
  measured from a 2D mask.

What the six worst images show (my reading, not a clinician's):

1. A tiny, dim region at the far edge is missed entirely (Dice 0.00).
2. On a broad raised fold, only two bumps are marked, not the whole annotated area.
3. With two lesions, the rounded one is found and the broad one is mostly missed.
4. The annotated polyp is found, plus a second bump that has no annotation.
5. In inflamed, bubbly tissue the prediction spreads far beyond the mask.
6. With several polyps, the lower, less raised ones are largely missed.

![Dice against polyp size](results/figures/dice_vs_size.png)
![Best test cases](results/figures/best_cases.png)

## Speed (ONNX export)

Apple M2 **CPU**, one image at a time, median of 100 images, without test-time augmentation.

| Model | ONNX size | Model only | Resize + model + mask | Largest probability difference from PyTorch |
|---|---:|---:|---:|---:|
| Small U-Net | 31 MB | 100 ms | 111 ms | 0.000002 |
| ResNet34 U-Net | 98 MB | 76 ms | 80 ms | 0.000009 |

The smaller network is slower: parameter count is not compute, and the small U-Net runs
convolutions on full-resolution feature maps. About 80 ms per image is roughly 12 images per second,
short of 25 fps video on this CPU. The shipped TTA setting runs the network four times per image;
it was not timed. PyTorch's own CPU times were 117 ms and 73 ms.

## External validation

The finished models, with their weights and Kvasir-validation thresholds unchanged, scored on polyp
images from other sources. Nothing was trained or chosen on these images.

**Data.** The test folder released by the authors of
[PraNet](https://github.com/DengPingFan/PraNet) (`TestDataset.zip`, 327 MB, research and education
use). It is a re-release, not the original hosts' download: the official CVC-ClinicDB page showed no
download link to a signed-out visitor and the CVC-ColonDB server timed out (30 November 2026).

| Set | Images | Size in pixels | Median polyp area | Note |
|---|---:|---|---:|---|
| ETIS-Larib (French) | 196 | 1225 × 966 | 2.0% | **main external test**: furthest from the training data |
| CVC-ColonDB (Spanish) | 380 | 574 × 500 | 3.6% | |
| CVC-ClinicDB (Barcelona) | 62 | 384 × 288 | 5.7% | only the 62 of its 612 images that PraNet uses for testing |
| CVC-300 | 60 | 574 × 500 | 2.8% | all 60 are pixel-identical to images in CVC-ColonDB, so **not separate evidence** |

Kvasir test polyps have a median area of 10.5%. The package's own Kvasir folder was not used,
because it may overlap our training images. A thumbnail comparison found no near-identical images
between Kvasir-SEG and the external sets.

The figure for this section is at the top of this page.

**Shipped model** (ResNet34 U-Net, ImageNet, TTA, threshold 0.40):

| Images from | Dice (95% CI) | IoU (95% CI) | Change in Dice from Kvasir (95% CI) | Pixel recall | Pixel precision | Dice < 0.5 | No overlap |
|---|---|---|---|---:|---:|---:|---:|
| Kvasir test | 0.894 (0.862 to 0.920) | 0.832 (0.794 to 0.864) | reference | 0.894 | 0.927 | 3 / 100 | 1 |
| ETIS-Larib | 0.649 (0.598 to 0.699) | 0.574 (0.525 to 0.623) | −0.245 (−0.303 to −0.186) | 0.867 | 0.681 | 53 / 196 | 31 |
| CVC-ColonDB | 0.754 (0.726 to 0.781) | 0.665 (0.637 to 0.692) | −0.140 (−0.179 to −0.099) | 0.635 | 0.821 | 55 / 380 | 23 |
| CVC-ClinicDB (62) | 0.806 (0.740 to 0.865) | 0.732 (0.663 to 0.795) | −0.088 (−0.161 to −0.021) | 0.764 | 0.874 | 7 / 62 | 2 |
| CVC-300 (part of ColonDB) | 0.872 (0.827 to 0.910) | 0.800 (0.751 to 0.843) | −0.022 (−0.075 to +0.027) | 0.950 | 0.842 | 4 / 60 | 1 |

CVC-ColonDB without the 60 CVC-300 images (320 images): Dice 0.732.

**All three models** (with TTA, mean Dice):

| Images from | Small U-Net | ResNet34, random start | ResNet34, ImageNet |
|---|---:|---:|---:|
| Kvasir test | 0.788 | 0.806 | 0.894 |
| ETIS-Larib | 0.394 | 0.497 | 0.649 |
| CVC-ColonDB | 0.514 | 0.645 | 0.754 |
| CVC-ClinicDB (62) | 0.623 | 0.703 | 0.806 |
| CVC-300 | 0.634 | 0.770 | 0.872 |

The ranking is the same everywhere, and the pretrained model's lead is larger outside Kvasir than
inside it. Every setting, with and without TTA, is in `results/external/comparison.md`.

### Dice by polyp size

Size bins are fixed from the thirds of the Kvasir test set, so the same bin means the same thing
everywhere (shipped model; number of images in brackets).

| Images from | Small (≤ 7.1% of image) | Medium (7.1% to 17.0%) | Large (> 17.0%) |
|---|---|---|---|
| Kvasir test | 0.871 (34) | 0.916 (33) | 0.895 (33) |
| ETIS-Larib | 0.588 (157) | 0.906 (28) | 0.871 (11) |
| CVC-ColonDB | 0.777 (269) | 0.801 (70) | 0.526 (41) |
| CVC-ClinicDB (62) | 0.795 (39) | 0.890 (14) | 0.727 (9) |

- **ETIS:** the loss is concentrated in small polyps, which are 80% of the set. Giving ETIS the
  Kvasir size mix would raise its mean from 0.649 to 0.786, still below 0.894. This is arithmetic on
  the table, not proof that size is the cause: within the small bin ETIS polyps are much smaller
  (median 1.5% of the image) than Kvasir's (4.2%), and camera and hospital differ too.
- **CVC-ColonDB behaves differently:** large polyps do worst, and size mix does not explain its drop
  (re-weighted: 0.702, lower than 0.754).

### Failure analysis on the new images

- **ETIS fails mostly by marking the wrong or extra tissue** (precision 0.681, recall 0.867).
  **ColonDB fails mostly by missing polyp pixels** (recall 0.635, precision 0.821).
- 31 of the 196 ETIS images have no overlap with the expert mask. On 18 ETIS images the model marked
  nothing at all.
- Within ETIS, low colour contrast goes with low Dice: 0.457 in the lowest third against 0.858 in the
  highest (rank correlation 0.52). The link is weak in the other sets (0.09 to 0.29), and contrast is
  tangled with size, so treat it as a lead.
- In ColonDB, polyps cut off by the frame score 0.654 (87 images) against 0.784 (293).
- Looking at the worst ETIS cases (my reading, not a clinician's): tiny polyps far down the lumen are
  missed, and a smooth fold or bump nearby is sometimes marked instead. Many of the failures are
  consecutive frames of the same few polyps.

**Reading these intervals.** The external frames come from a limited number of videos, so they are
not independent and the real uncertainty is wider than shown. The sets also differ from Kvasir in
several ways at once (camera, resolution, preparation, how masks were drawn, polyp mix); this test
shows *that* performance drops, not *why*.

### Exploratory fixes

Two common remedies, each tried once **after** the external results above had been seen. Settings
were fixed in advance of scoring them, thresholds again come from Kvasir validation, and the shipped
model is unchanged.

1. **Stronger augmentation** (retrained ResNet34 U-Net): wider colour changes, gamma and resolution
   changes. Same seed, epochs and data; training took 44.0 min on a busy machine, over the 30-minute
   target.
2. **Colour transfer** (no retraining): before prediction, shift each image's CIELAB colour
   statistics to the Kvasir training average.

Mean Dice with TTA; the change is a paired bootstrap against the shipped model on the same images.

| Images from | Shipped | Strong augmentation | Change (95% CI) | Colour transfer | Change (95% CI) |
|---|---:|---:|---|---:|---|
| Kvasir test | 0.894 | 0.899 | +0.005 (−0.005 to +0.016) | 0.893 | not compared |
| ETIS-Larib | 0.649 | 0.669 | +0.020 (−0.006 to +0.046) | 0.641 | −0.008 (−0.026 to +0.011) |
| CVC-ColonDB | 0.754 | 0.765 | +0.010 (−0.004 to +0.025) | 0.758 | +0.004 (−0.009 to +0.018) |
| CVC-ClinicDB (62) | 0.806 | 0.795 | −0.011 (−0.036 to +0.005) | 0.793 | −0.013 (−0.041 to +0.007) |
| CVC-300 | 0.872 | 0.872 | +0.000 (−0.021 to +0.026) | 0.867 | −0.005 (−0.027 to +0.022) |

**Neither fix gave a clear gain: every interval includes zero.** The gap to Kvasir stays large. That
suggests colour and lighting are not the main cause here, though one run of each cannot settle it.

## Limitations

- **Possible leakage.** No patient IDs exist. Grouping repeat views reduces the risk but cannot catch
  different views or different polyps of the same patient.
- **One training source.** Kvasir-SEG comes from one hospital trust in Norway. On other sources the
  Dice fell to between 0.649 and 0.806 on the distinct sets (see above).
- **Every image has a polyp.** The false-alarm rate on normal colon images is unknown.
- **Still images, not video**, and probably clearer than typical procedure frames.
- **Black boxes.** The dataset blanks an on-screen overlay in many images, and some expert masks stop
  at the box. A model could use such artefacts.
- **Small test set, single seed.** The intervals cover which images were tested, not training
  randomness.
- **Masks are one annotation** per image; polyp edges are partly a judgement call.
- Not calibrated, not clinically validated, not reviewed by a clinician.

## Next steps

Train on more than one source and hold one out; try a larger input size, aimed at small polyps
(choose it on validation, and note that these external sets have now been looked at); add normal
images and count false alarms; repeat over several seeds; test on video.

## How to run

Python 3.11. Tested on an Apple M2 (MPS); falls back to CPU.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the dataset (46 MB; read its terms first) and unpack it to `data/raw/Kvasir-SEG`:

```bash
mkdir -p data/raw && curl -L -o data/raw/kvasir-seg.zip https://datasets.simula.no/downloads/kvasir-seg.zip && unzip -q data/raw/kvasir-seg.zip -d data/raw
```

```bash
python -m src.check_data
./run_training.sh
for m in scratch resnet34 resnet34_noimagenet; do python -m src.evaluate --run-name $m; python -m src.evaluate --run-name $m --tta; done
python -m src.compare
python -m src.failure
python -m src.export_onnx
python app.py
```

External validation needs `TestDataset.zip` from the PraNet page (327 MB; read the terms first),
unpacked so that `data/external/TestDataset/ETIS-LaribPolypDB/images/` exists. Then:

```bash
python -m src.external
python -m src.external_plots
./run_exploratory.sh
```

## Hugging Face Spaces demo

`space/` holds a CPU-only version of the app that runs the ONNX model without PyTorch.
`python -m src.build_space` copies the model into it; `space/DEPLOY.md` explains the upload, which
you do yourself. A test checks that it gives the same masks as the project code. It was run only on
this Mac, not on Hugging Face. Its three example photos are openly licensed Wikimedia Commons images
(credits in `space/examples/ATTRIBUTION.md`) with no expert masks.

The saved split is used as it is (`python -m src.data --force` rebuilds it). The first pretrained run
downloads ResNet34 weights (87 MB). Seeds are fixed, but GPU arithmetic means reruns can differ
slightly.

## Project structure

```
src/          data, split, models, loss, training, evaluation, failure analysis, ONNX export
app.py        Gradio demo
space/        Hugging Face Spaces version of the demo (CPU, ONNX)
notebooks/    end-to-end walkthrough
exercises/    small experiments used in LEARN.md
tests/        checks for metrics, shapes, flips and the split
results/      metrics and figures from the real runs
LEARN.md      guided explanation of every file and choice
INTERVIEW.md  ten likely questions with answers
MODEL_CARD.md intended use, data, metrics, limitations
DECISIONS.md  choices made and why
demo.sh       one-command local demo
```

## References

- Jha, Smedsrud, Riegler, Halvorsen, de Lange, Johansen D., Johansen H.D. (2020).
  *Kvasir-SEG: A segmented polyp dataset.* MMM 2020, pp. 451–462.
- Ronneberger, Fischer, Brox (2015). *U-Net: Convolutional networks for biomedical image
  segmentation.* MICCAI.
- Fan, Ji, Zhou, Chen, Fu, Shen, Shao (2020). *PraNet: Parallel reverse attention network for polyp
  segmentation.* MICCAI. (Source of the external test folder.)
- Bernal et al. (2015). *WM-DOVA maps for accurate polyp highlighting in colonoscopy.* Computerized
  Medical Imaging and Graphics. (CVC-ClinicDB)
- Bernal, Sánchez, Vilariño (2012). *Towards automatic polyp detection with a polyp appearance
  model.* Pattern Recognition. (CVC-ColonDB)
- Silva, Histace, Romain, Dray, Granado (2014). *Toward embedded detection of polyps in WCE images
  for early diagnosis of colorectal cancer.* IJCARS. (ETIS-Larib)
- Vázquez et al. (2017). *A benchmark for endoluminal scene segmentation of colonoscopy images.*
  Journal of Healthcare Engineering. (CVC-300)
- He, Zhang, Ren, Sun (2016). *Deep residual learning for image recognition.* CVPR.
