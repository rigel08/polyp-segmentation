# PolypShift: how far does a polyp segmenter travel?

[![tests](https://github.com/rigel08/polyp-segmentation/actions/workflows/tests.yml/badge.svg)](https://github.com/rigel08/polyp-segmentation/actions/workflows/tests.yml)

**[▶ Try it live](https://rigel08.github.io/portfolio-site/demos/polyp/)**: the U-Net runs in your browser, so no image is uploaded.

**A U-Net that scores 0.89 Dice on its home dataset and 0.65 on a dataset it never saw.**

PolypShift marks which pixels of a colonoscopy image belong to a polyp, then tests the finished model,
unchanged, on images from other sources. Built with PyTorch: a U-Net written from scratch, an
ImageNet-pretrained ResNet34 U-Net, bootstrap confidence intervals, failure analysis, ONNX export and
a Gradio demo.

![Dice on the home test set and on four outside sets, and by polyp size](results/figures/external_validation.png)

![Demo: pick an example colonoscopy image and segment the polyp](assets/demo.gif)

## Results

| Images (shipped model, no retraining) | n | Dice (95% CI) | IoU |
|---|---:|---|---:|
| Kvasir-SEG held-out test (same source as training) | 100 | **0.894** (0.862 to 0.920) | 0.832 |
| ETIS-Larib (other source) | 196 | **0.649** (0.598 to 0.699) | 0.574 |
| CVC-ColonDB (other source) | 380 | **0.754** (0.726 to 0.781) | 0.665 |
| CVC-ClinicDB, 62-image subset (other source) | 62 | **0.806** (0.740 to 0.865) | 0.732 |

- **Small polyps drive much of the ETIS drop** (0.588 for polyps up to 7.1% of the image, 0.871 for
  that size at home). Size is not the whole story: CVC-ColonDB does worst on large ones.
- **Pretraining helped:** +0.069 Dice over the same network with random weights (paired 95% CI 0.031
  to 0.110).
- **Two attempted fixes, stronger augmentation and colour transfer, gave no clear gain.**

One training seed per model; every image contains a polyp; outside images are video frames, so the
intervals are narrower than the real uncertainty. **Research project, not a medical device.**

## Demo

![The web demo outlining a polyp in an openly licensed example photo](docs/demo.png)

```bash
./demo.sh
```

Upload a colonoscopy frame or pick an example and see the predicted mask. The script installs the
pinned packages on first use (Python 3.11). Trained weights are not stored in git, so a fresh clone
needs to [train the model first](docs/DETAILS.md#reproducing-the-results). `space/` holds a CPU
version for Hugging Face Spaces. Example photo: Stephen Holland, M.D.,
[CC BY 2.5](https://creativecommons.org/licenses/by/2.5/) ([credits](space/examples/ATTRIBUTION.md)).

## Read more

| | |
|---|---|
| [Full write-up](docs/DETAILS.md) | data, method, all results, failure analysis, how to reproduce |
| [Model card](MODEL_CARD.md) | intended use, metrics, limitations |
| [Decisions](docs/DECISIONS.md) | the main choices and why |

```
src/      data, models, training, evaluation, external validation, export
tests/    checks for metrics, shapes, the split and demo parity
results/  saved metrics and figures from the real runs
space/    Hugging Face Spaces version of the demo
```

Data: [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) (research and education use) and the test
sets released with [PraNet](https://github.com/DengPingFan/PraNet). Datasets are not included in full;
some result figures show sample images. Full citations are in the write-up.
