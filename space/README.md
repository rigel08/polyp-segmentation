---
title: Polyp Segmentation Demo
emoji: 🔬
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.32.0
python_version: "3.11"
app_file: app.py
pinned: false
license: other
license_name: research-and-education-only
license_link: https://datasets.simula.no/kvasir-seg/
short_description: Research demo that outlines polyps in colonoscopy images
---

# Polyp segmentation demo

Outlines polyp tissue in a colonoscopy image with a U-Net (ImageNet-pretrained ResNet34 encoder)
trained on Kvasir-SEG, running on CPU with ONNX Runtime.

> **Not a medical device.** A research and learning project. Do not use it for any medical decision,
> and do not upload images that could identify a patient. Images you upload are processed on the
> server that hosts this Space.

## Results

| Images from | Images | Mean Dice (95% CI) |
|---|---:|---|
| Kvasir-SEG held-out test (same source as training) | 100 | 0.894 (0.862 to 0.920) |
| ETIS-Larib (other source) | 196 | 0.649 (0.598 to 0.699) |
| CVC-ColonDB (other source) | 380 | 0.754 (0.726 to 0.781) |

Performance drops clearly on images from elsewhere. One training run; every image tested contains a
polyp, so the false-alarm rate on normal colon is unknown. Uploads larger than 1600 pixels are shrunk
first. Speed on Hugging Face hardware has not been measured.

## Terms and credits

- **Non-commercial research and education only**, following the terms of the training data.
- Training data: Jha, Smedsrud, Riegler, Halvorsen, de Lange, Johansen D., Johansen H.D.,
  *Kvasir-SEG: A segmented polyp dataset*, MMM 2020. No dataset images are included here.
- Encoder weights: ResNet34 pretrained on ImageNet. Architecture from
  [segmentation-models-pytorch](https://github.com/qubvel-org/segmentation_models.pytorch).
- Example photos have their own licences: see `examples/ATTRIBUTION.md`.
