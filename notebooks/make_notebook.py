import nbformat as nbf, sys
nb = nbf.v4.new_notebook()
cells = []
def md(s): cells.append(nbf.v4.new_markdown_cell(s.strip()))
def code(s): cells.append(nbf.v4.new_code_cell(s.strip()))

md('''
# Polyp segmentation with U-Net: walkthrough

This notebook follows the project from raw images to an exported model. It **loads** the trained checkpoints and saved results instead of retraining (training takes tens of minutes; the commands are in the README).

Run these once before the notebook: `python -m src.data`, both `python -m src.train ...` runs, `python -m src.evaluate ...`, `python -m src.compare`, `python -m src.failure`, `python -m src.export_onnx`.

> Research and learning project. Not a medical device.
''')
code('''
import os, sys, json
from pathlib import Path
ROOT = Path.cwd() if (Path.cwd() / "src").exists() else Path.cwd().parent
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)

from src import config, metrics
from src.data import PolypDataset, load_image, load_mask, load_split, resize_image, resize_mask, train_augmentations
import numpy as np, pandas as pd, torch
import matplotlib.pyplot as plt
from IPython.display import Image, Markdown, display
from src.plots import overlay, square
%matplotlib inline
config.set_seed()
device = config.get_device()
print("device:", device, "| torch", torch.__version__)
''')
md('''
## 1. The task

Classification gives one label per image. **Segmentation** gives one label per pixel: is this pixel part of a polyp? That yields location, outline and size.

Kvasir-SEG: 1,000 colonoscopy images, each with a mask drawn and checked by medical experts.
''')
code('''
split = load_split()
print({name: len(split[name]) for name in ("train", "val", "test")})
image_id = split["train"][0]
image, mask = load_image(image_id), load_mask(image_id)
print("image", image.shape, image.dtype, "| mask", mask.shape, np.unique(mask), f"| polyp = {100*mask.mean():.1f}% of pixels")
fig, ax = plt.subplots(1, 3, figsize=(12, 4))
for a, (title, picture) in zip(ax, [("image", image), ("mask", mask * 255), ("overlay", overlay(image, truth=mask))]):
    a.imshow(picture, cmap="gray"); a.set_title(title); a.axis("off")
plt.show()
''')
md('''
The mask files are JPEGs, which are lossy, so we threshold at 127 to get a clean 0/1 mask (`load_mask`).

## 2. Data checks and leakage

Kvasir-SEG has **no patient IDs**. Some images are near-copies (the same polyp seconds apart). If one copy lands in training and another in test, the test score rewards memory. `src/duplicates.py` finds repeat views with ORB feature matching and `make_split` keeps each group in one split.
''')
code('''
summary = json.loads((config.RESULTS_DIR / "data_summary.json").read_text())
display(pd.DataFrame({k: summary[k] for k in ("train", "val", "test")}))
print("repeat-view groups:", summary["near_duplicate_groups"], "| images in them:", summary["images_in_near_duplicate_groups"])
display(Image("results/figures/duplicate_groups.png", width=700))
''')
md('''
## 3. Preprocessing and augmentation

Every image is resized to 256 x 256 and normalised with ImageNet statistics. Training images are also randomly flipped, rotated, scaled and colour-shifted. **The same geometric change is applied to the mask**, otherwise the labels would point at the wrong pixels.
''')
code('''
display(Image("results/figures/augmentation_check.png", width=900))
x, y = PolypDataset(split["train"][:1], augment=train_augmentations())[0]
print("model input", tuple(x.shape), f"range {x.min():.2f} to {x.max():.2f}", "| target", tuple(y.shape), y.unique().tolist())
''')
md('''
## 4. The two models

`src/models.py` has a U-Net written from scratch. The hooks below print the shape after every block: resolution halves going down, doubles going up, and skip connections join matching sizes.
''')
code('''
from src.models import UNet, build_model, count_parameters
unet = UNet().eval()
for name, block in unet.named_children():
    if name != "pool":
        block.register_forward_hook(lambda m, i, o, name=name: print(f"{name:<11} in {tuple(i[0].shape[1:])!s:<17} out {tuple(o.shape[1:])}"))
with torch.no_grad():
    unet(torch.zeros(1, 3, 256, 256))
print()
for name in ("scratch", "resnet34"):
    print(f"{name:<9} {count_parameters(build_model(name, pretrained=False)):>12,} parameters")
''')
md('''
## 5. The loss: why not BCE alone?

Take an image where the polyp is 2% of the pixels and a "model" that predicts **no polyp anywhere**.
''')
code('''
from src.losses import soft_dice_loss
target = torch.zeros(1, 1, 100, 100); target[..., :10, :20] = 1
for label, logit in [("predict nothing, fairly sure", -5.0), ("predict nothing, very sure", -10.0)]:
    logits = torch.full_like(target, logit)
    bce = torch.nn.functional.binary_cross_entropy_with_logits(logits, target).item()
    print(f"{label:<30} BCE {bce:.3f}   soft Dice loss {soft_dice_loss(logits, target).item():.3f}")
''')
md('''
BCE averages over all pixels, so 98% easy background hides the total miss. The Dice loss is close to its worst value (1.0). We train on their sum.

## 6. Training

First a sanity check every segmentation project should do: can the network **overfit one batch**? If the loss will not fall on 4 images, there is a bug.
''')
code('''
from src.losses import DiceBCELoss
config.set_seed()
batch = PolypDataset(split["train"][:4])
xb = torch.stack([batch[i][0] for i in range(4)]).to(device)
yb = torch.stack([batch[i][1] for i in range(4)]).to(device)
tiny = UNet(base=16).to(device)
optimizer = torch.optim.AdamW(tiny.parameters(), lr=3e-3)
losses = []
for step in range(80):
    optimizer.zero_grad(); loss = DiceBCELoss()(tiny(xb), yb); loss.backward(); optimizer.step(); losses.append(loss.item())
print(f"loss: {losses[0]:.3f} -> {losses[-1]:.3f}")
plt.figure(figsize=(6, 3)); plt.plot(losses); plt.xlabel("step"); plt.ylabel("Dice + BCE"); plt.title("Overfitting 4 images (tiny U-Net)"); plt.show()
''')
md('''
The full runs use `src/train.py`: AdamW, cosine learning-rate schedule, identical settings for every model, best epoch chosen by **validation** Dice.
''')
code('''
display(Image("results/figures/training_curves.png", width=1000))
result = json.loads((config.RESULTS_DIR / "summary.json").read_text())
for run, minutes in result["training_minutes"].items():
    h = json.loads((config.RESULTS_DIR / "runs" / run / "history.json").read_text())
    best = max(h["history"], key=lambda r: r["val_dice"])
    print(f"{run:<22} best val Dice {best['val_dice']:.4f} at epoch {best['epoch']:>2} of {h['config']['epochs']} | {minutes:.1f} min on {h['config']['device']}")
''')
md('''
## 7. Choosing the threshold (validation only)

The model outputs a probability per pixel; a threshold turns it into a mask. We try 19 thresholds on validation and keep the best. The test set plays no part.
''')
code('display(Image("results/figures/threshold_sweep.png", width=600))')
md('''
## 8. Test results

Per-image Dice and IoU, with 95% bootstrap confidence intervals (resampling images). Scores are computed at original resolution.
''')
code('''
display(Markdown((config.RESULTS_DIR / "comparison.md").read_text()))
print("Selected on validation:", result["selected"]["label"])
display(pd.DataFrame(result["paired_test_differences"]))
display(Image("results/figures/dice_distribution.png", width=950))
''')
md('''
The paired table compares models **image by image** on the same test set. If an interval excludes zero, the difference is unlikely to be an accident of which test images were drawn. It does not cover run-to-run training randomness (one seed per model).

## 9. One prediction, step by step
''')
code('''
from src.predict import Predictor
selected = result["selected"]
predictor = Predictor(config.CHECKPOINT_DIR / f"{selected['run_name']}.pt", tta=selected["tta"])
image_id = split["test"][0]
image, truth = load_image(image_id), load_mask(image_id)
prob = predictor.predict_prob(image)
pred = prob > selected["threshold"]
scores = metrics.segmentation_scores(*metrics.confusion_counts(pred, truth))
print({k: round(v, 4) for k, v in scores.items()})
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
ax[0].imshow(image); ax[0].set_title("image")
im = ax[1].imshow(prob, cmap="magma", vmin=0, vmax=1); ax[1].set_title("probability"); fig.colorbar(im, ax=ax[1], fraction=0.04)
ax[2].imshow(overlay(image, pred, truth)); ax[2].set_title("green = expert, blue = model")
for a in ax: a.axis("off")
plt.show()
''')
md('## 10. Failure analysis')
code('''
display(Image("results/figures/best_cases.png", width=1000))
display(Image("results/figures/worst_cases.png", width=1000))
failure = json.loads((config.RESULTS_DIR / "failure_analysis.json").read_text())
rows = [{"factor": factor, **{k: g[k] for k in ("group", "n", "mean_dice", "ci95", "dice_below_0.5")}}
        for factor, groups in failure["groups"].items() for g in groups]
display(pd.DataFrame(rows))
print("Spearman correlation with Dice:", failure["spearman_correlation_with_dice"])
display(Image("results/figures/dice_vs_size.png", width=650))
''')
md('''
These subgroups are small, so treat differences as leads to investigate, not conclusions.

## 11. Test-time augmentation and ONNX

TTA averages predictions over four flips (rows marked "+ TTA" above). ONNX export lets the model run without PyTorch.
''')
code('''
bench = json.loads((config.RESULTS_DIR / "benchmark.json").read_text())
rows = []
for run, b in bench["models"].items():
    rows.append({"model": run, "ONNX MB": round(b["onnx_file_mb"], 1),
                 "PyTorch CPU ms": round(b["cpu_forward_pytorch"]["median_ms"], 1),
                 "ONNX Runtime CPU ms": round(b["cpu_forward_onnxruntime"]["median_ms"], 1),
                 "end to end ms": round(b["cpu_end_to_end_onnxruntime"]["median_ms"], 1),
                 "max prob. difference": b["parity"]["max_probability_difference"]})
display(pd.DataFrame(rows))
''')
md('''
## 12. Limitations

* **Leakage risk:** no patient IDs. Repeat views were grouped, but other images of the same patient may still cross splits.
* **One centre**, one endoscopy setup family; performance elsewhere is unknown.
* **Every image contains a polyp**, so the false-alarm rate on normal colon is unmeasured.
* Still frames chosen for annotation, not continuous video.
* One training seed per model.
* **Not a medical device.**
''')
nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, sys.argv[1])
print("cells", len(cells))
