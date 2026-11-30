"""Exploratory fix 1: colour transfer before prediction (no retraining).

    python -m src.colour_fix

Reinhard transfer: shift and rescale each image's CIELAB channels so that their mean and spread
match the average of the Kvasir-SEG **training** images. The threshold is chosen again on Kvasir
**validation** with the same transform. The external images play no part in any setting.
Applied to the shipped model (with its TTA setting).
"""

import json

import cv2
import numpy as np

from . import config, metrics
from .data import load_image as load_kvasir_image
from .data import load_mask as load_kvasir_mask
from .data import load_split
from .evaluate import THRESHOLDS, choose_threshold, score_images, summarise
from .external import DATASETS, list_ids, markdown_table, score
from .predict import Predictor

RUN_LABEL = "resnet34_colourfix"
VISIBLE = 20  # pixels darker than this are the black frame around the endoscope view


def lab_stats(image: np.ndarray):
    lab = cv2.cvtColor(image.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    visible = image.max(axis=2) > VISIBLE
    pixels = lab[visible]
    return lab, visible, pixels.mean(axis=0), pixels.std(axis=0)


def make_transform(mean: np.ndarray, std: np.ndarray):
    def transform(image: np.ndarray) -> np.ndarray:
        lab, visible, own_mean, own_std = lab_stats(image)
        lab[visible] = (lab[visible] - own_mean) / np.maximum(own_std, 1e-3) * std + mean
        rgb = (np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1) * 255).round().astype(np.uint8)
        rgb[~visible] = image[~visible]
        return rgb

    return transform


class TransformedPredictor:
    def __init__(self, predictor: Predictor, transform):
        self.predictor, self.transform = predictor, transform

    def predict_prob(self, image: np.ndarray) -> np.ndarray:
        return self.predictor.predict_prob(self.transform(image))


def main() -> None:
    split = load_split()
    stats = [lab_stats(load_kvasir_image(i))[2:] for i in split["train"]]
    mean = np.mean([s[0] for s in stats], axis=0)
    std = np.mean([s[1] for s in stats], axis=0)
    transform = make_transform(mean, std)

    selected = json.loads((config.RESULTS_DIR / "summary.json").read_text())["selected"]
    predictor = Predictor(config.CHECKPOINT_DIR / f"{selected['run_name']}.pt", tta=selected["tta"])
    wrapped = TransformedPredictor(predictor, transform)

    curve = np.zeros(len(THRESHOLDS))
    for image_id in split["val"]:
        prob, truth = wrapped.predict_prob(load_kvasir_image(image_id)), load_kvasir_mask(image_id)
        curve += [metrics.segmentation_scores(*metrics.confusion_counts(prob > t, truth))["dice"]
                  for t in THRESHOLDS]
    curve /= len(split["val"])
    threshold = choose_threshold(curve)
    val_dice = float(curve[np.isclose(THRESHOLDS, threshold)][0])
    print(f"threshold {threshold:.2f} from Kvasir validation (mean Dice {val_dice:.4f})")

    out_dir = config.RESULTS_DIR / "external_exploratory"
    out_dir.mkdir(parents=True, exist_ok=True)
    kvasir = score_images(wrapped, split["test"], threshold)
    base = {"run": RUN_LABEL, "tta": selected["tta"], "threshold": threshold}
    rows = [{**base, "dataset": "Kvasir-SEG test", **summarise(kvasir)}]
    for dataset in DATASETS:
        table = score(predictor, list_ids(dataset), threshold, transform)
        table.to_csv(out_dir / f"{RUN_LABEL}_{dataset}.csv", index=False)
        rows.append({**base, "dataset": dataset, **summarise(table),
                     "dice_minus_kvasir": metrics.unpaired_bootstrap_difference(table.dice, kvasir.dice)})
        print(dataset, f"{rows[-1]['per_image_dice']['mean']:.3f}")
    (out_dir / "colour_fix.json").write_text(json.dumps(
        {"val_mean_dice": val_dice, "lab_mean": mean.tolist(), "lab_std": std.tolist(), "runs": rows}, indent=1))
    (out_dir / "colour_fix.md").write_text(markdown_table(rows))


if __name__ == "__main__":
    main()
