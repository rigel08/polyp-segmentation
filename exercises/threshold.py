"""Exercise: what does the threshold trade?   python -m exercises.threshold

Uses a trained model on the **validation** images only and prints pixel precision, pixel recall
and mean Dice at several thresholds. Needs checkpoints/resnet34.pt (or pass another run name).
"""

import sys

import numpy as np

from src import config, metrics
from src.data import load_image, load_mask, load_split
from src.predict import Predictor

THRESHOLDS = (0.05, 0.2, 0.5, 0.8, 0.95)


def main(run_name: str = "resnet34") -> None:
    predictor = Predictor(config.CHECKPOINT_DIR / f"{run_name}.pt")
    counts = {t: [] for t in THRESHOLDS}
    for image_id in load_split()["val"]:
        prob = predictor.predict_prob(load_image(image_id))
        truth = load_mask(image_id)
        for t in THRESHOLDS:
            counts[t].append(metrics.confusion_counts(prob > t, truth))
    print(f"{run_name}, validation images")
    print("threshold  precision  recall  mean Dice")
    for t in THRESHOLDS:
        tp, fp, fn = np.array(counts[t]).sum(axis=0)
        dice = np.mean([metrics.segmentation_scores(*c)["dice"] for c in counts[t]])
        print(f"{t:9.2f}  {tp / (tp + fp):9.3f}  {tp / (tp + fn):6.3f}  {dice:9.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:2])
