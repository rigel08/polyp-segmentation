"""Choose the threshold on validation, then score the test set once.

    python -m src.evaluate --run-name resnet34          # plain prediction
    python -m src.evaluate --run-name resnet34 --tta    # with test-time augmentation

All scores are computed at each image's **original resolution** (the probability map is resized
back up first), so losses from working at 256x256 are counted rather than hidden.
"""

import argparse
import json

import numpy as np
import pandas as pd

from . import config, metrics
from .data import load_image, load_mask, load_split
from .predict import Predictor

THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.05), 2)


def sweep_validation(predictor: Predictor, ids: list[str]) -> np.ndarray:
    """Mean per-image Dice on validation images for every candidate threshold."""
    dice = np.zeros((len(ids), len(THRESHOLDS)))
    for row, image_id in enumerate(ids):
        prob = predictor.predict_prob(load_image(image_id))
        truth = load_mask(image_id)
        for col, threshold in enumerate(THRESHOLDS):
            counts = metrics.confusion_counts(prob > threshold, truth)
            dice[row, col] = metrics.segmentation_scores(*counts)["dice"]
    return dice.mean(axis=0)


def choose_threshold(mean_dice: np.ndarray) -> float:
    """Highest mean validation Dice; if several tie, the one closest to 0.5."""
    best = np.flatnonzero(np.isclose(mean_dice, mean_dice.max(), rtol=0, atol=1e-9))
    return float(THRESHOLDS[best[np.argmin(np.abs(THRESHOLDS[best] - 0.5))]])


def score_images(predictor: Predictor, ids: list[str], threshold: float) -> pd.DataFrame:
    """One row of counts and scores per image."""
    rows = []
    for image_id in ids:
        prob = predictor.predict_prob(load_image(image_id))
        truth = load_mask(image_id)
        pred = prob > threshold
        tp, fp, fn = metrics.confusion_counts(pred, truth)
        at_half = metrics.segmentation_scores(*metrics.confusion_counts(prob > 0.5, truth))
        rows.append({
            "id": image_id, "tp": tp, "fp": fp, "fn": fn,
            **metrics.segmentation_scores(tp, fp, fn),
            "dice_at_0.5": at_half["dice"],
            "true_area_pct": 100 * float(truth.mean()),
            "pred_area_pct": 100 * float(pred.mean()),
        })
    return pd.DataFrame(rows)


def summarise(table: pd.DataFrame) -> dict:
    """Test-set summary with bootstrap 95% confidence intervals."""
    summary: dict = {"n_images": len(table)}
    for name in ("dice", "iou", "precision", "recall"):
        values = table[name].to_numpy()
        summary[f"per_image_{name}"] = {
            "mean": float(values.mean()),
            "ci95": list(metrics.bootstrap_mean_ci(values)),
            "median": float(np.median(values)),
        }
    summary["pixel_pooled"] = metrics.pooled_precision_recall(table.tp, table.fp, table.fn)
    summary["mean_dice_at_threshold_0.5"] = float(table["dice_at_0.5"].mean())
    summary["images_dice_below_0.5"] = int((table.dice < 0.5).sum())
    summary["images_with_no_overlap"] = int((table.tp == 0).sum())
    summary["images_dice_at_least_0.9"] = int((table.dice >= 0.9).sum())
    area_error = (table.pred_area_pct - table.true_area_pct).abs()
    summary["area_error_percentage_points"] = {
        "mean_absolute": float(area_error.mean()), "median_absolute": float(area_error.median())}
    return summary


def file_suffix(tta: bool) -> str:
    return "_tta" if tta else ""


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--tta", action="store_true", help="average predictions over 4 flips")
    args = parser.parse_args(argv)

    split = load_split()
    predictor = Predictor(config.CHECKPOINT_DIR / f"{args.run_name}.pt", tta=args.tta)

    # 1. Everything that involves a choice happens on validation.
    val_curve = sweep_validation(predictor, split["val"])
    threshold = choose_threshold(val_curve)
    val_dice = float(val_curve[np.isclose(THRESHOLDS, threshold)][0])
    print(f"threshold {threshold:.2f} chosen on validation (mean Dice {val_dice:.4f})")

    # 2. The test set is scored with that fixed threshold.
    table = score_images(predictor, split["test"], threshold)
    summary = summarise(table)

    run_dir = config.RESULTS_DIR / "runs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    suffix = file_suffix(args.tta)
    table.to_csv(run_dir / f"test_per_image{suffix}.csv", index=False)
    result = {
        "run_name": args.run_name,
        "model": predictor.checkpoint["config"]["model"],
        "tta": args.tta,
        "best_epoch": predictor.checkpoint["epoch"],
        "parameters": predictor.checkpoint["config"]["parameters"],
        "threshold": threshold,
        "val_mean_dice": val_dice,
        "val_threshold_sweep": {f"{t:.2f}": float(d) for t, d in zip(THRESHOLDS, val_curve)},
        "test": summary,
    }
    (run_dir / f"metrics{suffix}.json").write_text(json.dumps(result, indent=1))

    dice, iou = summary["per_image_dice"], summary["per_image_iou"]
    pooled = summary["pixel_pooled"]
    print(f"test Dice      {dice['mean']:.4f}  95% CI [{dice['ci95'][0]:.4f}, {dice['ci95'][1]:.4f}]")
    print(f"test IoU       {iou['mean']:.4f}  95% CI [{iou['ci95'][0]:.4f}, {iou['ci95'][1]:.4f}]")
    print(f"pixel precision {pooled['precision']['value']:.4f}   pixel recall {pooled['recall']['value']:.4f}")
    print(f"images with Dice < 0.5: {summary['images_dice_below_0.5']} / {summary['n_images']}")


if __name__ == "__main__":
    main()
