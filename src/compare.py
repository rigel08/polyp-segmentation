"""Put all evaluated runs side by side, pick the headline model on validation, draw figures.

    python -m src.compare

Reads results/runs/*/metrics*.json (written by ``src.evaluate``); trains and predicts nothing.
"""

import json

import numpy as np
import pandas as pd

from . import config, metrics
from .plots import MODEL_COLORS, MODEL_LABELS, MUTED, plt, use_style

RUN_ORDER = ("scratch", "resnet34", "resnet34_noimagenet")


def load_results() -> dict[tuple[str, bool], dict]:
    results = {}
    for run in RUN_ORDER:
        for tta, name in ((False, "metrics.json"), (True, "metrics_tta.json")):
            path = config.RESULTS_DIR / "runs" / run / name
            if path.exists():
                results[(run, tta)] = json.loads(path.read_text())
    if not results:
        raise FileNotFoundError("No evaluated runs found. Run: python -m src.evaluate --run-name <name>")
    return results


def per_image_dice(run: str, tta: bool) -> pd.Series:
    name = "test_per_image_tta.csv" if tta else "test_per_image.csv"
    return pd.read_csv(config.RESULTS_DIR / "runs" / run / name).set_index("id")["dice"]


def history(run: str) -> dict:
    return json.loads((config.RESULTS_DIR / "runs" / run / "history.json").read_text())


def label(run: str, tta: bool) -> str:
    return MODEL_LABELS[run] + (" + TTA" if tta else "")


def markdown_table(results: dict) -> str:
    lines = [
        "| Model | Threshold (val) | Val Dice | Test Dice (95% CI) | Test IoU (95% CI) | Pixel precision | Pixel recall | Dice < 0.5 |",
        "|---|---:|---:|---|---|---:|---:|---:|",
    ]
    for (run, tta), r in results.items():
        t = r["test"]
        dice, iou, pooled = t["per_image_dice"], t["per_image_iou"], t["pixel_pooled"]
        lines.append(
            f"| {label(run, tta)} | {r['threshold']:.2f} | {r['val_mean_dice']:.3f} "
            f"| {dice['mean']:.3f} ({dice['ci95'][0]:.3f} to {dice['ci95'][1]:.3f}) "
            f"| {iou['mean']:.3f} ({iou['ci95'][0]:.3f} to {iou['ci95'][1]:.3f}) "
            f"| {pooled['precision']['value']:.3f} | {pooled['recall']['value']:.3f} "
            f"| {t['images_dice_below_0.5']} / {t['n_images']} |"
        )
    return "\n".join(lines) + "\n"


def paired_comparisons(results: dict) -> list[dict]:
    pairs = [
        (("resnet34", False), ("scratch", False)),
        (("resnet34_noimagenet", False), ("scratch", False)),
        (("resnet34", False), ("resnet34_noimagenet", False)),
        (("scratch", True), ("scratch", False)),
        (("resnet34", True), ("resnet34", False)),
    ]
    out = []
    for a, b in pairs:
        if a in results and b in results:
            dice_a = per_image_dice(*a)
            dice_b = per_image_dice(*b).loc[dice_a.index]  # same images, same order
            out.append({"a": label(*a), "b": label(*b),
                        **metrics.paired_bootstrap_difference(dice_a.to_numpy(), dice_b.to_numpy())})
    return out


def plot_training_curves(runs: list[str]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    panels = (("train_loss", "Training loss (Dice + BCE)"), ("val_loss", "Validation loss"),
              ("val_dice", "Validation Dice (threshold 0.5)"))
    for run in runs:
        rows = history(run)["history"]
        for ax, (key, title) in zip(axes, panels):
            ax.plot([r["epoch"] for r in rows], [r[key] for r in rows],
                    color=MODEL_COLORS[run], label=MODEL_LABELS[run])
            ax.set_title(title)
            ax.set_xlabel("epoch")
    axes[1].sharey(axes[0])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(runs), bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "training_curves.png")
    plt.close(fig)


def plot_threshold_sweep(results: dict, runs: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for run in runs:
        r = results[(run, False)]
        thresholds = [float(t) for t in r["val_threshold_sweep"]]
        values = list(r["val_threshold_sweep"].values())
        ax.plot(thresholds, values, color=MODEL_COLORS[run], label=MODEL_LABELS[run])
        ax.scatter([r["threshold"]], [r["val_mean_dice"]], s=70, color=MODEL_COLORS[run],
                   edgecolor="white", linewidth=2, zorder=3)
    ax.set_xlabel("probability threshold")
    ax.set_ylabel("mean Dice on validation")
    ax.set_title("Threshold choice (validation only; dot = chosen)")
    ax.legend(loc="lower center")
    fig.savefig(config.FIGURE_DIR / "threshold_sweep.png")
    plt.close(fig)


def plot_dice_distribution(results: dict, runs: list[str]) -> None:
    fig, axes = plt.subplots(1, len(runs), figsize=(4.4 * len(runs), 3.3), sharex=True, sharey=True, squeeze=False)
    bins = np.linspace(0, 1, 21)
    for ax, run in zip(axes[0], runs):
        dice = per_image_dice(run, False).to_numpy()
        ax.hist(dice, bins=bins, color=MODEL_COLORS[run], edgecolor="white", linewidth=1.5)
        ax.axvline(dice.mean(), color=MUTED, linewidth=1.2, linestyle="--")
        ax.axvline(np.median(dice), color=MUTED, linewidth=1.2, linestyle=":")
        ax.set_title(MODEL_LABELS[run])
        ax.set_xlabel("Dice of one test image")
        ax.text(0.03, 0.95, f"mean {dice.mean():.3f} (dashed)\nmedian {np.median(dice):.3f} (dotted)",
                transform=ax.transAxes, va="top", color=MUTED)
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("number of test images")
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "dice_distribution.png")
    plt.close(fig)


def main() -> None:
    use_style()
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    results = load_results()
    runs = [run for run in RUN_ORDER if (run, False) in results]

    # Which model do we put forward (and ship in the app)? Decided by validation Dice only.
    selected = max(results, key=lambda key: results[key]["val_mean_dice"])
    summary = {
        "selected": {"run_name": selected[0], "tta": selected[1], "label": label(*selected),
                     "threshold": results[selected]["threshold"],
                     "val_mean_dice": results[selected]["val_mean_dice"],
                     "rule": "highest mean Dice on validation"},
        "runs": [results[key] for key in results],
        "paired_test_differences": paired_comparisons(results),
        "training_minutes": {run: history(run)["total_seconds"] / 60 for run in runs},
    }
    (config.RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=1))
    table = markdown_table(results)
    (config.RESULTS_DIR / "comparison.md").write_text(table)

    plot_training_curves(runs)
    plot_threshold_sweep(results, runs)
    plot_dice_distribution(results, runs)

    print(table)
    print("selected on validation:", summary["selected"]["label"])
    for c in summary["paired_test_differences"]:
        print(f"{c['a']}  minus  {c['b']}: {c['mean_difference']:+.4f} "
              f"95% CI [{c['ci95'][0]:+.4f}, {c['ci95'][1]:+.4f}]")


if __name__ == "__main__":
    main()
