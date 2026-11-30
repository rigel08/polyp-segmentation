"""Where does the selected model fail on the test set?

    python -m src.failure                      # the model picked by src.compare
    python -m src.failure --run-name scratch   # any other run

This looks at the test set *after* all choices are fixed. It is for understanding and honest
reporting; nothing here feeds back into the model. If you use what you learn to change the
model, this test set is no longer untouched.
"""

import argparse
import json

import cv2
import numpy as np
import pandas as pd

from . import config, metrics
from .data import load_image, load_mask
from .evaluate import file_suffix
from .plots import MODEL_COLORS, MODEL_LABELS, MUTED, overlay, plt, square, use_style
from .predict import Predictor

MIN_POLYP_FRACTION = 0.001  # smaller specks in a mask (JPEG debris) are not counted as polyps


# --- simple, measurable image properties ------------------------------------------------------

def count_polyps(mask: np.ndarray) -> int:
    """Number of separate blobs in a binary mask, ignoring specks."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    areas = stats[1:n, cv2.CC_STAT_AREA]  # label 0 is the background
    return int((areas >= MIN_POLYP_FRACTION * mask.size).sum())


def glare_fraction(image: np.ndarray) -> float:
    """Share of the visible (non-black) pixels that are very bright and nearly colourless."""
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    saturation, value = hsv[..., 1], hsv[..., 2]
    visible = value > 20
    return float(((value > 230) & (saturation < 60) & visible).sum() / max(visible.sum(), 1))


def colour_contrast(image: np.ndarray, mask: np.ndarray) -> float:
    """Colour distance between the polyp and a ring of tissue just around it (CIELAB units).

    A low value means the polyp blends into its surroundings. This is a rough stand-in for
    "hard to see"; it does not measure how flat a polyp is, which cannot be read from a 2D mask.
    """
    lab = cv2.cvtColor(image.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    width = max(5, int(0.05 * max(mask.shape))) | 1  # odd kernel, about 5% of the image
    grown = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width)))
    ring = (grown == 1) & (mask == 0) & (image.max(axis=2) > 20)
    if mask.sum() == 0 or ring.sum() == 0:
        return float("nan")
    return float(np.linalg.norm(lab[mask == 1].mean(axis=0) - lab[ring].mean(axis=0)))


def touches_edge(image: np.ndarray, mask: np.ndarray) -> bool:
    """True if the polyp runs into the image border or the black frame, so it is partly cut off."""
    visible = (image.max(axis=2) > 20).astype(np.uint8)
    visible = cv2.morphologyEx(visible, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    inner = cv2.erode(visible, np.ones((11, 11), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return bool(((mask == 1) & (inner == 0)).sum() > 0.01 * mask.sum())


# --- analysis -----------------------------------------------------------------------------------

def add_properties(table: pd.DataFrame, loaders=(load_image, load_mask)) -> pd.DataFrame:
    rows = []
    for image_id in table.id:
        image, mask = loaders[0](image_id), loaders[1](image_id)
        rows.append({"id": image_id, "n_polyps": count_polyps(mask), "glare": glare_fraction(image),
                     "contrast": colour_contrast(image, mask), "touches_edge": touches_edge(image, mask)})
    return table.merge(pd.DataFrame(rows), on="id")


def group_stats(name: str, group: pd.DataFrame) -> dict:
    return {"group": name, "n": len(group), "mean_dice": float(group.dice.mean()),
            "ci95": list(metrics.bootstrap_mean_ci(group.dice)), "median_dice": float(group.dice.median()),
            "dice_below_0.5": int((group.dice < 0.5).sum()),
            "mean_precision": float(group.precision.mean()), "mean_recall": float(group.recall.mean())}


def terciles(table: pd.DataFrame, column: str, names: tuple[str, str, str]) -> list[dict]:
    """Split the test images into thirds by one property."""
    low, high = table[column].quantile([1 / 3, 2 / 3])
    groups = (table[table[column] <= low],
              table[(table[column] > low) & (table[column] <= high)],
              table[table[column] > high])
    return [{**group_stats(n, g), "range": [float(g[column].min()), float(g[column].max())]}
            for n, g in zip(names, groups)]


def analyse(table: pd.DataFrame) -> dict:
    groups = {
        "polyp size (share of image)": terciles(table, "true_area_pct", ("small", "medium", "large")),
        "number of polyps": [group_stats("one", table[table.n_polyps <= 1]),
                             group_stats("two or more", table[table.n_polyps >= 2])],
        "glare": terciles(table, "glare", ("little", "some", "most")),
        "colour contrast with surroundings": terciles(table, "contrast", ("low", "medium", "high")),
        "cut off by the frame": [group_stats("no", table[~table.touches_edge]),
                                 group_stats("yes", table[table.touches_edge])],
    }
    groups = {k: [g for g in v if g["n"] > 0] for k, v in groups.items()}
    # Spearman = correlation between ranks; it does not assume a straight-line relationship.
    ranks = table[["dice", "true_area_pct", "glare", "contrast"]].rank()
    correlations = {c: float(ranks["dice"].corr(ranks[c])) for c in ("true_area_pct", "glare", "contrast")}
    return {"groups": groups, "spearman_correlation_with_dice": correlations,
            "note": "Exploratory: many small subgroups of 100 test images; treat differences as leads."}


def plot_cases(predictor: Predictor, cases: pd.DataFrame, threshold: float, title: str, filename: str,
               loaders=(load_image, load_mask)) -> None:
    fig, axes = plt.subplots(2, len(cases), figsize=(2.5 * len(cases), 5.6))
    for column, (_, row) in enumerate(cases.iterrows()):
        image, truth = loaders[0](row.id), loaders[1](row.id)
        pred = predictor.predict_prob(image) > threshold
        axes[0, column].imshow(square(image))
        axes[1, column].imshow(square(overlay(image, pred, truth)))
        axes[0, column].set_title(f"Dice {row.dice:.2f}\npolyp {row.true_area_pct:.1f}% of image", fontsize=9)
        axes[1, column].set_xlabel(row.id[-8:], fontsize=7, color=MUTED)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle(f"{title}.  Green outline = expert mask, blue = model", fontsize=11)
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / filename)
    plt.close(fig)


def plot_dice_vs_size(table: pd.DataFrame, size_groups: list[dict], color: str, label: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.scatter(table.true_area_pct, table.dice, s=36, color=color, alpha=0.75, edgecolor="white", linewidth=0.8,
               label="one test image")
    for i, group in enumerate(size_groups):
        ax.plot(group["range"], [group["mean_dice"]] * 2, color=MUTED, linewidth=2.5,
                label="mean of that third (small / medium / large)" if i == 0 else None)
    ax.set_xscale("log")
    ticks = [t for t in (0.5, 1, 2, 5, 10, 20, 50, 80)
             if table.true_area_pct.min() * 0.8 <= t <= table.true_area_pct.max() * 1.2]
    ax.set_xticks(ticks, [f"{t:g}%" for t in ticks])
    ax.minorticks_off()
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("true polyp area, share of image (log scale)")
    ax.set_ylabel("Dice")
    ax.set_title(f"Dice against polyp size: {label}")
    ax.legend(loc="lower right")
    fig.savefig(config.FIGURE_DIR / "dice_vs_size.png")
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-name")
    parser.add_argument("--tta", action="store_true")
    parser.add_argument("--cases", type=int, default=6)
    args = parser.parse_args(argv)
    if args.run_name is None:
        selected = json.loads((config.RESULTS_DIR / "summary.json").read_text())["selected"]
        args.run_name, args.tta = selected["run_name"], selected["tta"]

    use_style()
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    run_dir = config.RESULTS_DIR / "runs" / args.run_name
    suffix = file_suffix(args.tta)
    threshold = json.loads((run_dir / f"metrics{suffix}.json").read_text())["threshold"]
    table = add_properties(pd.read_csv(run_dir / f"test_per_image{suffix}.csv"))
    predictor = Predictor(config.CHECKPOINT_DIR / f"{args.run_name}.pt", tta=args.tta)

    ordered = table.sort_values("dice")
    plot_cases(predictor, ordered.tail(args.cases)[::-1], threshold, "Best test cases", "best_cases.png")
    plot_cases(predictor, ordered.head(args.cases), threshold, "Worst test cases", "worst_cases.png")

    result = {"run_name": args.run_name, "tta": args.tta, "threshold": threshold, **analyse(table)}
    result["worst_ids"] = ordered.head(args.cases).id.tolist()
    plot_dice_vs_size(table, result["groups"]["polyp size (share of image)"],
                      MODEL_COLORS[args.run_name],
                      MODEL_LABELS[args.run_name] + (" + TTA" if args.tta else ""))
    table.to_csv(config.RESULTS_DIR / "failure_per_image.csv", index=False)
    (config.RESULTS_DIR / "failure_analysis.json").write_text(json.dumps(result, indent=1))

    for factor, groups in result["groups"].items():
        print(f"\n{factor}")
        for g in groups:
            print(f"  {g['group']:<12} n={g['n']:3d}  mean Dice {g['mean_dice']:.3f} "
                  f"[{g['ci95'][0]:.3f}, {g['ci95'][1]:.3f}]  below 0.5: {g['dice_below_0.5']}")
    print("\nSpearman with Dice:", {k: round(v, 3) for k, v in result["spearman_correlation_with_dice"].items()})


if __name__ == "__main__":
    main()
