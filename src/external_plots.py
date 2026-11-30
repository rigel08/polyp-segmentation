"""Figure for the external validation. Reads results/external/external.json; predicts nothing.

    python -m src.external_plots
"""

import json

import numpy as np

from . import config
from .plots import MODEL_COLORS, MODEL_LABELS, MUTED, plt, use_style

ORDER = (("Kvasir-SEG test", "Kvasir test\n(same source, Norway)"),
         ("CVC-300", "CVC-300\n(subset of ColonDB)"),
         ("CVC-ClinicDB", "CVC-ClinicDB\n(62-image subset)"),
         ("CVC-ColonDB", "CVC-ColonDB"),
         ("ETIS-LaribPolypDB", "ETIS-Larib\n(France)"))
SIZE_SERIES = (("Kvasir-SEG test", "Kvasir test", MUTED, "o"),
               ("CVC-ColonDB", "CVC-ColonDB", "#c98500", "s"),
               ("ETIS-LaribPolypDB", "ETIS-Larib", "#4a3aa7", "D"))


def main() -> None:
    use_style()
    report = json.loads((config.RESULTS_DIR / "external" / "external.json").read_text())
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1.5, 1]})

    # Left: every model on every image source, all with flip TTA so the comparison is like for like.
    runs = ("scratch", "resnet34_noimagenet", "resnet34")
    for offset, run in zip((0.22, 0.0, -0.22), runs):
        rows = {r["dataset"]: r for r in report["runs"] if r["run"] == run and r["tta"]}
        for i, (dataset, _) in enumerate(ORDER):
            d = rows[dataset]["per_image_dice"]
            y = len(ORDER) - 1 - i + offset
            left.plot(d["ci95"], [y, y], color=MODEL_COLORS[run], linewidth=2)
            left.plot(d["mean"], y, "o", color=MODEL_COLORS[run], markersize=8, markeredgecolor="white",
                      label=MODEL_LABELS[run] + " + TTA" if i == 0 else None)
            if run == "resnet34":
                left.text(d["ci95"][1] + 0.012, y, f"{d['mean']:.3f}", va="center", fontsize=9, color=MUTED)
    counts = {r["dataset"]: r["n_images"] for r in report["runs"]}
    left.set_yticks(range(len(ORDER)), [f"{label}  n={counts[name]}" for name, label in reversed(ORDER)])
    left.set_xlim(0.3, 1.0)
    left.set_xlabel("mean Dice (line = 95% bootstrap interval)")
    left.set_title("Same models, same thresholds, other image sources")
    left.grid(axis="y", visible=False)
    left.legend(loc="upper center", bbox_to_anchor=(0.4, -0.14), ncol=2, fontsize=9)

    # Right: the shipped model by polyp size, with size bins fixed on the Kvasir test set.
    low, high = report["size_bin_edges_pct"]
    for offset, (dataset, label, color, marker) in zip((-0.22, 0.0, 0.22), SIZE_SERIES):
        for row in (r for r in report["size_bins"] if r["dataset"] == dataset and r["n"] > 0):
            x = row["bin_index"] + offset
            right.plot([x, x], row["ci95"], color=color, linewidth=2)
            right.plot(x, row["mean_dice"], marker, color=color, markersize=8, markeredgecolor="white",
                       label=label if row["bin_index"] == 0 else None)
            right.text(x, 0.03, f"{row['n']}", ha="center", fontsize=8, color=color)
    right.text(-0.4, 0.09, "images in each group:", fontsize=8, color=MUTED)
    right.set_xticks(np.arange(3), [f"small\n≤ {low:.1f}%", f"medium\n{low:.1f} to {high:.1f}%",
                                    f"large\n> {high:.1f}%"])
    right.set_xlim(-0.45, 2.45)
    right.set_ylim(0, 1.02)
    right.set_ylabel("mean Dice")
    right.set_xlabel("true polyp area, share of image")
    right.set_title(f"By polyp size: {report['selected_on_kvasir_validation']['label']}")
    right.grid(axis="x", visible=False)
    right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=9)

    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "external_validation.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
