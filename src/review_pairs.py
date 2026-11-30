"""Check the repeat-view cutoff by eye.

    python -m src.review_pairs

Re-runs the matching (a few minutes) and draws every candidate pair, weakest first, so a person
can judge how many inliers it takes before a pair really shows the same scene.
"""

import json

from . import config, duplicates
from .data import list_ids, load_image
from .plots import plt, square, use_style

STRONG = 12  # only used to split the figure in two


def sheet(pairs, ids, title: str, name: str, per_row: int = 2) -> None:
    if not pairs:
        return
    rows = -(-len(pairs) // per_row)
    fig, axes = plt.subplots(rows, 2 * per_row, figsize=(5.2 * per_row, 2.7 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for k, (inliers, a, b) in enumerate(pairs):
        row, column = divmod(k, per_row)
        for offset, index in enumerate((a, b)):
            ax = axes[row, 2 * column + offset]
            ax.imshow(square(load_image(ids[index])))
        axes[row, 2 * column].set_title(f"pair {k + 1}: {inliers} inliers", fontsize=9, loc="left")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / name, dpi=80)
    plt.close(fig)


def main() -> None:
    use_style()
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    ids = list_ids()
    found = sorted(duplicates.match_all_pairs([config.IMAGE_DIR / f"{i}.jpg" for i in ids], seed=config.SEED))
    (config.RESULTS_DIR / "duplicate_candidates.json").write_text(json.dumps(
        [{"inliers": n, "a": ids[a], "b": ids[b]} for n, a, b in found], indent=1))
    # Weakest pairs first. These are the ones whose links are worth questioning.
    weak = [p for p in found if p[0] < STRONG]
    strong = [p for p in found if p[0] >= STRONG]
    print(f"{len(weak)} pairs with fewer than {STRONG} inliers, {len(strong)} with {STRONG} or more")
    sheet(weak, ids, f"Weak links (fewer than {STRONG} inliers)", "pairs_weak.png")
    sheet(strong, ids, f"Strong links ({STRONG} or more inliers)", "pairs_strong.png")


if __name__ == "__main__":
    main()
