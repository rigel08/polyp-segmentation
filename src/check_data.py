"""Look at the data before training on it.

    python -m src.check_data

Writes figures (image/mask pairs, augmentation examples, repeat-view groups) and summary numbers.
"""

import json

import numpy as np

from . import config
from .data import PolypDataset, load_image, load_mask, load_split, resize_image, resize_mask, train_augmentations
from .failure import count_polyps
from .plots import overlay, plt, square, use_style


def _clean(axes) -> None:
    for ax in np.ravel(axes):
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)


def split_summary(split: dict) -> dict:
    summary = {}
    for name in ("train", "val", "test"):
        areas, polyps, sizes = [], [], []
        for image_id in split[name]:
            mask = load_mask(image_id)
            areas.append(100 * mask.mean())
            polyps.append(count_polyps(mask))
            sizes.append(mask.shape)
        areas = np.array(areas)
        summary[name] = {
            "images": len(areas),
            "median_polyp_area_pct": float(np.median(areas)),
            "p10_polyp_area_pct": float(np.percentile(areas, 10)),
            "p90_polyp_area_pct": float(np.percentile(areas, 90)),
            "min_polyp_area_pct": float(areas.min()),
            "max_polyp_area_pct": float(areas.max()),
            "images_with_2plus_polyps": int(sum(p >= 2 for p in polyps)),
            "height_range": [int(min(s[0] for s in sizes)), int(max(s[0] for s in sizes))],
            "width_range": [int(min(s[1] for s in sizes)), int(max(s[1] for s in sizes))],
        }
    summary["mean_foreground_pct_all"] = float(np.mean(
        [100 * load_mask(i).mean() for n in ("train", "val", "test") for i in split[n]]))
    return summary


def plot_pairs(ids: list[str]) -> None:
    fig, axes = plt.subplots(2, len(ids), figsize=(2.3 * len(ids), 4.9))
    for column, image_id in enumerate(ids):
        image, mask = load_image(image_id), load_mask(image_id)
        axes[0, column].imshow(square(image))
        axes[1, column].imshow(square(overlay(image, truth=mask)))
        axes[0, column].set_title(f"polyp {100 * mask.mean():.1f}%", fontsize=9)
    _clean(axes)
    fig.suptitle("Training images (top) and their expert masks as green outlines (bottom)", fontsize=11)
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "data_check.png")
    plt.close(fig)


def plot_augmentations(ids: list[str], versions: int = 5) -> None:
    augment = train_augmentations(config.SEED)
    fig, axes = plt.subplots(len(ids), versions + 1, figsize=(2.2 * (versions + 1), 2.25 * len(ids)))
    for row, image_id in enumerate(ids):
        image, mask = resize_image(load_image(image_id)), resize_mask(load_mask(image_id))
        axes[row, 0].imshow(overlay(image, truth=mask))
        for column in range(1, versions + 1):
            out = augment(image=image, mask=mask)
            axes[row, column].imshow(overlay(out["image"], truth=out["mask"]))
    axes[0, 0].set_title("original", fontsize=10)
    for column in range(1, versions + 1):
        axes[0, column].set_title(f"augmented {column}", fontsize=10)
    _clean(axes)
    fig.suptitle("The mask (green) must follow the image through every geometric change", fontsize=11)
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "augmentation_check.png")
    plt.close(fig)


def plot_duplicate_groups(split: dict, max_groups: int = 4, per_group: int = 4) -> None:
    # Small groups illustrate repeat views. The few large groups are chains made by weak links and
    # mix different scenes; that is the harmless side of linking generously.
    small = [g for g in split["near_duplicate_groups"] if len(g) <= 3]
    groups = sorted(small, key=lambda g: (-len(g), g))[:max_groups]
    if not groups:
        return
    fig, axes = plt.subplots(len(groups), per_group, figsize=(2.3 * per_group, 2.35 * len(groups)), squeeze=False)
    where = {i: name for name in ("train", "val", "test") for i in split[name]}
    for row, group in enumerate(groups):
        for column in range(per_group):
            if column < len(group):
                axes[row, column].imshow(square(load_image(group[column])))
        axes[row, 0].set_title(f"group of {len(group)} (all in {where[group[0]]})", fontsize=9, loc="left")
    _clean(axes)
    fig.suptitle("Examples of small linked groups; each group stays in one split", fontsize=11)
    fig.tight_layout()
    fig.savefig(config.FIGURE_DIR / "duplicate_groups.png")
    plt.close(fig)


def main() -> None:
    use_style()
    config.set_seed()
    config.FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    split = load_split()
    all_ids = split["train"] + split["val"] + split["test"]
    assert len(set(all_ids)) == len(all_ids), "an image appears in more than one split"

    where = {i: name for name in ("train", "val", "test") for i in split[name]}
    crossing = [g for g in split["near_duplicate_groups"] if len({where[i] for i in g}) > 1]
    assert not crossing, "a repeat-view group is spread over several splits"

    rng = np.random.default_rng(config.SEED)
    plot_pairs(list(rng.choice(split["train"], 6, replace=False)))
    plot_augmentations(list(rng.choice(split["train"], 3, replace=False)))
    plot_duplicate_groups(split)

    # The tensors the model actually sees.
    image, mask = PolypDataset(split["train"][:1], augment=train_augmentations())[0]
    print("one training sample: image", tuple(image.shape), image.dtype, "mask", tuple(mask.shape),
          "values", sorted(mask.unique().tolist()))

    summary = split_summary(split)
    summary["near_duplicate_groups"] = len(split["near_duplicate_groups"])
    summary["images_in_near_duplicate_groups"] = sum(len(g) for g in split["near_duplicate_groups"])
    summary["largest_group"] = max((len(g) for g in split["near_duplicate_groups"]), default=1)
    (config.RESULTS_DIR / "data_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
