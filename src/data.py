"""Loading Kvasir-SEG, the fixed train/val/test split, preprocessing and augmentation.

``python -m src.data``  creates ``splits/split.json`` (only if it does not exist yet).
"""

import argparse
import json
from datetime import date

import cv2

from . import config  # noqa: F401  (sets environment variables before albumentations loads)

import albumentations as A
import numpy as np
import torch
from torch.utils.data import Dataset

from . import duplicates

SPLIT_SIZES = {"test": 100, "val": 100}  # everything else is training (800)


def list_ids() -> list[str]:
    """Sorted image IDs. Fails early with a clear message if the data is missing."""
    ids = sorted(p.stem for p in config.IMAGE_DIR.glob("*.jpg"))
    if not ids:
        raise FileNotFoundError(
            f"No images in {config.IMAGE_DIR}. Download kvasir-seg.zip from "
            "https://datasets.simula.no/kvasir-seg/ and unzip it into data/raw/."
        )
    missing = [i for i in ids if not (config.MASK_DIR / f"{i}.jpg").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} images have no mask, e.g. {missing[0]}")
    return ids


def load_image(image_id: str) -> np.ndarray:
    """RGB uint8 array (H, W, 3) at the original resolution."""
    bgr = cv2.imread(str(config.IMAGE_DIR / f"{image_id}.jpg"), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(image_id)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)  # OpenCV loads blue-green-red


def load_mask(image_id: str) -> np.ndarray:
    """Binary uint8 array (H, W) with values 0 and 1.

    The masks are stored as JPEG, a lossy format, so "white" and "black" pixels are not exactly
    255 and 0. Thresholding at the midpoint turns them back into a clean binary mask.
    """
    gray = cv2.imread(str(config.MASK_DIR / f"{image_id}.jpg"), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(image_id)
    return (gray > 127).astype(np.uint8)


# --- preprocessing: used by training, evaluation, export and the app alike ------------------

def resize_image(image: np.ndarray, size: int = config.IMAGE_SIZE) -> np.ndarray:
    """Squash to size x size. INTER_AREA averages pixels, which avoids aliasing when shrinking."""
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def resize_mask(mask: np.ndarray, size: int = config.IMAGE_SIZE) -> np.ndarray:
    """Nearest-neighbour keeps the mask strictly 0/1 (no invented in-between values)."""
    return cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)


def to_tensor(image: np.ndarray) -> torch.Tensor:
    """uint8 (H, W, 3) -> normalised float tensor (3, H, W)."""
    x = image.astype(np.float32) / 255.0
    x = (x - np.float32(config.IMAGENET_MEAN)) / np.float32(config.IMAGENET_STD)
    return torch.from_numpy(x.transpose(2, 0, 1))


def train_augmentations(seed: int = config.SEED, strength: str = "standard") -> A.Compose:
    """Random changes applied to training images. Geometry moves image and mask together.

    * Flips and 90-degree rotations: a colonoscope has no fixed "up", so these are realistic.
    * Scale / shift / rotate: distance and angle between camera and polyp vary.
    * Colour jitter: lighting and white balance differ between procedures (image only).
    * Blur and noise: motion and sensor noise (image only).

    ``strength="strong"`` (an exploratory run for images from other centres) widens the colour
    changes and adds gamma and resolution changes. ``"standard"`` is what the main results used.
    """
    strong = strength == "strong"
    colour = (A.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.05, p=0.8) if strong
              else A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02, p=0.7))
    extra = [A.RandomGamma(gamma_limit=(70, 140), p=0.4),
             A.Downscale(scale_range=(0.5, 0.9), p=0.3)] if strong else []
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(scale=(0.75, 1.25), translate_percent=(-0.1, 0.1), rotate=(-30, 30), p=0.7),
            colour,
            *extra,
            A.GaussianBlur(blur_limit=(3, 5), p=0.2),
            A.GaussNoise(std_range=(0.01, 0.05), p=0.2),
        ],
        seed=seed,
    )


class PolypDataset(Dataset):
    """Resizes every image once, keeps them in memory, augments on the fly.

    800 training images at 256x256 take about 200 MB, and skipping JPEG decoding every epoch
    makes training noticeably faster. Because everything happens in one process (no DataLoader
    workers), augmentation is repeatable from the seed.
    """

    def __init__(self, ids: list[str], size: int = config.IMAGE_SIZE, augment: A.Compose | None = None):
        self.ids = list(ids)
        self.images = np.stack([resize_image(load_image(i), size) for i in self.ids])
        self.masks = np.stack([resize_mask(load_mask(i), size) for i in self.ids])
        self.augment = augment

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image, mask = self.images[index], self.masks[index]
        if self.augment is not None:
            out = self.augment(image=image, mask=mask)
            image, mask = out["image"], out["mask"]
        mask_tensor = torch.from_numpy(np.ascontiguousarray(mask)).float().unsqueeze(0)
        return to_tensor(np.ascontiguousarray(image)), mask_tensor


# --- the fixed split -------------------------------------------------------------------------

def make_split(seed: int = config.SEED) -> dict:
    """Seeded 80/10/10 split that never separates images showing the same scene."""
    ids = list_ids()
    print(f"Looking for repeat views among {len(ids)} images (several minutes)...")
    matches = duplicates.match_all_pairs([config.IMAGE_DIR / f"{i}.jpg" for i in ids], seed=seed)
    linked = [(a, b) for inliers, a, b in matches if inliers >= duplicates.MIN_INLIERS]
    groups = duplicates.connected_groups(len(ids), linked)

    rng = np.random.default_rng(seed)
    split: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for g in rng.permutation(len(groups)):
        members = [ids[i] for i in groups[g]]
        # A whole group goes into one split: test first, then validation, the rest is training.
        for name, size in SPLIT_SIZES.items():
            if len(split[name]) + len(members) <= size:
                split[name].extend(members)
                break
        else:
            split["train"].extend(members)

    return {
        "seed": seed,
        "created": date.today().isoformat(),
        "method": (
            "Random split of whole near-duplicate groups (ORB matches + RANSAC, "
            f">= {duplicates.MIN_INLIERS} inliers). No patient IDs exist, so patient-level "
            "separation cannot be guaranteed."
        ),
        "near_duplicate_pairs": len(linked),
        "near_duplicate_groups": sorted(sorted(ids[i] for i in g) for g in groups if len(g) > 1),
        **{name: sorted(members) for name, members in split.items()},
    }


def load_split() -> dict:
    if not config.SPLIT_FILE.exists():
        raise FileNotFoundError(f"{config.SPLIT_FILE} not found. Run: python -m src.data")
    return json.loads(config.SPLIT_FILE.read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description="Create the fixed train/val/test split.")
    parser.add_argument("--force", action="store_true", help="overwrite an existing split (changes all results)")
    args = parser.parse_args()
    if config.SPLIT_FILE.exists() and not args.force:
        split = load_split()
        print(f"{config.SPLIT_FILE} already exists; leaving it unchanged.")
    else:
        split = make_split()
        config.SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
        config.SPLIT_FILE.write_text(json.dumps(split, indent=1))
        print(f"Wrote {config.SPLIT_FILE.relative_to(config.ROOT)}")
    print({name: len(split[name]) for name in ("train", "val", "test")},
          f"| repeat-view groups: {len(split['near_duplicate_groups'])}")


if __name__ == "__main__":
    main()
