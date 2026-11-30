"""Paths, fixed settings, seeding and device choice. Everything else imports from here."""

import os
import random
from pathlib import Path

# albumentations checks PyPI for a newer version on import; turn that off (must be set first).
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw" / "Kvasir-SEG"
IMAGE_DIR = DATA_DIR / "images"
MASK_DIR = DATA_DIR / "masks"
EXTERNAL_DIR = ROOT / "data" / "external" / "TestDataset"
SPLIT_FILE = ROOT / "splits" / "split.json"
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results"
FIGURE_DIR = RESULTS_DIR / "figures"
EXPORT_DIR = ROOT / "exports"

SEED = 42
# Network input is IMAGE_SIZE x IMAGE_SIZE. Must be divisible by 32 because the ResNet encoder
# halves the image five times. 256 (not 352) keeps a training run on an 8 GB M2 within ~30 min.
IMAGE_SIZE = 256

# The statistics the ImageNet-pretrained encoder was trained with. The scratch U-Net gets the
# same normalisation so that both models see identical inputs.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_device() -> torch.device:
    """Apple GPU (MPS) if present, else NVIDIA GPU (CUDA), else CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def set_seed(seed: int = SEED) -> None:
    """Seed every random number generator we use.

    This makes the split, weight initialisation, shuffling and augmentation repeatable.
    GPU kernels (MPS in particular) are still not guaranteed to be bit-for-bit identical.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds MPS and CUDA
