"""Shared plotting style and image overlays, so every figure looks and reads the same."""

import cv2
import matplotlib

matplotlib.use("Agg")  # write PNG files; no window needed
import matplotlib.pyplot as plt
import numpy as np

# Colour-blind-checked categorical colours. Each model keeps its colour in every figure.
MODEL_COLORS = {"scratch": "#2a78d6", "resnet34": "#eb6834", "resnet34_noimagenet": "#1baf7a"}
MODEL_LABELS = {
    "scratch": "Small U-Net (from scratch)",
    "resnet34": "ResNet34 U-Net (ImageNet)",
    "resnet34_noimagenet": "ResNet34 U-Net (random init)",
    "resnet34_strongaug": "ResNet34 U-Net (ImageNet, strong augmentation)",
    "resnet34_colourfix": "ResNet34 U-Net (ImageNet) + colour transfer",
}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

# Overlay colours (RGB).
TRUTH_COLOR = (0, 230, 60)  # ground truth: green outline
PRED_COLOR = (40, 90, 255)  # prediction: blue fill and outline


def use_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "axes.titlesize": 11,
            "axes.titlecolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "legend.frameon": False,
            "font.size": 10,
            "lines.linewidth": 2,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def overlay(image: np.ndarray, pred: np.ndarray | None = None, truth: np.ndarray | None = None,
            alpha: float = 0.35) -> np.ndarray:
    """Draw masks on an RGB uint8 image. Returns a new image.

    Line thickness scales with image size so outlines stay visible after figures are shrunk.
    """
    out = image.copy()
    thickness = max(2, round(max(image.shape[:2]) / 200))
    if pred is not None:
        region = pred.astype(bool)
        tint = np.asarray(PRED_COLOR, dtype=np.float32)
        out[region] = ((1 - alpha) * out[region] + alpha * tint).astype(np.uint8)
        _outline(out, region, PRED_COLOR, thickness)
    if truth is not None:
        _outline(out, truth.astype(bool), TRUTH_COLOR, thickness)
    return out


def _outline(canvas: np.ndarray, mask: np.ndarray, color, thickness: int) -> None:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(canvas, contours, -1, color, thickness)


def square(image: np.ndarray, side: int = 320) -> np.ndarray:
    """Resize to a square thumbnail so that image grids line up."""
    return cv2.resize(image, (side, side), interpolation=cv2.INTER_AREA)
