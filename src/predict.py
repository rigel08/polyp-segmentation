"""One inference path, shared by evaluation, failure analysis, export and the app.

Keeping a single path guarantees that the app does exactly what was measured.

    image (any size) -> resize to 256 -> normalise -> model -> sigmoid
                     -> resize probabilities back to the original size -> threshold
"""

from pathlib import Path

import cv2
import numpy as np
import torch

from . import config
from .data import resize_image, to_tensor
from .models import load_checkpoint

# Test-time augmentation: the four flip combinations, as the tensor dimensions to flip.
FLIPS = ((), (3,), (2,), (2, 3))  # none, left-right, up-down, both


class Predictor:
    def __init__(self, checkpoint_path: str | Path, device: torch.device | None = None, tta: bool = False):
        self.device = device or config.get_device()
        self.model, self.checkpoint = load_checkpoint(checkpoint_path, self.device)
        self.size = self.checkpoint["config"]["image_size"]
        self.tta = tta

    @torch.no_grad()
    def predict_small(self, image: np.ndarray) -> np.ndarray:
        """Probability map at network resolution (size x size) for one RGB uint8 image."""
        x = to_tensor(resize_image(image, self.size)).unsqueeze(0).to(self.device)
        flips = FLIPS if self.tta else FLIPS[:1]
        total = 0
        for dims in flips:
            if dims:
                # flip the input, predict, flip the prediction back, so all views line up
                prob = torch.sigmoid(self.model(torch.flip(x, dims))).flip(dims)
            else:
                prob = torch.sigmoid(self.model(x))
            total = total + prob
        return (total / len(flips))[0, 0].cpu().numpy()

    def predict_prob(self, image: np.ndarray) -> np.ndarray:
        """Probability map at the **original** image resolution, float32 in [0, 1]."""
        height, width = image.shape[:2]
        return cv2.resize(self.predict_small(image), (width, height), interpolation=cv2.INTER_LINEAR)
