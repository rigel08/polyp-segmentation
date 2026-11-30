"""Dice + binary cross-entropy (BCE) loss.

Why two terms?

* **BCE** scores every pixel on its own and averages. It gives smooth, well-behaved gradients,
  but if a polyp covers 3% of the image, the other 97% dominates the average: a model that says
  "no polyp anywhere" already gets a low loss.
* **Soft Dice** scores the *overlap* between the predicted region and the true region,
  2|P n T| / (|P| + |T|). Background pixels that are correctly ignored do not enter the formula,
  so missing a small polyp costs the same as missing a large one. Its gradients can be noisy
  early on, which BCE steadies.
"""

import torch
import torch.nn.functional as F
from torch import nn


def soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    """1 - Dice, computed per image on probabilities (not thresholded), then averaged.

    Probabilities are used because a hard threshold has zero gradient almost everywhere.
    ``smooth`` avoids 0/0 when both prediction and target are empty.
    """
    probs = torch.sigmoid(logits)
    dims = (1, 2, 3)  # sum over channel, height, width; keep the batch dimension
    intersection = (probs * targets).sum(dims)
    total = probs.sum(dims) + targets.sum(dims)
    dice = (2 * intersection + smooth) / (total + smooth)
    return 1 - dice.mean()


class DiceBCELoss(nn.Module):
    """BCE + soft Dice, equally weighted."""

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # "with_logits" applies the sigmoid inside the loss in a numerically stable way.
        bce = F.binary_cross_entropy_with_logits(logits, targets)
        return bce + soft_dice_loss(logits, targets)
