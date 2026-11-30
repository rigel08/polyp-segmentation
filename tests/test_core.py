"""Fast checks of the pieces that would silently corrupt results if wrong.

    python -m pytest -q
"""

import numpy as np
import pytest
import torch

from src import config, duplicates, metrics
from src.data import load_split
from src.losses import DiceBCELoss, soft_dice_loss
from src.models import UNet, build_model
from src.predict import FLIPS


def test_scores_on_a_known_example():
    truth = np.zeros((10, 10))
    truth[:, :4] = 1  # 40 polyp pixels
    pred = np.zeros((10, 10))
    pred[:, 2:6] = 1  # 40 predicted, 20 of them correct
    scores = metrics.segmentation_scores(*metrics.confusion_counts(pred, truth))
    assert scores["dice"] == pytest.approx(0.5)
    assert scores["iou"] == pytest.approx(1 / 3)
    assert scores["precision"] == pytest.approx(0.5)
    assert scores["recall"] == pytest.approx(0.5)


def test_empty_cases():
    assert metrics.segmentation_scores(0, 0, 0)["dice"] == 1.0
    assert metrics.segmentation_scores(0, 5, 0)["dice"] == 0.0
    assert metrics.segmentation_scores(0, 0, 5)["dice"] == 0.0


def test_bootstrap_interval_contains_the_mean():
    values = np.random.default_rng(1).uniform(0.5, 1.0, 100)
    low, high = metrics.bootstrap_mean_ci(values)
    assert low < values.mean() < high
    assert metrics.bootstrap_mean_ci(np.full(20, 0.7)) == pytest.approx((0.7, 0.7))


def test_loss_rewards_correct_masks():
    target = torch.zeros(2, 1, 32, 32)
    target[:, :, 8:16, 8:16] = 1
    good = (target * 2 - 1) * 20  # confident and correct logits
    assert DiceBCELoss()(good, target) < 0.01
    assert DiceBCELoss()(-good, target) > 1.0


def test_predicting_nothing_is_cheap_for_bce_but_not_for_dice():
    target = torch.zeros(1, 1, 100, 100)
    target[:, :, :10, :20] = 1  # polyp covers 2% of the image
    nothing = torch.full_like(target, -5.0)  # "no polyp anywhere", fairly confident
    bce = torch.nn.functional.binary_cross_entropy_with_logits(nothing, target)
    assert bce < 0.12
    assert soft_dice_loss(nothing, target) > 0.9


@pytest.mark.parametrize("name", ["scratch", "resnet34"])
def test_output_has_one_logit_per_pixel(name):
    model = build_model(name, pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.zeros(2, 3, 256, 256)).shape == (2, 1, 256, 256)


def test_unet_skip_connections_need_divisible_sizes():
    with torch.no_grad():
        assert UNet(base=8).eval()(torch.zeros(1, 3, 64, 96)).shape == (1, 1, 64, 96)


def test_tta_flips_undo_themselves():
    x = torch.arange(24.0).reshape(1, 1, 4, 6)
    for dims in FLIPS[1:]:
        assert torch.equal(torch.flip(torch.flip(x, dims), dims), x)


def test_groups_follow_chains_of_pairs():
    groups = duplicates.connected_groups(5, [(0, 1), (1, 3)])
    assert sorted(sorted(g) for g in groups) == [[0, 1, 3], [2], [4]]


@pytest.mark.skipif(not config.SPLIT_FILE.exists(), reason="split not created yet")
def test_split_is_disjoint_and_keeps_groups_together():
    split = load_split()
    sets = [set(split[n]) for n in ("train", "val", "test")]
    assert [len(s) for s in sets] == [800, 100, 100]
    assert len(set.union(*sets)) == 1000
    for group in split["near_duplicate_groups"]:
        assert sum(bool(set(group) & s) for s in sets) == 1
