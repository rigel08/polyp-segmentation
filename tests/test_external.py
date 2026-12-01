"""Checks for the external-validation helpers. No dataset or model files needed."""

import numpy as np
import pandas as pd

from src import metrics
from src.colour_fix import lab_stats, make_transform
from src.external import size_bins


def test_unpaired_difference_of_two_constant_sets():
    result = metrics.unpaired_bootstrap_difference(np.full(30, 0.6), np.full(50, 0.9))
    assert np.isclose(result["mean_difference"], -0.3)
    assert np.allclose(result["ci95"], [-0.3, -0.3])


def test_size_bins_use_the_given_edges():
    table = pd.DataFrame({"true_area_pct": [1.0, 5.0, 10.0, 40.0], "dice": [0.2, 0.4, 0.6, 0.8]})
    rows = size_bins({"set": table}, [5.0, 20.0])
    assert [r["n"] for r in rows] == [2, 1, 1]  # a value on an edge goes in the lower bin
    assert np.isclose(rows[0]["mean_dice"], 0.3)


def test_colour_transfer_keeps_size_and_black_frame():
    image = np.random.default_rng(0).integers(60, 200, (64, 64, 3)).astype(np.uint8)
    image[:8] = 0  # the black border around an endoscope view
    out = make_transform(*lab_stats(image)[2:])(image)
    assert out.shape == image.shape and out.dtype == np.uint8
    assert np.array_equal(out[:8], image[:8])
