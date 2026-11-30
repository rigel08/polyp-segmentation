"""Segmentation metrics and bootstrap confidence intervals (NumPy only).

For one image, with a binary prediction and a binary ground-truth mask:

    TP = polyp pixels predicted polyp       FP = background pixels predicted polyp
    FN = polyp pixels predicted background  (TN is huge and not used)

    Dice      = 2TP / (2TP + FP + FN)
    IoU       =  TP / ( TP + FP + FN)
    precision =  TP / ( TP + FP)    of the pixels we marked, how many were polyp
    recall    =  TP / ( TP + FN)    of the polyp pixels, how many we marked
"""

import numpy as np

N_BOOTSTRAP = 10_000


def confusion_counts(pred: np.ndarray, target: np.ndarray) -> tuple[int, int, int]:
    """Return (TP, FP, FN) for two boolean/0-1 arrays of the same shape."""
    if pred.shape != target.shape:
        raise ValueError(f"shape mismatch: {pred.shape} vs {target.shape}")
    pred, target = pred.astype(bool), target.astype(bool)
    tp = int(np.count_nonzero(pred & target))
    fp = int(np.count_nonzero(pred & ~target))
    fn = int(np.count_nonzero(~pred & target))
    return tp, fp, fn


def _ratio(numerator: float, denominator: float, empty: float) -> float:
    return numerator / denominator if denominator > 0 else empty


def segmentation_scores(tp: int, fp: int, fn: int) -> dict[str, float]:
    """Dice, IoU, precision and recall from pixel counts.

    Edge cases: if prediction and target are both empty the result is a perfect 1.0.
    If only one of them is empty, the overlap scores are 0.
    """
    both_empty = (tp + fp + fn) == 0
    empty = 1.0 if both_empty else 0.0
    return {
        "dice": _ratio(2 * tp, 2 * tp + fp + fn, empty),
        "iou": _ratio(tp, tp + fp + fn, empty),
        "precision": _ratio(tp, tp + fp, empty),
        "recall": _ratio(tp, tp + fn, empty),
    }


def _resample_indices(n: int, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n) matrix: each row is one resample of image indices, with replacement."""
    return np.random.default_rng(seed).integers(0, n, size=(n_boot, n))


def bootstrap_mean_ci(values, n_boot: int = N_BOOTSTRAP, seed: int = 0) -> tuple[float, float]:
    """95% percentile confidence interval for the mean of per-image values.

    The *image* is the unit that gets resampled, because pixels inside one image are strongly
    correlated; resampling pixels would give absurdly narrow intervals.
    """
    values = np.asarray(values, dtype=float)
    means = values[_resample_indices(len(values), n_boot, seed)].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return float(low), float(high)


def unpaired_bootstrap_difference(a, b, n_boot: int = N_BOOTSTRAP, seed: int = 0) -> dict:
    """mean(a) - mean(b) for two **different** sets of images, with a 95% CI.

    Each set is resampled on its own, because there is no image-by-image pairing between them.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    means_a = a[_resample_indices(len(a), n_boot, seed)].mean(axis=1)
    means_b = b[_resample_indices(len(b), n_boot, seed + 1)].mean(axis=1)
    low, high = np.percentile(means_a - means_b, [2.5, 97.5])
    return {"mean_difference": float(a.mean() - b.mean()), "ci95": [float(low), float(high)]}


def pooled_precision_recall(tp, fp, fn, n_boot: int = N_BOOTSTRAP, seed: int = 0) -> dict:
    """Pixel precision and recall with all test pixels pooled together, plus 95% CIs.

    Pooling weights images by how many pixels they contribute, so large polyps and
    high-resolution images count for more than in a per-image mean. Both views are reported.
    The CI resamples whole images.
    """
    tp, fp, fn = (np.asarray(a, dtype=float) for a in (tp, fp, fn))
    index = _resample_indices(len(tp), n_boot, seed)
    tp_b, fp_b, fn_b = tp[index].sum(1), fp[index].sum(1), fn[index].sum(1)
    out = {}
    for name, other, other_b in (("precision", fp, fp_b), ("recall", fn, fn_b)):
        value = tp.sum() / (tp.sum() + other.sum())
        samples = tp_b / np.maximum(tp_b + other_b, 1)
        low, high = np.percentile(samples, [2.5, 97.5])
        out[name] = {"value": float(value), "ci95": [float(low), float(high)]}
    return out


def paired_bootstrap_difference(a, b, n_boot: int = N_BOOTSTRAP, seed: int = 0) -> dict:
    """Mean of (a - b) over the same images, with a 95% CI.

    Both models are tested on the same images, so compare them image by image. This removes the
    "some images are just harder" variation and is far more sensitive than checking whether two
    separate confidence intervals overlap.
    """
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    low, high = bootstrap_mean_ci(diff, n_boot, seed)
    return {
        "mean_difference": float(diff.mean()),
        "ci95": [low, high],
        "images_a_better": int((diff > 0).sum()),
        "images_b_better": int((diff < 0).sum()),
        "images_tied": int((diff == 0).sum()),
    }
