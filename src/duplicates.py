"""Find images that show the same scene, so they can be kept on the same side of the split.

Kvasir-SEG has no patient IDs, and a random split can put two frames of one polyp, taken seconds
apart, into train and test. The model could then score well by memorising.

Method (classical computer vision, no learning):

1. ORB finds distinctive points (vessel branches, texture corners) in each image and describes
   each with a 256-bit code.
2. For every pair of images, keep point matches that are clearly better than the runner-up
   (Lowe's ratio test).
3. RANSAC looks for one rotation + scale + shift that explains many matches at once. The number
   of matches that agree ("inliers") is the evidence that both images show the same surface.

Burnt-in text and black borders are masked out, otherwise every image with the same on-screen
overlay would "match". This finds repeat views; it cannot find two different polyps of the same
patient, so some leakage risk remains.
"""

from pathlib import Path

import cv2
import numpy as np

MAX_SIDE = 480
N_FEATURES = 500
RATIO = 0.8  # Lowe ratio test: best match distance must be < RATIO x second best
MIN_CANDIDATE_MATCHES = 10  # skip RANSAC for pairs with fewer good matches than this
MIN_INLIERS_SAVED = 8  # weakest pairs worth reporting at all
# Inliers needed to link two images. Judged by eye on contact sheets of candidate pairs: some pairs
# with only 8 inliers clearly show the same scene, while other low-scoring pairs clearly do not. A
# wrong link only forces two images into the same split; a missed link can leak. So link generously.
MIN_INLIERS = 8


def _features(path: Path, orb) -> tuple[np.ndarray, np.ndarray | None]:
    gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    scale = MAX_SIDE / max(gray.shape)
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    h, w = gray.shape
    mask = (gray > 20).astype(np.uint8) * 255  # ignore the black frame and black boxes
    mask = cv2.erode(mask, np.ones((15, 15), np.uint8))  # ...and their sharp edges
    mask[int(0.15 * h) : int(0.85 * h), : int(0.30 * w)] = 0  # burnt-in date / patient text
    keypoints, descriptors = orb.detectAndCompute(gray, mask)
    points = np.float32([k.pt for k in keypoints]).reshape(-1, 2)
    return points, descriptors


def match_all_pairs(paths: list[Path], seed: int = 42, progress: bool = True) -> list[tuple[int, int, int]]:
    """Return (inliers, index_a, index_b) for every pair with at least 8 geometric inliers.

    About 500,000 pairs for 1,000 images; takes several minutes on a CPU.
    """
    cv2.setRNGSeed(seed)  # RANSAC is random
    orb = cv2.ORB_create(nfeatures=N_FEATURES, fastThreshold=10)
    features = [_features(p, orb) for p in paths]
    found = []
    for a in range(len(paths)):
        points_a, desc_a = features[a]
        for b in range(a + 1, len(paths)):
            points_b, desc_b = features[b]
            if desc_a is None or desc_b is None or min(len(desc_a), len(desc_b)) < MIN_CANDIDATE_MATCHES:
                continue
            distance, neighbour = cv2.batchDistance(desc_a, desc_b, cv2.CV_32S, normType=cv2.NORM_HAMMING, K=2)
            good = np.flatnonzero(distance[:, 0] < RATIO * distance[:, 1])
            if len(good) < MIN_CANDIDATE_MATCHES:
                continue
            _, inlier_mask = cv2.estimateAffinePartial2D(
                points_a[good], points_b[neighbour[good, 0]], method=cv2.RANSAC, ransacReprojThreshold=5.0
            )
            if inlier_mask is None:
                continue
            # Count distinct target points, so many-to-one matches cannot inflate the score.
            inliers = len(np.unique(neighbour[good, 0][inlier_mask.ravel() > 0]))
            if inliers >= MIN_INLIERS_SAVED:
                found.append((inliers, a, b))
        if progress and a % 100 == 0:
            print(f"  matching image {a}/{len(paths)} ({len(found)} candidate pairs)", flush=True)
    return found


def connected_groups(n_items: int, pairs: list[tuple[int, int]]) -> list[list[int]]:
    """Union-find: merge items linked by any chain of pairs. Returns every group, singles too."""
    parent = list(range(n_items))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]  # shorten the chain as we walk it
            i = parent[i]
        return i

    for a, b in pairs:
        parent[root(a)] = root(b)
    groups: dict[int, list[int]] = {}
    for i in range(n_items):
        groups.setdefault(root(i), []).append(i)
    return list(groups.values())
