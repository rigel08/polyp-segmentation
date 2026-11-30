"""Exercise: what would a plain random split have done?   python -m exercises.leakage

Splits the same 1,000 images at random (ignoring repeat views) with several seeds and counts how
many repeat-view groups end up on both sides.
"""

import numpy as np

from src.data import list_ids, load_split

ids = list_ids()
groups = load_split()["near_duplicate_groups"]
print(f"{len(groups)} repeat-view groups, {sum(map(len, groups))} images in them")
for seed in range(5):
    order = np.random.default_rng(seed).permutation(ids)
    where = {i: ("test" if k < 100 else "val" if k < 200 else "train") for k, i in enumerate(order)}
    crossing = [g for g in groups if len({where[i] for i in g}) > 1]
    test_with_twin = sum(1 for g in crossing for i in g
                         if where[i] == "test" and any(where[j] == "train" for j in g))
    print(f"seed {seed}: {len(crossing)} groups split apart; "
          f"{test_with_twin} of 100 test images have a repeat view in training")
