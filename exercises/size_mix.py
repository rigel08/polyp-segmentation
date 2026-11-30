"""How much of the drop on another source comes from it having smaller polyps?

    python -m exercises.size_mix

Re-weights each source's per-size-bin Dice to the Kvasir test size mix. Reads saved results only.
"""

import json

from src import config

report = json.loads((config.RESULTS_DIR / "external" / "external.json").read_text())
rows = report["size_bins"]
kvasir = {r["bin_index"]: r["n"] for r in rows if r["dataset"] == "Kvasir-SEG test"}
total = sum(kvasir.values())
print("bin edges (share of image, %):", [round(e, 1) for e in report["size_bin_edges_pct"]])
print(f"{'images from':<20}{'own size mix':>14}{'Kvasir size mix':>18}{'images per bin':>20}")
for dataset in dict.fromkeys(r["dataset"] for r in rows):
    bins = [r for r in rows if r["dataset"] == dataset]
    own = sum(r["n"] * r.get("mean_dice", 0) for r in bins) / sum(r["n"] for r in bins)
    standardised = sum(kvasir[r["bin_index"]] / total * r["mean_dice"] for r in bins)
    print(f"{dataset:<20}{own:>14.3f}{standardised:>18.3f}{str([r['n'] for r in bins]):>20}")
