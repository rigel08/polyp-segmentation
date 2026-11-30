"""External validation: score the finished models on polyp images from other sources.

    python -m src.external                          # all runs, plain and with TTA
    python -m src.external --runs resnet34_strongaug --exploratory

Nothing is trained or chosen here. Every threshold comes from Kvasir-SEG **validation**
(results/runs/<run>/metrics*.json), and the model put forward is the one already chosen there.

Data: the ``TestDataset`` folder released with PraNet (Fan et al., MICCAI 2020), unpacked into
data/external/TestDataset/<set>/{images,masks}/. Its Kvasir subset is skipped on purpose: it
comes from the same source as our training data and may overlap our training images.

Caveat for every interval printed here: these images are frames from a limited number of videos,
so they are not independent and the true uncertainty is larger than the bootstrap shows.
"""

import argparse
import json

import cv2
import numpy as np
import pandas as pd

from . import config, metrics
from .evaluate import file_suffix, summarise
from .failure import add_properties, analyse, plot_cases
from .plots import use_style
from .predict import Predictor

# folder name -> short description. ETIS is listed first: it is the one furthest from our training
# data (French hospital, higher resolution) and shares no centre with the other sets.
DATASETS = {
    "ETIS-LaribPolypDB": "ETIS-Larib (France)",
    "CVC-ClinicDB": "CVC-ClinicDB, 62-image subset (Barcelona)",
    "CVC-ColonDB": "CVC-ColonDB (Spain)",
    "CVC-300": "CVC-300 (all 60 also in CVC-ColonDB)",
}
PRIMARY = "ETIS-LaribPolypDB"
RUNS = ("scratch", "resnet34", "resnet34_noimagenet")


def list_ids(dataset: str) -> list[str]:
    """Ids look like 'ETIS-LaribPolypDB/12'. Every image must have a mask and vice versa."""
    folder = config.EXTERNAL_DIR / dataset
    images = {p.stem: p for p in (folder / "images").glob("*.*") if not p.name.startswith(".")}
    masks = {p.stem for p in (folder / "masks").glob("*.*") if not p.name.startswith(".")}
    if not images:
        raise FileNotFoundError(f"no images in {folder / 'images'}")
    if set(images) != masks:
        raise ValueError(f"{dataset}: images and masks do not match")
    return [f"{dataset}/{stem}" for stem in sorted(images, key=lambda s: (len(s), s))]


def _read(image_id: str, kind: str, flag: int) -> np.ndarray:
    dataset, stem = image_id.split("/")
    path = next((config.EXTERNAL_DIR / dataset / kind).glob(f"{stem}.*"))
    array = cv2.imread(str(path), flag)
    if array is None:
        raise OSError(f"cannot read {path}")
    return array


def load_image(image_id: str) -> np.ndarray:
    return cv2.cvtColor(_read(image_id, "images", cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def load_mask(image_id: str) -> np.ndarray:
    return (_read(image_id, "masks", cv2.IMREAD_GRAYSCALE) > 127).astype(np.uint8)


def score(predictor: Predictor, ids: list[str], threshold: float, transform=None) -> pd.DataFrame:
    """Same per-image scoring as src.evaluate, at the original resolution."""
    rows = []
    for image_id in ids:
        image, truth = load_image(image_id), load_mask(image_id)
        if image.shape[:2] != truth.shape:
            raise ValueError(f"{image_id}: image {image.shape[:2]} and mask {truth.shape} differ in size")
        if transform is not None:
            image = transform(image)
        prob = predictor.predict_prob(image)
        pred = prob > threshold
        tp, fp, fn = metrics.confusion_counts(pred, truth)
        at_half = metrics.segmentation_scores(*metrics.confusion_counts(prob > 0.5, truth))
        rows.append({
            "id": image_id, "tp": tp, "fp": fp, "fn": fn,
            **metrics.segmentation_scores(tp, fp, fn),
            "dice_at_0.5": at_half["dice"],
            "true_area_pct": 100 * float(truth.mean()),
            "pred_area_pct": 100 * float(pred.mean()),
        })
    return pd.DataFrame(rows)


def kvasir_table(run: str, tta: bool) -> pd.DataFrame:
    name = "test_per_image_tta.csv" if tta else "test_per_image.csv"
    return pd.read_csv(config.RESULTS_DIR / "runs" / run / name)


def size_bins(tables: dict[str, pd.DataFrame], edges: list[float]) -> list[dict]:
    """Dice in three size bins whose edges are fixed by the Kvasir test thirds.

    Using the same edges everywhere separates "this set has smaller polyps" from
    "the model does worse on polyps of the same size".
    """
    names = (f"small (<= {edges[0]:.1f}%)", f"medium", f"large (> {edges[1]:.1f}%)")
    out = []
    for dataset, table in tables.items():
        which = np.digitize(table.true_area_pct, edges, right=True)
        for i, name in enumerate(names):
            values = table.dice[which == i].to_numpy()
            row = {"dataset": dataset, "bin": name, "bin_index": i, "n": int(len(values))}
            if len(values):
                row |= {"mean_dice": float(values.mean()), "ci95": list(metrics.bootstrap_mean_ci(values)),
                        "dice_below_0.5": int((values < 0.5).sum())}
            out.append(row)
    return out


def distinct_scenes(ordered: pd.DataFrame, count: int, limit: float = 0.9) -> pd.DataFrame:
    """The first ``count`` rows whose pictures do not look nearly the same as an earlier pick.

    Several frames can show one polyp moments apart; a figure of six such frames shows one case.
    Similarity is the correlation between small grey thumbnails.
    """
    picked, thumbs = [], []
    for index, row in ordered.iterrows():
        grey = cv2.cvtColor(load_image(row.id), cv2.COLOR_RGB2GRAY)
        thumb = cv2.resize(grey, (32, 32), interpolation=cv2.INTER_AREA).astype(float).ravel()
        thumb = (thumb - thumb.mean()) / np.linalg.norm(thumb - thumb.mean())
        if all(float(thumb @ other) < limit for other in thumbs):
            picked.append(index)
            thumbs.append(thumb)
        if len(picked) == count:
            break
    return ordered.loc[picked]


def evaluate_run(run: str, tta: bool, ids: dict[str, list[str]], out_dir) -> tuple[list[dict], dict]:
    suffix = file_suffix(tta)
    threshold = json.loads((config.RESULTS_DIR / "runs" / run / f"metrics{suffix}.json").read_text())["threshold"]
    predictor = Predictor(config.CHECKPOINT_DIR / f"{run}.pt", tta=tta)
    kvasir = kvasir_table(run, tta)
    reference = summarise(kvasir)
    rows = [{"run": run, "tta": tta, "dataset": "Kvasir-SEG test", "threshold": threshold, **reference}]
    tables = {"Kvasir-SEG test": kvasir}
    for dataset, dataset_ids in ids.items():
        table = score(predictor, dataset_ids, threshold)
        table.to_csv(out_dir / f"{run}{suffix}_{dataset}.csv", index=False)
        tables[dataset] = table
        rows.append({"run": run, "tta": tta, "dataset": dataset, "threshold": threshold, **summarise(table),
                     "dice_minus_kvasir": metrics.unpaired_bootstrap_difference(table.dice, kvasir.dice)})
        dice = rows[-1]["per_image_dice"]
        print(f"{run}{suffix:<5} {dataset:<20} Dice {dice['mean']:.3f} "
              f"[{dice['ci95'][0]:.3f}, {dice['ci95'][1]:.3f}]", flush=True)
    return rows, tables


def markdown_table(rows: list[dict]) -> str:
    from .plots import MODEL_LABELS

    lines = ["| Model | Images from | n | Dice (95% CI) | IoU (95% CI) | Dice change from Kvasir (95% CI) "
             "| Recall | Precision | Dice < 0.5 |",
             "|---|---|---:|---|---|---|---:|---:|---:|"]
    for r in rows:
        d, i = r["per_image_dice"], r["per_image_iou"]
        change = r.get("dice_minus_kvasir")
        change_text = "reference" if change is None else (
            f"{change['mean_difference']:+.3f} ({change['ci95'][0]:+.3f} to {change['ci95'][1]:+.3f})")
        lines.append(
            f"| {MODEL_LABELS.get(r['run'], r['run'])}{' + TTA' if r['tta'] else ''} "
            f"| {DATASETS.get(r['dataset'], r['dataset'])} | {r['n_images']} "
            f"| {d['mean']:.3f} ({d['ci95'][0]:.3f} to {d['ci95'][1]:.3f}) "
            f"| {i['mean']:.3f} ({i['ci95'][0]:.3f} to {i['ci95'][1]:.3f}) | {change_text} "
            f"| {r['pixel_pooled']['recall']['value']:.3f} | {r['pixel_pooled']['precision']['value']:.3f} "
            f"| {r['images_dice_below_0.5']} / {r['n_images']} |")
    return "\n".join(lines) + "\n"


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", default=list(RUNS))
    parser.add_argument("--exploratory", action="store_true",
                        help="write to results/external_exploratory/ and skip the failure analysis")
    args = parser.parse_args(argv)
    out_dir = config.RESULTS_DIR / ("external_exploratory" if args.exploratory else "external")
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = {name: list_ids(name) for name in DATASETS}
    print({name: len(v) for name, v in ids.items()})

    selected = json.loads((config.RESULTS_DIR / "summary.json").read_text())["selected"]
    kvasir_selected = kvasir_table(selected["run_name"], selected["tta"])
    edges = [float(x) for x in kvasir_selected.true_area_pct.quantile([1 / 3, 2 / 3])]

    rows, report = [], {"selected_on_kvasir_validation": selected, "size_bin_edges_pct": edges}
    for run in args.runs:
        for tta in (False, True):
            run_rows, tables = evaluate_run(run, tta, ids, out_dir)
            rows += run_rows
            if run == selected["run_name"] and tta == selected["tta"] and not args.exploratory:
                report["size_bins"] = size_bins(tables, edges)
                # Failure analysis of the shipped model on the new images.
                use_style()
                loaders = (load_image, load_mask)
                predictor = Predictor(config.CHECKPOINT_DIR / f"{run}.pt", tta=tta)
                threshold = run_rows[0]["threshold"]
                report["failure"] = {}
                for dataset in DATASETS:
                    table = add_properties(tables[dataset], loaders)
                    table.to_csv(out_dir / f"failure_{dataset}.csv", index=False)
                    result = analyse(table)
                    result["note"] = "Exploratory: many small subgroups; frames from one video are not independent."
                    result["no_overlap"] = int((table.tp == 0).sum())
                    result["predicted_nothing"] = int(((table.tp + table.fp) == 0).sum())
                    report["failure"][dataset] = result
                    if dataset == PRIMARY:
                        ordered = table.sort_values(["dice", "id"])
                        # Dataset images: kept out of git (see .gitignore), for private study.
                        plot_cases(predictor, distinct_scenes(ordered, 6), threshold,
                                   "Worst ETIS-Larib cases (near-identical frames skipped)",
                                   "external_cases_worst.png", loaders)
                        plot_cases(predictor, distinct_scenes(ordered[::-1], 6), threshold, "Best ETIS-Larib cases",
                                   "external_cases_best.png", loaders)
    report["runs"] = rows
    (out_dir / "external.json").write_text(json.dumps(report, indent=1))
    (out_dir / "comparison.md").write_text(markdown_table(rows))


if __name__ == "__main__":
    main()
