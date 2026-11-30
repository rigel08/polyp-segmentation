"""Fill ``space/`` with the selected model's ONNX file and its settings.

    python -m src.export_onnx --run-names resnet34   # first, if exports/ is empty
    python -m src.build_space

Reads the choice made on validation (results/summary.json); chooses nothing itself.
"""

import json
import shutil

from . import config

SPACE_DIR = config.ROOT / "space"


def main() -> None:
    selected = json.loads((config.RESULTS_DIR / "summary.json").read_text())["selected"]
    run = selected["run_name"]
    onnx_path = config.EXPORT_DIR / f"{run}.onnx"
    if not onnx_path.exists():
        raise FileNotFoundError(f"{onnx_path} missing. Run: python -m src.export_onnx --run-names {run}")
    shutil.copy(onnx_path, SPACE_DIR / "model.onnx")
    notes_file = SPACE_DIR / "notes.md"
    settings = {
        "model": selected["label"], "image_size": config.IMAGE_SIZE,
        "threshold": selected["threshold"], "tta": selected["tta"],
        "mean": config.IMAGENET_MEAN, "std": config.IMAGENET_STD,
        "notes": notes_file.read_text() if notes_file.exists() else "",
    }
    (SPACE_DIR / "model_config.json").write_text(json.dumps(settings, indent=1))
    print(f"space/ now serves {selected['label']} at threshold {selected['threshold']}")


if __name__ == "__main__":
    main()
