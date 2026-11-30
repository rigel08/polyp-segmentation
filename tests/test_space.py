"""The Spaces demo (ONNX, NumPy) must give the same masks as the measured PyTorch path."""

import importlib.util

import numpy as np
import pytest
import torch

from src import config
from src.data import load_image, load_split
from src.predict import Predictor

SPACE_DIR = config.ROOT / "space"
CHECKPOINT = config.CHECKPOINT_DIR / "resnet34.pt"


@pytest.mark.skipif(not ((SPACE_DIR / "model.onnx").exists() and CHECKPOINT.exists()
                         and config.IMAGE_DIR.exists()), reason="needs model files and dataset")
def test_space_matches_project_predictor():
    spec = importlib.util.spec_from_file_location("space_app", SPACE_DIR / "app.py")
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    predictor = Predictor(CHECKPOINT, device=torch.device("cpu"), tta=app.CONFIG["tta"])
    for image_id in load_split()["val"][:5]:
        image = load_image(image_id)
        ours, theirs = predictor.predict_prob(image), app.predict_prob(image)
        assert np.abs(ours - theirs).max() < 1e-3
        assert np.mean((ours > app.THRESHOLD) != (theirs > app.THRESHOLD)) < 1e-4
