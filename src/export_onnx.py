"""Export to ONNX, check the exported model agrees with PyTorch, and time it on the CPU.

    python -m src.export_onnx --run-names scratch resnet34

ONNX is a framework-independent model file: it can run in C++, on a hospital workstation or in a
browser without installing PyTorch. An export is only useful if it gives the same answers, so the
two are compared on real test images. Close other heavy programs before timing.
"""

import argparse
import json
import platform
import time

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch

from . import config
from .data import load_image, load_split, resize_image, to_tensor
from .models import load_checkpoint
from .predict import Predictor

N_PARITY = 20
N_TIMING = 100


def export(run_name: str):
    model, checkpoint = load_checkpoint(config.CHECKPOINT_DIR / f"{run_name}.pt", torch.device("cpu"))
    size = checkpoint["config"]["image_size"]
    config.EXPORT_DIR.mkdir(exist_ok=True)
    path = config.EXPORT_DIR / f"{run_name}.onnx"
    torch.onnx.export(model, (torch.zeros(1, 3, size, size),), str(path), input_names=["image"],
                      output_names=["logits"], dynamo=True, external_data=False, verbose=False)
    onnx.checker.check_model(str(path))
    return model, size, path


def timed(function, inputs) -> dict:
    for x in inputs[:5]:  # warm-up: the first calls allocate memory and are slower
        function(x)
    milliseconds = []
    for x in inputs:
        start = time.perf_counter()
        function(x)
        milliseconds.append(1000 * (time.perf_counter() - start))
    return {"median_ms": float(np.median(milliseconds)), "p95_ms": float(np.percentile(milliseconds, 95)),
            "n": len(milliseconds)}


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-names", nargs="+", default=["scratch", "resnet34"])
    args = parser.parse_args(argv)
    test_ids = load_split()["test"]
    report = {"machine": platform.platform(), "torch": torch.__version__, "onnxruntime": ort.__version__,
              "torch_threads": torch.get_num_threads(), "models": {}}

    for run_name in args.run_names:
        model, size, path = export(run_name)
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        tensors = [to_tensor(resize_image(load_image(i), size)).unsqueeze(0) for i in test_ids[:N_TIMING]]

        @torch.no_grad()
        def torch_forward(x):
            return model(x).numpy()

        def ort_forward(x):
            return session.run(["logits"], {"image": x.numpy()})[0]

        # Parity: same probabilities, and how many pixels would change side at threshold 0.5.
        max_difference, changed, total = 0.0, 0, 0
        for x in tensors[:N_PARITY]:
            a, b = sigmoid(torch_forward(x)), sigmoid(ort_forward(x))
            max_difference = max(max_difference, float(np.abs(a - b).max()))
            changed += int(((a > 0.5) != (b > 0.5)).sum())
            total += a.size

        # End to end on CPU with ONNX Runtime: resize, normalise, run, resize back, threshold.
        # (Reading the JPEG from disk is not included.)
        predictor = Predictor(config.CHECKPOINT_DIR / f"{run_name}.pt", device=torch.device("cpu"))

        def end_to_end(image):
            x = to_tensor(resize_image(image, size)).unsqueeze(0)
            prob = sigmoid(ort_forward(x))[0, 0].astype(np.float32)
            return cv2.resize(prob, (image.shape[1], image.shape[0])) > 0.5

        images = [load_image(i) for i in test_ids[:N_TIMING]]
        report["models"][run_name] = {
            "onnx_file_mb": path.stat().st_size / 1e6,
            "parameters": predictor.checkpoint["config"]["parameters"],
            "parity": {"images": N_PARITY, "max_probability_difference": max_difference,
                       "pixels_changing_at_0.5": changed, "pixels_compared": total},
            "cpu_forward_pytorch": timed(torch_forward, tensors),
            "cpu_forward_onnxruntime": timed(ort_forward, tensors),
            "cpu_end_to_end_onnxruntime": timed(end_to_end, images),
        }
        print(run_name, json.dumps(report["models"][run_name], indent=1))

    (config.RESULTS_DIR / "benchmark.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
