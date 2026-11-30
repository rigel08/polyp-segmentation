"""Hugging Face Spaces version of the polyp segmentation demo. CPU only, no PyTorch.

Run locally from this folder:  python app.py

The model is the ONNX export of the shipped ResNet34 U-Net. Preprocessing and flip test-time
augmentation repeat the steps in ``src/predict.py`` of the project, so the demo does what was
measured. ``tests/test_space.py`` checks that the two give the same masks.
"""

import json
import os
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import cv2
import gradio as gr
import numpy as np
import onnxruntime as ort

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "model_config.json").read_text())
SIZE = CONFIG["image_size"]
THRESHOLD = CONFIG["threshold"]
MEAN, STD = np.float32(CONFIG["mean"]), np.float32(CONFIG["std"])
MAX_SIDE = 1600  # shrink huge uploads so a free CPU machine stays responsive
BLUE = np.float32((40, 90, 255))
# The four flip combinations, as the array axes (N, C, H, W) to flip.
FLIPS = ((), (3,), (2,), (2, 3))

session = ort.InferenceSession(str(HERE / "model.onnx"), providers=["CPUExecutionProvider"])


def predict_prob(image: np.ndarray, tta: bool = CONFIG["tta"]) -> np.ndarray:
    """Polyp probability for every pixel of an RGB uint8 image."""
    small = cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    x = ((small.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
    flips = FLIPS if tta else FLIPS[:1]
    total = 0
    for axes in flips:
        view = np.ascontiguousarray(np.flip(x, axes)) if axes else np.ascontiguousarray(x)
        logits = session.run(["logits"], {"image": view})[0]
        prob = 1 / (1 + np.exp(-logits))
        total = total + (np.flip(prob, axes) if axes else prob)
    probability = np.ascontiguousarray(total[0, 0] / len(flips), dtype=np.float32)
    return cv2.resize(probability, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)


def overlay(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = image.copy()
    out[mask] = (0.65 * out[mask] + 0.35 * BLUE).astype(np.uint8)
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (40, 90, 255), max(2, round(max(image.shape[:2]) / 200)))
    return out


def segment(image: np.ndarray | None, threshold: float):
    if image is None:
        return None, "Upload a colonoscopy image first."
    scale = MAX_SIDE / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    mask = predict_prob(image) > threshold
    if not mask.any():
        text = "**No polyp pixels above the threshold.** This does not rule out a polyp."
    else:
        text = (f"**Predicted polyp area: {100 * mask.mean():.1f}% of the image.**\n\n"
                "This is a share of the picture, not a physical size: it changes with camera distance.")
    return overlay(image, mask), text


examples = [[str(p), THRESHOLD] for p in sorted((HERE / "examples").glob("*"))
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]

with gr.Blocks(title="Polyp segmentation demo") as demo:
    gr.Markdown(
        "# Polyp segmentation demo\n"
        "**Research and learning project. Not a medical device; do not use it for any medical decision.** "
        "Do not upload images that could identify a patient. The model learned from one dataset of "
        "images that all contain a polyp, so it can mark normal tissue and can miss real polyps. "
        "It does worse on images from other sources; see the notes below the demo.")
    with gr.Row():
        with gr.Column():
            image_in = gr.Image(type="numpy", image_mode="RGB", label="Colonoscopy image")
            threshold_in = gr.Slider(0.05, 0.95, value=THRESHOLD, step=0.05,
                                     label=f"Threshold (chosen on validation: {THRESHOLD:.2f})")
            button = gr.Button("Segment", variant="primary")
        with gr.Column():
            image_out = gr.Image(label="Predicted mask (blue)", format="png")
            text_out = gr.Markdown()
    button.click(segment, [image_in, threshold_in], [image_out, text_out])
    threshold_in.release(segment, [image_in, threshold_in], [image_out, text_out])
    if examples:
        gr.Examples(examples, [image_in, threshold_in],
                    label="Openly licensed examples (no expert masks; credits in examples/ATTRIBUTION.md)")
    gr.Markdown(CONFIG["notes"])

if __name__ == "__main__":
    demo.launch()
