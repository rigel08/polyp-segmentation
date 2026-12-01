"""Local web demo: upload a colonoscopy image, get the predicted polyp mask and its area.

    python app.py

Runs on your own machine only; uploaded images are not sent anywhere.
"""

import json
import os

os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"  # no usage statistics

import gradio as gr
import numpy as np

from src import config
from src.data import load_split
from src.plots import overlay
from src.predict import Predictor

selected = json.loads((config.RESULTS_DIR / "summary.json").read_text())["selected"]
predictor = Predictor(config.CHECKPOINT_DIR / f"{selected['run_name']}.pt", tta=selected["tta"])
DEFAULT_THRESHOLD = selected["threshold"]


def segment(image: np.ndarray | None, threshold: float):
    if image is None:
        return None, "Upload a colonoscopy image first."
    mask = predictor.predict_prob(image) > threshold
    area = 100 * float(mask.mean())
    if not mask.any():
        text = "**No polyp pixels above the threshold.** This does not rule out a polyp."
    else:
        text = (f"**Predicted polyp area: {area:.1f}% of the image.**\n\n"
                "This is a share of the picture, not a physical size: it changes with camera distance.")
    return overlay(image, pred=mask), text


# One-click examples: openly licensed photos that ship with the project (no expert masks), then a few
# held-out test images if the dataset has been downloaded.
example_paths = sorted((config.ROOT / "space" / "examples").glob("*.jpg"))
if config.IMAGE_DIR.exists():
    example_paths += [config.IMAGE_DIR / f"{i}.jpg" for i in load_split()["test"][:4]]
examples = [[str(p), DEFAULT_THRESHOLD] for p in example_paths]

with gr.Blocks(title="Polyp segmentation demo") as demo:
    gr.Markdown(
        "# Polyp segmentation demo\n"
        "**Research and learning project. Not a medical device; do not use it for any medical decision.** "
        "The model was trained only on images that contain a polyp, from one dataset, so it can mark "
        "normal tissue as polyp and can miss real polyps. On images from other sources it does worse "
        "(see the README).\n\n"
        f"Model: {selected['label']}")
    with gr.Row():
        with gr.Column():
            image_in = gr.Image(type="numpy", image_mode="RGB", label="Colonoscopy image")
            threshold_in = gr.Slider(0.05, 0.95, value=DEFAULT_THRESHOLD, step=0.05,
                                     label=f"Threshold (chosen on validation: {DEFAULT_THRESHOLD:.2f})")
            button = gr.Button("Segment", variant="primary")
        with gr.Column():
            image_out = gr.Image(label="Predicted mask (blue)", format="png")
            text_out = gr.Markdown()
    button.click(segment, [image_in, threshold_in], [image_out, text_out])
    threshold_in.release(segment, [image_in, threshold_in], [image_out, text_out])
    if examples:
        gr.Examples(examples, [image_in, threshold_in], label="Examples: openly licensed photos, then held-out test images if downloaded")

if __name__ == "__main__":
    demo.launch()
