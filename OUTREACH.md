# Resume bullet and LinkedIn post

Add the GitHub link once the repository is up.

## Resume bullet

**Polyp segmentation on colonoscopy images (PyTorch)**: built U-Net models on Kvasir-SEG
(1,000 images); a pretrained ResNet34 U-Net reached 0.894 Dice (95% CI 0.862–0.920) on 100 held-out
images; tested it unchanged on outside datasets, where Dice fell to 0.649 on ETIS-Larib (n=196) and
0.754 on CVC-ColonDB (n=380); added a leakage-aware split, a pretraining ablation (+0.069 Dice),
failure analysis, ONNX export (about 80 ms per image on CPU, without test-time augmentation) and a
Gradio demo.

## LinkedIn post (draft)

I built a polyp segmentation project to learn medical image segmentation properly.

Task: mark every polyp pixel in a colonoscopy image (Kvasir-SEG, 1,000 images).

What I found on 100 held-out images:
• U-Net written from scratch: 0.776 Dice
• U-Net with an ImageNet-pretrained ResNet34 encoder, plus flip test-time augmentation: 0.894 Dice
  (95% CI 0.862–0.920)
• Same ResNet34 network with and without pretraining: pretraining added 0.069 Dice

Then the test that mattered: the same model, unchanged, on images from other sources.
• ETIS-Larib (196 images): 0.649 Dice
• CVC-ColonDB (380 images): 0.754 Dice
On ETIS, most of the polyps are small, and those are where it struggled. Stronger augmentation and
colour transfer gave no clear gain.

What I learned: a good test score on one dataset says little about the next hospital.

Limits: one training source, one training seed, no normal-colon images, not a medical device.

Code and write-up: <GitHub link>

I'm looking for healthcare AI internships and would be glad to hear what you'd test next.
