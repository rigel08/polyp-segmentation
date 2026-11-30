### How good is it?

| Images from | Images | Mean Dice (95% CI) |
|---|---:|---|
| Kvasir-SEG held-out test (same source as training) | 100 | 0.894 (0.862 to 0.920) |
| ETIS-Larib (other source) | 196 | 0.649 (0.598 to 0.699) |
| CVC-ColonDB (other source) | 380 | 0.754 (0.726 to 0.781) |

Dice measures overlap with an expert outline (1 is perfect). One training run; all images contain a
polyp; frames from the same video are not independent, so the real uncertainty is larger. Expect worse
results on small polyps and on equipment unlike the training data.

Training data: Jha et al., *Kvasir-SEG: A segmented polyp dataset*, MMM 2020 (research and
educational use only).
