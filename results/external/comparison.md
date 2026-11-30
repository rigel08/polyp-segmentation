| Model | Images from | n | Dice (95% CI) | IoU (95% CI) | Dice change from Kvasir (95% CI) | Recall | Precision | Dice < 0.5 |
|---|---|---:|---|---|---|---:|---:|---:|
| Small U-Net (from scratch) | Kvasir-SEG test | 100 | 0.776 (0.730 to 0.818) | 0.679 (0.630 to 0.726) | reference | 0.805 | 0.834 | 12 / 100 |
| Small U-Net (from scratch) | ETIS-Larib (France) | 196 | 0.395 (0.344 to 0.449) | 0.326 (0.280 to 0.373) | -0.381 (-0.448 to -0.310) | 0.644 | 0.567 | 112 / 196 |
| Small U-Net (from scratch) | CVC-ClinicDB, 62-image subset (Barcelona) | 62 | 0.618 (0.540 to 0.695) | 0.515 (0.439 to 0.592) | -0.158 (-0.249 to -0.069) | 0.612 | 0.738 | 17 / 62 |
| Small U-Net (from scratch) | CVC-ColonDB (Spain) | 380 | 0.532 (0.494 to 0.568) | 0.444 (0.410 to 0.477) | -0.244 (-0.301 to -0.186) | 0.440 | 0.765 | 149 / 380 |
| Small U-Net (from scratch) | CVC-300 (all 60 also in CVC-ColonDB) | 60 | 0.649 (0.563 to 0.730) | 0.557 (0.476 to 0.636) | -0.127 (-0.221 to -0.035) | 0.684 | 0.792 | 15 / 60 |
| Small U-Net (from scratch) + TTA | Kvasir-SEG test | 100 | 0.788 (0.741 to 0.831) | 0.696 (0.647 to 0.743) | reference | 0.779 | 0.874 | 11 / 100 |
| Small U-Net (from scratch) + TTA | ETIS-Larib (France) | 196 | 0.394 (0.340 to 0.449) | 0.331 (0.283 to 0.381) | -0.394 (-0.463 to -0.321) | 0.610 | 0.665 | 109 / 196 |
| Small U-Net (from scratch) + TTA | CVC-ClinicDB, 62-image subset (Barcelona) | 62 | 0.623 (0.539 to 0.705) | 0.531 (0.450 to 0.613) | -0.165 (-0.259 to -0.070) | 0.592 | 0.803 | 19 / 62 |
| Small U-Net (from scratch) + TTA | CVC-ColonDB (Spain) | 380 | 0.514 (0.476 to 0.553) | 0.434 (0.399 to 0.469) | -0.273 (-0.331 to -0.214) | 0.408 | 0.819 | 156 / 380 |
| Small U-Net (from scratch) + TTA | CVC-300 (all 60 also in CVC-ColonDB) | 60 | 0.634 (0.541 to 0.722) | 0.552 (0.466 to 0.634) | -0.154 (-0.255 to -0.054) | 0.654 | 0.818 | 17 / 60 |
| ResNet34 U-Net (ImageNet) | Kvasir-SEG test | 100 | 0.872 (0.834 to 0.906) | 0.807 (0.764 to 0.846) | reference | 0.846 | 0.899 | 6 / 100 |
| ResNet34 U-Net (ImageNet) | ETIS-Larib (France) | 196 | 0.617 (0.565 to 0.668) | 0.541 (0.491 to 0.591) | -0.256 (-0.317 to -0.192) | 0.845 | 0.656 | 58 / 196 |
| ResNet34 U-Net (ImageNet) | CVC-ClinicDB, 62-image subset (Barcelona) | 62 | 0.804 (0.734 to 0.866) | 0.733 (0.660 to 0.798) | -0.068 (-0.145 to +0.005) | 0.748 | 0.878 | 8 / 62 |
| ResNet34 U-Net (ImageNet) | CVC-ColonDB (Spain) | 380 | 0.742 (0.713 to 0.771) | 0.655 (0.625 to 0.683) | -0.130 (-0.175 to -0.082) | 0.599 | 0.814 | 57 / 380 |
| ResNet34 U-Net (ImageNet) | CVC-300 (all 60 also in CVC-ColonDB) | 60 | 0.883 (0.849 to 0.912) | 0.809 (0.766 to 0.846) | +0.011 (-0.037 to +0.058) | 0.952 | 0.853 | 2 / 60 |
| ResNet34 U-Net (ImageNet) + TTA | Kvasir-SEG test | 100 | 0.894 (0.862 to 0.920) | 0.832 (0.794 to 0.864) | reference | 0.894 | 0.927 | 3 / 100 |
| ResNet34 U-Net (ImageNet) + TTA | ETIS-Larib (France) | 196 | 0.649 (0.598 to 0.699) | 0.574 (0.525 to 0.623) | -0.245 (-0.303 to -0.186) | 0.867 | 0.681 | 53 / 196 |
| ResNet34 U-Net (ImageNet) + TTA | CVC-ClinicDB, 62-image subset (Barcelona) | 62 | 0.806 (0.740 to 0.865) | 0.732 (0.663 to 0.795) | -0.088 (-0.161 to -0.021) | 0.764 | 0.874 | 7 / 62 |
| ResNet34 U-Net (ImageNet) + TTA | CVC-ColonDB (Spain) | 380 | 0.754 (0.726 to 0.781) | 0.665 (0.637 to 0.692) | -0.140 (-0.179 to -0.099) | 0.635 | 0.821 | 55 / 380 |
| ResNet34 U-Net (ImageNet) + TTA | CVC-300 (all 60 also in CVC-ColonDB) | 60 | 0.872 (0.827 to 0.910) | 0.800 (0.751 to 0.843) | -0.022 (-0.075 to +0.027) | 0.950 | 0.842 | 4 / 60 |
| ResNet34 U-Net (random init) | Kvasir-SEG test | 100 | 0.804 (0.756 to 0.848) | 0.722 (0.670 to 0.771) | reference | 0.854 | 0.794 | 9 / 100 |
| ResNet34 U-Net (random init) | ETIS-Larib (France) | 196 | 0.468 (0.418 to 0.518) | 0.386 (0.339 to 0.434) | -0.336 (-0.403 to -0.266) | 0.790 | 0.450 | 102 / 196 |
| ResNet34 U-Net (random init) | CVC-ClinicDB, 62-image subset (Barcelona) | 62 | 0.693 (0.614 to 0.767) | 0.602 (0.523 to 0.677) | -0.111 (-0.201 to -0.022) | 0.686 | 0.714 | 15 / 62 |
| ResNet34 U-Net (random init) | CVC-ColonDB (Spain) | 380 | 0.632 (0.598 to 0.665) | 0.541 (0.510 to 0.574) | -0.172 (-0.228 to -0.113) | 0.697 | 0.640 | 103 / 380 |
| ResNet34 U-Net (random init) | CVC-300 (all 60 also in CVC-ColonDB) | 60 | 0.708 (0.634 to 0.778) | 0.613 (0.539 to 0.685) | -0.096 (-0.182 to -0.011) | 0.885 | 0.590 | 14 / 60 |
| ResNet34 U-Net (random init) + TTA | Kvasir-SEG test | 100 | 0.806 (0.758 to 0.850) | 0.726 (0.674 to 0.775) | reference | 0.843 | 0.794 | 11 / 100 |
| ResNet34 U-Net (random init) + TTA | ETIS-Larib (France) | 196 | 0.497 (0.445 to 0.550) | 0.420 (0.371 to 0.470) | -0.309 (-0.379 to -0.238) | 0.766 | 0.514 | 88 / 196 |
| ResNet34 U-Net (random init) + TTA | CVC-ClinicDB, 62-image subset (Barcelona) | 62 | 0.703 (0.625 to 0.775) | 0.612 (0.535 to 0.687) | -0.103 (-0.193 to -0.015) | 0.673 | 0.808 | 11 / 62 |
| ResNet34 U-Net (random init) + TTA | CVC-ColonDB (Spain) | 380 | 0.645 (0.612 to 0.679) | 0.555 (0.523 to 0.587) | -0.161 (-0.216 to -0.103) | 0.666 | 0.734 | 100 / 380 |
| ResNet34 U-Net (random init) + TTA | CVC-300 (all 60 also in CVC-ColonDB) | 60 | 0.770 (0.705 to 0.827) | 0.675 (0.608 to 0.737) | -0.036 (-0.116 to +0.038) | 0.901 | 0.709 | 9 / 60 |
