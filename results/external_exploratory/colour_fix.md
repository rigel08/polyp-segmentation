| Model | Images from | n | Dice (95% CI) | IoU (95% CI) | Dice change from Kvasir (95% CI) | Recall | Precision | Dice < 0.5 |
|---|---|---:|---|---|---|---:|---:|---:|
| ResNet34 U-Net (ImageNet) + colour transfer + TTA | Kvasir-SEG test | 100 | 0.893 (0.861 to 0.918) | 0.829 (0.791 to 0.860) | reference | 0.897 | 0.910 | 4 / 100 |
| ResNet34 U-Net (ImageNet) + colour transfer + TTA | ETIS-Larib (France) | 196 | 0.641 (0.589 to 0.693) | 0.566 (0.516 to 0.615) | -0.251 (-0.310 to -0.192) | 0.878 | 0.633 | 51 / 196 |
| ResNet34 U-Net (ImageNet) + colour transfer + TTA | CVC-ClinicDB, 62-image subset (Barcelona) | 62 | 0.793 (0.726 to 0.854) | 0.716 (0.646 to 0.780) | -0.099 (-0.173 to -0.031) | 0.759 | 0.881 | 8 / 62 |
| ResNet34 U-Net (ImageNet) + colour transfer + TTA | CVC-ColonDB (Spain) | 380 | 0.758 (0.732 to 0.782) | 0.661 (0.635 to 0.686) | -0.135 (-0.171 to -0.095) | 0.675 | 0.779 | 48 / 380 |
| ResNet34 U-Net (ImageNet) + colour transfer + TTA | CVC-300 (all 60 also in CVC-ColonDB) | 60 | 0.867 (0.828 to 0.901) | 0.788 (0.741 to 0.831) | -0.026 (-0.072 to +0.020) | 0.967 | 0.818 | 3 / 60 |
