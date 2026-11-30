| Model | Threshold (val) | Val Dice | Test Dice (95% CI) | Test IoU (95% CI) | Pixel precision | Pixel recall | Dice < 0.5 |
|---|---:|---:|---|---|---:|---:|---:|
| Small U-Net (from scratch) | 0.35 | 0.808 | 0.776 (0.730 to 0.818) | 0.679 (0.630 to 0.726) | 0.834 | 0.805 | 12 / 100 |
| Small U-Net (from scratch) + TTA | 0.50 | 0.827 | 0.788 (0.741 to 0.831) | 0.696 (0.647 to 0.743) | 0.874 | 0.779 | 11 / 100 |
| ResNet34 U-Net (ImageNet) | 0.40 | 0.908 | 0.872 (0.834 to 0.906) | 0.807 (0.764 to 0.846) | 0.899 | 0.846 | 6 / 100 |
| ResNet34 U-Net (ImageNet) + TTA | 0.40 | 0.911 | 0.894 (0.862 to 0.920) | 0.832 (0.794 to 0.864) | 0.927 | 0.894 | 3 / 100 |
| ResNet34 U-Net (random init) | 0.45 | 0.868 | 0.804 (0.756 to 0.848) | 0.722 (0.670 to 0.771) | 0.794 | 0.854 | 9 / 100 |
| ResNet34 U-Net (random init) + TTA | 0.50 | 0.872 | 0.806 (0.758 to 0.850) | 0.726 (0.674 to 0.775) | 0.794 | 0.843 | 11 / 100 |
