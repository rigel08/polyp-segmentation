| Model | Images from | n | Dice (95% CI) | IoU (95% CI) | Dice change from Kvasir (95% CI) | Recall | Precision | Dice < 0.5 |
|---|---|---:|---|---|---|---:|---:|---:|
| ResNet34 U-Net (ImageNet, strong augmentation) | Kvasir-SEG test | 100 | 0.895 (0.864 to 0.922) | 0.833 (0.797 to 0.866) | reference | 0.907 | 0.907 | 4 / 100 |
| ResNet34 U-Net (ImageNet, strong augmentation) | ETIS-Larib (France) | 196 | 0.658 (0.607 to 0.706) | 0.579 (0.531 to 0.625) | -0.238 (-0.295 to -0.180) | 0.887 | 0.648 | 46 / 196 |
| ResNet34 U-Net (ImageNet, strong augmentation) | CVC-ClinicDB, 62-image subset (Barcelona) | 62 | 0.792 (0.718 to 0.858) | 0.721 (0.649 to 0.789) | -0.104 (-0.182 to -0.031) | 0.754 | 0.904 | 8 / 62 |
| ResNet34 U-Net (ImageNet, strong augmentation) | CVC-ColonDB (Spain) | 380 | 0.751 (0.722 to 0.778) | 0.662 (0.633 to 0.690) | -0.144 (-0.184 to -0.103) | 0.699 | 0.807 | 57 / 380 |
| ResNet34 U-Net (ImageNet, strong augmentation) | CVC-300 (all 60 also in CVC-ColonDB) | 60 | 0.871 (0.831 to 0.906) | 0.795 (0.747 to 0.838) | -0.024 (-0.072 to +0.022) | 0.972 | 0.798 | 4 / 60 |
| ResNet34 U-Net (ImageNet, strong augmentation) + TTA | Kvasir-SEG test | 100 | 0.899 (0.868 to 0.923) | 0.836 (0.801 to 0.867) | reference | 0.902 | 0.923 | 2 / 100 |
| ResNet34 U-Net (ImageNet, strong augmentation) + TTA | ETIS-Larib (France) | 196 | 0.669 (0.620 to 0.718) | 0.589 (0.542 to 0.636) | -0.230 (-0.285 to -0.173) | 0.908 | 0.704 | 49 / 196 |
| ResNet34 U-Net (ImageNet, strong augmentation) + TTA | CVC-ClinicDB, 62-image subset (Barcelona) | 62 | 0.795 (0.724 to 0.861) | 0.725 (0.653 to 0.792) | -0.103 (-0.181 to -0.032) | 0.766 | 0.886 | 8 / 62 |
| ResNet34 U-Net (ImageNet, strong augmentation) + TTA | CVC-ColonDB (Spain) | 380 | 0.765 (0.737 to 0.791) | 0.675 (0.647 to 0.702) | -0.134 (-0.171 to -0.094) | 0.668 | 0.841 | 50 / 380 |
| ResNet34 U-Net (ImageNet, strong augmentation) + TTA | CVC-300 (all 60 also in CVC-ColonDB) | 60 | 0.872 (0.837 to 0.903) | 0.793 (0.748 to 0.833) | -0.027 (-0.069 to +0.016) | 0.973 | 0.805 | 1 / 60 |
