"""Two segmentation models with the same interface: image (B, 3, H, W) -> logits (B, 1, H, W).

* ``UNet``          : a small U-Net written from scratch, random initialisation.
* ``resnet34`` U-Net: the same U-shape, but the encoder is a ResNet34 pretrained on ImageNet
                      (from ``segmentation_models_pytorch``).

A *logit* is the raw score before the sigmoid. ``sigmoid(logit)`` is the model's estimate that
a pixel belongs to a polyp.
"""

import torch
from torch import nn


class DoubleConv(nn.Module):
    """(3x3 convolution -> batch norm -> ReLU) twice. The basic block of U-Net.

    ``padding=1`` keeps height and width unchanged, so skip connections line up without
    cropping (the 2015 paper used unpadded convolutions and had to crop).
    ``bias=False`` because batch norm adds its own bias right after.
    """

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet(nn.Module):
    """U-Net with four down steps and four up steps.

    Shapes for a 256x256 input and ``base=32`` (channels x height x width):

        input        3 x 256 x 256
        enc1        32 x 256 x 256  ------------------ skip 1 ------------------>  dec1   32 x 256 x 256
        enc2        64 x 128 x 128  ----------- skip 2 ----------->  dec2   64 x 128 x 128
        enc3       128 x  64 x  64  ------ skip 3 ------>  dec3  128 x  64 x  64
        enc4       256 x  32 x  32  - skip 4 ->  dec4  256 x  32 x  32
        bottleneck 512 x  16 x  16
        head         1 x 256 x 256  (logits)

    Going down, resolution halves and channels double: the network learns *what* is in the
    image but loses *where* exactly. Going up, resolution is restored, and each skip connection
    hands the decoder the sharp, same-sized encoder features so boundaries can be placed precisely.
    """

    def __init__(self, in_channels: int = 3, out_channels: int = 1, base: int = 32):
        super().__init__()
        c1, c2, c3, c4, c5 = base, base * 2, base * 4, base * 8, base * 16
        self.pool = nn.MaxPool2d(kernel_size=2)  # halves height and width

        # Encoder (contracting path)
        self.enc1 = DoubleConv(in_channels, c1)
        self.enc2 = DoubleConv(c1, c2)
        self.enc3 = DoubleConv(c2, c3)
        self.enc4 = DoubleConv(c3, c4)
        self.bottleneck = DoubleConv(c4, c5)

        # Decoder (expanding path). A 2x2 transposed convolution with stride 2 doubles height
        # and width; kernel == stride means no overlapping outputs, so no checkerboard pattern.
        self.up4 = nn.ConvTranspose2d(c5, c4, kernel_size=2, stride=2)
        self.dec4 = DoubleConv(c4 + c4, c4)  # input = upsampled features + skip features
        self.up3 = nn.ConvTranspose2d(c4, c3, kernel_size=2, stride=2)
        self.dec3 = DoubleConv(c3 + c3, c3)
        self.up2 = nn.ConvTranspose2d(c3, c2, kernel_size=2, stride=2)
        self.dec2 = DoubleConv(c2 + c2, c2)
        self.up1 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
        self.dec1 = DoubleConv(c1 + c1, c1)

        # 1x1 convolution: turns the c1 features at each pixel into one logit for that pixel.
        self.head = nn.Conv2d(c1, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder: keep each level's output for the skip connections.
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        # Decoder: upsample, concatenate the matching encoder output along the channel
        # dimension (dim=1), then convolve to mix "what" (from below) with "where" (from skip).
        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


MODEL_NAMES = ("scratch", "resnet34")


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    """Create a model by name.

    ``pretrained`` only matters for ``resnet34``: True downloads/loads ImageNet encoder
    weights. Pass False when you are about to load your own checkpoint over it.
    """
    if name == "scratch":
        return UNet(in_channels=3, out_channels=1, base=32)
    if name == "resnet34":
        import segmentation_models_pytorch as smp

        return smp.Unet(
            encoder_name="resnet34",
            encoder_weights="imagenet" if pretrained else None,
            in_channels=3,
            classes=1,
        )
    raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def load_checkpoint(path, device: torch.device) -> tuple[nn.Module, dict]:
    """Rebuild a trained model from a checkpoint written by ``src.train``."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(checkpoint["config"]["model"], pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    return model.to(device).eval(), checkpoint
