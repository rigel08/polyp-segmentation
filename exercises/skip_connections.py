"""Exercise: what do skip connections buy?   python -m exercises.skip_connections

Asks both versions of the small U-Net to memorise the same 32 training images: normally, and with
every skip connection replaced by zeros. Memorising removes the question of generalisation and
shows how precisely each network can draw an outline at all. Same seed, data and settings.
Uses training images only. A few minutes on an M2.

(A first version trained on 200 images for 10 epochs and compared validation Dice. Both versions
swung between about 0.25 and 0.46 from epoch to epoch, too noisy to show any difference.)
"""

import torch
from torch.utils.data import DataLoader

from src import config
from src.data import PolypDataset, load_split
from src.losses import DiceBCELoss
from src.models import UNet
from src.train import validate


class NoSkipUNet(UNet):
    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        d = self.bottleneck(self.pool(e4))
        for up, dec, skip in ((self.up4, self.dec4, e4), (self.up3, self.dec3, e3),
                              (self.up2, self.dec2, e2), (self.up1, self.dec1, e1)):
            d = dec(torch.cat([up(d), torch.zeros_like(skip)], dim=1))  # <- skip removed
        return self.head(d)


def run(cls, epochs=80):
    config.set_seed()
    device = config.get_device()
    images = PolypDataset(load_split()["train"][:32])
    loader = DataLoader(images, batch_size=8, shuffle=True,
                        generator=torch.Generator().manual_seed(config.SEED))
    check = DataLoader(images, batch_size=8)
    model, criterion = cls().to(device), DiceBCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for x, y in loader:
            optimizer.zero_grad()
            loss = criterion(model(x.to(device)), y.to(device))
            loss.backward()
            optimizer.step()
            running += loss.item()
        if epoch % 10 == 0:
            _, dice = validate(model, check, criterion, device)
            print(f"{cls.__name__:<11} epoch {epoch:2d}  loss {running / len(loader):.3f}  "
                  f"Dice on the memorised images {dice:.3f}", flush=True)


if __name__ == "__main__":
    for cls in (UNet, NoSkipUNet):
        run(cls)
