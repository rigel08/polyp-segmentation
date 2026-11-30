"""Train one model.

    python -m src.train --model scratch
    python -m src.train --model resnet34
    python -m src.train --model resnet34 --no-pretrained --run-name resnet34_noimagenet

Every model gets the same data, augmentation, loss, optimiser, schedule, epochs and seed, so that
differences in the results come from the model. The best epoch is picked on **validation** Dice.
The test set is not loaded here at all.
"""

import argparse
import json
import platform
import time

import torch
from torch.utils.data import DataLoader

from . import config
from .data import PolypDataset, load_split, train_augmentations
from .losses import DiceBCELoss
from .models import MODEL_NAMES, build_model, count_parameters


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=MODEL_NAMES, required=True)
    p.add_argument("--run-name", help="folder name under results/runs (default: model name)")
    p.add_argument("--no-pretrained", action="store_true", help="resnet34 without ImageNet weights")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--augment", choices=("standard", "strong"), default="standard")
    p.add_argument("--limit", type=int, help="use only this many images (smoke test)")
    args = p.parse_args(argv)
    args.run_name = args.run_name or args.model
    return args


@torch.no_grad()
def validate(model, loader, criterion, device) -> tuple[float, float]:
    """Mean loss and mean per-image Dice (threshold 0.5, at network resolution)."""
    model.eval()  # batch norm uses its running statistics
    loss_sum, dice_scores = 0.0, []
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        logits = model(images)
        loss_sum += criterion(logits, masks).item() * len(images)
        pred = (logits > 0).float()  # logit > 0 is the same as probability > 0.5
        intersection = (pred * masks).sum((1, 2, 3))
        total = pred.sum((1, 2, 3)) + masks.sum((1, 2, 3))
        dice_scores.extend(((2 * intersection + 1e-7) / (total + 1e-7)).cpu().tolist())
    return loss_sum / len(loader.dataset), sum(dice_scores) / len(dice_scores)


def train(args: argparse.Namespace) -> dict:
    config.set_seed(args.seed)
    device = config.get_device()
    split = load_split()
    train_ids, val_ids = split["train"][: args.limit], split["val"][: args.limit]

    train_set = PolypDataset(train_ids, augment=train_augmentations(args.seed, args.augment))
    val_set = PolypDataset(val_ids)
    # A seeded generator fixes the shuffling order. drop_last avoids a tiny final batch,
    # which would make batch-norm statistics noisy.
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True,
                              generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(val_set, batch_size=args.batch_size)

    pretrained = args.model == "resnet34" and not args.no_pretrained
    model = build_model(args.model, pretrained=pretrained).to(device)
    criterion = DiceBCELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    # Cosine schedule: start at lr and glide down to 1% of it, one small step per batch.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs * len(train_loader), eta_min=args.lr * 0.01)

    run_dir = config.RESULTS_DIR / "runs" / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    config.CHECKPOINT_DIR.mkdir(exist_ok=True)
    checkpoint_path = config.CHECKPOINT_DIR / f"{args.run_name}.pt"
    run_config = {
        "model": args.model, "run_name": args.run_name, "pretrained": pretrained,
        "epochs": args.epochs, "augment": args.augment, "batch_size": args.batch_size, "lr": args.lr,
        "weight_decay": args.weight_decay, "seed": args.seed, "image_size": config.IMAGE_SIZE,
        "n_train": len(train_set), "n_val": len(val_set), "parameters": count_parameters(model),
        "device": device.type, "torch": str(torch.__version__), "machine": platform.platform(),
    }
    log = open(run_dir / "train_log.txt", "w")

    def say(message: str) -> None:
        print(message, flush=True)
        print(message, file=log, flush=True)

    say(json.dumps(run_config))
    history, best_dice, started = [], -1.0, time.time()
    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        model.train()
        # Keep the running loss on the GPU: calling .item() every batch would stall it.
        running = torch.zeros((), device=device)
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), masks)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running += loss.detach()
        train_loss = running.item() / len(train_loader)
        val_loss, val_dice = validate(model, val_loader, criterion, device)
        seconds = time.time() - epoch_start
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "val_dice": val_dice, "seconds": seconds})

        marker = ""
        if val_dice > best_dice:
            best_dice, marker = val_dice, "  * best"
            torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                        "config": run_config, "epoch": epoch, "val_dice": val_dice}, checkpoint_path)
        say(f"epoch {epoch:3d}/{args.epochs}  train loss {train_loss:.4f}  val loss {val_loss:.4f}  "
            f"val Dice {val_dice:.4f}  {seconds:5.1f}s{marker}")
        # Written every epoch so an interrupted run still leaves a record.
        (run_dir / "history.json").write_text(json.dumps(
            {"config": run_config, "history": history, "best_val_dice": best_dice,
             "total_seconds": time.time() - started}, indent=1))

    say(f"done in {(time.time() - started) / 60:.1f} min; best val Dice {best_dice:.4f}; "
        f"checkpoint {checkpoint_path.relative_to(config.ROOT)}")
    log.close()
    return {"best_val_dice": best_dice, "checkpoint": checkpoint_path}


if __name__ == "__main__":
    train(parse_args())
