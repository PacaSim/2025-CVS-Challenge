"""Train a temporal CVS classifier (SwinV2 backbone + LSTM / Transformer / TCN)."""
import argparse
import logging
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.datasets import MultiLabelDataset
from models.models import TEMPORAL_MODELS, build_model
from utils import OutputCollector, build_transform, format_metrics, set_seed


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="SwinV2_TCN", choices=list(TEMPORAL_MODELS))
    p.add_argument("--data-root", default="Sages_Challenge_2025",
                   help="directory containing annotation/ and images/")
    p.add_argument("--frame-ckpt", default="checkpoint/best_SWINv2.pth",
                   help="frame-level SwinV2_SP weights used to initialise the backbone")
    p.add_argument("--output-dir", default="checkpoint")
    p.add_argument("--img-size", type=int, default=512)
    p.add_argument("--num-classes", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=4, help="videos per batch")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--log-interval", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def setup_logger(path):
    """Per-iteration losses (DEBUG) go to the file only; epoch summaries (INFO) also to stdout."""
    logger = logging.getLogger("train")
    logger.setLevel(logging.DEBUG)
    fmt = logging.Formatter("%(asctime)s - %(message)s")
    for handler, level in ((logging.FileHandler(path), logging.DEBUG),
                           (logging.StreamHandler(), logging.INFO)):
        handler.setFormatter(fmt)
        handler.setLevel(level)
        logger.addHandler(handler)
    return logger


@torch.no_grad()
def evaluate(model, loader, device, num_classes):
    model.eval()
    frame_out, temporal_out = OutputCollector(num_classes), OutputCollector(num_classes)
    for batch in loader:
        images = batch["image"].to(device)
        targets = batch["hard_labels"].to(device)
        frame_logits, temporal_logits = model(images)
        frame_out.update(frame_logits, targets)
        temporal_out.update(temporal_logits, targets)
    return frame_out.compute(), temporal_out.compute()


def main():
    args = parse_args()
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    logger = setup_logger(os.path.join(args.output_dir, f"train_{args.model}.log"))
    logger.info(f"Args: {vars(args)}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Data
    csv_dir = os.path.join(args.data_root, "annotation")
    img_dir = os.path.join(args.data_root, "images")
    transform = build_transform(args.img_size)
    train_dataset = MultiLabelDataset(csv_dir, img_dir, mode="train", transform=transform)
    val_dataset = MultiLabelDataset(csv_dir, img_dir, mode="val", transform=transform)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False,
                            num_workers=args.num_workers, pin_memory=True)

    # Model / loss / optimizer
    model = build_model(args.model, args.num_classes, device, frame_ckpt=args.frame_ckpt)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)

    best_map = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        frame_out, temporal_out = OutputCollector(args.num_classes), OutputCollector(args.num_classes)

        for it, batch in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}", leave=False)):
            images = batch["image"].to(device)          # [B, T, 3, H, W]
            targets = batch["hard_labels"].to(device)   # [B, T, C]

            optimizer.zero_grad()
            frame_logits, temporal_logits = model(images)
            loss_frame = criterion(frame_logits, targets)
            loss_temporal = criterion(temporal_logits, targets)
            loss = loss_frame + loss_temporal
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            if it % args.log_interval == 0:
                logger.debug(f"[Iter {it}] loss {loss.item():.6f} | frame {loss_frame.item():.6f} "
                             f"| temporal {loss_temporal.item():.6f}")

            frame_out.update(frame_logits, targets)
            temporal_out.update(temporal_logits, targets)

        train_loss /= len(train_loader)
        val_frame, val_temporal = evaluate(model, val_loader, device, args.num_classes)

        logger.info(
            f"Epoch {epoch}/{args.epochs} | loss {train_loss:.4f}\n"
            f"  Train[frame]    {format_metrics(frame_out.compute())}\n"
            f"  Train[temporal] {format_metrics(temporal_out.compute())}\n"
            f"  Val[frame]      {format_metrics(val_frame)}\n"
            f"  Val[temporal]   {format_metrics(val_temporal)}"
        )

        torch.save(model.state_dict(), os.path.join(args.output_dir, f"latest_{args.model}.pth"))
        if val_temporal["mAP"] > best_map:
            best_map = val_temporal["mAP"]
            torch.save(model.state_dict(), os.path.join(args.output_dir, f"best_{args.model}.pth"))
            logger.info(f"  New best val mAP (temporal): {best_map:.4f}")


if __name__ == "__main__":
    main()
