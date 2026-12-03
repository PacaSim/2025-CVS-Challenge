"""Evaluate a trained temporal CVS classifier on the test split."""
import argparse
import json
import os

import matplotlib
import torch
from sklearn.metrics import ConfusionMatrixDisplay
from torch.utils.data import DataLoader
from tqdm import tqdm

from datasets.datasets import MultiLabelDataset
from models.models import TEMPORAL_MODELS, build_model
from utils import OutputCollector, build_transform, format_metrics

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CLASS_NAMES = ["C1", "C2", "C3"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="SwinV2_Transformer", choices=list(TEMPORAL_MODELS))
    p.add_argument("--checkpoint", required=True, help="path to the trained model weights")
    p.add_argument("--data-root", default="Sages_Challenge_2025")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--output-dir", default="results")
    p.add_argument("--img-size", type=int, default=512)
    p.add_argument("--num-classes", type=int, default=3)
    p.add_argument("--num-workers", type=int, default=4)
    return p.parse_args()


def save_confusion_matrices(targets, preds, output_dir, prefix):
    for i in range(targets.shape[1]):
        name = CLASS_NAMES[i] if i < len(CLASS_NAMES) else f"class_{i}"
        fig, ax = plt.subplots(figsize=(4, 4))
        ConfusionMatrixDisplay.from_predictions(
            targets[:, i], preds[:, i], labels=[0, 1], cmap="Blues", colorbar=False, ax=ax
        )
        ax.set_title(f"Confusion Matrix - {name}")
        fig.tight_layout()
        fig.savefig(os.path.join(output_dir, f"{prefix}_confusion_matrix_{name}.png"), dpi=300)
        plt.close(fig)


@torch.no_grad()
def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = MultiLabelDataset(
        os.path.join(args.data_root, "annotation"),
        os.path.join(args.data_root, "images"),
        mode=args.split,
        transform=build_transform(args.img_size),
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    model = build_model(args.model, args.num_classes, device, checkpoint=args.checkpoint)
    model.eval()

    frame_out, temporal_out = OutputCollector(args.num_classes), OutputCollector(args.num_classes)
    for batch in tqdm(loader):
        images = batch["image"].to(device)
        targets = batch["hard_labels"].to(device)
        frame_logits, temporal_logits = model(images)
        frame_out.update(frame_logits, targets)
        temporal_out.update(temporal_logits, targets)

    results = {"frame": frame_out.compute(), "temporal": temporal_out.compute()}
    for head, metrics in results.items():
        print(f"[{args.split}] {args.model} ({head} head): {format_metrics(metrics)}")

    with open(os.path.join(args.output_dir, f"{args.model}_{args.split}_metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    targets, preds, _ = temporal_out.arrays()
    save_confusion_matrices(targets, preds, args.output_dir, f"{args.model}_{args.split}")
    print(f"Saved metrics and confusion matrices to {args.output_dir}/")


if __name__ == "__main__":
    main()
