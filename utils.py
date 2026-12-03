import random

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torchvision import transforms

# Per-channel mean/std of the SAGES CVS Challenge 2025 images
# (computed with scripts/compute_mean_std.py)
DATASET_MEAN = [0.575, 0.407, 0.342]
DATASET_STD = [0.220, 0.201, 0.153]


def build_transform(img_size=512):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=DATASET_MEAN, std=DATASET_STD),
    ])


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compute_metrics(targets, preds, probs):
    """Macro-averaged multi-label metrics.

    Args:
        targets: [N, C] binary ground truth.
        preds:   [N, C] binary predictions.
        probs:   [N, C] predicted probabilities.
    """
    per_class_bal_acc = [
        balanced_accuracy_score(targets[:, i], preds[:, i]) for i in range(targets.shape[1])
    ]
    has_pos = targets.sum() > 0 and probs.sum() > 0
    return {
        "f1": f1_score(targets, preds, average="macro", zero_division=0),
        "acc": accuracy_score(targets, preds),
        "precision": precision_score(targets, preds, average="macro", zero_division=0),
        "recall": recall_score(targets, preds, average="macro", zero_division=0),
        "balanced_acc": float(np.mean(per_class_bal_acc)),
        "auc": roc_auc_score(targets, probs, average="macro") if has_pos else 0.0,
        "mAP": average_precision_score(targets, probs, average="macro") if has_pos else 0.0,
    }


def format_metrics(m):
    return " | ".join(f"{k}: {v:.4f}" for k, v in m.items())


class OutputCollector:
    """Accumulates per-frame targets / predictions over an epoch."""

    def __init__(self, num_classes, threshold=0.5):
        self.num_classes = num_classes
        self.threshold = threshold
        self.targets, self.probs = [], []

    def update(self, logits, targets):
        probs = torch.sigmoid(logits.detach()).reshape(-1, self.num_classes).cpu().numpy()
        self.probs.append(probs)
        self.targets.append(targets.reshape(-1, self.num_classes).cpu().numpy())

    def arrays(self):
        targets = np.vstack(self.targets)
        probs = np.vstack(self.probs)
        preds = (probs > self.threshold).astype(int)
        return targets, preds, probs

    def compute(self):
        return compute_metrics(*self.arrays())
