"""
src/utils.py
─────────────
Training utilities: metrics, logging, early stopping, seed setting.
"""

import random
import numpy as np
import torch
import json
from pathlib import Path
from typing import Optional


# ── Reproducibility ───────────────────────────────────────────────────────────
def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark     = False


# ── Device ────────────────────────────────────────────────────────────────────
def get_device() -> torch.device:
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[Device] GPU: {torch.cuda.get_device_name(0)}")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        print("[Device] Apple Silicon MPS")
    else:
        device = torch.device("cpu")
        print("[Device] CPU (training will be slow — use Google Colab for GPU)")
    return device


# ── Metrics ───────────────────────────────────────────────────────────────────
def compute_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == labels).float().mean().item()


def compute_topk_accuracy(logits: torch.Tensor, labels: torch.Tensor, k: int = 3) -> float:
    """Top-K accuracy — useful when num_classes is large."""
    topk_preds = logits.topk(k, dim=1).indices
    correct    = topk_preds.eq(labels.unsqueeze(1).expand_as(topk_preds))
    return correct.any(dim=1).float().mean().item()


# ── AverageMeter ──────────────────────────────────────────────────────────────
class AverageMeter:
    """Tracks running average of a metric across batches."""
    def __init__(self, name: str = ""):
        self.name = name
        self.reset()

    def reset(self):
        self.val   = 0.0
        self.avg   = 0.0
        self.sum   = 0.0
        self.count = 0

    def update(self, val: float, n: int = 1):
        self.val    = val
        self.sum   += val * n
        self.count += n
        self.avg    = self.sum / self.count

    def __str__(self):
        return f"{self.name}: {self.avg:.4f}"


# ── Early Stopping ────────────────────────────────────────────────────────────
class EarlyStopping:
    """
    Stops training when monitored metric stops improving.

    Args:
        patience : epochs to wait before stopping
        monitor  : "val_loss" (lower is better) or "val_acc" (higher is better)
        delta    : minimum change to count as improvement
    """

    def __init__(self, patience: int = 7, monitor: str = "val_loss", delta: float = 1e-4):
        self.patience  = patience
        self.monitor   = monitor
        self.delta     = delta
        self.counter   = 0
        self.best      = float("inf") if "loss" in monitor else -float("inf")
        self.triggered = False

    def step(self, metric: float) -> bool:
        """Returns True if training should stop."""
        improved = (
            metric < self.best - self.delta if "loss" in self.monitor
            else metric > self.best + self.delta
        )
        if improved:
            self.best    = metric
            self.counter = 0
        else:
            self.counter += 1
            print(f"  [EarlyStopping] No improvement for {self.counter}/{self.patience} epochs.")
            if self.counter >= self.patience:
                self.triggered = True
                print("  [EarlyStopping] Triggered. Stopping training.")
        return self.triggered


# ── Logger ────────────────────────────────────────────────────────────────────
class TrainingLogger:
    """Saves per-epoch metrics to a JSON file for later plotting."""

    def __init__(self, log_dir: str):
        self.log_dir  = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.log_dir / "training_log.json"
        self.history  = []

    def log(self, epoch: int, metrics: dict):
        entry = {"epoch": epoch, **metrics}
        self.history.append(entry)
        with open(self.log_path, "w") as f:
            json.dump(self.history, f, indent=2)

    def get_history(self) -> list:
        return self.history