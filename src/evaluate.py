"""
src/evaluate.py
────────────────
Phase 3: Full model evaluation on the test set.

Generates:
  - Per-class Precision, Recall, F1 (classification report)
  - Confusion matrix heatmap
  - Top-1 and Top-3 accuracy
  - Worst predicted samples (most confused classes)
  - Saves all results to logs/evaluation/

Run:
    python src/evaluate.py
"""

import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
import yaml
from pathlib import Path
from tqdm import tqdm
from torch.utils.data import DataLoader
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    top_k_accuracy_score,
)

from src.dataset import GameShotDataset, build_transforms
from src.model   import load_checkpoint
from src.utils   import get_device


CONFIG_PATH = Path("configs/train_config.yaml")


def load_config(path=CONFIG_PATH):
    with open(path) as f:
        return yaml.safe_load(f)


# ── Run inference on test set ─────────────────────────────────────────────────
@torch.no_grad()
def run_inference(model, loader, device):
    """Returns all true labels, predicted labels, and probability arrays."""
    model.eval()
    all_labels = []
    all_preds  = []
    all_probs  = []

    for imgs, labels in tqdm(loader, desc="  Evaluating"):
        imgs   = imgs.to(device)
        logits = model(imgs)
        probs  = torch.softmax(logits, dim=1).cpu().numpy()
        preds  = probs.argmax(axis=1)

        all_labels.extend(labels.numpy())
        all_preds.extend(preds)
        all_probs.extend(probs)

    return (
        np.array(all_labels),
        np.array(all_preds),
        np.array(all_probs),
    )


# ── Confusion matrix ──────────────────────────────────────────────────────────
def plot_confusion_matrix(
    y_true, y_pred, class_names, save_path
):
    cm = confusion_matrix(y_true, y_pred)

    # Normalize to percentages
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100

    fig, axes = plt.subplots(1, 2, figsize=(20, 8))
    fig.suptitle("Confusion Matrix — GameShot Classifier", fontsize=14, fontweight="bold")

    # Raw counts
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        ax=axes[0], linewidths=0.5,
    )
    axes[0].set_title("Raw Counts")
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("True")
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].tick_params(axis="y", rotation=0)

    # Normalized %
    sns.heatmap(
        cm_norm, annot=True, fmt=".1f", cmap="Greens",
        xticklabels=class_names, yticklabels=class_names,
        ax=axes[1], linewidths=0.5, vmin=0, vmax=100,
    )
    axes[1].set_title("Normalized (%)")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("True")
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].tick_params(axis="y", rotation=0)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Eval] Confusion matrix saved → {save_path}")


# ── Per-class F1 bar chart ────────────────────────────────────────────────────
def plot_per_class_f1(report_dict, class_names, save_path):
    f1_scores = [report_dict[c]["f1-score"] for c in class_names if c in report_dict]
    classes   = [c for c in class_names if c in report_dict]

    colors = ["#2ecc71" if f >= 0.9 else "#f39c12" if f >= 0.7 else "#e74c3c"
              for f in f1_scores]

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.barh(classes, f1_scores, color=colors, edgecolor="white")
    ax.axvline(x=0.9, color="green",  linestyle="--", alpha=0.5, label="0.90 threshold")
    ax.axvline(x=0.7, color="orange", linestyle="--", alpha=0.5, label="0.70 threshold")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1 Score")
    ax.set_title("Per-Class F1 Score", fontsize=13, fontweight="bold")
    ax.legend()

    for bar, score in zip(bars, f1_scores):
        ax.text(score + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{score:.3f}", va="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [Eval] Per-class F1 chart saved → {save_path}")


# ── Most confused pairs ───────────────────────────────────────────────────────
def get_most_confused(y_true, y_pred, class_names, top_n=10):
    """Returns the top-N most confused class pairs (excluding diagonal)."""
    cm = confusion_matrix(y_true, y_pred)
    np.fill_diagonal(cm, 0)   # zero out correct predictions

    confused = []
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            if cm[i, j] > 0:
                confused.append({
                    "true":       class_names[i],
                    "predicted":  class_names[j],
                    "count":      cm[i, j],
                })

    df = pd.DataFrame(confused).sort_values("count", ascending=False).head(top_n)
    return df


# ── Main evaluation ───────────────────────────────────────────────────────────
def evaluate(cfg=None):
    if cfg is None:
        cfg = load_config()

    device   = get_device()
    eval_dir = Path("logs/evaluation")
    eval_dir.mkdir(parents=True, exist_ok=True)

    # ── Load model ─────────────────────────────────────────────────────────
    ckpt_path = Path(cfg["paths"]["checkpoint_dir"]) / "best_model.pt"
    model, label_map, epoch, val_acc = load_checkpoint(str(ckpt_path), device)
    idx_to_class = {v: k for k, v in label_map.items()}
    class_names  = [idx_to_class[i] for i in range(len(label_map))]
    print(f"\n[Eval] Loaded checkpoint — epoch={epoch}, val_acc={val_acc:.4f}")
    print(f"[Eval] Evaluating on TEST set ({len(class_names)} classes)\n")

    # ── Test DataLoader ────────────────────────────────────────────────────
    test_ds = GameShotDataset(
        metadata_csv=cfg["paths"]["metadata_csv"],
        split="test",
        transform=build_transforms("test"),
        label_map=label_map,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=64,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )

    # ── Inference ──────────────────────────────────────────────────────────
    y_true, y_pred, y_probs = run_inference(model, test_loader, device)

    # ── Metrics ────────────────────────────────────────────────────────────
    top1 = (y_true == y_pred).mean()
    top3 = top_k_accuracy_score(y_true, y_probs, k=3)
    top5 = top_k_accuracy_score(y_true, y_probs, k=min(5, len(class_names)))

    print("=" * 55)
    print("  TEST SET RESULTS")
    print("=" * 55)
    print(f"  Top-1 Accuracy : {top1*100:.2f}%")
    print(f"  Top-3 Accuracy : {top3*100:.2f}%")
    print(f"  Top-5 Accuracy : {top5*100:.2f}%")
    print("=" * 55)

    # ── Classification report ──────────────────────────────────────────────
    report_str  = classification_report(y_true, y_pred, target_names=class_names)
    report_dict = classification_report(y_true, y_pred, target_names=class_names,
                                         output_dict=True)
    print("\n  Per-Class Report:\n")
    print(report_str)

    # Save report
    with open(eval_dir / "classification_report.txt", "w") as f:
        f.write(f"Top-1 Accuracy: {top1*100:.2f}%\n")
        f.write(f"Top-3 Accuracy: {top3*100:.2f}%\n")
        f.write(f"Top-5 Accuracy: {top5*100:.2f}%\n\n")
        f.write(report_str)

    # ── Most confused pairs ────────────────────────────────────────────────
    confused_df = get_most_confused(y_true, y_pred, class_names)
    print("\n  Most Confused Class Pairs:")
    print(confused_df.to_string(index=False))
    confused_df.to_csv(eval_dir / "confused_pairs.csv", index=False)

    # ── Plots ──────────────────────────────────────────────────────────────
    plot_confusion_matrix(
        y_true, y_pred, class_names,
        save_path=eval_dir / "confusion_matrix.png"
    )
    plot_per_class_f1(
        report_dict, class_names,
        save_path=eval_dir / "per_class_f1.png"
    )

    # ── Save summary JSON ──────────────────────────────────────────────────
    summary = {
        "checkpoint_epoch": int(epoch),
        "val_acc_at_save":  float(val_acc),
        "test_top1":        float(top1),
        "test_top3":        float(top3),
        "test_top5":        float(top5),
        "num_classes":      len(class_names),
        "test_samples":     len(y_true),
        "per_class_f1":     {c: report_dict[c]["f1-score"]
                              for c in class_names if c in report_dict},
    }
    with open(eval_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n[Eval] ✅ All results saved → {eval_dir}/")
    return summary


if __name__ == "__main__":
    evaluate()