"""
src/model.py
─────────────
Model definition for GameShot Classifier.

Uses `timm` (PyTorch Image Models) to load pretrained EfficientNet-B0
or any other supported architecture, then replaces the classifier head
for our number of game classes.

Why EfficientNet-B0?
  - 5.3M parameters — lightweight enough to train free on Colab T4
  - Strong ImageNet pretraining — transfers well to screenshot textures
  - Easy to export to ONNX for the stretch goal
"""

import torch
import torch.nn as nn
import timm
from pathlib import Path


# ── Model ─────────────────────────────────────────────────────────────────────
class GameShotClassifier(nn.Module):
    """
    Fine-tuned EfficientNet-B0 (or any timm model) for game screenshot
    classification.

    Architecture:
        backbone (EfficientNet-B0, pretrained ImageNet)
            └── custom classifier head
                    ├── Dropout(p)
                    └── Linear(in_features → num_classes)
    """

    def __init__(
        self,
        architecture: str = "efficientnet_b0",
        num_classes: int = 10,
        pretrained: bool = True,
        dropout: float = 0.3,
    ):
        super().__init__()

        # Load backbone from timm (downloads weights once, cached locally)
        self.backbone = timm.create_model(
            architecture,
            pretrained=pretrained,
            num_classes=0,          # remove default classifier head
        )

        # Get backbone output feature dimension
        in_features = self.backbone.num_features

        # Custom classifier head
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )

        self.num_classes  = num_classes
        self.architecture = architecture

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)       # (B, in_features)
        logits   = self.classifier(features)  # (B, num_classes)
        return logits

    def freeze_backbone(self):
        """Freeze backbone weights — only train the classifier head."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        print("[Model] Backbone frozen. Training classifier head only.")

    def unfreeze_backbone(self):
        """Unfreeze all weights — full fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        print("[Model] Backbone unfrozen. Full fine-tuning enabled.")

    def count_parameters(self) -> dict:
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": total, "trainable": trainable}


# ── Checkpoint helpers ────────────────────────────────────────────────────────
def save_checkpoint(
    model: GameShotClassifier,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    val_acc: float,
    val_loss: float,
    label_map: dict,
    save_path: str,
):
    """Save model checkpoint with all metadata needed to resume or deploy."""
    torch.save({
        "epoch":        epoch,
        "val_acc":      val_acc,
        "val_loss":     val_loss,
        "architecture": model.architecture,
        "num_classes":  model.num_classes,
        "label_map":    label_map,
        "model_state":  model.state_dict(),
        "optim_state":  optimizer.state_dict(),
    }, save_path)
    print(f"  [Checkpoint] Saved → {save_path}  (val_acc={val_acc:.4f})")


def load_checkpoint(
    checkpoint_path: str,
    device: torch.device,
) -> tuple:
    """
    Load a checkpoint and reconstruct the model.
    Returns (model, label_map, epoch, val_acc)
    """
    ckpt = torch.load(checkpoint_path, map_location=device)

    model = GameShotClassifier(
        architecture=ckpt["architecture"],
        num_classes=ckpt["num_classes"],
        pretrained=False,
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device)

    print(f"[Load] Checkpoint loaded from {checkpoint_path}")
    print(f"  epoch={ckpt['epoch']} | val_acc={ckpt['val_acc']:.4f}")

    return model, ckpt["label_map"], ckpt["epoch"], ckpt["val_acc"]