"""
src/gradcam.py
───────────────
Grad-CAM visualization — shows WHAT the model looks at
when classifying a screenshot.

This is a standout feature for interviews and your resume:
it proves the model learned meaningful visual features
(e.g. HUD elements, art style, UI layout) rather than
just memorizing colours.

Outputs:
  - logs/evaluation/gradcam/ — one image per sample showing
    original + heatmap overlay side by side

Run:
    python src/gradcam.py
"""

import torch
import torch.nn.functional as F
import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import yaml
from pathlib import Path
from tqdm import tqdm

from src.dataset import build_transforms
from src.model   import load_checkpoint
from src.utils   import get_device


CONFIG_PATH = Path("configs/train_config.yaml")


def load_config(path=CONFIG_PATH):
    with open(path) as f:
        return yaml.safe_load(f)


# ── Grad-CAM implementation ───────────────────────────────────────────────────
class GradCAM:
    """
    Gradient-weighted Class Activation Mapping.

    Hooks into the last convolutional block of the backbone,
    computes gradient of the predicted class score w.r.t.
    feature map activations, and produces a heatmap.

    Works with any timm EfficientNet or ResNet backbone.
    """

    def __init__(self, model):
        self.model       = model
        self.gradients   = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        # EfficientNet-B0: last conv block is backbone.blocks[-1]
        # This works for most timm EfficientNet variants
        target_layer = self.model.backbone.blocks[-1]

        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        target_layer.register_forward_hook(forward_hook)
        target_layer.register_full_backward_hook(backward_hook)

    def generate(self, img_tensor, class_idx=None):
        """
        Generate Grad-CAM heatmap for an image tensor.

        Args:
            img_tensor : (1, 3, H, W) tensor
            class_idx  : target class (None = use predicted class)

        Returns:
            heatmap : (H, W) numpy array, values 0–1
            pred_idx: predicted class index
            confidence: predicted class probability
        """
        self.model.eval()
        img_tensor = img_tensor.requires_grad_(True)

        # Forward pass
        logits = self.model(img_tensor)
        probs  = torch.softmax(logits, dim=1)

        if class_idx is None:
            class_idx = logits.argmax(dim=1).item()

        confidence = probs[0, class_idx].item()

        # Backward pass for target class
        self.model.zero_grad()
        logits[0, class_idx].backward()

        # Pool gradients across channels
        pooled_grads = self.gradients.mean(dim=[0, 2, 3])  # (C,)

        # Weight activations by pooled gradients
        activations = self.activations[0]                  # (C, H, W)
        for i, w in enumerate(pooled_grads):
            activations[i] *= w

        # Average across channels → heatmap
        heatmap = activations.mean(dim=0).cpu().numpy()    # (H, W)
        heatmap = np.maximum(heatmap, 0)                   # ReLU

        # Normalize to 0–1
        if heatmap.max() > 0:
            heatmap /= heatmap.max()

        return heatmap, class_idx, confidence


# ── Overlay heatmap on image ──────────────────────────────────────────────────
def overlay_heatmap(original_img, heatmap, alpha=0.4):
    """
    Resize heatmap to match image, apply colormap, blend with original.

    Args:
        original_img : (H, W, 3) RGB numpy array
        heatmap      : (h, w) numpy array 0–1
        alpha        : heatmap transparency

    Returns:
        blended : (H, W, 3) RGB numpy array
    """
    h, w = original_img.shape[:2]

    # Resize heatmap to image size
    heatmap_resized = cv2.resize(heatmap, (w, h))

    # Apply colormap (jet: blue=cold/unimportant, red=hot/important)
    colormap = cm.jet(heatmap_resized)[:, :, :3]           # (H, W, 3), 0–1
    colormap = (colormap * 255).astype(np.uint8)

    # Blend
    original_norm = original_img.astype(float)
    colormap_norm = colormap.astype(float)
    blended = (1 - alpha) * original_norm + alpha * colormap_norm
    return np.clip(blended, 0, 255).astype(np.uint8)


# ── Visualize a single sample ─────────────────────────────────────────────────
def visualize_sample(
    gradcam, img_tensor, original_img,
    true_label, idx_to_class, save_path
):
    heatmap, pred_idx, confidence = gradcam.generate(img_tensor.unsqueeze(0))
    pred_label = idx_to_class[pred_idx]
    is_correct = pred_label == true_label

    overlay = overlay_heatmap(original_img, heatmap)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    title_color = "#2ecc71" if is_correct else "#e74c3c"
    status      = "✓ Correct" if is_correct else "✗ Wrong"

    fig.suptitle(
        f"True: {true_label}   |   Pred: {pred_label} ({confidence*100:.1f}%)   [{status}]",
        fontsize=11, fontweight="bold", color=title_color
    )

    axes[0].imshow(original_img)
    axes[0].set_title("Original Screenshot")
    axes[0].axis("off")

    axes[1].imshow(heatmap, cmap="jet")
    axes[1].set_title("Grad-CAM Heatmap")
    axes[1].axis("off")

    axes[2].imshow(overlay)
    axes[2].set_title("Overlay (what model sees)")
    axes[2].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close()


# ── Main ──────────────────────────────────────────────────────────────────────
def run_gradcam(cfg=None, n_samples_per_class=2):
    """
    Generate Grad-CAM visualizations for n_samples_per_class images
    from each game class in the validation set.
    """
    if cfg is None:
        cfg = load_config()

    device   = get_device()
    out_dir  = Path("logs/evaluation/gradcam")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load model
    ckpt_path = Path(cfg["paths"]["checkpoint_dir"]) / "best_model.pt"
    model, label_map, epoch, val_acc = load_checkpoint(str(ckpt_path), device)
    idx_to_class = {v: k for k, v in label_map.items()}

    gradcam = GradCAM(model)

    # Load val metadata
    df = pd.read_csv(cfg["paths"]["metadata_csv"])
    df = df[df["split"] == "val"].dropna(subset=["game"]).reset_index(drop=True)

    transform = build_transforms("val")

    print(f"\n[Grad-CAM] Generating {n_samples_per_class} samples per class...")
    total = 0

    for game, group in tqdm(df.groupby("game"), desc="Classes"):
        if game not in label_map:
            continue

        samples = group.sample(min(n_samples_per_class, len(group)), random_state=42)

        for i, (_, row) in enumerate(samples.iterrows()):
            fp  = str(row.get("processed_filepath") or row.get("filepath"))
            img = cv2.imread(fp)
            if img is None:
                continue
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

            tensor = transform(image=img_rgb)["image"].to(device)

            safe_name = game.replace(" ", "_").replace(":", "")
            save_path = out_dir / f"{safe_name}_{i+1}.png"

            visualize_sample(
                gradcam, tensor, img_rgb,
                true_label=game,
                idx_to_class=idx_to_class,
                save_path=save_path,
            )
            total += 1

    print(f"\n[Grad-CAM] ✅ Generated {total} visualizations → {out_dir}/")


if __name__ == "__main__":
    run_gradcam(n_samples_per_class=2)