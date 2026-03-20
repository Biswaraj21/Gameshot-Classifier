"""
app/app.py
───────────
GameShot Classifier — Gradio Web App
Hosted for free on Hugging Face Spaces.

Features:
  - Game title classification (EfficientNet-B0, 24 classes)
  - Top-5 predictions with confidence bars
  - Aesthetic quality score (sharpness + exposure + composition)
  - Grad-CAM heatmap visualization
  - Works with any gaming screenshot
"""

import os
import sys
import json
import torch
import cv2
import numpy as np
import gradio as gr
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path
from PIL import Image

# ── Path setup ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from src.model            import load_checkpoint
from src.dataset          import build_transforms
from src.aesthetic_scorer import AestheticScorer
from src.gradcam          import GradCAM, overlay_heatmap


# ── Load model once at startup ────────────────────────────────────────────────
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT_PATH  = ROOT / "checkpoints" / "best_model.pt"
LABEL_PATH = ROOT / "checkpoints" / "label_map.json"

print(f"[App] Loading model from {CKPT_PATH}...")
model, label_map, epoch, val_acc = load_checkpoint(str(CKPT_PATH), DEVICE)
model.eval()

idx_to_class = {v: k for k, v in label_map.items()}
class_names  = [idx_to_class[i] for i in range(len(label_map))]
TRANSFORM    = build_transforms("val")
GRADCAM      = GradCAM(model)
SCORER       = AestheticScorer()

print(f"[App] ✅ Model ready — {len(class_names)} classes | val_acc={val_acc:.4f}")


# ── Inference ─────────────────────────────────────────────────────────────────
def predict(image: Image.Image):
    """
    Main prediction function called by Gradio.

    Args:
        image: PIL Image uploaded by user

    Returns:
        top5_label     : str — formatted top-5 predictions
        quality_label  : str — formatted quality score
        gradcam_image  : PIL Image — heatmap overlay
        score_plot     : matplotlib figure — quality score bars
    """
    if image is None:
        return "No image provided.", "N/A", None, None

    # Convert PIL → numpy RGB
    img_rgb = np.array(image.convert("RGB"))

    # ── Game Classification ────────────────────────────────────────────────
    tensor = TRANSFORM(image=img_rgb)["image"].unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        logits = model(tensor)
        probs  = torch.softmax(logits, dim=1)[0].cpu().numpy()

    top5_idx   = probs.argsort()[::-1][:5]
    top5_probs = probs[top5_idx]
    top5_names = [idx_to_class[i] for i in top5_idx]

    # Format classification result
    classification_result = {
        top5_names[i]: float(top5_probs[i]) for i in range(5)
    }

    # ── Aesthetic Scoring ──────────────────────────────────────────────────
    quality = SCORER.score(img_rgb)

    quality_text = (
        f"**{quality['label']}**\n\n"
        f"Overall Score: **{quality['total']} / 100**\n\n"
        f"🔍 Sharpness:    {quality['sharpness']:.1f} / 100\n"
        f"💡 Exposure:     {quality['exposure']:.1f} / 100\n"
        f"🎨 Composition:  {quality['composition']:.1f} / 100"
    )

    # ── Grad-CAM ───────────────────────────────────────────────────────────
    tensor_grad = TRANSFORM(image=img_rgb)["image"].to(DEVICE)
    heatmap, pred_idx, confidence = GRADCAM.generate(tensor_grad.unsqueeze(0))

    # Resize original for display
    display_img = cv2.resize(img_rgb, (224, 224))
    overlay     = overlay_heatmap(display_img, heatmap, alpha=0.45)
    gradcam_pil = Image.fromarray(overlay)

    # ── Quality Score Bar Chart ────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(5, 2.5))
    components = ["Sharpness\n(40%)", "Exposure\n(35%)", "Composition\n(25%)", "Overall"]
    scores     = [quality["sharpness"], quality["exposure"], quality["composition"], quality["total"]]
    colors     = ["#3498db", "#2ecc71", "#9b59b6",
                  "#e74c3c" if quality["total"] < 60 else
                  "#f39c12" if quality["total"] < 75 else "#27ae60"]

    bars = ax.barh(components, scores, color=colors, height=0.5)
    ax.set_xlim(0, 100)
    ax.axvline(x=75, color="gray", linestyle="--", alpha=0.4, linewidth=1)
    ax.set_title("Aesthetic Quality Breakdown", fontsize=10, fontweight="bold")
    ax.set_xlabel("Score (0–100)")

    for bar, score in zip(bars, scores):
        ax.text(score + 1, bar.get_y() + bar.get_height() / 2,
                f"{score:.0f}", va="center", fontsize=9)

    plt.tight_layout()

    return classification_result, quality_text, gradcam_pil, fig


# ── Gradio UI ─────────────────────────────────────────────────────────────────
with gr.Blocks(
    title="🎮 GameShot Classifier",
    theme=gr.themes.Soft(primary_hue="violet"),
    css="""
        .gradio-container { max-width: 1000px; margin: auto; }
        .title { text-align: center; margin-bottom: 10px; }
        footer { display: none !important; }
    """
) as demo:

    gr.Markdown(
        """
        <div class="title">
        <h1>🎮📸 GameShot Classifier</h1>
        <p>Upload a gaming screenshot to identify the game and get an aesthetic quality score.</p>
        <p><em>EfficientNet-B0 fine-tuned on 26,000+ screenshots across 24 games • 99.2% accuracy</em></p>
        </div>
        """
    )

    with gr.Row():
        with gr.Column(scale=1):
            input_image = gr.Image(
                type="pil",
                label="📤 Upload Screenshot",
                height=300,
            )
            submit_btn = gr.Button("🔍 Analyse Screenshot", variant="primary", size="lg")

            gr.Examples(
                examples=[],   # add example images here after deployment
                inputs=input_image,
                label="Try an example",
            )

        with gr.Column(scale=1):
            classification_out = gr.Label(
                num_top_classes=5,
                label="🎮 Game Classification (Top-5)",
            )
            quality_out = gr.Markdown(label="📊 Aesthetic Quality Score")

    with gr.Row():
        with gr.Column(scale=1):
            gradcam_out = gr.Image(
                label="🔥 Grad-CAM — What the Model Focuses On",
                height=250,
            )
        with gr.Column(scale=1):
            score_plot_out = gr.Plot(label="📈 Quality Score Breakdown")

    gr.Markdown(
        """
        ---
        ### How it works
        - **Game Classification**: EfficientNet-B0 fine-tuned on 26k+ screenshots using 2-phase transfer learning
        - **Aesthetic Score**: Computer vision signals — sharpness (Laplacian variance), exposure analysis, and rule-of-thirds composition
        - **Grad-CAM**: Shows which regions of the screenshot the model focuses on to make its prediction
        
        *Built as an AI/ML portfolio project • [GitHub](#)*
        """
    )

    submit_btn.click(
        fn=predict,
        inputs=[input_image],
        outputs=[classification_out, quality_out, gradcam_out, score_plot_out],
    )

    # Also trigger on image upload
    input_image.change(
        fn=predict,
        inputs=[input_image],
        outputs=[classification_out, quality_out, gradcam_out, score_plot_out],
    )


# ── Launch ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    demo.launch()