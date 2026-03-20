"""
src/aesthetic_scorer.py
────────────────────────
Aesthetic Quality Scorer for gaming screenshots.

Combines 3 computer-vision signals into a single 0–100 quality score:

  1. Sharpness   — Laplacian variance (is the image in focus?)
  2. Exposure    — Brightness + contrast distribution (well lit?)
  3. Composition — Rule of thirds + subject saliency (visually balanced?)

No ML model needed — pure OpenCV signal processing.
Fast enough to run in real-time in the Gradio app.

Usage:
    from src.aesthetic_scorer import AestheticScorer
    scorer = AestheticScorer()
    result = scorer.score(image_rgb)   # numpy (H,W,3) uint8
    print(result)
    # {
    #   'total':       82.4,
    #   'sharpness':   91.0,
    #   'exposure':    78.5,
    #   'composition': 77.6,
    #   'label':       'Great Shot',
    #   'breakdown':   {...}
    # }
"""

import cv2
import numpy as np
from dataclasses import dataclass
from typing import Optional


# ── Score label thresholds ────────────────────────────────────────────────────
SCORE_LABELS = [
    (90, "🏆 Wallpaper Quality"),
    (75, "✨ Great Shot"),
    (60, "👍 Good Shot"),
    (40, "📷 Average"),
    ( 0, "⚠️  Poor Quality"),
]

def score_to_label(score: float) -> str:
    for threshold, label in SCORE_LABELS:
        if score >= threshold:
            return label
    return "⚠️  Poor Quality"


# ── Individual signal scorers ─────────────────────────────────────────────────

def score_sharpness(gray: np.ndarray) -> tuple[float, dict]:
    """
    Laplacian variance measures edge strength — blurry images have low variance.

    Calibrated against gaming screenshots:
      < 50   → very blurry (motion blur, heavy compression)
      50–200 → acceptable
      200–800→ sharp
      800+   → very sharp (high-res, clean render)
    """
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Map to 0–100 with soft saturation
    if lap_var < 50:
        score = (lap_var / 50) * 30          # 0–30
    elif lap_var < 200:
        score = 30 + ((lap_var - 50) / 150) * 30    # 30–60
    elif lap_var < 800:
        score = 60 + ((lap_var - 200) / 600) * 30   # 60–90
    else:
        score = 90 + min(10, (lap_var - 800) / 500) # 90–100

    return round(min(score, 100), 1), {"laplacian_variance": round(lap_var, 1)}


def score_exposure(gray: np.ndarray, bgr: np.ndarray) -> tuple[float, dict]:
    """
    Combines:
      - Brightness: mean pixel value (want 80–180 for gaming screens)
      - Contrast:   std dev of pixel values (want > 40 — not washed out)
      - Clipping:   % of pixels that are pure black or pure white (want < 5%)
    """
    mean_brightness = float(gray.mean())
    std_brightness  = float(gray.std())
    black_clip      = float((gray < 10).mean() * 100)
    white_clip      = float((gray > 245).mean() * 100)
    total_clip      = black_clip + white_clip

    # Brightness score (bell curve centered at 130)
    brightness_score = max(0, 100 - abs(mean_brightness - 130) * 1.2)

    # Contrast score
    contrast_score = min(100, (std_brightness / 60) * 100)

    # Clipping penalty
    clip_penalty = min(40, total_clip * 4)

    exposure_score = (brightness_score * 0.4 + contrast_score * 0.4) - clip_penalty * 0.2

    return round(max(0, min(exposure_score, 100)), 1), {
        "mean_brightness": round(mean_brightness, 1),
        "contrast_std":    round(std_brightness, 1),
        "black_clip_pct":  round(black_clip, 2),
        "white_clip_pct":  round(white_clip, 2),
    }


def score_composition(rgb: np.ndarray) -> tuple[float, dict]:
    """
    Two composition signals:

    1. Saliency distribution — does the image have a clear focal point?
       Uses OpenCV's SpectralResidual saliency map.
       Good composition = saliency concentrated, not spread uniformly.

    2. Rule of thirds — is the salient region near a thirds intersection?
       Intersections at (1/3, 1/3), (1/3, 2/3), (2/3, 1/3), (2/3, 2/3)
    """
    h, w = rgb.shape[:2]

    # ── Saliency map ──────────────────────────────────────────────────────
    saliency = cv2.saliency.StaticSaliencySpectralResidual_create()
    success, sal_map = saliency.computeSaliency(rgb)

    if not success:
        return 50.0, {"saliency": "unavailable"}

    sal_map = (sal_map * 255).astype(np.uint8)

    # Concentration: std dev of saliency (high = focused subject)
    sal_std  = float(sal_map.std())
    sal_mean = float(sal_map.mean())

    # Score: higher std = more concentrated saliency = better composition
    concentration_score = min(100, (sal_std / 60) * 100)

    # ── Rule of thirds ────────────────────────────────────────────────────
    # Find centroid of high-saliency region
    threshold  = sal_mean + sal_std
    high_sal   = (sal_map > threshold).astype(np.uint8)
    moments    = cv2.moments(high_sal)

    thirds_score = 50.0  # default if no clear subject
    if moments["m00"] > 0:
        cx = moments["m10"] / moments["m00"] / w   # 0–1
        cy = moments["m01"] / moments["m00"] / h   # 0–1

        # Distance to nearest thirds intersection
        thirds_x = [1/3, 2/3]
        thirds_y = [1/3, 2/3]
        min_dist = min(
            np.sqrt((cx - tx)**2 + (cy - ty)**2)
            for tx in thirds_x for ty in thirds_y
        )
        # max possible distance to a thirds point ≈ 0.47
        thirds_score = max(0, 100 - (min_dist / 0.47) * 100)
    else:
        cx, cy = 0.5, 0.5

    composition_score = concentration_score * 0.6 + thirds_score * 0.4

    return round(min(composition_score, 100), 1), {
        "saliency_std":       round(sal_std, 2),
        "subject_center_x":   round(cx, 3),
        "subject_center_y":   round(cy, 3),
        "thirds_distance":    round(min_dist if moments.get("m00", 0) > 0 else 0.5, 3),
    }


# ── Main scorer class ─────────────────────────────────────────────────────────
class AestheticScorer:
    """
    Combines sharpness, exposure, and composition into a single quality score.

    Weights:
        sharpness   40% — most impactful for screenshot quality
        exposure    35% — lighting/contrast matters a lot
        composition 25% — nice-to-have, harder to control in gaming
    """

    WEIGHTS = {"sharpness": 0.40, "exposure": 0.35, "composition": 0.25}

    def score(self, image_rgb: np.ndarray) -> dict:
        """
        Args:
            image_rgb: numpy array (H, W, 3) uint8, RGB

        Returns:
            dict with total score, per-component scores, label, and breakdown
        """
        if image_rgb is None or image_rgb.size == 0:
            return self._empty_result()

        bgr  = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

        sharpness_score,   sharp_detail   = score_sharpness(gray)
        exposure_score,    exposure_detail = score_exposure(gray, bgr)
        composition_score, comp_detail     = score_composition(image_rgb)

        total = (
            sharpness_score   * self.WEIGHTS["sharpness"]   +
            exposure_score    * self.WEIGHTS["exposure"]     +
            composition_score * self.WEIGHTS["composition"]
        )
        total = round(min(total, 100), 1)

        return {
            "total":       total,
            "sharpness":   sharpness_score,
            "exposure":    exposure_score,
            "composition": composition_score,
            "label":       score_to_label(total),
            "breakdown": {
                "sharpness":   sharp_detail,
                "exposure":    exposure_detail,
                "composition": comp_detail,
            },
        }

    def _empty_result(self) -> dict:
        return {
            "total": 0.0, "sharpness": 0.0,
            "exposure": 0.0, "composition": 0.0,
            "label": "⚠️  Invalid Image", "breakdown": {},
        }


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    scorer = AestheticScorer()

    if len(sys.argv) > 1:
        img_path = sys.argv[1]
        img = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        # Generate a synthetic test image
        print("[Test] No image path provided — using synthetic test image")
        img_rgb = np.random.randint(80, 180, (224, 224, 3), dtype=np.uint8)

    result = scorer.score(img_rgb)

    print("\n── Aesthetic Quality Score ──────────────────")
    print(f"  Overall : {result['total']:>6.1f} / 100  {result['label']}")
    print(f"  Sharpness   ({int(AestheticScorer.WEIGHTS['sharpness']*100)}%): {result['sharpness']:>6.1f}")
    print(f"  Exposure    ({int(AestheticScorer.WEIGHTS['exposure']*100)}%): {result['exposure']:>6.1f}")
    print(f"  Composition ({int(AestheticScorer.WEIGHTS['composition']*100)}%): {result['composition']:>6.1f}")
    print("\n  Breakdown:")
    for component, details in result["breakdown"].items():
        print(f"    {component}:")
        for k, v in details.items():
            print(f"      {k}: {v}")