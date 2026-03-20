"""
src/augment.py
───────────────
Augments the training split to balance class distribution
and increase dataset diversity.

Uses Albumentations — the industry standard for vision augmentation.
Only the TRAINING split is augmented; val/test remain clean.

Run:
    python src/augment.py
"""

import yaml
import pandas as pd
import numpy as np
import albumentations as A
import cv2
from pathlib import Path
from tqdm import tqdm
from PIL import Image


# ── Config ────────────────────────────────────────────────────────────────────
CONFIG_PATH = Path(__file__).parent.parent / "configs" / "data_config.yaml"

def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


# ── Build Albumentations transform pipeline ───────────────────────────────────
def build_transform(cfg: dict) -> A.Compose:
    """
    Constructs an Albumentations pipeline from the config file.
    Gaming screenshots benefit from:
      - Horizontal flips (many game scenes are symmetric)
      - Brightness/contrast (mimics different monitor calibrations)
      - Hue/saturation shifts (different game art styles)
      - Mild blur (simulates motion or compression artifacts)
      - Random crops (focus on sub-regions of the scene)
    """
    aug_cfg    = cfg["augmentation"]
    transforms = aug_cfg["transforms"]

    # Build list of albumentations transforms from config
    transform_list = []
    for t in transforms:
        for name, params in t.items():
            cls = getattr(A, name, None)
            if cls is None:
                print(f"  ⚠️  Unknown transform: {name}. Skipping.")
                continue
            transform_list.append(cls(**params))

    return A.Compose(transform_list)


# ── Augment a single image ────────────────────────────────────────────────────
def augment_image(
    src_path: Path,
    dst_path: Path,
    transform: A.Compose,
    aug_idx: int,
) -> bool:
    """Apply transform and save augmented image. Returns True on success."""
    try:
        img = cv2.imread(str(src_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        augmented = transform(image=img)["image"]
        augmented_bgr = cv2.cvtColor(augmented, cv2.COLOR_RGB2BGR)

        dst_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst_path), augmented_bgr)
        return True
    except Exception as e:
        print(f"  ⚠️  Failed to augment {src_path}: {e}")
        return False


# ── Main ──────────────────────────────────────────────────────────────────────
def augment_dataset(cfg: dict) -> pd.DataFrame:
    meta_path     = Path(cfg["paths"]["metadata_csv"])
    aug_dir       = Path(cfg["paths"]["augmented_dir"])
    target_count  = cfg["augmentation"]["target_per_class"]
    proc_dir      = Path(cfg["paths"]["processed_dir"])

    aug_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(meta_path)
    train_df = df[df["split"] == "train"].copy()

    print(f"[Augment] Training images before augmentation: {len(train_df)}")
    print("[Augment] Class distribution:")
    print(train_df["game"].value_counts().to_string())

    transform = build_transform(cfg)

    new_records = []

    for game, group in tqdm(train_df.groupby("game"), desc="Classes"):
        current_count = len(group)
        needed        = max(0, target_count - current_count)

        if needed == 0:
            print(f"  {game}: already has {current_count} ≥ {target_count}, skipping.")
            continue

        print(f"  {game}: {current_count} images → generating {needed} augmented copies...")

        # Sample with replacement to get `needed` source images
        sources = group.sample(n=needed, replace=True, random_state=42)

        for aug_idx, (_, row) in enumerate(sources.iterrows()):
            src_path = Path(row.get("processed_filepath", row["filepath"]))
            if not src_path.exists():
                continue

            safe_game = game.replace(" ", "_").replace(":", "")
            filename  = f"aug_{safe_game}_{aug_idx:05d}.jpg"
            dst_path  = aug_dir / safe_game / filename

            success = augment_image(src_path, dst_path, transform, aug_idx)
            if success:
                new_records.append({
                    "filepath":            str(src_path),
                    "processed_filepath":  str(dst_path),
                    "game":                game,
                    "source":              "augmented",
                    "scene_type":          row.get("scene_type"),
                    "split":               "train",
                    "blur_score":          None,
                    "brightness":          None,
                    "phash":               None,
                })

    aug_df = pd.DataFrame(new_records)
    print(f"\n[Augment] Generated {len(aug_df)} augmented images.")

    # Merge augmented rows into metadata
    full_df = pd.concat([df, aug_df], ignore_index=True)
    full_df.to_csv(meta_path, index=False)

    # Final class distribution (train only)
    train_final = full_df[full_df["split"] == "train"]
    print("\n[Augment] Final training class distribution:")
    print(train_final["game"].value_counts().to_string())
    print(f"\n[Augment] ✅ Done. Total dataset: {len(full_df)} images.")
    print(f"  Train: {len(train_final)}")
    print(f"  Val:   {len(full_df[full_df['split'] == 'val'])}")
    print(f"  Test:  {len(full_df[full_df['split'] == 'test'])}")

    return full_df


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    cfg = load_config()
    augment_dataset(cfg)