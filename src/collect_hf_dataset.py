"""
src/collect_hf_dataset.py
─────────────────────────
Source 1: Download the Bingsu/Gameplay_Images dataset from Hugging Face.
10,000 labeled gaming screenshots across 10 game classes.
No API key required — uses the open `datasets` library.

Run:
    python src/collect_hf_dataset.py
"""

import os
import yaml
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from datasets import load_dataset
from PIL import Image


# ── Config ────────────────────────────────────────────────────────────────────
CONFIG_PATH = Path(__file__).parent.parent / "configs" / "data_config.yaml"

def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


# ── Main ──────────────────────────────────────────────────────────────────────
def collect_hf_dataset(cfg: dict) -> pd.DataFrame:
    hf_cfg   = cfg["huggingface"]
    raw_dir  = Path(cfg["paths"]["raw_dir"]) / hf_cfg["output_subdir"]
    raw_dir.mkdir(parents=True, exist_ok=True)

    print(f"[HF] Loading dataset: {hf_cfg['repo_id']} (split={hf_cfg['split']})")
    print("[HF] This may take a few minutes on first run (downloads ~1.2 GB)...\n")

    dataset = load_dataset(hf_cfg["repo_id"], split=hf_cfg["split"])

    # Class label names from the dataset's ClassLabel feature
    label_names = dataset.features["label"].names
    print(f"[HF] Classes ({len(label_names)}): {label_names}\n")

    records = []
    for idx, sample in enumerate(tqdm(dataset, desc="Saving images")):
        img: Image.Image = sample["image"]
        label_id: int    = sample["label"]
        label_name: str  = label_names[label_id]

        # Save into per-class subfolders (standard ImageFolder layout)
        class_dir = raw_dir / label_name
        class_dir.mkdir(parents=True, exist_ok=True)

        filename = f"hf_{idx:05d}.png"
        save_path = class_dir / filename
        img.save(save_path)

        records.append({
            "filepath":   str(save_path),
            "game":       label_name,
            "source":     "huggingface",
            "scene_type": None,          # to be labeled later
            "width":      img.width,
            "height":     img.height,
        })

    df = pd.DataFrame(records)
    print(f"\n[HF] ✅ Saved {len(df)} images across {df['game'].nunique()} classes.")
    print(df["game"].value_counts().to_string())
    return df


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    cfg = load_config()
    df  = collect_hf_dataset(cfg)

    # Append to global metadata CSV
    meta_path = Path(cfg["paths"]["metadata_csv"])
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    if meta_path.exists():
        existing = pd.read_csv(meta_path)
        df = pd.concat([existing, df], ignore_index=True)

    df.to_csv(meta_path, index=False)
    print(f"\n[HF] Metadata saved → {meta_path}")