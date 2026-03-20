"""
src/preprocess.py
──────────────────
Cleans, resizes, deduplicates, and splits the raw collected dataset.

Steps:
  1. Load all images from data/raw/
  2. Filter out corrupt, too-small, or blurry images
  3. Perceptual-hash deduplication (removes near-duplicates)
  4. Resize to target resolution (224x224 for model input)
  5. Train / Val / Test split with stratification by game label
  6. Save processed images and updated metadata CSV

Run:
    python src/preprocess.py
"""

import yaml
import shutil
import pandas as pd
import numpy as np
import cv2
import imagehash
from PIL import Image
from pathlib import Path
from tqdm import tqdm
from sklearn.model_selection import train_test_split


# ── Config ────────────────────────────────────────────────────────────────────
CONFIG_PATH = Path(__file__).parent.parent / "configs" / "data_config.yaml"

def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


# ── Quality Filters ───────────────────────────────────────────────────────────
def compute_blur_score(img_path: Path) -> float:
    """Laplacian variance — low value = blurry image."""
    img_bgr = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    if img_bgr is None:
        return 0.0
    return float(cv2.Laplacian(img_bgr, cv2.CV_64F).var())


def compute_brightness(img_path: Path) -> float:
    """Mean pixel brightness (0–255)."""
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        return 0.0
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return float(hsv[:, :, 2].mean())


def is_corrupt(img_path: Path) -> bool:
    """Try to open the image — returns True if it fails."""
    try:
        Image.open(img_path).verify()
        return False
    except Exception:
        return True


def compute_phash(img_path: Path) -> str:
    """Compute perceptual hash for near-duplicate detection."""
    try:
        return str(imagehash.phash(Image.open(img_path)))
    except Exception:
        return ""


# ── Main Pipeline ─────────────────────────────────────────────────────────────
def preprocess(cfg: dict) -> pd.DataFrame:
    prep_cfg  = cfg["preprocessing"]
    qual_cfg  = cfg["quality"]
    raw_dir   = Path(cfg["paths"]["raw_dir"])
    proc_dir  = Path(cfg["paths"]["processed_dir"])
    meta_path = Path(cfg["paths"]["metadata_csv"])

    target_w, target_h  = prep_cfg["target_size"]
    hash_threshold       = prep_cfg["dedup_hash_threshold"]
    min_file_kb          = prep_cfg["min_file_size_kb"]
    blur_thresh          = qual_cfg["blur_threshold"]
    brightness_min, brightness_max = qual_cfg["brightness_range"]

    # ── Load existing metadata ─────────────────────────────────────────────────
    if meta_path.exists():
        df = pd.read_csv(meta_path)
        print(f"[Preprocess] Loaded {len(df)} records from metadata CSV.")
    else:
        # Discover images from raw directory if metadata doesn't exist
        print("[Preprocess] No metadata CSV found. Discovering images from raw dir...")
        filepaths = list(raw_dir.rglob("*.png")) + \
                    list(raw_dir.rglob("*.jpg")) + \
                    list(raw_dir.rglob("*.jpeg"))
        df = pd.DataFrame({"filepath": [str(p) for p in filepaths]})
        df["game"] = df["filepath"].apply(lambda p: Path(p).parent.name)
        df["source"] = "unknown"
        df["scene_type"] = None

    df["filepath"] = df["filepath"].apply(lambda p: Path(p))

    # ── Step 1: Filter corrupt / too-small images ──────────────────────────────
    print("\n[Step 1] Filtering corrupt and undersized images...")
    initial_count = len(df)

    valid_mask = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="  Checking"):
        p = row["filepath"]
        if not Path(p).exists():
            valid_mask.append(False)
            continue
        if Path(p).stat().st_size < min_file_kb * 1024:
            valid_mask.append(False)
            continue
        if is_corrupt(p):
            valid_mask.append(False)
            continue
        valid_mask.append(True)

    df = df[valid_mask].reset_index(drop=True)
    print(f"  → Removed {initial_count - len(df)} corrupt/small images. Remaining: {len(df)}")

    # ── Step 2: Quality scoring (blur + brightness) ────────────────────────────
    print("\n[Step 2] Computing quality scores...")
    df["blur_score"]  = [compute_blur_score(p)  for p in tqdm(df["filepath"], desc="  Blur")]
    df["brightness"]  = [compute_brightness(p)  for p in tqdm(df["filepath"], desc="  Brightness")]

    before = len(df)
    df = df[df["blur_score"] >= blur_thresh].reset_index(drop=True)
    df = df[df["brightness"].between(brightness_min, brightness_max)].reset_index(drop=True)
    print(f"  → Removed {before - len(df)} low-quality images. Remaining: {len(df)}")

    # ── Step 3: Perceptual hash deduplication ──────────────────────────────────
    print("\n[Step 3] Deduplicating via perceptual hash...")
    df["phash"] = [compute_phash(p) for p in tqdm(df["filepath"], desc="  Hashing")]

    seen_hashes: dict[str, str] = {}
    keep_mask = []
    for _, row in df.iterrows():
        h = row["phash"]
        if not h:
            keep_mask.append(False)
            continue
        is_dup = any(
            abs(int(h, 16) - int(seen_h, 16)) <= hash_threshold
            for seen_h in seen_hashes
        )
        if is_dup:
            keep_mask.append(False)
        else:
            seen_hashes[h] = str(row["filepath"])
            keep_mask.append(True)

    before = len(df)
    df = df[keep_mask].reset_index(drop=True)
    print(f"  → Removed {before - len(df)} near-duplicates. Remaining: {len(df)}")

    # ── Step 4: Resize and save to processed/ ─────────────────────────────────
    print(f"\n[Step 4] Resizing to {target_w}x{target_h} and saving to {proc_dir}...")
    proc_dir.mkdir(parents=True, exist_ok=True)

    new_paths = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="  Resizing"):
        src = Path(row["filepath"])
        # Preserve game folder structure
        relative = src.relative_to(raw_dir)
        dst = proc_dir / relative
        dst.parent.mkdir(parents=True, exist_ok=True)

        try:
            img = Image.open(src).convert("RGB")
            img = img.resize((target_w, target_h), Image.LANCZOS)
            img.save(dst)
            new_paths.append(str(dst))
        except Exception as e:
            print(f"  ⚠️  Failed to resize {src}: {e}")
            new_paths.append(str(src))  # fall back to original path

    df["processed_filepath"] = new_paths

    # ── Step 5: Train / Val / Test split ──────────────────────────────────────
    print("\n[Step 5] Creating stratified train/val/test split...")
    train_ratio, val_ratio, test_ratio = prep_cfg["train_val_test_split"]

    # Only stratify on rows with a valid game label
    labeled = df.dropna(subset=["game"])

    train_val, test = train_test_split(
        labeled, test_size=test_ratio, stratify=labeled["game"], random_state=42
    )
    val_size_adjusted = val_ratio / (train_ratio + val_ratio)
    train, val = train_test_split(
        train_val, test_size=val_size_adjusted, stratify=train_val["game"], random_state=42
    )

    df.loc[train.index, "split"] = "train"
    df.loc[val.index,   "split"] = "val"
    df.loc[test.index,  "split"] = "test"

    print(f"  Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")

    # ── Save metadata ──────────────────────────────────────────────────────────
    df["filepath"] = df["filepath"].astype(str)
    df.to_csv(meta_path, index=False)
    print(f"\n[Preprocess] ✅ Done. Metadata saved → {meta_path}")

    # ── Summary ───────────────────────────────────────────────────────────────
    print("\n── Dataset Summary ──────────────────────────────────────────────")
    print(df["game"].value_counts().to_string())
    print(f"\nTotal clean images: {len(df)}")
    return df


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    cfg = load_config()
    preprocess(cfg)