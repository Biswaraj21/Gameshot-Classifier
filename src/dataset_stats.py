"""
src/dataset_stats.py
─────────────────────
Generates a full Exploratory Data Analysis (EDA) report on the
collected and preprocessed dataset.

Outputs:
  - Console summary
  - data/eda_report.png  (class distribution + quality score plots)
  - data/sample_grid.png (visual sample grid per class)

Run:
    python src/dataset_stats.py
"""

import yaml
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from pathlib import Path
from PIL import Image


CONFIG_PATH = Path(__file__).parent.parent / "configs" / "data_config.yaml"

def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


# ── Report ────────────────────────────────────────────────────────────────────
def generate_report(cfg: dict):
    meta_path = Path(cfg["paths"]["metadata_csv"])
    data_dir  = Path("data")

    if not meta_path.exists():
        print("[Stats] ❌ No metadata CSV found. Run collection + preprocessing first.")
        return

    df = pd.read_csv(meta_path)
    print("=" * 60)
    print("  GAMESHOT CLASSIFIER — Dataset EDA Report")
    print("=" * 60)
    print(f"\nTotal images    : {len(df):,}")
    print(f"Unique games    : {df['game'].nunique()}")
    print(f"Sources         : {df['source'].value_counts().to_dict()}")
    print(f"Split breakdown :")
    print(df["split"].value_counts().to_string())
    print(f"\nScene type labels assigned: {df['scene_type'].notna().sum()} / {len(df)}")

    if "blur_score" in df.columns:
        print(f"\nBlur score      : mean={df['blur_score'].mean():.1f}, "
              f"min={df['blur_score'].min():.1f}, max={df['blur_score'].max():.1f}")
    if "brightness" in df.columns:
        print(f"Brightness      : mean={df['brightness'].mean():.1f}, "
              f"min={df['brightness'].min():.1f}, max={df['brightness'].max():.1f}")

    # ── Plot 1: Class distribution ─────────────────────────────────────────────
    sns.set_theme(style="darkgrid")
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle("GameShot Classifier — Dataset EDA", fontsize=16, fontweight="bold")

    # Class counts
    ax = axes[0, 0]
    game_counts = df["game"].value_counts()
    sns.barplot(x=game_counts.values, y=game_counts.index, ax=ax, palette="viridis")
    ax.set_title("Images per Game Class")
    ax.set_xlabel("Count")
    ax.set_ylabel("Game")
    for i, v in enumerate(game_counts.values):
        ax.text(v + 10, i, str(v), va="center", fontsize=8)

    # Source distribution
    ax = axes[0, 1]
    source_counts = df["source"].value_counts()
    ax.pie(source_counts.values, labels=source_counts.index,
           autopct="%1.1f%%", startangle=140,
           colors=sns.color_palette("Set2", len(source_counts)))
    ax.set_title("Images by Source")

    # Blur score distribution
    ax = axes[1, 0]
    if "blur_score" in df.columns and df["blur_score"].notna().sum() > 0:
        df["blur_score"].dropna().hist(bins=50, ax=ax, color="#4C72B0", edgecolor="white")
        ax.axvline(cfg["quality"]["blur_threshold"], color="red",
                   linestyle="--", label=f"Threshold ({cfg['quality']['blur_threshold']})")
        ax.set_title("Blur Score Distribution (Laplacian Variance)")
        ax.set_xlabel("Blur Score")
        ax.set_ylabel("Count")
        ax.legend()
    else:
        ax.set_title("Blur Score (not computed yet)")
        ax.text(0.5, 0.5, "Run preprocess.py first", ha="center", va="center",
                transform=ax.transAxes, fontsize=12, color="gray")

    # Split pie
    ax = axes[1, 1]
    split_counts = df["split"].value_counts()
    if split_counts.notna().any():
        ax.pie(split_counts.values, labels=split_counts.index,
               autopct="%1.1f%%", startangle=90,
               colors=["#2ecc71", "#3498db", "#e74c3c"])
        ax.set_title("Train / Val / Test Split")
    else:
        ax.set_title("Splits (not assigned yet)")

    plt.tight_layout()
    eda_path = data_dir / "eda_report.png"
    plt.savefig(eda_path, dpi=150, bbox_inches="tight")
    print(f"\n[Stats] EDA plot saved → {eda_path}")
    plt.close()

    # ── Plot 2: Sample grid (3 images per game class) ──────────────────────────
    games      = df["game"].dropna().unique()[:12]  # show at most 12 games
    n_cols     = 3
    n_rows     = len(games)
    fig, axes  = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3, n_rows * 2))
    fig.suptitle("Sample Images per Class", fontsize=14, fontweight="bold")

    for row_idx, game in enumerate(games):
        game_df  = df[df["game"] == game].dropna(subset=["processed_filepath"])
        if len(game_df) == 0:
            game_df = df[df["game"] == game].dropna(subset=["filepath"])

        samples = game_df.sample(min(n_cols, len(game_df)), random_state=42)
        for col_idx in range(n_cols):
            ax = axes[row_idx, col_idx] if n_rows > 1 else axes[col_idx]
            ax.axis("off")
            if col_idx < len(samples):
                row = samples.iloc[col_idx]
                fp  = row.get("processed_filepath") or row.get("filepath")
                try:
                    img = Image.open(fp).convert("RGB")
                    ax.imshow(img)
                    if col_idx == 0:
                        ax.set_ylabel(game, fontsize=7, rotation=0,
                                      labelpad=60, va="center")
                except Exception:
                    ax.text(0.5, 0.5, "N/A", ha="center", va="center",
                            transform=ax.transAxes, color="gray")

    plt.tight_layout()
    grid_path = data_dir / "sample_grid.png"
    plt.savefig(grid_path, dpi=150, bbox_inches="tight")
    print(f"[Stats] Sample grid saved → {grid_path}")
    plt.close()

    print("\n[Stats] ✅ EDA complete.")


if __name__ == "__main__":
    cfg = load_config()
    generate_report(cfg)