"""
src/dataset.py
───────────────
PyTorch Dataset class for GameShot Classifier.

Reads from the metadata CSV produced in Phase 1.
Supports:
  - Train / val / test splits
  - Albumentations transforms
  - Class-weighted sampling for imbalanced datasets
  - Label encoding for game names and scene types
"""

import pandas as pd
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset, WeightedRandomSampler
from pathlib import Path
from typing import Optional
import albumentations as A
from albumentations.pytorch import ToTensorV2


# ── Transforms ────────────────────────────────────────────────────────────────
def build_transforms(split: str, img_size: int = 224) -> A.Compose:
    """
    Train: augmentation + normalize + tensor
    Val/Test: only resize + normalize (no augmentation — clean evaluation)
    """
    mean = [0.485, 0.456, 0.406]   # ImageNet mean
    std  = [0.229, 0.224, 0.225]   # ImageNet std

    if split == "train":
        return A.Compose([
            A.RandomResizedCrop(height=img_size, width=img_size,
                                scale=(0.7, 1.0), ratio=(0.75, 1.33)),
            A.HorizontalFlip(p=0.5),
            A.RandomBrightnessContrast(brightness_limit=0.2,
                                       contrast_limit=0.2, p=0.5),
            A.HueSaturationValue(hue_shift_limit=10,
                                 sat_shift_limit=20,
                                 val_shift_limit=10, p=0.3),
            A.GaussianBlur(blur_limit=[3, 5], p=0.15),
            A.CoarseDropout(max_holes=4, max_height=32,
                            max_width=32, p=0.2),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ])
    else:
        return A.Compose([
            A.Resize(height=img_size, width=img_size),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ])


# ── Dataset ───────────────────────────────────────────────────────────────────
class GameShotDataset(Dataset):
    """
    Args:
        metadata_csv : path to data/metadata.csv
        split        : "train", "val", or "test"
        transform    : Albumentations Compose pipeline
        label_col    : "game" or "scene_type"
        label_map    : optional pre-built {class_name: int} dict
    """

    def __init__(
        self,
        metadata_csv: str,
        split: str,
        transform: Optional[A.Compose] = None,
        label_col: str = "game",
        label_map: Optional[dict] = None,
    ):
        df_full   = pd.read_csv(metadata_csv)
        self.df   = df_full[df_full["split"] == split].reset_index(drop=True)
        self.df   = self.df.dropna(subset=[label_col]).reset_index(drop=True)

        self.transform = transform
        self.label_col = label_col

        if label_map is None:
            classes = sorted(self.df[label_col].unique().tolist())
            self.label_map = {c: i for i, c in enumerate(classes)}
        else:
            self.label_map = label_map

        self.idx_to_class = {v: k for k, v in self.label_map.items()}
        self.num_classes  = len(self.label_map)

        print(f"[Dataset] split='{split}' | {len(self.df)} images | "
              f"{self.num_classes} classes")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        fp  = str(row.get("processed_filepath") or row.get("filepath"))

        img = cv2.imread(fp)
        if img is None:
            img = np.zeros((224, 224, 3), dtype=np.uint8)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        if self.transform:
            img = self.transform(image=img)["image"]
        else:
            img = torch.from_numpy(img.transpose(2, 0, 1)).float() / 255.0

        label = self.label_map[row[self.label_col]]
        return img, label

    def get_class_names(self) -> list:
        return [self.idx_to_class[i] for i in range(self.num_classes)]


# ── Helpers ───────────────────────────────────────────────────────────────────
def get_class_weights(dataset: GameShotDataset) -> torch.Tensor:
    """Inverse-frequency weights for CrossEntropyLoss."""
    labels  = [dataset.label_map[row[dataset.label_col]]
                for _, row in dataset.df.iterrows()]
    counts  = np.bincount(labels, minlength=dataset.num_classes).astype(float)
    counts  = np.where(counts == 0, 1, counts)
    weights = 1.0 / counts
    weights = weights / weights.sum()
    return torch.tensor(weights, dtype=torch.float32)


def get_weighted_sampler(dataset: GameShotDataset) -> WeightedRandomSampler:
    """Balanced batch sampler — use instead of shuffle=True for imbalanced data."""
    labels = [dataset.label_map[row[dataset.label_col]]
               for _, row in dataset.df.iterrows()]
    counts              = np.bincount(labels, minlength=dataset.num_classes).astype(float)
    counts              = np.where(counts == 0, 1, counts)
    weights_per_class   = 1.0 / counts
    sample_weights      = [weights_per_class[l] for l in labels]
    return WeightedRandomSampler(
        weights=torch.tensor(sample_weights, dtype=torch.float64),
        num_samples=len(sample_weights),
        replacement=True,
    )