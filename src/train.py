"""
src/train.py
─────────────
Main training script for GameShot Classifier.

Strategy (2-phase fine-tuning):
  Phase A — Warm-up (epochs 1–5):
    Freeze backbone, only train classifier head.
    Lets the new head adapt before touching pretrained weights.

  Phase B — Full fine-tuning (epochs 6–30):
    Unfreeze backbone, use lower LR for backbone vs head.
    Extracts game-specific features from pretrained ImageNet knowledge.

Run:
    python src/train.py
    python src/train.py --config configs/train_config.yaml
    python src/train.py --arch vit_small_patch16_224   # try ViT instead
"""

import argparse
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from pathlib import Path
from tqdm import tqdm

from src.dataset import GameShotDataset, build_transforms, get_class_weights, get_weighted_sampler
from src.model   import GameShotClassifier, save_checkpoint
from src.utils   import set_seed, get_device, compute_accuracy, compute_topk_accuracy, \
                         AverageMeter, EarlyStopping, TrainingLogger


# ── Config ────────────────────────────────────────────────────────────────────
def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ── One training epoch ────────────────────────────────────────────────────────
def train_one_epoch(
    model, loader, optimizer, criterion, scaler, device, cfg
) -> dict:
    model.train()
    loss_meter = AverageMeter("loss")
    acc_meter  = AverageMeter("acc")

    for imgs, labels in tqdm(loader, desc="  Train", leave=False):
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()

        with torch.cuda.amp.autocast(enabled=cfg["training"]["mixed_precision"]):
            logits = model(imgs)
            loss   = criterion(logits, labels)

        scaler.scale(loss).backward()

        # Gradient clipping
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), cfg["training"]["gradient_clip"]
        )

        scaler.step(optimizer)
        scaler.update()

        batch_size = imgs.size(0)
        loss_meter.update(loss.item(), batch_size)
        acc_meter.update(compute_accuracy(logits.detach(), labels), batch_size)

    return {"train_loss": loss_meter.avg, "train_acc": acc_meter.avg}


# ── Validation epoch ──────────────────────────────────────────────────────────
@torch.no_grad()
def validate(model, loader, criterion, device, cfg) -> dict:
    model.eval()
    loss_meter  = AverageMeter("val_loss")
    acc_meter   = AverageMeter("val_acc")
    top3_meter  = AverageMeter("val_top3")

    for imgs, labels in tqdm(loader, desc="  Val  ", leave=False):
        imgs, labels = imgs.to(device), labels.to(device)

        with torch.cuda.amp.autocast(enabled=cfg["training"]["mixed_precision"]):
            logits = model(imgs)
            loss   = criterion(logits, labels)

        batch_size = imgs.size(0)
        loss_meter.update(loss.item(), batch_size)
        acc_meter.update(compute_accuracy(logits, labels), batch_size)
        top3_meter.update(compute_topk_accuracy(logits, labels, k=3), batch_size)

    return {
        "val_loss": loss_meter.avg,
        "val_acc":  acc_meter.avg,
        "val_top3": top3_meter.avg,
    }


# ── Main training loop ────────────────────────────────────────────────────────
def train(cfg: dict, arch_override: str = None):
    set_seed(cfg["training"]["seed"])
    device = get_device()

    # ── Datasets & DataLoaders ─────────────────────────────────────────────
    train_ds = GameShotDataset(
        metadata_csv=cfg["paths"]["metadata_csv"],
        split="train",
        transform=build_transforms("train"),
    )
    val_ds = GameShotDataset(
        metadata_csv=cfg["paths"]["metadata_csv"],
        split="val",
        transform=build_transforms("val"),
        label_map=train_ds.label_map,   # share label map!
    )

    label_map    = train_ds.label_map
    num_classes  = train_ds.num_classes
    class_names  = train_ds.get_class_names()
    print(f"\n[Train] Classes: {class_names}")

    train_sampler = get_weighted_sampler(train_ds)
    train_loader  = DataLoader(
        train_ds,
        batch_size=cfg["training"]["batch_size"],
        sampler=train_sampler,
        num_workers=cfg["training"]["num_workers"],
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["training"]["batch_size"] * 2,
        shuffle=False,
        num_workers=cfg["training"]["num_workers"],
        pin_memory=True,
    )

    # ── Model ──────────────────────────────────────────────────────────────
    arch = arch_override or cfg["model"]["architecture"]
    model = GameShotClassifier(
        architecture=arch,
        num_classes=num_classes,
        pretrained=cfg["model"]["pretrained"],
        dropout=cfg["model"]["dropout"],
    ).to(device)

    params = model.count_parameters()
    print(f"[Model] {arch} | "
          f"Total params: {params['total']:,} | "
          f"Trainable: {params['trainable']:,}")

    # ── Loss ───────────────────────────────────────────────────────────────
    class_weights = get_class_weights(train_ds).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        label_smoothing=cfg["loss"]["label_smoothing"],
    )

    # ── Optimizer & Scheduler ──────────────────────────────────────────────
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["optimizer"]["lr"],
        weight_decay=cfg["optimizer"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=cfg["scheduler"]["T_max"],
        eta_min=cfg["scheduler"]["eta_min"],
    )
    scaler = torch.cuda.amp.GradScaler(
        enabled=cfg["training"]["mixed_precision"] and device.type == "cuda"
    )

    # ── Utilities ──────────────────────────────────────────────────────────
    early_stopper = EarlyStopping(
        patience=cfg["early_stopping"]["patience"],
        monitor=cfg["early_stopping"]["monitor"],
    )
    logger = TrainingLogger(cfg["paths"]["log_dir"])

    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    best_val_acc  = 0.0
    best_ckpt_path = ckpt_dir / "best_model.pt"
    warmup_epochs  = 5

    # ── Training Loop ──────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Starting training for {cfg['training']['epochs']} epochs")
    print(f"  Phase A (epochs 1–{warmup_epochs}): head-only warm-up")
    print(f"  Phase B (epochs {warmup_epochs+1}–{cfg['training']['epochs']}): full fine-tune")
    print(f"{'='*60}\n")

    for epoch in range(1, cfg["training"]["epochs"] + 1):

        # ── Phase switching ────────────────────────────────────────────────
        if epoch == 1:
            model.freeze_backbone()
        elif epoch == warmup_epochs + 1:
            model.unfreeze_backbone()
            # Use lower LR for backbone to preserve pretrained knowledge
            optimizer = torch.optim.AdamW([
                {"params": model.backbone.parameters(),   "lr": cfg["optimizer"]["lr"] * 0.1},
                {"params": model.classifier.parameters(), "lr": cfg["optimizer"]["lr"]},
            ], weight_decay=cfg["optimizer"]["weight_decay"])
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=cfg["scheduler"]["T_max"] - warmup_epochs,
                eta_min=cfg["scheduler"]["eta_min"],
            )
            print(f"[Epoch {epoch}] Switched to full fine-tuning with differential LR")

        # ── Train & validate ───────────────────────────────────────────────
        train_metrics = train_one_epoch(model, train_loader, optimizer,
                                         criterion, scaler, device, cfg)
        val_metrics   = validate(model, val_loader, criterion, device, cfg)
        scheduler.step()

        metrics = {**train_metrics, **val_metrics,
                   "lr": optimizer.param_groups[-1]["lr"]}
        logger.log(epoch, metrics)

        # ── Print epoch summary ────────────────────────────────────────────
        print(
            f"Epoch {epoch:>3}/{cfg['training']['epochs']} | "
            f"Train loss: {metrics['train_loss']:.4f}  acc: {metrics['train_acc']:.4f} | "
            f"Val loss: {metrics['val_loss']:.4f}  acc: {metrics['val_acc']:.4f}  "
            f"top3: {metrics['val_top3']:.4f} | "
            f"LR: {metrics['lr']:.2e}"
        )

        # ── Save best checkpoint ───────────────────────────────────────────
        if val_metrics["val_acc"] > best_val_acc:
            best_val_acc = val_metrics["val_acc"]
            save_checkpoint(
                model, optimizer, epoch,
                val_metrics["val_acc"], val_metrics["val_loss"],
                label_map, str(best_ckpt_path),
            )

        # ── Early stopping ─────────────────────────────────────────────────
        monitor_val = val_metrics[cfg["early_stopping"]["monitor"]]
        if early_stopper.step(monitor_val):
            break

    print(f"\n[Train] ✅ Done. Best val accuracy: {best_val_acc:.4f}")
    print(f"[Train] Best checkpoint saved → {best_ckpt_path}")
    return best_ckpt_path


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train_config.yaml")
    parser.add_argument("--arch",   default=None, help="Override model architecture")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train(cfg, arch_override=args.arch)