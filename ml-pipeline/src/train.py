"""Train RAF-DB emotion classifiers with AMP, cosine warmup schedule, and early stopping."""

from __future__ import annotations

import argparse
import copy
import csv
import random
import time
from typing import Literal

import numpy as np
import timm
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader

from config import (
    DATA,
    IMAGE_SIZE,
    MODEL_NAMES,
    NUM_CLASSES,
    PATHS,
    SEED,
    TRAIN,
)
from dataset import (
    DatasetSplits,
    RAFDBDataset,
    build_eval_transform,
    build_train_transform,
    compute_class_weights,
    create_stratified_splits,
    seed_worker,
)

WeightMode = Literal["sqrt", "balanced", "none"]


def set_global_seed(seed: int = SEED) -> None:
    """Set deterministic seeds across Python, NumPy, PyTorch, and CUDA."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def resolve_class_weights(
    train_labels: list[int],
    weight_mode: WeightMode,
) -> torch.Tensor | None:
    """Compute class weights for CrossEntropyLoss according to weight_mode."""
    if weight_mode == "none":
        return None
    balanced = compute_class_weights(train_labels, num_classes=NUM_CLASSES)
    if weight_mode == "balanced":
        return balanced
    if weight_mode == "sqrt":
        smoothed = torch.sqrt(balanced)
        return smoothed / smoothed.mean()
    raise ValueError(f"Unsupported weight_mode: {weight_mode}")


def create_train_val_loaders(
    splits: DatasetSplits,
    batch_size: int,
    num_workers: int = DATA.num_workers,
    pin_memory: bool = DATA.pin_memory,
    seed: int = SEED,
) -> tuple[DataLoader[tuple[torch.Tensor, int]], DataLoader[tuple[torch.Tensor, int]]]:
    """Create persistent train/val DataLoaders for multi-epoch training on Windows."""
    train_dataset = RAFDBDataset(splits.train, transform=build_train_transform())
    val_dataset = RAFDBDataset(splits.val, transform=build_eval_transform())

    generator = torch.Generator()
    generator.manual_seed(seed)

    persistent = num_workers > 0
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=generator,
        persistent_workers=persistent,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        persistent_workers=persistent,
    )
    return train_loader, val_loader


def _train_one_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float]:
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        batch_size = targets.size(0)
        running_loss += float(loss.item()) * batch_size
        preds = logits.argmax(dim=1)
        correct += int((preds == targets).sum().item())
        total += batch_size

    return running_loss / total, correct / total


@torch.no_grad()
def _validate_one_epoch(
    model: nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float, float]:
    model.eval()
    running_loss = 0.0
    all_targets: list[int] = []
    all_preds: list[int] = []

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)

        batch_size = targets.size(0)
        running_loss += float(loss.item()) * batch_size
        preds = logits.argmax(dim=1)

        all_targets.extend(targets.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())

    total = len(all_targets)
    avg_loss = running_loss / total
    acc = sum(t == p for t, p in zip(all_targets, all_preds, strict=True)) / total
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    return avg_loss, acc, macro_f1


def train_single_model(
    model_name: str,
    splits: DatasetSplits,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_mode: WeightMode,
) -> None:
    """Train one timm backbone and save best checkpoint and history CSV."""
    set_global_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    PATHS.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    PATHS.reports_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = create_train_val_loaders(
        splits=splits,
        batch_size=batch_size,
        num_workers=DATA.num_workers,
        pin_memory=DATA.pin_memory and use_amp,
        seed=SEED,
    )

    train_labels = [rec.label for rec in splits.train]
    class_weights = resolve_class_weights(train_labels, weight_mode)
    criterion_weights = class_weights.to(device) if class_weights is not None else None

    print(f"\n{'=' * 72}")
    print(f"Training model: {model_name} | device={device} | amp={use_amp}")
    print(
        f"Params: epochs={epochs}, batch_size={batch_size}, lr={lr}, "
        f"weight_mode={weight_mode}, warmup={TRAIN.warmup_epochs}, "
        f"patience={TRAIN.patience}, label_smoothing={TRAIN.label_smoothing}, "
        f"drop_rate={TRAIN.drop_rate}"
    )
    if class_weights is not None:
        formatted_w = ", ".join(f"{w:.4f}" for w in class_weights.tolist())
        print(f"Class weights: [{formatted_w}]")
    else:
        print("Class weights: None")

    model = timm.create_model(
        model_name,
        pretrained=True,
        num_classes=NUM_CLASSES,
        drop_rate=TRAIN.drop_rate,
    ).to(device)

    criterion = nn.CrossEntropyLoss(
        weight=criterion_weights,
        label_smoothing=TRAIN.label_smoothing,
    )
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=TRAIN.weight_decay)

    warmup_epochs = min(TRAIN.warmup_epochs, max(0, epochs - 1))
    if warmup_epochs > 0:
        warmup_scheduler = LinearLR(
            optimizer,
            start_factor=0.1,
            end_factor=1.0,
            total_iters=warmup_epochs,
        )
        cosine_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=max(1, epochs - warmup_epochs),
            eta_min=lr * 0.01,
        )
        scheduler: torch.optim.lr_scheduler.LRScheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[warmup_epochs],
        )
    else:
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=max(1, epochs),
            eta_min=lr * 0.01,
        )

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_macro_f1 = -1.0
    best_val_acc = 0.0
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    history_rows: list[dict[str, int | float]] = []

    train_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        current_lr = float(optimizer.param_groups[0]["lr"])

        train_loss, train_acc = _train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
        )
        val_loss, val_acc, val_macro_f1 = _validate_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
        )
        scheduler.step()

        epoch_time = time.perf_counter() - epoch_start
        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "train_acc": round(train_acc, 6),
                "val_acc": round(val_acc, 6),
                "val_macro_f1": round(val_macro_f1, 6),
                "lr": current_lr,
                "epoch_time_s": round(epoch_time, 3),
            }
        )

        marker = ""
        if val_macro_f1 > best_macro_f1:
            best_macro_f1 = val_macro_f1
            best_val_acc = val_acc
            best_epoch = epoch
            best_state_dict = copy.deepcopy(
                {k: v.detach().cpu() for k, v in model.state_dict().items()}
            )
            epochs_without_improvement = 0
            marker = " *"
        else:
            epochs_without_improvement += 1

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"tr_loss={train_loss:.4f} va_loss={val_loss:.4f} | "
            f"tr_acc={train_acc:.4f} va_acc={val_acc:.4f} | "
            f"va_f1={val_macro_f1:.4f} | lr={current_lr:.2e} | "
            f"{epoch_time:.1f}s{marker}",
            flush=True,
        )

        if epochs_without_improvement >= TRAIN.patience:
            print(
                f"Early stopping at epoch {epoch} "
                f"(no val_macro_f1 improvement for {TRAIN.patience} epochs)."
            )
            break

    total_train_time = time.perf_counter() - train_start

    if best_state_dict is None:
        raise RuntimeError(f"Training failed to produce a checkpoint for {model_name}")

    checkpoint_path = PATHS.checkpoints_dir / f"{model_name}_best.pt"
    checkpoint = {
        "state_dict": best_state_dict,
        "model_name": model_name,
        "best_epoch": best_epoch,
        "train_time_s": round(total_train_time, 3),
        "val_macro_f1": round(best_macro_f1, 6),
        "val_acc": round(best_val_acc, 6),
        "hyperparams": {
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "weight_decay": TRAIN.weight_decay,
            "label_smoothing": TRAIN.label_smoothing,
            "drop_rate": TRAIN.drop_rate,
            "warmup_epochs": warmup_epochs,
            "patience": TRAIN.patience,
            "weight_mode": weight_mode,
            "seed": SEED,
            "image_size": IMAGE_SIZE,
            "num_classes": NUM_CLASSES,
        },
        "class_weights": (
            [round(float(w), 6) for w in class_weights.tolist()]
            if class_weights is not None
            else None
        ),
    }
    torch.save(checkpoint, checkpoint_path)

    history_path = PATHS.reports_dir / f"history_{model_name}.csv"
    with history_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(history_rows[0].keys()))
        writer.writeheader()
        writer.writerows(history_rows)

    print(
        f"Saved best checkpoint: {checkpoint_path} "
        f"(epoch={best_epoch}, val_macro_f1={best_macro_f1:.4f}, "
        f"val_acc={best_val_acc:.4f}, time={total_train_time:.1f}s)"
    )
    print(f"Saved history CSV: {history_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train RAF-DB emotion classifiers.")
    parser.add_argument(
        "--model",
        type=str,
        default="all",
        choices=[*MODEL_NAMES, "all"],
        help="Model architecture to train (default: all).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=TRAIN.epochs,
        help=f"Maximum number of epochs (default: {TRAIN.epochs}).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=TRAIN.batch_size,
        help=f"Batch size (default: {TRAIN.batch_size}).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=TRAIN.lr,
        help=f"Peak learning rate (default: {TRAIN.lr}).",
    )
    parser.add_argument(
        "--weight-mode",
        type=str,
        default=TRAIN.weight_mode,
        choices=["sqrt", "balanced", "none"],
        help=f"Class weight strategy (default: {TRAIN.weight_mode}).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    models_to_train = list(MODEL_NAMES) if args.model == "all" else [args.model]
    splits = create_stratified_splits()
    print(
        f"Loaded RAF-DB splits -> train: {len(splits.train)}, "
        f"val: {len(splits.val)}, test: {len(splits.test)}"
    )

    for model_name in models_to_train:
        train_single_model(
            model_name=model_name,
            splits=splits,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_mode=args.weight_mode,
        )


if __name__ == "__main__":
    main()
