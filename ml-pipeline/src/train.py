"""Train 5-class emotion classifiers on RAF-DB + AffectNet HQ with webcam augs, Mixup, differential LR, and EMA."""

from __future__ import annotations

import argparse
import copy
import csv
import random
import time
import urllib.request
from pathlib import Path
from typing import Literal

import numpy as np
import timm
import torch
from sklearn.metrics import f1_score
from timm.data import Mixup
from timm.loss import SoftTargetCrossEntropy
from timm.utils import ModelEmaV2
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, WeightedRandomSampler

from config import (
    DATA,
    FACE_PRETRAINED_FILENAMES,
    FACE_PRETRAINED_SOURCES,
    FACE_PRETRAINED_URLS,
    IMAGE_SIZE,
    MODEL_BACKBONE_LR_MULT,
    MODEL_NAMES,
    MODEL_TIMM_NAMES,
    NUM_CLASSES,
    PATHS,
    SEED,
    TRAIN,
)
from dataset import (
    DatasetSplits,
    EmotionDataset,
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
    """Compute smoothed class weights according to weight_mode."""
    if weight_mode == "none":
        return None
    balanced = compute_class_weights(train_labels, num_classes=NUM_CLASSES)
    if weight_mode == "balanced":
        return balanced
    if weight_mode == "sqrt":
        smoothed = torch.sqrt(balanced)
        return smoothed / smoothed.mean()
    raise ValueError(f"Unsupported weight_mode: {weight_mode}")


def download_face_pretrained_checkpoint(model_name: str) -> Path:
    """Download and cache HSEmotion face/FER pretrained weights locally."""
    url = FACE_PRETRAINED_URLS[model_name]
    filename = FACE_PRETRAINED_FILENAMES[model_name]
    PATHS.pretrained_dir.mkdir(parents=True, exist_ok=True)
    dst_path = PATHS.pretrained_dir / filename
    if not dst_path.is_file() or dst_path.stat().st_size == 0:
        print(f"Downloading face-pretrained weights for {model_name} -> {dst_path}")
        urllib.request.urlretrieve(url, dst_path)
    return dst_path


def create_emotion_model(
    model_name: str,
    pretrained: bool,
    drop_rate: float = TRAIN.drop_rate,
) -> tuple[nn.Module, str, str]:
    """Instantiate timm model (with HSEmotion face-pretrain for EfficientNet-B0)."""
    timm_name = MODEL_TIMM_NAMES.get(model_name, model_name)

    if pretrained and model_name in FACE_PRETRAINED_URLS:
        ckpt_path = download_face_pretrained_checkpoint(model_name)
        loaded_obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        raw_sd: dict[str, torch.Tensor] = (
            loaded_obj.state_dict() if hasattr(loaded_obj, "state_dict") else loaded_obj
        )
        backbone_sd = {
            k: v for k, v in raw_sd.items() if not k.startswith("classifier.")
        }

        model = timm.create_model(
            timm_name,
            pretrained=False,
            num_classes=NUM_CLASSES,
            drop_rate=drop_rate,
        )
        missing, unexpected = model.load_state_dict(backbone_sd, strict=False)
        matched_count = len(backbone_sd) - len(unexpected)
        if matched_count < 350 or unexpected or any(
            not k.startswith("classifier.") for k in missing
        ):
            raise RuntimeError(
                f"Unexpected pretrained key mismatch for {model_name} ({timm_name}): "
                f"matched={matched_count}, missing={missing}, unexpected={unexpected}"
            )
        init_source = FACE_PRETRAINED_SOURCES.get(model_name, "face_pretrained")
        print(
            f"Loaded {init_source} backbone weights ({matched_count} keys matched, "
            f"fresh classifier keys={missing})"
        )
        return model, timm_name, init_source

    model = timm.create_model(
        timm_name,
        pretrained=pretrained,
        num_classes=NUM_CLASSES,
        drop_rate=drop_rate,
    )
    return model, timm_name, "imagenet" if pretrained else "none"


def build_optimizer(
    model: nn.Module,
    model_name: str,
    lr: float,
    weight_decay: float,
) -> tuple[AdamW, float]:
    """Create AdamW with differential LR between backbone and classifier head."""
    backbone_mult = MODEL_BACKBONE_LR_MULT.get(model_name, TRAIN.backbone_lr_mult)
    classifier = model.get_classifier()
    if isinstance(classifier, nn.Module):
        head_param_ids = {id(p) for p in classifier.parameters()}
    else:
        head_param_ids = set()

    backbone_params = [
        p for p in model.parameters() if p.requires_grad and id(p) not in head_param_ids
    ]
    head_params = [
        p for p in model.parameters() if p.requires_grad and id(p) in head_param_ids
    ]

    if not head_params:
        return AdamW(model.parameters(), lr=lr, weight_decay=weight_decay), 1.0

    param_groups = [
        {"params": backbone_params, "lr": lr * backbone_mult},
        {"params": head_params, "lr": lr},
    ]
    return AdamW(param_groups, weight_decay=weight_decay), backbone_mult


def create_train_val_loaders(
    splits: DatasetSplits,
    batch_size: int,
    class_weights: torch.Tensor | None,
    use_weighted_sampler: bool,
    num_workers: int = DATA.num_workers,
    pin_memory: bool = DATA.pin_memory,
    seed: int = SEED,
) -> tuple[DataLoader[tuple[torch.Tensor, int]], DataLoader[tuple[torch.Tensor, int]]]:
    """Create train (even batch size for Mixup) and val DataLoaders."""
    train_dataset = EmotionDataset(splits.train, transform=build_train_transform())
    val_dataset = EmotionDataset(splits.val, transform=build_eval_transform())

    generator = torch.Generator()
    generator.manual_seed(seed)
    persistent = num_workers > 0

    if use_weighted_sampler and class_weights is not None:
        sample_weights = [float(class_weights[rec.label].item()) for rec in splits.train]
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
            generator=generator,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=sampler,
            drop_last=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_init_fn=seed_worker,
            persistent_workers=persistent,
        )
    else:
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            drop_last=True,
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
    model_ema: ModelEmaV2 | None,
    loader: DataLoader[tuple[torch.Tensor, int]],
    criterion: nn.Module,
    mixup_fn: Mixup | None,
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

        if mixup_fn is not None:
            images, soft_targets = mixup_fn(images, targets)
            loss_targets = soft_targets
            hard_targets = soft_targets.argmax(dim=1)
        else:
            loss_targets = targets
            hard_targets = targets

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, loss_targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        if model_ema is not None:
            model_ema.update(model)

        batch_size = targets.size(0)
        running_loss += float(loss.item()) * batch_size
        preds = logits.argmax(dim=1)
        correct += int((preds == hard_targets).sum().item())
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
    mixup_alpha: float,
    ema_decay: float,
) -> None:
    """Train one emotion classifier and save best checkpoint (raw or EMA) and history CSV."""
    set_global_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    PATHS.checkpoints_dir.mkdir(parents=True, exist_ok=True)
    PATHS.reports_dir.mkdir(parents=True, exist_ok=True)

    train_labels = [rec.label for rec in splits.train]
    class_weights = resolve_class_weights(train_labels, weight_mode)
    use_sampler = TRAIN.use_weighted_sampler and class_weights is not None

    train_loader, val_loader = create_train_val_loaders(
        splits=splits,
        batch_size=batch_size,
        class_weights=class_weights,
        use_weighted_sampler=use_sampler,
        num_workers=DATA.num_workers,
        pin_memory=DATA.pin_memory and use_amp,
        seed=SEED,
    )

    print(f"\n{'=' * 78}")
    print(f"Training model: {model_name} | device={device} | amp={use_amp}")
    model, timm_name, init_source = create_emotion_model(
        model_name=model_name,
        pretrained=True,
        drop_rate=TRAIN.drop_rate,
    )
    model = model.to(device)

    optimizer, backbone_mult = build_optimizer(
        model=model,
        model_name=model_name,
        lr=lr,
        weight_decay=TRAIN.weight_decay,
    )
    model_ema = ModelEmaV2(model, decay=ema_decay) if ema_decay > 0 else None

    use_mixup = mixup_alpha > 0.0
    mixup_fn = (
        Mixup(
            mixup_alpha=mixup_alpha,
            cutmix_alpha=0.0,
            prob=TRAIN.mixup_prob,
            switch_prob=0.0,
            mode="batch",
            label_smoothing=TRAIN.label_smoothing,
            num_classes=NUM_CLASSES,
        )
        if use_mixup
        else None
    )

    if use_mixup:
        train_criterion: nn.Module = SoftTargetCrossEntropy()
    else:
        criterion_weights = class_weights.to(device) if (class_weights is not None and not use_sampler) else None
        train_criterion = nn.CrossEntropyLoss(
            weight=criterion_weights,
            label_smoothing=TRAIN.label_smoothing,
        )
    val_criterion = nn.CrossEntropyLoss(label_smoothing=TRAIN.label_smoothing)

    print(
        f"Config: timm={timm_name}, init={init_source}, epochs={epochs}, "
        f"bs={batch_size}, lr={lr:.2e} (backbone_mult={backbone_mult:.2f}), "
        f"mixup={mixup_alpha}, ema={ema_decay}, sampler={use_sampler}, "
        f"weight_mode={weight_mode}, classes={NUM_CLASSES}"
    )
    if class_weights is not None:
        print(f"Class weights: [{', '.join(f'{w:.4f}' for w in class_weights.tolist())}]")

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
    best_used_ema = False
    best_state_dict: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    history_rows: list[dict[str, int | float | str]] = []

    train_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        epoch_start = time.perf_counter()
        head_lr = float(optimizer.param_groups[-1]["lr"])

        train_loss, train_acc = _train_one_epoch(
            model=model,
            model_ema=model_ema,
            loader=train_loader,
            criterion=train_criterion,
            mixup_fn=mixup_fn,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
        )
        raw_val_loss, raw_val_acc, raw_val_f1 = _validate_one_epoch(
            model=model,
            loader=val_loader,
            criterion=val_criterion,
            device=device,
            use_amp=use_amp,
        )

        if model_ema is not None:
            ema_val_loss, ema_val_acc, ema_val_f1 = _validate_one_epoch(
                model=model_ema.module,
                loader=val_loader,
                criterion=val_criterion,
                device=device,
                use_amp=use_amp,
            )
        else:
            ema_val_loss, ema_val_acc, ema_val_f1 = raw_val_loss, raw_val_acc, raw_val_f1

        scheduler.step()

        if model_ema is not None and ema_val_f1 >= raw_val_f1:
            cand_f1 = ema_val_f1
            cand_acc = ema_val_acc
            cand_loss = ema_val_loss
            cand_used_ema = True
            cand_module = model_ema.module
        else:
            cand_f1 = raw_val_f1
            cand_acc = raw_val_acc
            cand_loss = raw_val_loss
            cand_used_ema = False
            cand_module = model

        epoch_time = time.perf_counter() - epoch_start
        history_rows.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(cand_loss, 6),
                "raw_val_loss": round(raw_val_loss, 6),
                "ema_val_loss": round(ema_val_loss, 6),
                "train_acc": round(train_acc, 6),
                "val_acc": round(cand_acc, 6),
                "val_macro_f1": round(cand_f1, 6),
                "raw_val_macro_f1": round(raw_val_f1, 6),
                "ema_val_macro_f1": round(ema_val_f1, 6),
                "selected": "ema" if cand_used_ema else "raw",
                "lr": head_lr,
                "epoch_time_s": round(epoch_time, 3),
            }
        )

        marker = ""
        if cand_f1 > best_macro_f1:
            best_macro_f1 = cand_f1
            best_val_acc = cand_acc
            best_epoch = epoch
            best_used_ema = cand_used_ema
            best_state_dict = copy.deepcopy(
                {k: v.detach().cpu() for k, v in cand_module.state_dict().items()}
            )
            epochs_without_improvement = 0
            marker = f" * ({'EMA' if cand_used_ema else 'RAW'})"
        else:
            epochs_without_improvement += 1

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"tr_loss={train_loss:.4f} va_loss={cand_loss:.4f} | "
            f"tr_acc={train_acc:.4f} va_acc={cand_acc:.4f} | "
            f"raw_f1={raw_val_f1:.4f} ema_f1={ema_val_f1:.4f} | "
            f"lr={head_lr:.2e} | {epoch_time:.1f}s{marker}",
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
        "timm_name": timm_name,
        "init_source": init_source,
        "used_ema": best_used_ema,
        "best_epoch": best_epoch,
        "train_time_s": round(total_train_time, 3),
        "val_macro_f1": round(best_macro_f1, 6),
        "val_acc": round(best_val_acc, 6),
        "hyperparams": {
            "epochs": epochs,
            "batch_size": batch_size,
            "lr": lr,
            "backbone_lr_mult": backbone_mult,
            "weight_decay": TRAIN.weight_decay,
            "label_smoothing": TRAIN.label_smoothing,
            "drop_rate": TRAIN.drop_rate,
            "warmup_epochs": warmup_epochs,
            "patience": TRAIN.patience,
            "weight_mode": weight_mode,
            "use_weighted_sampler": use_sampler,
            "mixup_alpha": mixup_alpha,
            "mixup_prob": TRAIN.mixup_prob,
            "ema_decay": ema_decay,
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
        f"(epoch={best_epoch}, used_ema={best_used_ema}, "
        f"val_macro_f1={best_macro_f1:.4f}, val_acc={best_val_acc:.4f}, "
        f"time={total_train_time:.1f}s)"
    )
    print(f"Saved history CSV: {history_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train 5-class emotion classifiers.")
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
        help=f"Batch size (default: {TRAIN.batch_size}, must be even for Mixup).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=TRAIN.lr,
        help=f"Peak head learning rate (default: {TRAIN.lr}).",
    )
    parser.add_argument(
        "--weight-mode",
        type=str,
        default=TRAIN.weight_mode,
        choices=["sqrt", "balanced", "none"],
        help=f"Class weight strategy (default: {TRAIN.weight_mode}).",
    )
    parser.add_argument(
        "--mixup-alpha",
        type=float,
        default=TRAIN.mixup_alpha,
        help=f"Mixup alpha (0 disables Mixup, default: {TRAIN.mixup_alpha}).",
    )
    parser.add_argument(
        "--ema-decay",
        type=float,
        default=TRAIN.ema_decay,
        help=f"ModelEmaV2 decay (0 disables EMA, default: {TRAIN.ema_decay}).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mixup_alpha > 0 and args.batch_size % 2 != 0:
        raise ValueError(f"Mixup requires an even batch size, got {args.batch_size}")

    models_to_train = list(MODEL_NAMES) if args.model == "all" else [args.model]
    splits = create_stratified_splits()
    print(
        f"Loaded combined 5-class splits -> train: {len(splits.train)}, "
        f"val: {len(splits.val)}, test: {len(splits.test)} "
        f"(RAF-DB test={len(splits.raf_test)}, AffectNet HQ test={len(splits.affectnet_test)})"
    )

    for model_name in models_to_train:
        train_single_model(
            model_name=model_name,
            splits=splits,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_mode=args.weight_mode,
            mixup_alpha=args.mixup_alpha,
            ema_decay=args.ema_decay,
        )


if __name__ == "__main__":
    main()
