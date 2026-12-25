"""Evaluate trained RAF-DB checkpoints on the isolated test split and generate thesis plots."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader

from config import (
    CLASS_NAMES_PL,
    DATA,
    EDGE_CANDIDATE_MODELS,
    EMOTION_CLASSES,
    MODEL_NAMES,
    NUM_CLASSES,
    PATHS,
)
from dataset import (
    RAFDBDataset,
    build_eval_transform,
    create_stratified_splits,
    seed_worker,
)

MODEL_DISPLAY_NAMES: dict[str, str] = {
    "mobilenetv3_small_100": "MobileNetV3-Small",
    "efficientnet_b0": "EfficientNet-B0",
    "resnet18": "ResNet-18",
}
MODEL_COLORS: dict[str, str] = {
    "mobilenetv3_small_100": "#2563eb",
    "efficientnet_b0": "#10b981",
    "resnet18": "#f59e0b",
}


def compute_fp32_size_mb(model: torch.nn.Module) -> float:
    """Compute theoretical FP32 parameter + floating-point buffer size in MiB."""
    total_bytes = 0
    for tensor in list(model.parameters()) + list(model.buffers()):
        if tensor.is_floating_point():
            total_bytes += tensor.numel() * 4
        else:
            total_bytes += tensor.numel() * tensor.element_size()
    return total_bytes / (1024**2)


@torch.no_grad()
def predict_on_loader(
    model: torch.nn.Module,
    loader: DataLoader[tuple[torch.Tensor, int]],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_targets: list[int] = []
    all_preds: list[int] = []
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        logits = model(images)
        preds = logits.argmax(dim=1).cpu().tolist()
        all_preds.extend(preds)
        all_targets.extend(targets.tolist())
    return np.asarray(all_targets, dtype=np.int64), np.asarray(all_preds, dtype=np.int64)


def save_per_class_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
) -> list[dict[str, str | int | float]]:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    labels = list(range(NUM_CLASSES))
    precisions, recalls, f1s, supports = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        zero_division=0,
    )

    rows: list[dict[str, str | int | float]] = []
    for cls in EMOTION_CLASSES:
        idx = cls.index
        rows.append(
            {
                "class_index": idx,
                "class_en": cls.name_en,
                "class_pl": cls.name_pl,
                "precision": round(float(precisions[idx]), 4),
                "recall": round(float(recalls[idx]), 4),
                "f1": round(float(f1s[idx]), 4),
                "support": int(supports[idx]),
            }
        )

    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return rows


def plot_training_curves(
    model_names: tuple[str, ...],
    output_path: Path,
) -> None:
    """Save 2-panel side-by-side training curves (300 DPI, white bg, Polish labels, no title)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_loss, ax_f1) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=300)
    fig.patch.set_facecolor("white")

    for model_name in model_names:
        history_path = PATHS.reports_dir / f"history_{model_name}.csv"
        if not history_path.is_file():
            raise FileNotFoundError(f"Missing history file: {history_path}")

        epochs: list[int] = []
        val_losses: list[float] = []
        val_f1s: list[float] = []
        with history_path.open(encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            for row in reader:
                epochs.append(int(row["epoch"]))
                val_losses.append(float(row["val_loss"]))
                val_f1s.append(float(row["val_macro_f1"]))

        label = MODEL_DISPLAY_NAMES.get(model_name, model_name)
        color = MODEL_COLORS.get(model_name, "#334155")
        ax_loss.plot(epochs, val_losses, label=label, color=color, linewidth=2.0)
        ax_f1.plot(epochs, val_f1s, label=label, color=color, linewidth=2.0)

    for ax, ylabel in (
        (ax_loss, "Strata walidacyjna (Val Loss)"),
        (ax_f1, "Macro F1 (zbiór walidacyjny)"),
    ):
        ax.set_facecolor("white")
        ax.set_xlabel("Epoka", fontsize=11, labelpad=6)
        ax.set_ylabel(ylabel, fontsize=11, labelpad=6)
        ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.5, color="#94a3b8")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.5)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(output_path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    output_path: Path,
) -> None:
    """Save row-normalized (%) confusion matrix (300 DPI, white bg, Polish labels, no title)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES)))
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(
        cm * 100.0,
        row_sums,
        out=np.zeros_like(cm, dtype=np.float64),
        where=row_sums != 0,
    )

    fig, ax = plt.subplots(figsize=(7.6, 6.4), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    im = ax.imshow(cm_pct, interpolation="nearest", cmap="Blues", vmin=0.0, vmax=100.0)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Udział klasy rzeczywistej [%]", fontsize=10, labelpad=8)

    ticks = np.arange(NUM_CLASSES)
    ax.set_xticks(ticks)
    ax.set_xticklabels(CLASS_NAMES_PL, rotation=30, ha="right", fontsize=9.5)
    ax.set_yticks(ticks)
    ax.set_yticklabels(CLASS_NAMES_PL, fontsize=9.5)
    ax.set_xlabel("Klasa przewidziana", fontsize=11, labelpad=8)
    ax.set_ylabel("Klasa rzeczywista", fontsize=11, labelpad=8)

    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            value = cm_pct[i, j]
            text_color = "white" if value >= 50.0 else "#0f172a"
            ax.text(
                j,
                i,
                f"{value:.1f}%",
                ha="center",
                va="center",
                color=text_color,
                fontsize=8.5,
                fontweight="medium" if i == j else "normal",
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = create_stratified_splits()
    test_dataset = RAFDBDataset(splits.test, transform=build_eval_transform())
    test_loader = DataLoader(
        test_dataset,
        batch_size=DATA.batch_size,
        shuffle=False,
        num_workers=DATA.num_workers,
        pin_memory=DATA.pin_memory and device.type == "cuda",
        worker_init_fn=seed_worker,
    )

    PATHS.reports_dir.mkdir(parents=True, exist_ok=True)

    comparison_rows: list[dict[str, str | int | float]] = []
    cm_paths: dict[str, Path] = {}
    edge_scores: dict[str, float] = {}

    for model_name in MODEL_NAMES:
        ckpt_path = PATHS.checkpoints_dir / f"{model_name}_best.pt"
        if not ckpt_path.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

        checkpoint: dict[str, Any] = torch.load(
            ckpt_path,
            map_location=device,
            weights_only=False,
        )
        model = timm.create_model(model_name, pretrained=False, num_classes=NUM_CLASSES)
        model.load_state_dict(checkpoint["state_dict"])
        model.to(device)

        params_m = sum(p.numel() for p in model.parameters()) / 1e6
        fp32_size_mb = compute_fp32_size_mb(model)

        y_true, y_pred = predict_on_loader(model, test_loader, device)

        test_acc = float(accuracy_score(y_true, y_pred))
        test_macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        test_weighted_f1 = float(
            f1_score(y_true, y_pred, average="weighted", zero_division=0)
        )
        test_macro_precision = float(
            precision_score(y_true, y_pred, average="macro", zero_division=0)
        )
        test_macro_recall = float(
            recall_score(y_true, y_pred, average="macro", zero_division=0)
        )

        row: dict[str, str | int | float] = {
            "model": model_name,
            "params_m": round(params_m, 3),
            "fp32_size_mb": round(fp32_size_mb, 2),
            "best_epoch": int(checkpoint["best_epoch"]),
            "train_time_s": round(float(checkpoint["train_time_s"]), 2),
            "test_acc": round(test_acc, 4),
            "test_macro_f1": round(test_macro_f1, 4),
            "test_weighted_f1": round(test_weighted_f1, 4),
            "test_macro_precision": round(test_macro_precision, 4),
            "test_macro_recall": round(test_macro_recall, 4),
        }
        comparison_rows.append(row)

        per_class_path = PATHS.reports_dir / f"per_class_metrics_{model_name}.csv"
        save_per_class_metrics(y_true, y_pred, per_class_path)

        cm_path = PATHS.reports_dir / f"cm_{model_name}.png"
        plot_confusion_matrix(y_true, y_pred, cm_path)
        cm_paths[model_name] = cm_path

        if model_name in EDGE_CANDIDATE_MODELS:
            edge_scores[model_name] = test_macro_f1

        print(
            f"Evaluated {model_name:<22} | acc={test_acc:.4f} | "
            f"macro_f1={test_macro_f1:.4f} | weighted_f1={test_weighted_f1:.4f} | "
            f"params={params_m:.2f}M | fp32={fp32_size_mb:.2f} MiB"
        )

    comparison_path = PATHS.reports_dir / "model_comparison.csv"
    with comparison_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(comparison_rows[0].keys()))
        writer.writeheader()
        writer.writerows(comparison_rows)

    curves_path = PATHS.reports_dir / "fig_4_1_training_curves.png"
    plot_training_curves(MODEL_NAMES, curves_path)

    best_edge_model = max(edge_scores, key=lambda name: edge_scores[name])
    fig_cm_path = PATHS.reports_dir / "fig_4_2_confusion_matrix.png"
    shutil.copyfile(cm_paths[best_edge_model], fig_cm_path)

    print(f"\nSaved comparison CSV: {comparison_path}")
    print(comparison_path.read_text(encoding="utf-8"))
    print(f"Saved training curves: {curves_path}")
    print(
        f"Best lightweight Edge model: {best_edge_model} "
        f"(test_macro_f1={edge_scores[best_edge_model]:.4f}) -> copied to {fig_cm_path}"
    )

    best_per_class_path = PATHS.reports_dir / f"per_class_metrics_{best_edge_model}.csv"
    print(f"\nPer-class metrics for {best_edge_model} ({best_per_class_path}):")
    print(best_per_class_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
