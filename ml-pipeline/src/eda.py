"""Exploratory Data Analysis (EDA) for RAF-DB splits, stats CSV, and thesis plots."""

from __future__ import annotations

import csv
import random
from collections import Counter
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from config import EMOTION_CLASSES, IMAGE_SIZE, PATHS, SEED
from dataset import (
    DatasetSplits,
    build_train_visual_transform,
    compute_class_weights,
    create_dataloaders,
    create_stratified_splits,
    verify_no_data_leakage,
)


def _count_by_label(labels: list[int]) -> Counter[int]:
    return Counter(labels)


def save_dataset_stats_csv(
    splits: DatasetSplits,
    output_path: Path,
) -> list[dict[str, str | int | float]]:
    """Save per-class counts, percentages, and balanced class weights to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    train_labels = [rec.label for rec in splits.train]
    val_labels = [rec.label for rec in splits.val]
    test_labels = [rec.label for rec in splits.test]

    train_counts = _count_by_label(train_labels)
    val_counts = _count_by_label(val_labels)
    test_counts = _count_by_label(test_labels)

    n_train = len(train_labels)
    n_val = len(val_labels)
    n_test = len(test_labels)
    n_total = n_train + n_val + n_test

    weights = compute_class_weights(train_labels)

    rows: list[dict[str, str | int | float]] = []
    for cls in EMOTION_CLASSES:
        tr = train_counts[cls.index]
        va = val_counts[cls.index]
        te = test_counts[cls.index]
        tot = tr + va + te
        rows.append(
            {
                "class_index": cls.index,
                "raw_label": cls.raw_label,
                "class_en": cls.name_en,
                "class_pl": cls.name_pl,
                "train_count": tr,
                "train_pct": round(100.0 * tr / n_train, 2),
                "val_count": va,
                "val_pct": round(100.0 * va / n_val, 2),
                "test_count": te,
                "test_pct": round(100.0 * te / n_test, 2),
                "total_count": tot,
                "total_pct": round(100.0 * tot / n_total, 2),
                "class_weight": round(float(weights[cls.index].item()), 4),
            }
        )

    fieldnames = list(rows[0].keys())
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return rows


def plot_class_distribution(
    stats_rows: list[dict[str, str | int | float]],
    output_path: Path,
) -> None:
    """Save grouped bar chart of RAF-DB class distribution (300 DPI, Polish labels, no title)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    labels_pl = [str(row["class_pl"]) for row in stats_rows]
    train_vals = [int(row["train_count"]) for row in stats_rows]
    val_vals = [int(row["val_count"]) for row in stats_rows]
    test_vals = [int(row["test_count"]) for row in stats_rows]

    x = np.arange(len(labels_pl))
    width = 0.26

    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    bars_train = ax.bar(
        x - width,
        train_vals,
        width,
        label="Zbiór uczący (85%)",
        color="#2563eb",
        edgecolor="white",
        linewidth=0.6,
    )
    bars_val = ax.bar(
        x,
        val_vals,
        width,
        label="Zbiór walidacyjny (15%)",
        color="#10b981",
        edgecolor="white",
        linewidth=0.6,
    )
    bars_test = ax.bar(
        x + width,
        test_vals,
        width,
        label="Zbiór testowy",
        color="#f59e0b",
        edgecolor="white",
        linewidth=0.6,
    )

    for bars in (bars_train, bars_val, bars_test):
        ax.bar_label(bars, padding=2, fontsize=6.5, color="#1e293b")

    ax.set_xlabel("Klasa emocji", fontsize=11, labelpad=8)
    ax.set_ylabel("Liczba obrazów", fontsize=11, labelpad=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_pl, fontsize=9.5)
    ax.set_ylim(0, max(train_vals) * 1.14)
    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.5, color="#94a3b8")
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_augmentations_grid(
    splits: DatasetSplits,
    output_path: Path,
    seed: int = SEED,
) -> Path:
    """Save 2x4 grid: original + 7 augmented variants (300 DPI, Polish captions, no title)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Pick a clear, colorful, unobstructed Happiness face sample for thesis visualization.
    preferred_filename = "train_01754_aligned.jpg"
    sample_candidates = [rec for rec in splits.train if rec.raw_label == 4] or splits.train
    sample_record = next(
        (rec for rec in sample_candidates if rec.filename == preferred_filename),
        sample_candidates[0],
    )

    bgr_image = cv2.imread(str(sample_record.path), cv2.IMREAD_COLOR)
    if bgr_image is None:
        raise OSError(f"Failed to read sample image: {sample_record.path}")
    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    resized_original = cv2.resize(
        rgb_image,
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=cv2.INTER_LINEAR,
    )

    visual_transform = build_train_visual_transform(image_size=IMAGE_SIZE)

    images: list[np.ndarray] = [resized_original]
    captions: list[str] = ["Oryginał"]

    random.seed(seed)
    np.random.seed(seed)
    for variant_idx in range(1, 8):
        augmented = visual_transform(image=rgb_image)["image"]
        images.append(augmented)
        captions.append(f"Augmentacja {variant_idx}")

    fig, axes = plt.subplots(2, 4, figsize=(10.5, 5.6), dpi=300)
    fig.patch.set_facecolor("white")

    for ax, img, caption in zip(axes.flat, images, captions, strict=True):
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#cbd5e1")
            spine.set_linewidth(0.8)
        ax.set_xlabel(caption, fontsize=9.5, labelpad=6, color="#0f172a")

    fig.tight_layout(h_pad=1.6, w_pad=1.0)
    fig.savefig(output_path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return sample_record.path


def main() -> None:
    print("Loading RAF-DB and creating stratified 85/15 train/val split...")
    splits = create_stratified_splits()
    print(
        f"Split sizes -> train: {len(splits.train)}, "
        f"val: {len(splits.val)}, test: {len(splits.test)}"
    )

    print("\nChecking data leakage (paths, filenames, SHA-256 content hashes)...")
    leakage_reports = verify_no_data_leakage(splits, check_hashes=True)
    for report in leakage_reports:
        print(
            f"  {report.pair_name:<14} | path_overlap={report.path_overlap} "
            f"| filename_overlap={report.filename_overlap} "
            f"| sha256_overlap={report.sha256_overlap}"
        )

    stats_csv_path = PATHS.reports_dir / "dataset_stats.csv"
    stats_rows = save_dataset_stats_csv(splits, stats_csv_path)
    print(f"\nSaved stats CSV: {stats_csv_path}")
    print(stats_csv_path.read_text(encoding="utf-8"))

    fig_dist_path = PATHS.reports_dir / "fig_2_1_class_distribution.png"
    plot_class_distribution(stats_rows, fig_dist_path)
    print(f"Saved class distribution plot: {fig_dist_path}")

    fig_aug_path = PATHS.reports_dir / "fig_2_2_augmentations.png"
    sample_path = plot_augmentations_grid(splits, fig_aug_path)
    print(f"Saved augmentations grid: {fig_aug_path} (source: {sample_path.name})")

    print("\nVerifying DataLoader (num_workers=2, pin_memory=True)...")
    loaders = create_dataloaders(splits)
    images_batch, labels_batch = next(iter(loaders.train))
    print(
        f"Train batch images: shape={tuple(images_batch.shape)}, "
        f"dtype={images_batch.dtype}, "
        f"min={images_batch.min().item():.4f}, "
        f"max={images_batch.max().item():.4f}"
    )
    print(
        f"Train batch labels: shape={tuple(labels_batch.shape)}, "
        f"dtype={labels_batch.dtype}, "
        f"min={int(labels_batch.min().item())}, "
        f"max={int(labels_batch.max().item())}"
    )


if __name__ == "__main__":
    main()
