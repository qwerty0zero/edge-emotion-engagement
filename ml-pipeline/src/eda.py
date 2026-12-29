"""Exploratory Data Analysis (EDA) for combined RAF-DB + AffectNet HQ 5-class splits."""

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
    SampleRecord,
    build_train_visual_transform,
    compute_class_weights,
    create_dataloaders,
    create_stratified_splits,
    save_leakage_audit_csv,
    verify_no_data_leakage,
)


def _count_by_label(records: list[SampleRecord], source: str | None = None) -> Counter[int]:
    if source is None:
        return Counter(rec.label for rec in records)
    return Counter(rec.label for rec in records if rec.source == source)


def save_dataset_stats_csv(
    splits: DatasetSplits,
    output_path: Path,
) -> list[dict[str, str | int | float]]:
    """Save per-class counts (combined and per-source), percentages, and class weights."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    train_counts = _count_by_label(splits.train)
    val_counts = _count_by_label(splits.val)
    test_counts = _count_by_label(splits.test)

    raf_train_counts = _count_by_label(splits.train, "raf-db")
    aff_train_counts = _count_by_label(splits.train, "affectnet-hq")
    raf_val_counts = _count_by_label(splits.val, "raf-db")
    aff_val_counts = _count_by_label(splits.val, "affectnet-hq")
    raf_test_counts = _count_by_label(splits.test, "raf-db")
    aff_test_counts = _count_by_label(splits.test, "affectnet-hq")

    n_train = len(splits.train)
    n_val = len(splits.val)
    n_test = len(splits.test)
    n_total = n_train + n_val + n_test

    weights = compute_class_weights([rec.label for rec in splits.train])

    rows: list[dict[str, str | int | float]] = []
    for cls in EMOTION_CLASSES:
        tr = train_counts[cls.index]
        va = val_counts[cls.index]
        te = test_counts[cls.index]
        tot = tr + va + te
        rows.append(
            {
                "class_index": cls.index,
                "raf_raw_label": cls.raw_label,
                "affectnet_label": cls.affectnet_label,
                "class_en": cls.name_en,
                "class_pl": cls.name_pl,
                "raf_train_count": raf_train_counts[cls.index],
                "affectnet_train_count": aff_train_counts[cls.index],
                "raf_val_count": raf_val_counts[cls.index],
                "affectnet_val_count": aff_val_counts[cls.index],
                "raf_test_count": raf_test_counts[cls.index],
                "affectnet_test_count": aff_test_counts[cls.index],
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

    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return rows


def plot_class_distribution(
    stats_rows: list[dict[str, str | int | float]],
    output_path: Path,
) -> None:
    """Save 2-panel 5-class distribution chart (300 DPI, Polish labels, white bg, no title)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    labels_pl = [str(row["class_pl"]) for row in stats_rows]
    train_vals = [int(row["train_count"]) for row in stats_rows]
    val_vals = [int(row["val_count"]) for row in stats_rows]
    test_vals = [int(row["test_count"]) for row in stats_rows]
    raf_train_vals = [int(row["raf_train_count"]) for row in stats_rows]
    aff_train_vals = [int(row["affectnet_train_count"]) for row in stats_rows]

    x = np.arange(len(labels_pl))
    width_split = 0.26
    width_src = 0.36

    fig, (ax_split, ax_src) = plt.subplots(1, 2, figsize=(12.2, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    # Left panel: Combined train / val / test
    b_tr = ax_split.bar(
        x - width_split, train_vals, width_split, label="Zbiór uczący", color="#2563eb", edgecolor="white", linewidth=0.6
    )
    b_va = ax_split.bar(
        x, val_vals, width_split, label="Zbiór walidacyjny", color="#10b981", edgecolor="white", linewidth=0.6
    )
    b_te = ax_split.bar(
        x + width_split, test_vals, width_split, label="Zbiór testowy", color="#f59e0b", edgecolor="white", linewidth=0.6
    )
    for bars in (b_tr, b_va, b_te):
        ax_split.bar_label(bars, padding=2, fontsize=6.5, color="#1e293b")
    ax_split.set_ylim(0, max(train_vals) * 1.16)
    ax_split.set_ylabel("Liczba obrazów", fontsize=10.5, labelpad=6)

    # Right panel: Training set composition by source (RAF-DB vs AffectNet HQ)
    b_raf = ax_src.bar(
        x - width_src / 2, raf_train_vals, width_src, label="RAF-DB (uczący)", color="#1d4ed8", edgecolor="white", linewidth=0.6
    )
    b_aff = ax_src.bar(
        x + width_src / 2, aff_train_vals, width_src, label="AffectNet HQ (uczący)", color="#0d9488", edgecolor="white", linewidth=0.6
    )
    for bars in (b_raf, b_aff):
        ax_src.bar_label(bars, padding=2, fontsize=6.8, color="#1e293b")
    ax_src.set_ylim(0, max(max(raf_train_vals), max(aff_train_vals)) * 1.16)
    ax_src.set_ylabel("Liczba obrazów (uczący)", fontsize=10.5, labelpad=6)

    for ax in (ax_split, ax_src):
        ax.set_facecolor("white")
        ax.set_xlabel("Klasa emocji", fontsize=10.5, labelpad=6)
        ax.set_xticks(x)
        ax.set_xticklabels(labels_pl, fontsize=9.0)
        ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.5, color="#94a3b8")
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=8.8)

    fig.tight_layout(w_pad=2.4)
    fig.savefig(output_path, dpi=300, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def plot_augmentations_grid(
    splits: DatasetSplits,
    output_path: Path,
    seed: int = SEED,
) -> Path:
    """Save 2x4 grid: original + 7 webcam-augmented variants (300 DPI, Polish captions, no title)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    preferred_filename = "train_01754_aligned.jpg"
    sample_candidates = [
        rec for rec in splits.train if rec.source == "raf-db" and rec.raw_label == 4
    ] or splits.train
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
    print("Loading RAF-DB + AffectNet HQ (5 classes) with SHA-256 + dHash dedup...")
    splits = create_stratified_splits()
    ds = splits.dedup_stats
    print("\nRaw 5-class counts:")
    print(f"  RAF-DB train={ds.raw_raf_train}, test={ds.raw_raf_test}")
    print(
        f"  AffectNet HQ train={ds.raw_affectnet_train}, "
        f"valid={ds.raw_affectnet_valid}, test={ds.raw_affectnet_test}"
    )
    print("\nDeduplication removals (SHA-256 / dHash<=4):")
    print(
        f"  AffectNet HQ test: sha256={ds.removed_affectnet_test_sha256}, "
        f"dhash={ds.removed_affectnet_test_dhash}"
    )
    print(f"  Combined val:      sha256={ds.removed_val_sha256}, dhash={ds.removed_val_dhash}")
    print(f"  Combined train:    sha256={ds.removed_train_sha256}, dhash={ds.removed_train_dhash}")
    print(
        f"\nFinal split sizes -> train: {len(splits.train)}, val: {len(splits.val)}, "
        f"test: {len(splits.test)} (RAF-DB={len(splits.raf_test)}, "
        f"AffectNet HQ={len(splits.affectnet_test)})"
    )

    print("\nVerifying zero data leakage (paths, SHA-256, dHash<=4)...")
    leakage_reports = verify_no_data_leakage(splits, check_hashes=True, check_dhash=True)
    for report in leakage_reports:
        print(
            f"  {report.pair_name:<14} | path_overlap={report.path_overlap} "
            f"| filename_overlap={report.filename_overlap} "
            f"| sha256_overlap={report.sha256_overlap} "
            f"| dhash_overlap={report.dhash_overlap}"
        )

    audit_csv_path = PATHS.reports_dir / "data_leakage_audit.csv"
    save_leakage_audit_csv(leakage_reports, audit_csv_path)
    print(f"Saved leakage audit CSV: {audit_csv_path}")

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
