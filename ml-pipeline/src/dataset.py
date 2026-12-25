"""RAF-DB dataset loader, stratified split, leakage checks, augmentations, and DataLoaders."""

from __future__ import annotations

import csv
import hashlib
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset

from config import (
    DATA,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMAGE_SIZE,
    NUM_CLASSES,
    PATHS,
    RAW_LABEL_TO_INDEX,
    SEED,
)

SplitName = Literal["train", "test"]


@dataclass(frozen=True)
class SampleRecord:
    path: Path
    filename: str
    raw_label: int
    label: int
    original_split: SplitName


@dataclass(frozen=True)
class DatasetSplits:
    train: list[SampleRecord]
    val: list[SampleRecord]
    test: list[SampleRecord]


@dataclass(frozen=True)
class PairLeakageReport:
    pair_name: str
    path_overlap: int
    filename_overlap: int
    sha256_overlap: int


@dataclass(frozen=True)
class DataLoaders:
    train: DataLoader[tuple[torch.Tensor, int]]
    val: DataLoader[tuple[torch.Tensor, int]]
    test: DataLoader[tuple[torch.Tensor, int]]


def seed_worker(worker_id: int) -> None:
    """Seed NumPy and Python RNGs inside DataLoader worker processes."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def load_raf_db_split(
    split: SplitName,
    dataset_root: Path = PATHS.raf_db_dir,
) -> list[SampleRecord]:
    """Load RAF-DB split from Kaggle layout: DATASET/{split}/{1..7}/{image} + {split}_labels.csv."""
    csv_path = dataset_root / f"{split}_labels.csv"
    split_dir = dataset_root / "DATASET" / split

    if not csv_path.is_file():
        raise FileNotFoundError(f"Missing label file: {csv_path}")
    if not split_dir.is_dir():
        raise FileNotFoundError(f"Missing split directory: {split_dir}")

    records: list[SampleRecord] = []
    with csv_path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            filename = row["image"].strip()
            raw_label = int(row["label"])
            if raw_label not in RAW_LABEL_TO_INDEX:
                raise ValueError(f"Unexpected raw label {raw_label} in {csv_path}")

            img_path = (split_dir / str(raw_label) / filename).resolve()
            if not img_path.is_file():
                raise FileNotFoundError(
                    f"Image listed in {csv_path.name} not found at {img_path}"
                )

            records.append(
                SampleRecord(
                    path=img_path,
                    filename=filename,
                    raw_label=raw_label,
                    label=RAW_LABEL_TO_INDEX[raw_label],
                    original_split=split,
                )
            )

    folder_file_count = sum(1 for item in split_dir.glob("*/*") if item.is_file())
    if folder_file_count != len(records):
        raise ValueError(
            f"Count mismatch for split '{split}': CSV has {len(records)} rows, "
            f"DATASET/{split} has {folder_file_count} files"
        )

    return records


def _compute_file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_no_data_leakage(
    splits: DatasetSplits,
    check_hashes: bool = True,
) -> list[PairLeakageReport]:
    """Verify zero path/filename overlap across train, val, and test (and report SHA-256 overlaps)."""
    split_map: dict[str, list[SampleRecord]] = {
        "train": splits.train,
        "val": splits.val,
        "test": splits.test,
    }
    hash_sets: dict[str, set[str]] = {}
    if check_hashes:
        hash_sets = {
            name: {_compute_file_sha256(rec.path) for rec in recs}
            for name, recs in split_map.items()
        }

    pairs: tuple[tuple[str, str], ...] = (
        ("train", "val"),
        ("train", "test"),
        ("val", "test"),
    )
    reports: list[PairLeakageReport] = []

    for left, right in pairs:
        left_paths = {rec.path for rec in split_map[left]}
        right_paths = {rec.path for rec in split_map[right]}
        path_overlap = len(left_paths & right_paths)

        left_names = {rec.filename for rec in split_map[left]}
        right_names = {rec.filename for rec in split_map[right]}
        filename_overlap = len(left_names & right_names)

        sha256_overlap = (
            len(hash_sets[left] & hash_sets[right]) if check_hashes else 0
        )

        reports.append(
            PairLeakageReport(
                pair_name=f"{left} vs {right}",
                path_overlap=path_overlap,
                filename_overlap=filename_overlap,
                sha256_overlap=sha256_overlap,
            )
        )

        if path_overlap > 0 or filename_overlap > 0:
            raise ValueError(
                f"Data leakage detected between {left} and {right}: "
                f"path_overlap={path_overlap}, filename_overlap={filename_overlap}"
            )

    return reports


def create_stratified_splits(
    dataset_root: Path = PATHS.raf_db_dir,
    val_ratio: float = DATA.val_ratio,
    seed: int = SEED,
) -> DatasetSplits:
    """Split original RAF-DB train into stratified train/val; keep test isolated."""
    full_train = load_raf_db_split("train", dataset_root=dataset_root)
    test_records = load_raf_db_split("test", dataset_root=dataset_root)

    train_labels = [rec.label for rec in full_train]
    indices = list(range(len(full_train)))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=val_ratio,
        stratify=train_labels,
        random_state=seed,
    )

    train_records = [full_train[i] for i in train_idx]
    val_records = [full_train[i] for i in val_idx]

    return DatasetSplits(train=train_records, val=val_records, test=test_records)


def _train_augmentation_ops(image_size: int) -> list[A.BasicTransform]:
    """Core train augmentation transforms (Albumentations 2.x API)."""
    return [
        A.HorizontalFlip(p=0.5),
        A.Affine(
            scale=(0.92, 1.08),
            translate_percent=(-0.05, 0.05),
            rotate=(-12.0, 12.0),
            border_mode=cv2.BORDER_REFLECT_101,
            p=0.7,
        ),
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.5,
        ),
        A.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.2,
            hue=0.05,
            p=0.4,
        ),
        A.CoarseDropout(
            num_holes_range=(1, 2),
            hole_height_range=(0.08, 0.16),
            hole_width_range=(0.08, 0.16),
            fill=0,
            p=0.4,
        ),
        A.Resize(height=image_size, width=image_size),
    ]


def build_train_transform(
    image_size: int = IMAGE_SIZE,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> A.Compose:
    """Build full training transform pipeline returning a normalized CHW tensor."""
    return A.Compose(
        [
            *_train_augmentation_ops(image_size),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]
    )


def build_train_visual_transform(image_size: int = IMAGE_SIZE) -> A.Compose:
    """Build visual-only training augmentations returning uint8 RGB image for plots."""
    return A.Compose(_train_augmentation_ops(image_size))


def build_eval_transform(
    image_size: int = IMAGE_SIZE,
    mean: tuple[float, float, float] = IMAGENET_MEAN,
    std: tuple[float, float, float] = IMAGENET_STD,
) -> A.Compose:
    """Build deterministic validation/test transform pipeline."""
    return A.Compose(
        [
            A.Resize(height=image_size, width=image_size),
            A.Normalize(mean=mean, std=std),
            ToTensorV2(),
        ]
    )


def compute_class_weights(
    labels: Sequence[int],
    num_classes: int = NUM_CLASSES,
) -> torch.Tensor:
    """Compute balanced inverse-frequency weights: N / (K * n_c)."""
    classes = np.arange(num_classes, dtype=np.int64)
    y = np.asarray(labels, dtype=np.int64)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y)
    return torch.tensor(weights, dtype=torch.float32)


class RAFDBDataset(Dataset[tuple[torch.Tensor, int]]):
    """PyTorch Dataset returning (RGB tensor [3, H, W], class_index)."""

    def __init__(
        self,
        records: Sequence[SampleRecord],
        transform: A.Compose,
    ) -> None:
        self._records = list(records)
        self._transform = transform

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        record = self._records[index]
        bgr_image = cv2.imread(str(record.path), cv2.IMREAD_COLOR)
        if bgr_image is None:
            raise OSError(f"Failed to read image: {record.path}")
        rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
        transformed = self._transform(image=rgb_image)
        tensor: torch.Tensor = transformed["image"]
        return tensor, record.label


def create_dataloaders(
    splits: DatasetSplits,
    batch_size: int = DATA.batch_size,
    num_workers: int = DATA.num_workers,
    pin_memory: bool = DATA.pin_memory,
    seed: int = SEED,
) -> DataLoaders:
    """Create deterministic train/val/test DataLoaders (Windows-safe num_workers)."""
    train_dataset = RAFDBDataset(splits.train, transform=build_train_transform())
    val_dataset = RAFDBDataset(splits.val, transform=build_eval_transform())
    test_dataset = RAFDBDataset(splits.test, transform=build_eval_transform())

    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker,
    )

    return DataLoaders(train=train_loader, val=val_loader, test=test_loader)
