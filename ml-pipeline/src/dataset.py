"""Combined RAF-DB + AffectNet HQ 5-class loader, SHA-256/dHash dedup, webcam augmentations, and DataLoaders."""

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
    AFFECTNET_LABEL_TO_INDEX,
    DATA,
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMAGE_SIZE,
    NUM_CLASSES,
    PATHS,
    RAF_RAW_LABEL_TO_INDEX,
    SEED,
)

DatasetSource = Literal["raf-db", "affectnet-hq"]
SplitName = Literal["train", "valid", "test"]

_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp"})
_BYTE_POPCOUNT: np.ndarray = np.array(
    [bin(i).count("1") for i in range(256)], dtype=np.uint8
)
_DHASH_BIT_WEIGHTS: np.ndarray = (
    np.uint64(1) << np.arange(63, -1, -1, dtype=np.uint64)
)


@dataclass(frozen=True)
class SampleRecord:
    path: Path
    filename: str
    raw_label: int
    label: int
    original_split: SplitName
    source: DatasetSource


@dataclass(frozen=True)
class DedupStats:
    raw_raf_train: int
    raw_raf_test: int
    raw_affectnet_train: int
    raw_affectnet_valid: int
    raw_affectnet_test: int
    removed_affectnet_test_sha256: int
    removed_affectnet_test_dhash: int
    removed_val_sha256: int
    removed_val_dhash: int
    removed_train_sha256: int
    removed_train_dhash: int


@dataclass(frozen=True)
class DatasetSplits:
    train: list[SampleRecord]
    val: list[SampleRecord]
    test: list[SampleRecord]
    dedup_stats: DedupStats

    @property
    def raf_test(self) -> list[SampleRecord]:
        return [rec for rec in self.test if rec.source == "raf-db"]

    @property
    def affectnet_test(self) -> list[SampleRecord]:
        return [rec for rec in self.test if rec.source == "affectnet-hq"]


@dataclass(frozen=True)
class PairLeakageReport:
    pair_name: str
    path_overlap: int
    filename_overlap: int
    sha256_overlap: int
    dhash_overlap: int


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
    split: Literal["train", "test"],
    dataset_root: Path = PATHS.raf_db_dir,
) -> list[SampleRecord]:
    """Load 5-class filtered RAF-DB split from Kaggle layout."""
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
            if raw_label not in RAF_RAW_LABEL_TO_INDEX:
                continue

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
                    label=RAF_RAW_LABEL_TO_INDEX[raw_label],
                    original_split=split,
                    source="raf-db",
                )
            )

    return records


def load_affectnet_hq_split(
    split: SplitName,
    dataset_root: Path = PATHS.affectnet_hq_dir,
) -> list[SampleRecord]:
    """Load 5-class filtered AffectNet HQ split from YOLO layout."""
    labels_dir = dataset_root / split / "labels"
    images_dir = dataset_root / split / "images"

    if not labels_dir.is_dir():
        raise FileNotFoundError(f"Missing labels directory: {labels_dir}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Missing images directory: {images_dir}")

    image_by_stem: dict[str, Path] = {}
    for img_path in sorted(images_dir.iterdir()):
        if img_path.is_file() and img_path.suffix.lower() in _IMAGE_EXTENSIONS:
            image_by_stem[img_path.stem.lower()] = img_path.resolve()

    records: list[SampleRecord] = []
    for label_path in sorted(labels_dir.glob("*.txt")):
        content = label_path.read_text(encoding="utf-8").strip()
        if not content:
            continue
        first_line = content.splitlines()[0].strip()
        if not first_line:
            continue
        raw_label = int(first_line.split()[0])
        if raw_label not in AFFECTNET_LABEL_TO_INDEX:
            continue

        stem_key = label_path.stem.lower()
        img_path = image_by_stem.get(stem_key)
        if img_path is None:
            raise FileNotFoundError(
                f"No matching image for label {label_path} in {images_dir}"
            )

        records.append(
            SampleRecord(
                path=img_path,
                filename=img_path.name,
                raw_label=raw_label,
                label=AFFECTNET_LABEL_TO_INDEX[raw_label],
                original_split=split,
                source="affectnet-hq",
            )
        )

    return records


def compute_sha256_and_dhash64(path: Path) -> tuple[str, np.uint64]:
    """Read image bytes once to compute exact SHA-256 and 64-bit grayscale dHash."""
    raw_bytes = path.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise OSError(f"Failed to decode image for dHash: {path}")

    resized = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    diff_bits = (resized[:, 1:] > resized[:, :-1]).reshape(-1)
    dhash = np.uint64(np.bitwise_or.reduce(_DHASH_BIT_WEIGHTS[diff_bits]))
    return sha256, dhash


def _min_hamming_distance(query_hash: np.uint64, existing: np.ndarray) -> int:
    if existing.size == 0:
        return 65
    xor_vals = np.bitwise_xor(existing, query_hash)
    xor_bytes = xor_vals.view(np.uint8).reshape(-1, 8)
    distances = _BYTE_POPCOUNT[xor_bytes].sum(axis=1)
    return int(distances.min())


def _has_dhash_match(
    query_hash: np.uint64,
    existing_hashes: np.ndarray,
    threshold: int,
) -> bool:
    if existing_hashes.size == 0:
        return False
    return _min_hamming_distance(query_hash, existing_hashes) <= threshold


class _FingerprintRegistry:
    """Tracks accepted SHA-256 and 64-bit dHash fingerprints with fast vectorized checks."""

    def __init__(self, initial_capacity: int = 32768) -> None:
        self.sha256_set: set[str] = set()
        self._buffer = np.empty(initial_capacity, dtype=np.uint64)
        self._count = 0

    @property
    def dhash_array(self) -> np.ndarray:
        return self._buffer[: self._count]

    def contains_sha256(self, sha256: str) -> bool:
        return sha256 in self.sha256_set

    def contains_dhash(self, dhash: np.uint64, threshold: int) -> bool:
        return _has_dhash_match(dhash, self.dhash_array, threshold)

    def add(self, sha256: str, dhash: np.uint64) -> None:
        self.sha256_set.add(sha256)
        if self._count >= self._buffer.size:
            resized = np.empty(self._buffer.size * 2, dtype=np.uint64)
            resized[: self._count] = self._buffer
            self._buffer = resized
        self._buffer[self._count] = dhash
        self._count += 1


def _dedup_against_registry(
    candidates: Sequence[SampleRecord],
    registry: _FingerprintRegistry,
    dhash_threshold: int,
    fingerprints: dict[Path, tuple[str, np.uint64]],
) -> tuple[list[SampleRecord], int, int]:
    """Filter candidates against registry and add accepted items to prevent internal dupes."""
    kept: list[SampleRecord] = []
    removed_sha = 0
    removed_dhash = 0

    for rec in candidates:
        fp = fingerprints.get(rec.path)
        if fp is None:
            fp = compute_sha256_and_dhash64(rec.path)
            fingerprints[rec.path] = fp
        sha, dhash = fp

        if registry.contains_sha256(sha):
            removed_sha += 1
            continue
        if registry.contains_dhash(dhash, dhash_threshold):
            removed_dhash += 1
            continue

        registry.add(sha, dhash)
        kept.append(rec)

    return kept, removed_sha, removed_dhash


def _count_cross_dhash_overlap(
    left_hashes: np.ndarray,
    right_hashes: np.ndarray,
    threshold: int,
    chunk_size: int = 1024,
) -> int:
    if left_hashes.size == 0 or right_hashes.size == 0:
        return 0
    overlap = 0
    for start in range(0, left_hashes.size, chunk_size):
        chunk = left_hashes[start : start + chunk_size]
        # Broadcast xor: [chunk_size, right_size]
        xor_vals = np.bitwise_xor(chunk[:, None], right_hashes[None, :])
        xor_bytes = xor_vals.view(np.uint8).reshape(chunk.size, right_hashes.size, 8)
        dists = _BYTE_POPCOUNT[xor_bytes].sum(axis=2)
        overlap += int((dists.min(axis=1) <= threshold).sum())
    return overlap


def verify_no_data_leakage(
    splits: DatasetSplits,
    check_hashes: bool = True,
    check_dhash: bool = True,
    dhash_threshold: int = DATA.dhash_threshold,
) -> list[PairLeakageReport]:
    """Verify zero path, SHA-256, and near-duplicate dHash overlaps across train/val/test."""
    split_map: dict[str, list[SampleRecord]] = {
        "train": splits.train,
        "val": splits.val,
        "test": splits.test,
    }

    hash_sets: dict[str, set[str]] = {}
    dhash_arrays: dict[str, np.ndarray] = {}

    if check_hashes or check_dhash:
        for name, recs in split_map.items():
            shas: set[str] = set()
            dhashes = np.empty(len(recs), dtype=np.uint64)
            for idx, rec in enumerate(recs):
                sha, dhash = compute_sha256_and_dhash64(rec.path)
                shas.add(sha)
                dhashes[idx] = dhash
            hash_sets[name] = shas
            dhash_arrays[name] = dhashes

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

        left_names = {(rec.source, rec.filename) for rec in split_map[left]}
        right_names = {(rec.source, rec.filename) for rec in split_map[right]}
        filename_overlap = len(left_names & right_names)

        sha256_overlap = len(hash_sets[left] & hash_sets[right]) if check_hashes else 0
        dhash_overlap = (
            _count_cross_dhash_overlap(
                dhash_arrays[left], dhash_arrays[right], dhash_threshold
            )
            if check_dhash
            else 0
        )

        reports.append(
            PairLeakageReport(
                pair_name=f"{left} vs {right}",
                path_overlap=path_overlap,
                filename_overlap=filename_overlap,
                sha256_overlap=sha256_overlap,
                dhash_overlap=dhash_overlap,
            )
        )

        if path_overlap > 0 or sha256_overlap > 0 or dhash_overlap > 0:
            raise ValueError(
                f"Data leakage detected between {left} and {right}: "
                f"path_overlap={path_overlap}, sha256_overlap={sha256_overlap}, "
                f"dhash_overlap={dhash_overlap}"
            )

    return reports


def save_leakage_audit_csv(
    reports: Sequence[PairLeakageReport],
    output_path: Path,
) -> None:
    """Persist leakage audit table to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "pair_name",
                "path_overlap",
                "filename_overlap",
                "sha256_overlap",
                "dhash_overlap",
            ],
        )
        writer.writeheader()
        for rep in reports:
            writer.writerow(
                {
                    "pair_name": rep.pair_name,
                    "path_overlap": rep.path_overlap,
                    "filename_overlap": rep.filename_overlap,
                    "sha256_overlap": rep.sha256_overlap,
                    "dhash_overlap": rep.dhash_overlap,
                }
            )


def create_stratified_splits(
    raf_db_dir: Path = PATHS.raf_db_dir,
    affectnet_hq_dir: Path = PATHS.affectnet_hq_dir,
    val_ratio: float = DATA.val_ratio,
    dhash_threshold: int = DATA.dhash_threshold,
    seed: int = SEED,
) -> DatasetSplits:
    """Build leakage-free combined 5-class splits from RAF-DB and AffectNet HQ."""
    raf_train_full = load_raf_db_split("train", dataset_root=raf_db_dir)
    raf_test_raw = load_raf_db_split("test", dataset_root=raf_db_dir)

    aff_train_raw = load_affectnet_hq_split("train", dataset_root=affectnet_hq_dir)
    aff_valid_raw = load_affectnet_hq_split("valid", dataset_root=affectnet_hq_dir)
    aff_test_raw = load_affectnet_hq_split("test", dataset_root=affectnet_hq_dir)

    raf_labels = [rec.label for rec in raf_train_full]
    raf_indices = list(range(len(raf_train_full)))
    train_idx, val_idx = train_test_split(
        raf_indices,
        test_size=val_ratio,
        stratify=raf_labels,
        random_state=seed,
    )
    raf_train_raw = [raf_train_full[i] for i in train_idx]
    raf_val_raw = [raf_train_full[i] for i in val_idx]

    fingerprints: dict[Path, tuple[str, np.uint64]] = {}
    registry = _FingerprintRegistry()

    # 1. Keep RAF-DB 5-class test split strictly intact as primary isolated benchmark.
    kept_raf_test: list[SampleRecord] = []
    for rec in raf_test_raw:
        sha, dhash = compute_sha256_and_dhash64(rec.path)
        fingerprints[rec.path] = (sha, dhash)
        registry.add(sha, dhash)
        kept_raf_test.append(rec)

    # 2. Deduplicate AffectNet HQ test against RAF-DB test and internally.
    kept_aff_test, rem_aff_test_sha, rem_aff_test_dhash = _dedup_against_registry(
        aff_test_raw, registry, dhash_threshold, fingerprints
    )
    test_records = kept_raf_test + kept_aff_test

    # 3. Combined validation pool: deduplicate against test and internally.
    val_pool = raf_val_raw + aff_valid_raw
    val_records, rem_val_sha, rem_val_dhash = _dedup_against_registry(
        val_pool, registry, dhash_threshold, fingerprints
    )

    # 4. Combined training pool: deduplicate against test + val and internally.
    train_pool = raf_train_raw + aff_train_raw
    train_records, rem_train_sha, rem_train_dhash = _dedup_against_registry(
        train_pool, registry, dhash_threshold, fingerprints
    )

    dedup_stats = DedupStats(
        raw_raf_train=len(raf_train_full),
        raw_raf_test=len(raf_test_raw),
        raw_affectnet_train=len(aff_train_raw),
        raw_affectnet_valid=len(aff_valid_raw),
        raw_affectnet_test=len(aff_test_raw),
        removed_affectnet_test_sha256=rem_aff_test_sha,
        removed_affectnet_test_dhash=rem_aff_test_dhash,
        removed_val_sha256=rem_val_sha,
        removed_val_dhash=rem_val_dhash,
        removed_train_sha256=rem_train_sha,
        removed_train_dhash=rem_train_dhash,
    )

    return DatasetSplits(
        train=train_records,
        val=val_records,
        test=test_records,
        dedup_stats=dedup_stats,
    )


def _train_augmentation_ops(image_size: int) -> list[A.BasicTransform]:
    """Webcam-oriented train augmentation transforms (Albumentations 2.x API)."""
    return [
        A.HorizontalFlip(p=0.5),
        A.Affine(
            scale=(0.85, 1.15),
            translate_percent=(-0.08, 0.08),
            rotate=(-18.0, 18.0),
            border_mode=cv2.BORDER_REFLECT_101,
            p=0.75,
        ),
        A.OneOf(
            [
                A.GaussianBlur(blur_limit=(3, 5), p=1.0),
                A.MotionBlur(blur_limit=(3, 5), p=1.0),
            ],
            p=0.3,
        ),
        A.ImageCompression(quality_range=(40, 90), p=0.35),
        A.OneOf(
            [
                A.GaussNoise(std_range=(0.01, 0.04), p=1.0),
                A.ISONoise(color_shift=(0.01, 0.04), intensity=(0.1, 0.3), p=1.0),
            ],
            p=0.3,
        ),
        A.RandomBrightnessContrast(
            brightness_limit=0.25,
            contrast_limit=0.25,
            p=0.5,
        ),
        A.RandomGamma(gamma_limit=(80, 120), p=0.3),
        A.ColorJitter(
            brightness=0.15,
            contrast=0.15,
            saturation=0.25,
            hue=0.06,
            p=0.45,
        ),
        A.CoarseDropout(
            num_holes_range=(1, 2),
            hole_height_range=(0.08, 0.16),
            hole_width_range=(0.08, 0.16),
            fill=0,
            p=0.35,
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


class EmotionDataset(Dataset[tuple[torch.Tensor, int]]):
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


# Backward-compatible alias for any callers importing RAFDBDataset.
RAFDBDataset = EmotionDataset


def create_dataloaders(
    splits: DatasetSplits,
    batch_size: int = DATA.batch_size,
    num_workers: int = DATA.num_workers,
    pin_memory: bool = DATA.pin_memory,
    seed: int = SEED,
) -> DataLoaders:
    """Create deterministic train/val/test DataLoaders (Windows-safe num_workers)."""
    train_dataset = EmotionDataset(splits.train, transform=build_train_transform())
    val_dataset = EmotionDataset(splits.val, transform=build_eval_transform())
    test_dataset = EmotionDataset(splits.test, transform=build_eval_transform())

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
