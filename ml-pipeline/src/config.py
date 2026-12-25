"""Central configuration for paths, classes, preprocessing, and reproducibility."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final


@dataclass(frozen=True)
class EmotionClass:
    raw_label: int
    index: int
    name_en: str
    name_pl: str


@dataclass(frozen=True)
class PathsConfig:
    ml_pipeline_root: Path
    raf_db_dir: Path
    checkpoints_dir: Path
    onnx_dir: Path
    reports_dir: Path


@dataclass(frozen=True)
class DataConfig:
    image_size: int
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    val_ratio: float
    batch_size: int
    num_workers: int
    pin_memory: bool


@dataclass(frozen=True)
class TrainConfig:
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    label_smoothing: float
    drop_rate: float
    warmup_epochs: int
    patience: int
    weight_mode: str


SEED: Final[int] = 42

MODEL_NAMES: Final[tuple[str, ...]] = (
    "mobilenetv3_small_100",
    "efficientnet_b0",
    "resnet18",
)
EDGE_CANDIDATE_MODELS: Final[tuple[str, ...]] = (
    "mobilenetv3_small_100",
    "efficientnet_b0",
)

IMAGE_SIZE: Final[int] = 224
IMAGENET_MEAN: Final[tuple[float, float, float]] = (0.485, 0.456, 0.406)
IMAGENET_STD: Final[tuple[float, float, float]] = (0.229, 0.224, 0.225)

EMOTION_CLASSES: Final[tuple[EmotionClass, ...]] = (
    EmotionClass(raw_label=1, index=0, name_en="Surprise", name_pl="Zaskoczenie"),
    EmotionClass(raw_label=2, index=1, name_en="Fear", name_pl="Strach"),
    EmotionClass(raw_label=3, index=2, name_en="Disgust", name_pl="Wstręt"),
    EmotionClass(raw_label=4, index=3, name_en="Happiness", name_pl="Szczęście"),
    EmotionClass(raw_label=5, index=4, name_en="Sadness", name_pl="Smutek"),
    EmotionClass(raw_label=6, index=5, name_en="Anger", name_pl="Złość"),
    EmotionClass(raw_label=7, index=6, name_en="Neutral", name_pl="Neutralny"),
)

NUM_CLASSES: Final[int] = len(EMOTION_CLASSES)
RAW_LABEL_TO_INDEX: Final[dict[int, int]] = {
    item.raw_label: item.index for item in EMOTION_CLASSES
}
CLASS_NAMES_EN: Final[tuple[str, ...]] = tuple(item.name_en for item in EMOTION_CLASSES)
CLASS_NAMES_PL: Final[tuple[str, ...]] = tuple(item.name_pl for item in EMOTION_CLASSES)

ML_PIPELINE_ROOT: Final[Path] = Path(__file__).resolve().parent.parent

PATHS: Final[PathsConfig] = PathsConfig(
    ml_pipeline_root=ML_PIPELINE_ROOT,
    raf_db_dir=ML_PIPELINE_ROOT / "data" / "raw" / "raf-db",
    checkpoints_dir=ML_PIPELINE_ROOT / "artifacts" / "checkpoints",
    onnx_dir=ML_PIPELINE_ROOT / "artifacts" / "onnx",
    reports_dir=ML_PIPELINE_ROOT / "artifacts" / "reports",
)

DATA: Final[DataConfig] = DataConfig(
    image_size=IMAGE_SIZE,
    mean=IMAGENET_MEAN,
    std=IMAGENET_STD,
    val_ratio=0.15,
    batch_size=64,
    num_workers=2,
    pin_memory=True,
)

TRAIN: Final[TrainConfig] = TrainConfig(
    epochs=30,
    batch_size=64,
    lr=3e-4,
    weight_decay=1e-2,
    label_smoothing=0.05,
    drop_rate=0.2,
    warmup_epochs=2,
    patience=8,
    weight_mode="sqrt",
)
