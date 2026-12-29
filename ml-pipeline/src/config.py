"""Central configuration for paths, classes, preprocessing, and reproducibility."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Final


@dataclass(frozen=True)
class EmotionClass:
    raw_label: int
    affectnet_label: int
    index: int
    name_en: str
    name_pl: str


@dataclass(frozen=True)
class PathsConfig:
    ml_pipeline_root: Path
    raf_db_dir: Path
    affectnet_hq_dir: Path
    pretrained_dir: Path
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
    dhash_threshold: int


@dataclass(frozen=True)
class TrainConfig:
    epochs: int
    batch_size: int
    lr: float
    backbone_lr_mult: float
    weight_decay: float
    label_smoothing: float
    drop_rate: float
    warmup_epochs: int
    patience: int
    weight_mode: str
    mixup_alpha: float
    mixup_prob: float
    ema_decay: float
    use_weighted_sampler: bool


SEED: Final[int] = 42

MODEL_NAMES: Final[tuple[str, ...]] = (
    "mobilenetv3_small_100",
    "mobilenetv3_large_100",
    "efficientnet_b0",
    "resnet18",
)
EDGE_CANDIDATE_MODELS: Final[tuple[str, ...]] = (
    "mobilenetv3_small_100",
    "mobilenetv3_large_100",
    "efficientnet_b0",
)
DEFAULT_EDGE_MODEL_ID: Final[str] = "mobilenetv3_small_100_fp32"

# Map logical model artifact names to exact timm architecture names.
# HSEmotion enet_b0_8_best_vgaf.pt uses tf_efficientnet_b0 (Conv2dSame, bn_eps=1e-3, SiLU).
MODEL_TIMM_NAMES: Final[dict[str, str]] = {
    "mobilenetv3_small_100": "mobilenetv3_small_100",
    "mobilenetv3_large_100": "mobilenetv3_large_100",
    "efficientnet_b0": "tf_efficientnet_b0",
    "resnet18": "resnet18",
}

FACE_PRETRAINED_URLS: Final[dict[str, str]] = {
    "efficientnet_b0": (
        "https://github.com/HSE-asavchenko/face-emotion-recognition/"
        "blob/main/models/affectnet_emotions/enet_b0_8_best_vgaf.pt?raw=true"
    ),
}
FACE_PRETRAINED_FILENAMES: Final[dict[str, str]] = {
    "efficientnet_b0": "enet_b0_8_best_vgaf.pt",
}
FACE_PRETRAINED_SOURCES: Final[dict[str, str]] = {
    "efficientnet_b0": "hsemotion_vgaf",
}

# Lower backbone LR multiplier for face/FER-pretrained weights to preserve facial features.
MODEL_BACKBONE_LR_MULT: Final[dict[str, float]] = {
    "efficientnet_b0": 0.15,
}

IMAGE_SIZE: Final[int] = 224
IMAGENET_MEAN: Final[tuple[float, float, float]] = (0.485, 0.456, 0.406)
IMAGENET_STD: Final[tuple[float, float, float]] = (0.229, 0.224, 0.225)

# Unified 5-class taxonomy (Fear, Disgust, and Contempt dropped due to scarcity/noise).
EMOTION_CLASSES: Final[tuple[EmotionClass, ...]] = (
    EmotionClass(
        raw_label=1,
        affectnet_label=7,
        index=0,
        name_en="Surprise",
        name_pl="Zaskoczenie",
    ),
    EmotionClass(
        raw_label=4,
        affectnet_label=4,
        index=1,
        name_en="Happiness",
        name_pl="Szczęście",
    ),
    EmotionClass(
        raw_label=5,
        affectnet_label=6,
        index=2,
        name_en="Sadness",
        name_pl="Smutek",
    ),
    EmotionClass(
        raw_label=6,
        affectnet_label=0,
        index=3,
        name_en="Anger",
        name_pl="Złość",
    ),
    EmotionClass(
        raw_label=7,
        affectnet_label=5,
        index=4,
        name_en="Neutral",
        name_pl="Neutralny",
    ),
)

NUM_CLASSES: Final[int] = len(EMOTION_CLASSES)
RAF_RAW_LABEL_TO_INDEX: Final[dict[int, int]] = {
    item.raw_label: item.index for item in EMOTION_CLASSES
}
RAW_LABEL_TO_INDEX: Final[dict[int, int]] = RAF_RAW_LABEL_TO_INDEX
AFFECTNET_LABEL_TO_INDEX: Final[dict[int, int]] = {
    item.affectnet_label: item.index for item in EMOTION_CLASSES
}
CLASS_NAMES_EN: Final[tuple[str, ...]] = tuple(item.name_en for item in EMOTION_CLASSES)
CLASS_NAMES_PL: Final[tuple[str, ...]] = tuple(item.name_pl for item in EMOTION_CLASSES)

ML_PIPELINE_ROOT: Final[Path] = Path(__file__).resolve().parent.parent

PATHS: Final[PathsConfig] = PathsConfig(
    ml_pipeline_root=ML_PIPELINE_ROOT,
    raf_db_dir=ML_PIPELINE_ROOT / "data" / "raw" / "raf-db",
    affectnet_hq_dir=ML_PIPELINE_ROOT / "data" / "raw" / "affectnet-hq",
    pretrained_dir=ML_PIPELINE_ROOT / "artifacts" / "pretrained",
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
    dhash_threshold=4,
)

TRAIN: Final[TrainConfig] = TrainConfig(
    epochs=30,
    batch_size=64,
    lr=3e-4,
    backbone_lr_mult=0.25,
    weight_decay=1e-2,
    label_smoothing=0.05,
    drop_rate=0.2,
    warmup_epochs=2,
    patience=8,
    weight_mode="sqrt",
    mixup_alpha=0.2,
    mixup_prob=0.8,
    ema_decay=0.999,
    use_weighted_sampler=True,
)
