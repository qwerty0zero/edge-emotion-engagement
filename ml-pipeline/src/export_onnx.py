"""Export trained 5-class PyTorch checkpoints to self-contained FP32 ONNX models and metadata."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import timm
import torch
from PIL import Image

from config import (
    DEFAULT_EDGE_MODEL_ID,
    EDGE_CANDIDATE_MODELS,
    EMOTION_CLASSES,
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    MODEL_NAMES,
    MODEL_TIMM_NAMES,
    NUM_CLASSES,
    PATHS,
    SEED,
)
from dataset import DatasetSplits, SampleRecord, build_eval_transform, create_stratified_splits

OPSET_VERSION = 18
PARITY_SAMPLE_COUNT = 16
LOGIT_DIFF_THRESHOLD = 1e-4
CLOUDFLARE_MAX_FILE_MIB = 25.0

MODEL_LABELS: dict[str, str] = {
    "mobilenetv3_small_100": "MobileNetV3-Small",
    "mobilenetv3_large_100": "MobileNetV3-Large",
    "efficientnet_b0": "EfficientNet-B0",
}


def load_trained_model(model_name: str, device: torch.device) -> torch.nn.Module:
    """Instantiate timm model (via MODEL_TIMM_NAMES) and load best checkpoint state_dict."""
    ckpt_path = PATHS.checkpoints_dir / f"{model_name}_best.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    checkpoint: dict[str, Any] = torch.load(
        ckpt_path,
        map_location=device,
        weights_only=False,
    )
    timm_name = str(checkpoint.get("timm_name", MODEL_TIMM_NAMES.get(model_name, model_name)))
    model = timm.create_model(timm_name, pretrained=False, num_classes=NUM_CLASSES)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model


def _load_rgb_image(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f"Failed to read image: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def export_model_to_onnx(model_name: str, model: torch.nn.Module, onnx_path: Path) -> None:
    """Export model to a single self-contained FP32 ONNX file without external data."""
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar_path = Path(f"{onnx_path}.data")
    if sidecar_path.exists():
        sidecar_path.unlink()

    dummy_input = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            model,
            (dummy_input,),
            str(onnx_path),
            input_names=["input"],
            output_names=["logits"],
            opset_version=OPSET_VERSION,
            dynamo=True,
            external_data=False,
            optimize=True,
            do_constant_folding=True,
        )

    if sidecar_path.exists():
        raise RuntimeError(
            f"Unexpected external data file generated: {sidecar_path}. "
            "Model must be self-contained in a single .onnx file."
        )

    model_proto = onnx.load(str(onnx_path))
    onnx.checker.check_model(model_proto)

    inputs = [i.name for i in model_proto.graph.input]
    outputs = [o.name for o in model_proto.graph.output]
    if inputs != ["input"] or outputs != ["logits"]:
        raise RuntimeError(
            f"Unexpected ONNX I/O names for {model_name}: inputs={inputs}, outputs={outputs}"
        )

    size_mib = onnx_path.stat().st_size / (1024**2)
    if model_name in EDGE_CANDIDATE_MODELS and size_mib >= CLOUDFLARE_MAX_FILE_MIB:
        raise RuntimeError(
            f"Edge ONNX model {onnx_path.name} is {size_mib:.2f} MiB, "
            f"exceeding Cloudflare Workers Static Assets limit ({CLOUDFLARE_MAX_FILE_MIB:.0f} MiB)."
        )


def _select_parity_samples(splits: DatasetSplits, count: int = PARITY_SAMPLE_COUNT) -> list[SampleRecord]:
    rng = np.random.default_rng(SEED)
    by_label: dict[int, list[SampleRecord]] = {i: [] for i in range(NUM_CLASSES)}
    for rec in splits.test:
        by_label[rec.label].append(rec)

    selected: list[SampleRecord] = []
    round_idx = 0
    while len(selected) < count:
        added = False
        for cls_idx in range(NUM_CLASSES):
            candidates = by_label[cls_idx]
            if round_idx < len(candidates):
                selected.append(candidates[round_idx])
                added = True
                if len(selected) == count:
                    break
        if not added:
            break
        round_idx += 1

    order = rng.permutation(len(selected)).tolist()
    return [selected[i] for i in order]


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


def verify_onnx_parity(
    model_name: str,
    model: torch.nn.Module,
    onnx_path: Path,
    samples: list[SampleRecord],
) -> tuple[float, float]:
    """Compare PyTorch CPU outputs vs ONNX Runtime CPU outputs on real test images."""
    transform = build_eval_transform()
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 4
    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )

    max_logit_diff = 0.0
    max_prob_diff = 0.0

    with torch.no_grad():
        for rec in samples:
            rgb = _load_rgb_image(rec.path)
            tensor: torch.Tensor = transform(image=rgb)["image"].unsqueeze(0)

            pt_logits = model(tensor).cpu().numpy()
            ort_logits = session.run(["logits"], {"input": tensor.numpy()})[0]

            logit_diff = float(np.max(np.abs(pt_logits - ort_logits)))
            prob_diff = float(
                np.max(np.abs(_softmax_np(pt_logits) - _softmax_np(ort_logits)))
            )
            max_logit_diff = max(max_logit_diff, logit_diff)
            max_prob_diff = max(max_prob_diff, prob_diff)

    passed = max_logit_diff < LOGIT_DIFF_THRESHOLD
    status = "PASS" if passed else "FAIL"
    print(
        f"[{status}] {model_name:<22} | size={onnx_path.stat().st_size / (1024**2):.2f} MiB "
        f"| max_abs_diff_logits={max_logit_diff:.2e} "
        f"| max_abs_diff_probs={max_prob_diff:.2e}"
    )
    if not passed:
        raise RuntimeError(
            f"Numerical parity check failed for {model_name}: "
            f"max_abs_diff_logits={max_logit_diff:.2e} >= {LOGIT_DIFF_THRESHOLD:.0e}"
        )
    return max_logit_diff, max_prob_diff


def save_model_meta(output_path: Path) -> None:
    """Save single-source-of-truth metadata JSON (5 classes, 9 models) for the browser SPA."""
    models_list: list[dict[str, str]] = []
    for arch in EDGE_CANDIDATE_MODELS:
        display = MODEL_LABELS[arch]
        for precision in ("fp32", "fp16", "int8"):
            models_list.append(
                {
                    "id": f"{arch}_{precision}",
                    "architecture": arch,
                    "label": f"{display} ({precision.upper()})",
                    "precision": precision,
                    "file": f"{arch}_{precision}.onnx",
                }
            )

    meta: dict[str, Any] = {
        "image_size": IMAGE_SIZE,
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "classes": [
            {"id": cls.index, "en": cls.name_en, "pl": cls.name_pl}
            for cls in EMOTION_CLASSES
        ],
        "default_model": DEFAULT_EDGE_MODEL_ID,
        "models": models_list,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved model metadata: {output_path}")


def save_golden_samples(
    splits: DatasetSplits,
    edge_models: dict[str, torch.nn.Module],
    output_path: Path,
) -> None:
    """Save 5 test images (1 per emotion class 0..4, base64 PNG 224x224) with PyTorch probs."""
    target_class_indices = tuple(range(NUM_CLASSES))
    selected: list[SampleRecord] = []
    for cls_idx in target_class_indices:
        match = next(rec for rec in splits.test if rec.label == cls_idx)
        selected.append(match)

    transform = build_eval_transform()
    class_lookup = {cls.index: cls for cls in EMOTION_CLASSES}
    entries: list[dict[str, Any]] = []

    with torch.no_grad():
        for rec in selected:
            rgb = _load_rgb_image(rec.path)
            resized_rgb = cv2.resize(
                rgb,
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=cv2.INTER_LINEAR,
            )
            buffer = io.BytesIO()
            Image.fromarray(resized_rgb).save(buffer, format="PNG")
            b64_png = base64.b64encode(buffer.getvalue()).decode("ascii")

            tensor: torch.Tensor = transform(image=rgb)["image"].unsqueeze(0)
            expected_probs: dict[str, list[float]] = {}
            for model_name, model in edge_models.items():
                logits = model(tensor)
                probs = torch.softmax(logits, dim=1).squeeze(0).cpu().tolist()
                expected_probs[model_name] = [float(p) for p in probs]

            cls = class_lookup[rec.label]
            entries.append(
                {
                    "filename": rec.filename,
                    "source": rec.source,
                    "true_label": cls.index,
                    "true_class_en": cls.name_en,
                    "true_class_pl": cls.name_pl,
                    "width": IMAGE_SIZE,
                    "height": IMAGE_SIZE,
                    "image_png_base64": b64_png,
                    "expected_probs": expected_probs,
                }
            )

    payload = {
        "image_size": IMAGE_SIZE,
        "mean": list(IMAGENET_MEAN),
        "std": list(IMAGENET_STD),
        "models": list(edge_models.keys()),
        "samples": entries,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Saved golden samples ({len(entries)} images): {output_path}")


def main() -> None:
    device = torch.device("cpu")
    splits = create_stratified_splits()
    parity_samples = _select_parity_samples(splits, count=PARITY_SAMPLE_COUNT)
    print(
        f"Exporting {len(MODEL_NAMES)} models to FP32 ONNX (opset={OPSET_VERSION}, "
        f"classes={NUM_CLASSES}, single-file, parity samples={len(parity_samples)})..."
    )

    edge_models: dict[str, torch.nn.Module] = {}
    for model_name in MODEL_NAMES:
        model = load_trained_model(model_name, device=device)
        onnx_path = PATHS.onnx_dir / f"{model_name}_fp32.onnx"
        export_model_to_onnx(model_name, model, onnx_path)
        verify_onnx_parity(model_name, model, onnx_path, parity_samples)
        if model_name in EDGE_CANDIDATE_MODELS:
            edge_models[model_name] = model

    save_model_meta(PATHS.onnx_dir / "model_meta.json")
    save_golden_samples(splits, edge_models, PATHS.onnx_dir / "golden_samples.json")


if __name__ == "__main__":
    main()
