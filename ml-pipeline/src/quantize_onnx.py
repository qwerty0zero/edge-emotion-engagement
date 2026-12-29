"""Static INT8 QDQ quantization, FP16/INT8 evaluation (Combined + RAF-DB), and CPU latency benchmarks."""

from __future__ import annotations

import csv
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

from config import EDGE_CANDIDATE_MODELS, IMAGE_SIZE, MODEL_NAMES, PATHS, SEED
from dataset import SampleRecord, build_eval_transform, create_stratified_splits

CALIBRATION_SAMPLE_COUNT = 500
VALIDATION_TUNING_COUNT = 500
MAX_ALLOWED_F1_DROP_PP = 1.5
BENCH_WARMUP_RUNS = 30
BENCH_TIMED_RUNS = 300
INTRA_OP_THREADS = 4


@dataclass(frozen=True)
class QuantCandidate:
    label: str
    activation_type: QuantType
    weight_type: QuantType
    calibrate_method: CalibrationMethod
    op_types_to_quantize: list[str] | None = None
    extra_options: dict[str, object] | None = None


DEFAULT_CANDIDATE = QuantCandidate(
    label="MinMax (A8W8)",
    activation_type=QuantType.QUInt8,
    weight_type=QuantType.QInt8,
    calibrate_method=CalibrationMethod.MinMax,
)

FALLBACK_CANDIDATES: tuple[QuantCandidate, ...] = (
    QuantCandidate(
        label="Entropy (A8W8)",
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.Entropy,
    ),
    QuantCandidate(
        label="Percentile (A8W8)",
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.Percentile,
    ),
    QuantCandidate(
        label="MinMax (A16W8 Conv+Gemm)",
        activation_type=QuantType.QInt16,
        weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        op_types_to_quantize=["Conv", "Gemm"],
    ),
)


class EmotionCalibrationDataReader(CalibrationDataReader):
    """CalibrationDataReader yielding preprocessed [1, 3, 224, 224] float32 images."""

    def __init__(self, records: list[SampleRecord]) -> None:
        self._transform = build_eval_transform()
        self._samples: list[dict[str, np.ndarray]] = []
        for rec in records:
            bgr = cv2.imread(str(rec.path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise OSError(f"Failed to read calibration image: {rec.path}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            tensor = self._transform(image=rgb)["image"].unsqueeze(0).numpy()
            self._samples.append({"input": np.ascontiguousarray(tensor, dtype=np.float32)})
        self._index = 0

    def get_next(self) -> dict[str, np.ndarray] | None:
        if self._index >= len(self._samples):
            return None
        sample = self._samples[self._index]
        self._index += 1
        return sample

    def rewind(self) -> None:
        self._index = 0


def create_cpu_session(
    onnx_path: Path,
    intra_op_threads: int = INTRA_OP_THREADS,
) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = intra_op_threads
    return ort.InferenceSession(
        str(onnx_path),
        sess_options=opts,
        providers=["CPUExecutionProvider"],
    )


def preload_arrays(records: list[SampleRecord]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Preload images, labels, and RAF-DB boolean mask for fast multi-model evaluation."""
    transform = build_eval_transform()
    images = np.empty((len(records), 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    labels = np.empty(len(records), dtype=np.int64)
    is_raf = np.empty(len(records), dtype=bool)
    for idx, rec in enumerate(records):
        bgr = cv2.imread(str(rec.path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise OSError(f"Failed to read image: {rec.path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        images[idx] = transform(image=rgb)["image"].numpy()
        labels[idx] = rec.label
        is_raf[idx] = rec.source == "raf-db"
    return images, labels, is_raf


def evaluate_onnx_model(
    onnx_path: Path,
    images: np.ndarray,
    labels: np.ndarray,
    subset_mask: np.ndarray | None = None,
) -> tuple[float, float]:
    """Evaluate ONNX model (batch_size=1) on provided arrays."""
    session = create_cpu_session(onnx_path)
    indices = np.flatnonzero(subset_mask) if subset_mask is not None else np.arange(len(labels))
    preds = np.empty(len(indices), dtype=np.int64)
    for out_idx, img_idx in enumerate(indices):
        logits = session.run(["logits"], {"input": images[img_idx : img_idx + 1]})[0]
        preds[out_idx] = int(np.argmax(logits, axis=1)[0])
    target = labels[indices]
    acc = float(accuracy_score(target, preds))
    macro_f1 = float(f1_score(target, preds, average="macro", zero_division=0))
    return acc, macro_f1


def evaluate_onnx_combined_and_raf(
    onnx_path: Path,
    images: np.ndarray,
    labels: np.ndarray,
    is_raf: np.ndarray,
) -> tuple[float, float, float, float]:
    """Single-pass evaluation returning (comb_acc, comb_f1, raf_acc, raf_f1)."""
    session = create_cpu_session(onnx_path)
    preds = np.empty(len(labels), dtype=np.int64)
    for idx in range(len(labels)):
        logits = session.run(["logits"], {"input": images[idx : idx + 1]})[0]
        preds[idx] = int(np.argmax(logits, axis=1)[0])
    comb_acc = float(accuracy_score(labels, preds))
    comb_f1 = float(f1_score(labels, preds, average="macro", zero_division=0))
    raf_acc = float(accuracy_score(labels[is_raf], preds[is_raf]))
    raf_f1 = float(f1_score(labels[is_raf], preds[is_raf], average="macro", zero_division=0))
    return comb_acc, comb_f1, raf_acc, raf_f1


def benchmark_onnx_cpu(
    onnx_path: Path,
    sample_input: np.ndarray,
    warmup: int = BENCH_WARMUP_RUNS,
    runs: int = BENCH_TIMED_RUNS,
) -> tuple[float, float]:
    """Measure single-image CPU inference latency (mean and p95 in ms)."""
    session = create_cpu_session(onnx_path, intra_op_threads=INTRA_OP_THREADS)
    feed = {"input": np.ascontiguousarray(sample_input[:1], dtype=np.float32)}

    for _ in range(warmup):
        session.run(["logits"], feed)

    timings_ms = np.empty(runs, dtype=np.float64)
    for idx in range(runs):
        start = time.perf_counter()
        session.run(["logits"], feed)
        timings_ms[idx] = (time.perf_counter() - start) * 1000.0

    return float(np.mean(timings_ms)), float(np.percentile(timings_ms, 95))


def select_stratified_subset(
    records: list[SampleRecord],
    count: int,
    seed: int = SEED,
) -> list[SampleRecord]:
    if count >= len(records):
        return list(records)
    labels = [rec.label for rec in records]
    indices = list(range(len(records)))
    _, subset_idx = train_test_split(
        indices,
        test_size=count,
        stratify=labels,
        random_state=seed,
    )
    return [records[i] for i in subset_idx]


def preprocess_for_quantization(fp32_path: Path, prep_path: Path) -> Path:
    """Run quant_pre_process with safe fallback to raw FP32 ONNX if needed."""
    try:
        quant_pre_process(
            input_model=str(fp32_path),
            output_model_path=str(prep_path),
            skip_symbolic_shape=False,
            save_as_external_data=False,
        )
        return prep_path
    except Exception as exc:  # noqa: BLE001
        print(f"  [WARN] quant_pre_process failed for {fp32_path.name}: {exc}")
        print("  Falling back to raw FP32 ONNX model for quantization.")
        return fp32_path


def run_static_quantization(
    input_onnx_path: Path,
    output_onnx_path: Path,
    calib_reader: EmotionCalibrationDataReader,
    candidate: QuantCandidate,
) -> None:
    calib_reader.rewind()
    sidecar = Path(f"{output_onnx_path}.data")
    if sidecar.exists():
        sidecar.unlink()

    quantize_static(
        model_input=str(input_onnx_path),
        model_output=str(output_onnx_path),
        calibration_data_reader=calib_reader,
        quant_format=QuantFormat.QDQ,
        op_types_to_quantize=candidate.op_types_to_quantize,
        activation_type=candidate.activation_type,
        weight_type=candidate.weight_type,
        per_channel=True,
        use_external_data_format=False,
        calibrate_method=candidate.calibrate_method,
        extra_options=candidate.extra_options,
    )
    if sidecar.exists():
        raise RuntimeError(f"Unexpected external data file generated: {sidecar}")
    onnx.checker.check_model(onnx.load(str(output_onnx_path)))


def main() -> None:
    splits = create_stratified_splits()
    calib_records = select_stratified_subset(splits.train, CALIBRATION_SAMPLE_COUNT)
    val_tune_records = select_stratified_subset(splits.val, VALIDATION_TUNING_COUNT)

    print(
        f"Preparing stratified calibration set ({len(calib_records)} combined train images, "
        f"SEED={SEED})..."
    )
    calib_reader = EmotionCalibrationDataReader(calib_records)

    print(
        f"Preloading stratified validation subset ({len(val_tune_records)} images) "
        "for calibration method selection..."
    )
    val_images, val_labels, _ = preload_arrays(val_tune_records)

    print(
        f"Preloading full isolated test set ({len(splits.test)} images: "
        f"RAF-DB={len(splits.raf_test)}, AffectNet HQ={len(splits.affectnet_test)})..."
    )
    test_images, test_labels, test_is_raf = preload_arrays(splits.test)

    PATHS.reports_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, str | float]] = []

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)

        for model_name in MODEL_NAMES:
            print(f"\n{'=' * 78}")
            print(f"Model: {model_name}")
            fp32_path = PATHS.onnx_dir / f"{model_name}_fp32.onnx"
            fp16_path = PATHS.onnx_dir / f"{model_name}_fp16.onnx"
            int8_path = PATHS.onnx_dir / f"{model_name}_int8.onnx"
            if not fp32_path.is_file():
                raise FileNotFoundError(f"Missing FP32 ONNX model: {fp32_path}")

            fp32_size_mb = fp32_path.stat().st_size / (1024**2)
            fp32_val_acc, fp32_val_f1 = evaluate_onnx_model(
                fp32_path, val_images, val_labels
            )
            fp32_acc, fp32_f1, fp32_raf_acc, fp32_raf_f1 = evaluate_onnx_combined_and_raf(
                fp32_path, test_images, test_labels, test_is_raf
            )
            fp32_mean_ms, fp32_p95_ms = benchmark_onnx_cpu(fp32_path, test_images)
            print(
                f"  FP32 | size={fp32_size_mb:.2f} MiB | val_f1={fp32_val_f1:.4f} | "
                f"comb_acc={fp32_acc:.4f} comb_f1={fp32_f1:.4f} | "
                f"raf_acc={fp32_raf_acc:.4f} raf_f1={fp32_raf_f1:.4f} | "
                f"cpu_mean={fp32_mean_ms:.2f} ms"
            )
            rows.append(
                {
                    "model": model_name,
                    "precision": "fp32",
                    "size_mb": round(fp32_size_mb, 2),
                    "compression_ratio": 1.0,
                    "test_acc": round(fp32_acc, 4),
                    "test_macro_f1": round(fp32_f1, 4),
                    "delta_macro_f1_pp": 0.0,
                    "raf_test_acc": round(fp32_raf_acc, 4),
                    "raf_test_macro_f1": round(fp32_raf_f1, 4),
                    "cpu_mean_ms": round(fp32_mean_ms, 2),
                    "cpu_p95_ms": round(fp32_p95_ms, 2),
                    "calibration_method": "-",
                }
            )

            # Evaluate FP16 if present (all edge candidate models).
            if model_name in EDGE_CANDIDATE_MODELS and fp16_path.is_file():
                fp16_size_mb = fp16_path.stat().st_size / (1024**2)
                fp16_acc, fp16_f1, fp16_raf_acc, fp16_raf_f1 = evaluate_onnx_combined_and_raf(
                    fp16_path, test_images, test_labels, test_is_raf
                )
                fp16_delta_pp = (fp16_f1 - fp32_f1) * 100.0
                fp16_mean_ms, fp16_p95_ms = benchmark_onnx_cpu(fp16_path, test_images)
                fp16_ratio = fp32_size_mb / fp16_size_mb
                print(
                    f"  FP16 | size={fp16_size_mb:.2f} MiB ({fp16_ratio:.2f}x) | "
                    f"comb_acc={fp16_acc:.4f} comb_f1={fp16_f1:.4f} ({fp16_delta_pp:+.2f} pp) | "
                    f"raf_acc={fp16_raf_acc:.4f} raf_f1={fp16_raf_f1:.4f} | "
                    f"cpu_mean={fp16_mean_ms:.2f} ms"
                )
                fp16_method = (
                    "Mixed-precision FP16 (ReduceMean/BN/GAP/Softmax/Resize/Clip/Pad FP32)"
                    if model_name == "efficientnet_b0"
                    else "Mixed-precision FP16 (keep_io_types=True)"
                )
                rows.append(
                    {
                        "model": model_name,
                        "precision": "fp16",
                        "size_mb": round(fp16_size_mb, 2),
                        "compression_ratio": round(fp16_ratio, 2),
                        "test_acc": round(fp16_acc, 4),
                        "test_macro_f1": round(fp16_f1, 4),
                        "delta_macro_f1_pp": round(fp16_delta_pp, 2),
                        "raf_test_acc": round(fp16_raf_acc, 4),
                        "raf_test_macro_f1": round(fp16_raf_f1, 4),
                        "cpu_mean_ms": round(fp16_mean_ms, 2),
                        "cpu_p95_ms": round(fp16_p95_ms, 2),
                        "calibration_method": fp16_method,
                    }
                )

            prep_path = preprocess_for_quantization(
                fp32_path,
                tmp_dir / f"{model_name}_fp32_prep.onnx",
            )

            # Evaluate default MinMax (A8W8) on val subset first (test remains strictly isolated).
            best_candidate = DEFAULT_CANDIDATE
            best_path = tmp_dir / f"{model_name}_int8_0.onnx"
            run_static_quantization(prep_path, best_path, calib_reader, best_candidate)
            best_val_acc, best_val_f1 = evaluate_onnx_model(
                best_path, val_images, val_labels
            )
            best_val_drop_pp = (best_val_f1 - fp32_val_f1) * 100.0
            print(
                f"  [{best_candidate.label:<24}] val_acc={best_val_acc:.4f} | "
                f"val_f1={best_val_f1:.4f} ({best_val_drop_pp:+.2f} pp)"
            )

            if best_val_drop_pp < -MAX_ALLOWED_F1_DROP_PP:
                print(
                    f"  val Macro F1 drop ({best_val_drop_pp:.2f} pp) exceeds "
                    f"-{MAX_ALLOWED_F1_DROP_PP:.1f} pp threshold; testing fallback methods..."
                )
                for idx, candidate in enumerate(FALLBACK_CANDIDATES, start=1):
                    cand_path = tmp_dir / f"{model_name}_int8_{idx}.onnx"
                    try:
                        run_static_quantization(
                            prep_path, cand_path, calib_reader, candidate
                        )
                        cand_val_acc, cand_val_f1 = evaluate_onnx_model(
                            cand_path, val_images, val_labels
                        )
                        cand_val_drop_pp = (cand_val_f1 - fp32_val_f1) * 100.0
                        print(
                            f"  [{candidate.label:<24}] val_acc={cand_val_acc:.4f} | "
                            f"val_f1={cand_val_f1:.4f} ({cand_val_drop_pp:+.2f} pp)"
                        )
                        if cand_val_f1 > best_val_f1:
                            best_candidate = candidate
                            best_path = cand_path
                            best_val_acc = cand_val_acc
                            best_val_f1 = cand_val_f1
                            best_val_drop_pp = cand_val_drop_pp
                    except Exception as exc:  # noqa: BLE001
                        print(f"  [{candidate.label:<24}] FAILED: {exc}")

            shutil.copyfile(best_path, int8_path)
            int8_size_mb = int8_path.stat().st_size / (1024**2)
            compression_ratio = fp32_size_mb / int8_size_mb
            int8_acc, int8_f1, int8_raf_acc, int8_raf_f1 = evaluate_onnx_combined_and_raf(
                int8_path, test_images, test_labels, test_is_raf
            )
            int8_delta_pp = (int8_f1 - fp32_f1) * 100.0
            int8_mean_ms, int8_p95_ms = benchmark_onnx_cpu(int8_path, test_images)

            print(
                f"  -> Selected [{best_candidate.label}] | size={int8_size_mb:.2f} MiB "
                f"({compression_ratio:.2f}x) | comb_acc={int8_acc:.4f} "
                f"comb_f1={int8_f1:.4f} ({int8_delta_pp:+.2f} pp) | "
                f"raf_acc={int8_raf_acc:.4f} raf_f1={int8_raf_f1:.4f} | "
                f"cpu_mean={int8_mean_ms:.2f} ms"
            )
            rows.append(
                {
                    "model": model_name,
                    "precision": "int8",
                    "size_mb": round(int8_size_mb, 2),
                    "compression_ratio": round(compression_ratio, 2),
                    "test_acc": round(int8_acc, 4),
                    "test_macro_f1": round(int8_f1, 4),
                    "delta_macro_f1_pp": round(int8_delta_pp, 2),
                    "raf_test_acc": round(int8_raf_acc, 4),
                    "raf_test_macro_f1": round(int8_raf_f1, 4),
                    "cpu_mean_ms": round(int8_mean_ms, 2),
                    "cpu_p95_ms": round(int8_p95_ms, 2),
                    "calibration_method": best_candidate.label,
                }
            )

    csv_path = PATHS.reports_dir / "quantization_comparison.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved quantization comparison CSV: {csv_path}")
    print(csv_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
