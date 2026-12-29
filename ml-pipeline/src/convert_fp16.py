"""Convert FP32 ONNX edge emotion models to mixed-precision FP16 (keep_io_types=True) and verify parity."""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto
from onnxconverter_common import float16
from PIL import Image

from config import EDGE_CANDIDATE_MODELS, IMAGE_SIZE, PATHS, SEED

ARTIFACTS_ONNX_DIR = PATHS.onnx_dir
GOLDEN_SAMPLES_PATH = ARTIFACTS_ONNX_DIR / "golden_samples.json"

EFFNET_OP_BLOCK_LIST: list[str] = sorted(
    set(float16.DEFAULT_OP_BLOCK_LIST)
    | {
        "BatchNormalization",
        "GlobalAveragePool",
        "ReduceMean",
        "Softmax",
        "Resize",
        "Clip",
        "Pad",
    }
)
ARCH_DEFAULT_OP_BLOCK_LISTS: dict[str, list[str] | None] = {
    "mobilenetv3_small_100": None,
    "mobilenetv3_large_100": None,
    "efficientnet_b0": EFFNET_OP_BLOCK_LIST,
}


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def _decode_golden_inputs(golden_path: Path) -> tuple[list[np.ndarray], dict[str, Any]]:
    payload = json.loads(golden_path.read_text(encoding="utf-8"))
    mean = np.array(payload["mean"], dtype=np.float32).reshape(1, 3, 1, 1)
    std = np.array(payload["std"], dtype=np.float32).reshape(1, 3, 1, 1)
    inputs: list[np.ndarray] = []
    for sample in payload["samples"]:
        raw = base64.b64decode(sample["image_png_base64"])
        img = Image.open(io.BytesIO(raw)).convert("RGB")
        arr = np.asarray(img, dtype=np.float32) / 255.0
        nchw = np.transpose(arr, (2, 0, 1))[None, ...]
        normalized = (nchw - mean) / std
        inputs.append(np.ascontiguousarray(normalized, dtype=np.float32))
    return inputs, payload


def _verify_io_and_model(dst_path: Path) -> None:
    sidecar = Path(f"{dst_path}.data")
    if sidecar.exists():
        raise RuntimeError(f"Unexpected external data file generated: {sidecar}")

    proto = onnx.load(str(dst_path))
    onnx.checker.check_model(proto)

    inputs = [(i.name, i.type.tensor_type.elem_type) for i in proto.graph.input]
    outputs = [(o.name, o.type.tensor_type.elem_type) for o in proto.graph.output]
    if inputs != [("input", TensorProto.FLOAT)] or outputs != [("logits", TensorProto.FLOAT)]:
        raise RuntimeError(
            f"Expected float32 input/logits I/O, got inputs={inputs}, outputs={outputs}"
        )


def _evaluate_parity(
    fp32_path: Path,
    fp16_path: Path,
    golden_inputs: list[np.ndarray],
) -> tuple[float, float, int, float, float]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess_fp32 = ort.InferenceSession(
        str(fp32_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )
    sess_fp16 = ort.InferenceSession(
        str(fp16_path), sess_options=opts, providers=["CPUExecutionProvider"]
    )

    rng = np.random.default_rng(SEED)
    random_input = rng.standard_normal((1, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32)
    rand_logits_32 = sess_fp32.run(["logits"], {"input": random_input})[0]
    rand_logits_16 = sess_fp16.run(["logits"], {"input": random_input})[0]
    if not np.all(np.isfinite(rand_logits_16)):
        raise RuntimeError(f"Non-finite logits on random input for {fp16_path.name}")
    rand_diff_logits = float(np.max(np.abs(rand_logits_32 - rand_logits_16)))
    rand_diff_probs = float(
        np.max(np.abs(_softmax_np(rand_logits_32) - _softmax_np(rand_logits_16)))
    )

    max_logit_diff = 0.0
    max_prob_diff = 0.0
    argmax_matches = 0
    for tensor in golden_inputs:
        l32 = sess_fp32.run(["logits"], {"input": tensor})[0]
        l16 = sess_fp16.run(["logits"], {"input": tensor})[0]
        if not np.all(np.isfinite(l16)):
            raise RuntimeError(f"Non-finite logits on golden sample for {fp16_path.name}")
        max_logit_diff = max(max_logit_diff, float(np.max(np.abs(l32 - l16))))
        max_prob_diff = max(
            max_prob_diff,
            float(np.max(np.abs(_softmax_np(l32) - _softmax_np(l16)))),
        )
        if int(np.argmax(l32, axis=1)[0]) == int(np.argmax(l16, axis=1)[0]):
            argmax_matches += 1

    return max_logit_diff, max_prob_diff, argmax_matches, rand_diff_logits, rand_diff_probs


def convert_architecture(
    arch: str,
    golden_inputs: list[np.ndarray],
    extra_blocked_ops: list[str] | None = None,
) -> None:
    src_path = ARTIFACTS_ONNX_DIR / f"{arch}_fp32.onnx"
    dst_path = ARTIFACTS_ONNX_DIR / f"{arch}_fp16.onnx"
    if not src_path.is_file():
        raise FileNotFoundError(f"Missing FP32 model: {src_path}")

    base_block = ARCH_DEFAULT_OP_BLOCK_LISTS.get(arch)
    op_block_list: list[str] | None
    if extra_blocked_ops:
        op_block_list = sorted(
            set(base_block or float16.DEFAULT_OP_BLOCK_LIST) | set(extra_blocked_ops)
        )
    else:
        op_block_list = base_block

    model = onnx.load(str(src_path))
    kwargs: dict[str, Any] = {"keep_io_types": True}
    if op_block_list is not None:
        kwargs["op_block_list"] = op_block_list
    model_fp16 = float16.convert_float_to_float16(model, **kwargs)
    onnx.save(model_fp16, str(dst_path))
    _verify_io_and_model(dst_path)
    max_l, max_p, matches, rand_l, rand_p = _evaluate_parity(
        src_path, dst_path, golden_inputs
    )
    size_bytes = dst_path.stat().st_size
    fp32_bytes = src_path.stat().st_size
    size_mib = size_bytes / (1024**2)
    print(
        f"[OK] {arch}_fp16.onnx | blocked_ops={op_block_list} | "
        f"bytes={size_bytes} ({size_mib:.2f} MiB, {fp32_bytes / size_bytes:.2f}x smaller) | "
        f"rand_diff_logits={rand_l:.2e} | rand_diff_probs={rand_p:.2e} | "
        f"golden_argmax={matches}/{len(golden_inputs)} | "
        f"golden_diff_logits={max_l:.2e} | golden_diff_probs={max_p:.2e}"
    )
    if matches != len(golden_inputs):
        raise RuntimeError(
            f"FP16 argmax mismatch for {arch}: {matches}/{len(golden_inputs)}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert FP32 ONNX emotion models to FP16.")
    parser.add_argument(
        "--arch",
        choices=EDGE_CANDIDATE_MODELS,
        action="append",
        help="Architecture(s) to convert (defaults to all edge candidates).",
    )
    parser.add_argument(
        "--extra-block-op",
        action="append",
        default=[],
        help="Additional ONNX op types to keep in FP32.",
    )
    args = parser.parse_args()
    targets = tuple(args.arch) if args.arch else EDGE_CANDIDATE_MODELS
    golden_inputs, _ = _decode_golden_inputs(GOLDEN_SAMPLES_PATH)
    for arch in targets:
        convert_architecture(arch, golden_inputs, args.extra_block_op or None)


if __name__ == "__main__":
    main()
