"""Generate 300 DPI academic thesis charts (Polish labels, white background, no titles) for EdgeEngage."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARKS_DIR = REPO_ROOT / "docs" / "benchmarks"
CHARTS_DIR = REPO_ROOT / "docs" / "charts"

MODEL_ORDER: tuple[str, ...] = (
    "mobilenetv3_small_100_fp32",
    "mobilenetv3_small_100_fp16",
    "mobilenetv3_small_100_int8",
    "efficientnet_b0_fp32",
    "efficientnet_b0_fp16",
    "efficientnet_b0_int8",
)

MODEL_SHORT_LABELS: dict[str, str] = {
    "mobilenetv3_small_100_fp32": "MV3-Small\nFP32",
    "mobilenetv3_small_100_fp16": "MV3-Small\nFP16",
    "mobilenetv3_small_100_int8": "MV3-Small\nINT8",
    "efficientnet_b0_fp32": "EffNet-B0\nFP32",
    "efficientnet_b0_fp16": "EffNet-B0\nFP16",
    "efficientnet_b0_int8": "EffNet-B0\nINT8",
}

ARCH_MODELS: dict[str, tuple[str, ...]] = {
    "mobilenetv3_small_100": (
        "mobilenetv3_small_100_fp32",
        "mobilenetv3_small_100_fp16",
        "mobilenetv3_small_100_int8",
    ),
    "efficientnet_b0": (
        "efficientnet_b0_fp32",
        "efficientnet_b0_fp16",
        "efficientnet_b0_int8",
    ),
}

ARCH_LABELS: dict[str, str] = {
    "mobilenetv3_small_100": "MobileNetV3-Small",
    "efficientnet_b0": "EfficientNet-B0",
}

PREC_LABELS: dict[str, str] = {
    "fp32": "FP32",
    "fp16": "FP16",
    "int8": "INT8",
}

COLOR_WASM = "#2563eb"
COLOR_WEBGPU = "#059669"
COLOR_MOBILE = "#d97706"
COLOR_MV3 = "#1d4ed8"
COLOR_EFFNET = "#7c3aed"
COLOR_GRID = "#cbd5e1"
COLOR_TEXT = "#0f172a"
COLOR_MUTED = "#475569"

EMOTION_COLORS: dict[str, str] = {
    "Zaskoczenie": "#0ea5e9",
    "Strach": "#7c3aed",
    "Wstręt": "#65a30d",
    "Szczęście": "#10b981",
    "Smutek": "#3b82f6",
    "Złość": "#ef4444",
    "Neutralny": "#94a3b8",
}


def fmt_pl(value: float, digits: int = 1) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def configure_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "savefig.facecolor": "#ffffff",
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.labelsize": 10,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.8,
            "axes.edgecolor": "#64748b",
            "axes.linewidth": 0.9,
            "axes.labelcolor": COLOR_TEXT,
            "xtick.color": COLOR_TEXT,
            "ytick.color": COLOR_TEXT,
            "text.color": COLOR_TEXT,
            "grid.color": COLOR_GRID,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.75,
        }
    )


def style_axes(ax: plt.Axes, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis=grid_axis, zorder=0)
    ax.set_axisbelow(True)


def _to_float(raw: Any, default: float | None = None) -> float | None:
    if raw is None or raw == "":
        return default
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return default
    return val if np.isfinite(val) else default


def load_benchmark_results(stem: str) -> dict[str, dict[str, Any]] | None:
    json_path = BENCHMARKS_DIR / f"{stem}.json"
    csv_path = BENCHMARKS_DIR / f"{stem}.csv"

    rows: list[dict[str, Any]] = []
    if json_path.is_file():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        for item in payload.get("results", []):
            rows.append(
                {
                    "model_id": item["modelId"],
                    "model_label": item.get("modelLabel", item["modelId"]),
                    "architecture": item["architecture"],
                    "precision": item["precision"],
                    "size_mib": _to_float(item.get("sizeMb"), 0.0) or 0.0,
                    "load_ms": _to_float(item.get("loadMs"), 0.0) or 0.0,
                    "mean_inference_ms": _to_float(item.get("meanInferenceMs"), 0.0) or 0.0,
                    "p95_inference_ms": _to_float(item.get("p95InferenceMs"), 0.0) or 0.0,
                    "effective_fps": _to_float(item.get("effectiveFps"), 0.0) or 0.0,
                    "average_engagement_pct": _to_float(item.get("averageEngagementPct"), 0.0) or 0.0,
                    "fp32_agreement_pct": _to_float(item.get("fp32AgreementPct")),
                    "requested_backend": item.get("requestedBackend", ""),
                    "actual_backend": item.get("actualBackend", ""),
                }
            )
    elif csv_path.is_file():
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            for item in csv.DictReader(fh):
                rows.append(
                    {
                        "model_id": item["model_id"],
                        "model_label": item.get("model_label", item["model_id"]),
                        "architecture": item["architecture"],
                        "precision": item["precision"],
                        "size_mib": _to_float(item.get("size_mib"), 0.0) or 0.0,
                        "load_ms": _to_float(item.get("load_ms"), 0.0) or 0.0,
                        "mean_inference_ms": _to_float(item.get("mean_inference_ms"), 0.0) or 0.0,
                        "p95_inference_ms": _to_float(item.get("p95_inference_ms"), 0.0) or 0.0,
                        "effective_fps": _to_float(item.get("effective_fps"), 0.0) or 0.0,
                        "average_engagement_pct": _to_float(item.get("average_engagement_pct"), 0.0) or 0.0,
                        "fp32_agreement_pct": _to_float(item.get("fp32_agreement_pct")),
                        "requested_backend": item.get("requested_backend", ""),
                        "actual_backend": item.get("actual_backend", ""),
                    }
                )
    else:
        return None

    return {row["model_id"]: row for row in rows}


def generate_latency_wasm_vs_webgpu(
    wasm: dict[str, dict[str, Any]],
    webgpu: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    models = [m for m in MODEL_ORDER if m in wasm and m in webgpu]
    x = np.arange(len(models))
    width = 0.37

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.6), sharey=True)
    panels = [
        ("mean_inference_ms", "(a) Średni czas inferencji"),
        ("p95_inference_ms", "(b) 95. percentyl czasu inferencji (p95)"),
    ]

    all_vals = [
        val
        for m in models
        for val in (
            wasm[m]["mean_inference_ms"],
            webgpu[m]["mean_inference_ms"],
            wasm[m]["p95_inference_ms"],
            webgpu[m]["p95_inference_ms"],
        )
    ]
    y_max = max(all_vals) * 2.1

    for ax, (metric, panel_label) in zip(axes, panels, strict=True):
        wasm_vals = [wasm[m][metric] for m in models]
        gpu_vals = [webgpu[m][metric] for m in models]

        b1 = ax.bar(
            x - width / 2,
            wasm_vals,
            width,
            color=COLOR_WASM,
            edgecolor="#1e3a8a",
            linewidth=0.6,
            label="WASM SIMD (4 wątki)",
            zorder=3,
        )
        b2 = ax.bar(
            x + width / 2,
            gpu_vals,
            width,
            color=COLOR_WEBGPU,
            edgecolor="#065f46",
            linewidth=0.6,
            label="WebGPU (JSPI)",
            zorder=3,
        )

        ax.set_yscale("log")
        ax.set_ylim(1.0, y_max)
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: fmt_pl(v, 0) if v >= 1 else fmt_pl(v, 1)))
        ax.set_yticks([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000])
        ax.set_xticks(x)
        ax.set_xticklabels([MODEL_SHORT_LABELS[m] for m in models], fontsize=8.1)
        ax.set_title(panel_label, pad=10)
        style_axes(ax, grid_axis="y")
        ax.grid(which="minor", axis="y", visible=False)

        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                label = fmt_pl(h, 0) if h >= 100 else fmt_pl(h, 1)
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h * 1.08,
                    label,
                    ha="center",
                    va="bottom",
                    fontsize=7.3,
                    fontweight="bold",
                    color=COLOR_TEXT,
                )

    axes[0].set_ylabel("Czas inferencji [ms] (skala logarytmiczna)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    print(f"[OK] {out_path.name}")


def generate_size_accuracy_fps(
    wasm: dict[str, dict[str, Any]],
    webgpu: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    fig, (ax_acc, ax_fps) = plt.subplots(1, 2, figsize=(11.6, 4.7))

    arch_colors = {
        "mobilenetv3_small_100": COLOR_MV3,
        "efficientnet_b0": COLOR_EFFNET,
    }
    arch_markers = {
        "mobilenetv3_small_100": "o",
        "efficientnet_b0": "s",
    }

    # Offset map (dx, dy in points, ha) to guarantee zero label overlap
    acc_offsets: dict[str, tuple[int, int, str]] = {
        "mobilenetv3_small_100_fp32": (-2, -16, "center"),
        "mobilenetv3_small_100_fp16": (0, 17, "center"),
        "mobilenetv3_small_100_int8": (8, -2, "left"),
        "efficientnet_b0_fp32": (0, -16, "center"),
        "efficientnet_b0_fp16": (6, 17, "left"),
        "efficientnet_b0_int8": (8, -2, "left"),
    }

    fps_offsets: dict[tuple[str, str], tuple[int, int, str]] = {
        ("wasm", "mobilenetv3_small_100_fp32"): (8, -12, "left"),
        ("wasm", "mobilenetv3_small_100_fp16"): (7, -7, "left"),
        ("wasm", "mobilenetv3_small_100_int8"): (-4, 14, "left"),
        ("wasm", "efficientnet_b0_fp32"): (0, 12, "center"),
        ("wasm", "efficientnet_b0_fp16"): (6, -12, "left"),
        ("wasm", "efficientnet_b0_int8"): (-2, -14, "left"),
        ("webgpu", "mobilenetv3_small_100_fp32"): (4, 18, "center"),
        ("webgpu", "mobilenetv3_small_100_fp16"): (-6, 13, "center"),
        ("webgpu", "mobilenetv3_small_100_int8"): (7, 1, "left"),
        ("webgpu", "efficientnet_b0_fp32"): (0, 13, "center"),
        ("webgpu", "efficientnet_b0_fp16"): (8, -11, "left"),
        ("webgpu", "efficientnet_b0_int8"): (7, 1, "left"),
    }

    # Left panel: Size (MiB) vs Agreement with FP32 (%)
    for arch, ids in ARCH_MODELS.items():
        sizes = [wasm[m]["size_mib"] for m in ids]
        agrs = [wasm[m]["fp32_agreement_pct"] if wasm[m]["fp32_agreement_pct"] is not None else 100.0 for m in ids]
        ax_acc.plot(
            sizes,
            agrs,
            color=arch_colors[arch],
            marker=arch_markers[arch],
            markersize=7.5,
            linewidth=2.0,
            label=f"{ARCH_LABELS[arch]} (WASM SIMD)",
            zorder=4,
        )
        for m, sx, ay in zip(ids, sizes, agrs, strict=True):
            prec = PREC_LABELS[wasm[m]["precision"]]
            dx, dy, ha = acc_offsets[m]
            ax_acc.annotate(
                f"{prec}\n{fmt_pl(sx, 2)} MiB | {fmt_pl(ay, 1)}%",
                (sx, ay),
                xytext=(dx, dy),
                textcoords="offset points",
                fontsize=7.2,
                ha=ha,
                va="center",
                color=COLOR_TEXT,
                arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.6} if abs(dy) >= 15 else None,
                bbox={"boxstyle": "round,pad=0.18", "facecolor": "#ffffff", "edgecolor": "none", "alpha": 0.9},
            )

    # Highlight the one case where WebGPU FP16 differs from WASM FP16 agreement
    eff_fp16_gpu = webgpu["efficientnet_b0_fp16"]["fp32_agreement_pct"]
    eff_fp16_wasm = wasm["efficientnet_b0_fp16"]["fp32_agreement_pct"]
    if eff_fp16_gpu is not None and eff_fp16_wasm is not None and abs(eff_fp16_gpu - eff_fp16_wasm) > 0.1:
        sx = webgpu["efficientnet_b0_fp16"]["size_mib"]
        ax_acc.scatter(
            [sx],
            [eff_fp16_gpu],
            color=COLOR_WEBGPU,
            marker="D",
            s=52,
            zorder=5,
            label="EfficientNet-B0 FP16 (WebGPU)",
        )
        ax_acc.annotate(
            f"WebGPU FP16\n{fmt_pl(eff_fp16_gpu, 1)}%",
            (sx, eff_fp16_gpu),
            xytext=(9, -12),
            textcoords="offset points",
            fontsize=7.1,
            color="#065f46",
            fontweight="bold",
        )

    ax_acc.set_xlabel("Rozmiar pliku modelu [MiB]")
    ax_acc.set_ylabel("Zgodność z wariantem FP32 [%]")
    ax_acc.set_xlim(0.2, 18.6)
    ax_acc.set_ylim(81.5, 104.2)
    ax_acc.set_title("(a) Rozmiar modelu vs zgodność z FP32", pad=10)
    style_axes(ax_acc, grid_axis="both")
    ax_acc.legend(loc="lower right", frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1", fontsize=7.9)

    # Right panel: Size (MiB) vs Throughput (FPS) for WASM SIMD & WebGPU
    for arch, ids in ARCH_MODELS.items():
        sizes = [wasm[m]["size_mib"] for m in ids]
        fps_wasm = [wasm[m]["effective_fps"] for m in ids]
        fps_gpu = [webgpu[m]["effective_fps"] for m in ids]

        ax_fps.plot(
            sizes,
            fps_wasm,
            color=arch_colors[arch],
            marker=arch_markers[arch],
            markersize=7.0,
            linewidth=2.0,
            linestyle="-",
            label=f"{ARCH_LABELS[arch]} — WASM",
            zorder=4,
        )
        ax_fps.plot(
            sizes,
            fps_gpu,
            color=arch_colors[arch],
            marker=arch_markers[arch],
            markersize=6.5,
            linewidth=1.8,
            linestyle="--",
            markerfacecolor="#ffffff",
            markeredgewidth=1.8,
            label=f"{ARCH_LABELS[arch]} — WebGPU",
            zorder=4,
        )

        for m, sx, fw, fg in zip(ids, sizes, fps_wasm, fps_gpu, strict=True):
            prec = PREC_LABELS[wasm[m]["precision"]]
            for backend_key, fy in (("wasm", fw), ("webgpu", fg)):
                dx, dy, ha = fps_offsets[(backend_key, m)]
                tag = "WASM" if backend_key == "wasm" else "GPU"
                ax_fps.annotate(
                    f"{prec} ({tag}): {fmt_pl(fy, 1)}",
                    (sx, fy),
                    xytext=(dx, dy),
                    textcoords="offset points",
                    fontsize=6.8,
                    ha=ha,
                    va="center",
                    color=COLOR_TEXT if backend_key == "wasm" else COLOR_MUTED,
                    arrowprops={"arrowstyle": "-", "color": "#cbd5e1", "lw": 0.55} if abs(dy) >= 12 else None,
                    bbox={"boxstyle": "round,pad=0.16", "facecolor": "#ffffff", "edgecolor": "none", "alpha": 0.92},
                    zorder=10,
                )

    ax_fps.set_xlabel("Rozmiar pliku modelu [MiB]")
    ax_fps.set_ylabel("Przepustowość efektywna [FPS]")
    ax_fps.set_xlim(0.2, 18.8)
    ax_fps.set_ylim(-1.0, 35.2)
    ax_fps.set_title("(b) Rozmiar modelu vs przepustowość [FPS]", pad=10)
    style_axes(ax_fps, grid_axis="both")
    ax_fps.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=2,
        frameon=True,
        facecolor="#f8fafc",
        edgecolor="#cbd5e1",
        fontsize=7.8,
    )

    fig.tight_layout(rect=(0.0, 0.06, 1.0, 1.0))
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    print(f"[OK] {out_path.name}")


def generate_desktop_vs_mobile(
    desktop: dict[str, dict[str, Any]],
    mobile: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    models = [m for m in MODEL_ORDER if m in desktop and m in mobile]
    if not models:
        print("[SKIP] Brak wspólnych modeli w desktop_wasm i mobile_wasm.")
        return

    x = np.arange(len(models))
    width = 0.37

    fig, (ax_lat, ax_fps) = plt.subplots(1, 2, figsize=(11.6, 4.6))

    d_lat = [desktop[m]["mean_inference_ms"] for m in models]
    m_lat = [mobile[m]["mean_inference_ms"] for m in models]
    b1 = ax_lat.bar(x - width / 2, d_lat, width, color=COLOR_WASM, edgecolor="#1e3a8a", linewidth=0.6, label="PC (WASM SIMD)", zorder=3)
    b2 = ax_lat.bar(x + width / 2, m_lat, width, color=COLOR_MOBILE, edgecolor="#92400e", linewidth=0.6, label="Smartfon (WASM SIMD)", zorder=3)
    ax_lat.set_ylabel("Średni czas inferencji [ms]")
    ax_lat.set_title("Średnie opóźnienie inferencji (PC vs smartfon)", pad=10)
    ax_lat.set_xticks(x)
    ax_lat.set_xticklabels([MODEL_SHORT_LABELS[m] for m in models], fontsize=8.1)
    ax_lat.set_ylim(0, max(max(d_lat), max(m_lat)) * 1.22)
    style_axes(ax_lat, grid_axis="y")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_lat.text(bar.get_x() + bar.get_width() / 2, h + ax_lat.get_ylim()[1] * 0.015, fmt_pl(h, 1), ha="center", va="bottom", fontsize=7.4, fontweight="bold")

    d_fps = [desktop[m]["effective_fps"] for m in models]
    m_fps = [mobile[m]["effective_fps"] for m in models]
    b3 = ax_fps.bar(x - width / 2, d_fps, width, color=COLOR_WASM, edgecolor="#1e3a8a", linewidth=0.6, label="PC (WASM SIMD)", zorder=3)
    b4 = ax_fps.bar(x + width / 2, m_fps, width, color=COLOR_MOBILE, edgecolor="#92400e", linewidth=0.6, label="Smartfon (WASM SIMD)", zorder=3)
    ax_fps.set_ylabel("Przepustowość efektywna [FPS]")
    ax_fps.set_title("Przepustowość efektywna (PC vs smartfon)", pad=10)
    ax_fps.set_xticks(x)
    ax_fps.set_xticklabels([MODEL_SHORT_LABELS[m] for m in models], fontsize=8.1)
    ax_fps.set_ylim(0, max(max(d_fps), max(m_fps)) * 1.22)
    style_axes(ax_fps, grid_axis="y")
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax_fps.text(bar.get_x() + bar.get_width() / 2, h + ax_fps.get_ylim()[1] * 0.015, fmt_pl(h, 1), ha="center", va="bottom", fontsize=7.4, fontweight="bold")

    handles, labels = ax_lat.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, frameon=True, facecolor="#f8fafc", edgecolor="#cbd5e1")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    print(f"[OK] {out_path.name}")


def load_live_session() -> list[dict[str, Any]] | None:
    json_path = BENCHMARKS_DIR / "live_session.json"
    csv_path = BENCHMARKS_DIR / "live_session.csv"

    samples: list[dict[str, Any]] = []
    if json_path.is_file():
        payload = json.loads(json_path.read_text(encoding="utf-8"))
        for rec in payload.get("records", []):
            dom = rec.get("dominantEmotion") or {}
            samples.append(
                {
                    "time_s": (_to_float(rec.get("elapsedMs"), 0.0) or 0.0) / 1000.0,
                    "engagement_pct": _to_float(rec.get("scorePct"), 0.0) or 0.0,
                    "raw_pct": _to_float(rec.get("rawScorePct")),
                    "emotion_pl": dom.get("pl") or "Brak twarzy",
                    "face_detected": bool(rec.get("faceDetected", True)),
                }
            )
    elif csv_path.is_file():
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                samples.append(
                    {
                        "time_s": _to_float(row.get("timestamp_s"), 0.0) or 0.0,
                        "engagement_pct": _to_float(row.get("engagement_pct"), 0.0) or 0.0,
                        "raw_pct": None,
                        "emotion_pl": row.get("top_emotion_pl") or "Brak twarzy",
                        "face_detected": str(row.get("face_detected", "true")).lower() == "true",
                    }
                )
    else:
        return None
    return samples


def generate_live_session_timeline(samples: list[dict[str, Any]], out_path: Path) -> None:
    if not samples:
        print("[SKIP] Brak próbek w pliku live_session.")
        return

    times = np.array([s["time_s"] for s in samples], dtype=float)
    eng = np.array([s["engagement_pct"] for s in samples], dtype=float)

    fig, (ax_eng, ax_emo) = plt.subplots(
        2, 1, figsize=(11.2, 5.2), sharex=True, gridspec_kw={"height_ratios": [3.2, 1.0]}
    )

    ax_eng.axhspan(70, 100, color="#dcfce7", alpha=0.45, label="Wysokie (≥ 70%)")
    ax_eng.axhspan(40, 70, color="#fef9c3", alpha=0.45, label="Średnie (40–69%)")
    ax_eng.axhspan(0, 40, color="#fee2e2", alpha=0.45, label="Niskie (< 40%)")
    ax_eng.axhline(70, color="#16a34a", linestyle="--", linewidth=0.9, alpha=0.8)
    ax_eng.axhline(40, color="#d97706", linestyle="--", linewidth=0.9, alpha=0.8)

    if any(s["raw_pct"] is not None for s in samples):
        raw_vals = np.array([s["raw_pct"] if s["raw_pct"] is not None else np.nan for s in samples], dtype=float)
        ax_eng.plot(times, raw_vals, color="#64748b", linewidth=1.0, alpha=0.5, label="Wskaźnik surowy (E_raw)")

    ax_eng.plot(times, eng, color=COLOR_WASM, linewidth=2.0, label="Wskaźnik wygładzony (EMA, α = 0,25)")
    ax_eng.set_ylabel("Zaangażowanie [%]")
    ax_eng.set_ylim(0, 102)
    style_axes(ax_eng, grid_axis="x")
    ax_eng.legend(loc="lower right", ncol=3, frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=7.8)

    # Emotion strip timeline
    seen_emotions: list[str] = []
    for idx in range(len(samples)):
        t0 = times[idx]
        t1 = times[idx + 1] if idx + 1 < len(times) else t0 + (np.median(np.diff(times)) if len(times) > 1 else 0.25)
        emo = samples[idx]["emotion_pl"]
        color = EMOTION_COLORS.get(emo, "#cbd5e1")
        ax_emo.axvspan(t0, t1, color=color, linewidth=0)
        if emo not in seen_emotions and emo in EMOTION_COLORS:
            seen_emotions.append(emo)

    ax_emo.set_yticks([])
    ax_emo.set_ylabel("Emocja")
    ax_emo.set_xlabel("Czas sesji [s]")
    ax_emo.set_xlim(float(times[0]), float(times[-1]))
    ax_emo.spines["top"].set_visible(False)
    ax_emo.spines["right"].set_visible(False)
    ax_emo.spines["left"].set_visible(False)

    if seen_emotions:
        from matplotlib.patches import Patch
        patches = [Patch(facecolor=EMOTION_COLORS[e], label=e) for e in seen_emotions]
        ax_emo.legend(
            handles=patches,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.58),
            ncol=min(7, len(patches)),
            frameon=False,
            fontsize=8.0,
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="#ffffff")
    plt.close(fig)
    print(f"[OK] {out_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generuje wykresy 300 DPI dla pracy dyplomowej EdgeEngage.")
    parser.add_argument("--out-dir", type=Path, default=CHARTS_DIR, help="Katalog wyjściowy PNG.")
    args = parser.parse_args()

    configure_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    desktop_wasm = load_benchmark_results("desktop_wasm")
    desktop_webgpu = load_benchmark_results("desktop_webgpu")

    if desktop_wasm and desktop_webgpu:
        generate_latency_wasm_vs_webgpu(
            desktop_wasm, desktop_webgpu, args.out_dir / "01_latency_wasm_vs_webgpu.png"
        )
        generate_size_accuracy_fps(
            desktop_wasm, desktop_webgpu, args.out_dir / "02_size_accuracy_fps.png"
        )
    else:
        print("[SKIP] Brak plików desktop_wasm.{json,csv} lub desktop_webgpu.{json,csv}.")

    mobile_wasm = load_benchmark_results("mobile_wasm")
    if desktop_wasm and mobile_wasm:
        generate_desktop_vs_mobile(
            desktop_wasm, mobile_wasm, args.out_dir / "03_desktop_vs_mobile.png"
        )
    else:
        print("[SKIP] Brak pliku mobile_wasm.{json,csv} — pominięto 03_desktop_vs_mobile.png.")

    live_samples = load_live_session()
    if live_samples:
        generate_live_session_timeline(
            live_samples, args.out_dir / "04_live_session_timeline.png"
        )
    else:
        print("[SKIP] Brak pliku live_session.{json,csv} — pominięto 04_live_session_timeline.png.")


if __name__ == "__main__":
    main()
