"""Verify Python, PyTorch, CUDA, and GPU availability."""

from __future__ import annotations

import platform
import sys

import torch


def main() -> None:
    print(f"Python:         {platform.python_version()} ({sys.executable})")
    print(f"PyTorch:        {torch.__version__}")
    print(f"CUDA (PyTorch): {torch.version.cuda or 'N/A'}")
    print(f"CUDA available: {torch.cuda.is_available()}")

    if not torch.cuda.is_available():
        print("GPU:            Not detected")
        return

    device_count = torch.cuda.device_count()
    for idx in range(device_count):
        props = torch.cuda.get_device_properties(idx)
        vram_mib = props.total_memory / (1024**2)
        vram_gib = props.total_memory / (1024**3)
        print(f"GPU [{idx}]:        {props.name}")
        print(f"VRAM [{idx}]:       {vram_mib:.0f} MiB ({vram_gib:.2f} GiB)")


if __name__ == "__main__":
    main()
