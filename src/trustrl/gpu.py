"""Refuse to start GPU work on a machine without a GPU.

A Colab runtime can come up without a GPU when the free quota is used, even when the
runtime type still says T4. Training then runs on the CPU at a crawl, and FP16 code fails
late with a confusing error. Every command that loads the model calls require_gpu first,
so the run stops at once with a message that says what to do.
"""

from __future__ import annotations

HOW_TO_FIX = (
    "Runtime -> Change runtime type -> T4 GPU, then run `!nvidia-smi` and check that it "
    "prints a GPU before starting again. If Colab says the GPU usage limit is reached, "
    "wait for the quota to come back."
)


def require_gpu() -> str:
    """Return the GPU name, or stop with a clear message when no CUDA device is visible."""
    try:
        import torch
    except ImportError as e:
        raise SystemExit(f"No GPU: torch is not installed. {HOW_TO_FIX}") from e
    if not torch.cuda.is_available():
        build = getattr(torch, "__version__", "unknown")
        raise SystemExit(f"No GPU: CUDA is not available (torch {build}). {HOW_TO_FIX}")
    return torch.cuda.get_device_name(0)
