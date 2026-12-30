"""GPU/VRAM resource manager: on-demand loading, unloading, peak VRAM tracking, OOM handling."""

from __future__ import annotations

import gc
import logging
from contextlib import contextmanager
from typing import Any, Callable, Iterator

logger = logging.getLogger(__name__)


def _import_torch() -> Any | None:
    try:
        import torch  # type: ignore

        return torch
    except ImportError:
        return None


def get_preferred_torch_dtype(bf16_supported: bool) -> Any:
    """Return torch.bfloat16 when natively supported, else torch.float16 on CUDA or float32 on CPU."""
    torch = _import_torch()
    if torch is None:
        return None
    if not torch.cuda.is_available():
        return torch.float32
    return torch.bfloat16 if bf16_supported else torch.float16


def clear_gpu_memory() -> None:
    """Force garbage collection and empty PyTorch CUDA cache."""
    gc.collect()
    torch = _import_torch()
    if torch is not None and torch.cuda.is_available():
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        torch.cuda.empty_cache()
        if hasattr(torch.cuda, "ipc_collect"):
            torch.cuda.ipc_collect()


def reset_peak_vram() -> None:
    torch = _import_torch()
    if torch is not None and torch.cuda.is_available():
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass


def get_peak_vram_gb() -> float:
    torch = _import_torch()
    if torch is not None and torch.cuda.is_available():
        try:
            peak_bytes = torch.cuda.max_memory_allocated()
            return round(peak_bytes / (1024**3), 3)
        except Exception:
            return 0.0
    return 0.0


def is_cuda_oom_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda error: out of memory" in msg


def step_down_resolution(width: int, height: int, factor: float = 0.8, align: int = 32) -> tuple[int, int]:
    """Reduce resolution cleanly while preserving alignment for diffusion VAEs."""
    new_w = max(256, int(width * factor) // align * align)
    new_h = max(256, int(height * factor) // align * align)
    return new_w, new_h


def align_frame_count(target_frames: int, modulus: int = 4, min_frames: int = 17) -> int:
    """Align frame count to (k * modulus + 1) as required by Wan 2.2 (4n+1) and LTX-Video (8n+1)."""
    clamped = max(min_frames, target_frames)
    k = max(1, round((clamped - 1) / modulus))
    return k * modulus + 1


class ModelManager:
    """Ensures only one heavy generative model occupies VRAM at any time."""

    def __init__(self, bf16_supported: bool = False) -> None:
        self.bf16_supported = bf16_supported
        self._active_name: str | None = None
        self._active_model: Any = None
        self.max_observed_vram_gb: float = 0.0

    def unload(self) -> float:
        """Unload current model, clear CUDA cache, and record peak VRAM."""
        peak = get_peak_vram_gb()
        self.max_observed_vram_gb = max(self.max_observed_vram_gb, peak)
        if self._active_model is not None:
            logger.info("Unloading model '%s' (peak VRAM: %.2f GB)", self._active_name, peak)
            try:
                if hasattr(self._active_model, "to"):
                    self._active_model.to("cpu")
            except Exception:
                pass
            self._active_model = None
            self._active_name = None
        clear_gpu_memory()
        return peak

    @contextmanager
    def load(self, name: str, loader_fn: Callable[[], Any]) -> Iterator[Any]:
        """Context manager that guarantees sequential GPU model occupancy."""
        if self._active_name is not None:
            self.unload()
        reset_peak_vram()
        logger.info("Loading model '%s' on demand...", name)
        try:
            model = loader_fn()
            self._active_name = name
            self._active_model = model
            yield model
        finally:
            self.unload()
