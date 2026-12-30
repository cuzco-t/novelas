"""Stage 0: Environment & hardware diagnostics with automatic profile selection."""

from __future__ import annotations

import platform
import shutil
import sys
from pathlib import Path
from typing import Any

from ai_novel_studio.persistence import atomic_write_json
from ai_novel_studio.schemas import EnvironmentDiagnostics, ResourceProfile

# Minimum free disk space recommended before downloading heavy diffusion weights
MIN_DISK_GB_LOW_VRAM = 25.0
MIN_DISK_GB_STANDARD = 45.0

PROFILE_MODEL_MAP: dict[ResourceProfile, dict[str, str]] = {
    ResourceProfile.LOW_VRAM: {
        "llm": "Qwen/Qwen3-4B",
        "image": "stabilityai/stable-diffusion-xl-base-1.0",
        "image_edit": "h94/IP-Adapter",
        "video": "Lightricks/LTX-Video",
        "voice_design": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        "voice_synth": "ResembleAI/Chatterbox-Multilingual-es-mx-latam",
        "lip_sync": "TMElyralab/MuseTalk",
        "whisper": "SYSTRAN/faster-whisper",
    },
    ResourceProfile.STANDARD: {
        "llm": "Qwen/Qwen3-4B",
        "image": "Qwen/Qwen-Image",
        "image_edit": "Qwen/Qwen-Image-Edit",
        "video": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        "voice_design": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        "voice_synth": "ResembleAI/Chatterbox-Multilingual-es-mx-latam",
        "lip_sync": "TMElyralab/MuseTalk",
        "whisper": "SYSTRAN/faster-whisper",
    },
    ResourceProfile.HIGH_QUALITY: {
        "llm": "Qwen/Qwen3-4B",
        "image": "Qwen/Qwen-Image",
        "image_edit": "Qwen/Qwen-Image-Edit",
        "video": "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        "voice_design": "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        "voice_synth": "ResembleAI/Chatterbox-Multilingual-es-mx-latam",
        "lip_sync": "Wan-AI/Wan2.2-S2V-14B",
        "whisper": "SYSTRAN/faster-whisper",
    },
}


def _detect_ram_gb() -> tuple[float, float]:
    """Return (total_ram_gb, available_ram_gb) without requiring extra dependencies."""
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        return round(vm.total / (1024**3), 2), round(vm.available / (1024**3), 2)
    except ImportError:
        pass

    # Linux / Google Colab fallback via /proc/meminfo
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        vals: dict[str, int] = {}
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            parts = line.split(":")
            if len(parts) == 2:
                vals[parts[0].strip()] = int(parts[1].strip().split()[0])
        total = vals.get("MemTotal", 0) / (1024**2)
        avail = vals.get("MemAvailable", vals.get("MemFree", 0)) / (1024**2)
        return round(total, 2), round(avail, 2)
    return 0.0, 0.0


def select_profile_from_hardware(
    cuda_available: bool,
    vram_total_gb: float,
    bf16_supported: bool,
    requested_profile: ResourceProfile = ResourceProfile.AUTO,
) -> tuple[ResourceProfile, list[str]]:
    """Choose execution profile conservatively without assuming T4 supports BF16."""
    warnings: list[str] = []

    if not cuda_available:
        warnings.append(
            "No CUDA GPU detected. Heavy generative stages require a Google Colab GPU runtime; "
            "only dry-run / local validation or CPU utilities can execute here."
        )
        return ResourceProfile.LOW_VRAM, warnings

    if vram_total_gb >= 38.0 and bf16_supported:
        auto_profile = ResourceProfile.HIGH_QUALITY
    elif vram_total_gb >= 22.0 and bf16_supported:
        auto_profile = ResourceProfile.STANDARD
    else:
        auto_profile = ResourceProfile.LOW_VRAM
        if not bf16_supported:
            warnings.append(
                "GPU does not support native BF16 (e.g., NVIDIA T4 Turing SM 7.5). "
                "Using FP16 + low_vram profile with CPU offloading and T4-compatible models."
            )
        elif vram_total_gb < 22.0:
            warnings.append(
                f"Detected {vram_total_gb:.1f} GB VRAM (<22 GB). Selecting low_vram profile "
                "to avoid OOM with Qwen-Image 20B / Wan 2.2 TI2V 5B."
            )

    if requested_profile == ResourceProfile.AUTO:
        return auto_profile, warnings

    # Guard against user requesting a profile heavier than hardware can sustain
    rank = {
        ResourceProfile.LOW_VRAM: 0,
        ResourceProfile.STANDARD: 1,
        ResourceProfile.HIGH_QUALITY: 2,
    }
    if rank[requested_profile] > rank[auto_profile]:
        warnings.append(
            f"Requested profile '{requested_profile.value}' exceeds detected hardware capability "
            f"(recommended: '{auto_profile.value}'). Downgrading automatically to prevent OOM/download waste."
        )
        return auto_profile, warnings

    return requested_profile, warnings


def run_diagnostics(
    storage_dir: Path,
    requested_profile: ResourceProfile = ResourceProfile.AUTO,
    report_path: Path | None = None,
) -> EnvironmentDiagnostics:
    """Inspect Python, PyTorch, CUDA, VRAM, RAM, disk, precision, and FFmpeg."""
    storage_dir.mkdir(parents=True, exist_ok=True)
    disk_usage = shutil.disk_usage(storage_dir)
    disk_free_gb = round(disk_usage.free / (1024**3), 2)
    ram_total_gb, ram_available_gb = _detect_ram_gb()

    torch_version: str | None = None
    cuda_available = False
    cuda_version: str | None = None
    gpu_name: str | None = None
    compute_cap: str | None = None
    vram_total_gb = 0.0
    vram_free_gb = 0.0
    bf16_supported = False
    fp16_supported = False
    flash_attn_supported = False

    try:
        import torch  # type: ignore

        torch_version = str(torch.__version__)
        cuda_available = bool(torch.cuda.is_available())
        cuda_version = getattr(torch.version, "cuda", None)
        if cuda_available:
            props: Any = torch.cuda.get_device_properties(0)
            gpu_name = str(props.name)
            major, minor = int(props.major), int(props.minor)
            compute_cap = f"{major}.{minor}"
            vram_total_gb = round(props.total_memory / (1024**3), 2)
            try:
                free_bytes, _ = torch.cuda.mem_get_info(0)
                vram_free_gb = round(free_bytes / (1024**3), 2)
            except Exception:
                vram_free_gb = vram_total_gb
            # Strict check: Turing (SM 7.5, e.g. T4) does NOT have native BF16 tensor cores
            bf16_supported = bool(major >= 8 and torch.cuda.is_bf16_supported())
            fp16_supported = bool(major >= 7)
            flash_attn_supported = bool(major >= 8)
    except ImportError:
        pass

    profile, warnings = select_profile_from_hardware(
        cuda_available=cuda_available,
        vram_total_gb=vram_total_gb,
        bf16_supported=bf16_supported,
        requested_profile=requested_profile,
    )

    ffmpeg_ok = shutil.which("ffmpeg") is not None
    ffprobe_ok = shutil.which("ffprobe") is not None
    if not ffmpeg_ok:
        warnings.append("ffmpeg binary not found in PATH. Stage 11 postproduction requires FFmpeg.")
    if not ffprobe_ok:
        warnings.append("ffprobe binary not found in PATH. Media probing will fall back where possible.")

    min_disk = MIN_DISK_GB_STANDARD if profile != ResourceProfile.LOW_VRAM else MIN_DISK_GB_LOW_VRAM
    if disk_free_gb < min_disk:
        warnings.append(
            f"Low free disk space ({disk_free_gb:.1f} GB < {min_disk:.0f} GB recommended for model weights & temp files)."
        )

    can_run_gpu = bool(cuda_available and vram_total_gb >= 12.0 and disk_free_gb >= 15.0)
    if cuda_available and vram_total_gb < 12.0:
        warnings.append(
            f"GPU VRAM ({vram_total_gb:.1f} GB) is below the 12 GB floor for video diffusion; skipping heavy model downloads."
        )

    diag = EnvironmentDiagnostics(
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        platform=platform.platform(),
        torch_version=torch_version,
        cuda_available=cuda_available,
        cuda_version=cuda_version,
        gpu_name=gpu_name,
        gpu_compute_capability=compute_cap,
        vram_total_gb=vram_total_gb,
        vram_free_gb=vram_free_gb,
        ram_total_gb=ram_total_gb,
        ram_available_gb=ram_available_gb,
        disk_free_gb=disk_free_gb,
        bf16_supported=bf16_supported,
        fp16_supported=fp16_supported,
        flash_attn_supported=flash_attn_supported,
        ffmpeg_available=ffmpeg_ok,
        ffprobe_available=ffprobe_ok,
        recommended_profile=profile,
        selected_models=dict(PROFILE_MODEL_MAP[profile]),
        warnings=warnings,
        can_run_gpu_pipeline=can_run_gpu,
    )

    if report_path is not None:
        atomic_write_json(report_path, diag)

    return diag
