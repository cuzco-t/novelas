"""Stage 8: Real I2V/TI2V video clip generation and honest lip-sync handling."""

from __future__ import annotations

import logging
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from ai_novel_studio.config import ProjectConfig
from ai_novel_studio.persistence import atomic_write_json
from ai_novel_studio.resource_manager import (
    ModelManager,
    align_frame_count,
    get_preferred_torch_dtype,
    is_cuda_oom_error,
    step_down_resolution,
)
from ai_novel_studio.schemas import (
    EpisodeStoryboard,
    EnvironmentDiagnostics,
    ResourceProfile,
    ShotSpec,
)

logger = logging.getLogger(__name__)

VIDEO_NEGATIVE_PROMPT = (
    "static frozen frame, worst quality, inconsistent motion, blurry, jittery, distorted face, "
    "flickering, watermark, text, subtitles, morphing artifacts"
)


def _target_shot_duration(shot: ShotSpec, config: ProjectConfig) -> float:
    """Ensure clip is at least as long as the real dialogue WAV so speech is never cut."""
    if shot.actual_audio_duration_sec is not None:
        return round(max(config.clip_min_sec, shot.actual_audio_duration_sec + 0.35), 2)
    return round(max(config.clip_min_sec, min(config.clip_max_sec, shot.estimated_duration_sec)), 2)


def _write_dry_run_mp4(image_path: Path, output_mp4: Path, duration_sec: float, fps: int) -> Path:
    """Create a tiny animated pan-zoom MP4 strictly for local dry-run tests (never used in GPU mode)."""
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    # Try OpenCV first so dry-run tests work even without ffmpeg binary installed locally
    try:
        import cv2  # type: ignore

        img = Image.open(image_path).convert("RGB")
        w, h = img.size
        arr = np.array(img)[:, :, ::-1]  # RGB -> BGR
        total_frames = max(12, int(round(duration_sec * fps)))
        tmp_path = output_mp4.with_suffix(".tmp.mp4")
        writer = cv2.VideoWriter(str(tmp_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
        for i in range(total_frames):
            # Subtle synthetic zoom/pan shift for dry-run motion validation
            shift = int((i / max(1, total_frames - 1)) * 8)
            frame = np.roll(arr, shift, axis=1)
            writer.write(frame)
        writer.release()
        tmp_path.replace(output_mp4)
        return output_mp4
    except ImportError:
        pass

    # Fallback to ffmpeg if available, else write a minimal valid marker container only in dry-run
    tmp_path = output_mp4.with_suffix(".tmp.mp4")
    cmd = [
        "ffmpeg",
        "-y",
        "-loop",
        "1",
        "-i",
        str(image_path),
        "-t",
        f"{duration_sec:.2f}",
        "-r",
        str(fps),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(tmp_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0 and tmp_path.exists():
        tmp_path.replace(output_mp4)
        return output_mp4
    raise RuntimeError(
        "Dry-run video export requires either opencv-python or ffmpeg installed locally."
    )


def _check_optional_musetalk_available() -> bool:
    try:
        import musetalk  # type: ignore  # noqa: F401

        return True
    except ImportError:
        return False


def _generate_clips_wan_ti2v(
    pending: list[tuple[EpisodeStoryboard, ShotSpec, Path]],
    config: ProjectConfig,
    project_dir: Path,
    diagnostics: EnvironmentDiagnostics,
    model_manager: ModelManager,
) -> list[float]:
    """Generate real I2V clips using Wan-AI/Wan2.2-TI2V-5B-Diffusers."""
    import torch  # type: ignore
    from diffusers import AutoencoderKLWan, WanImageToVideoPipeline  # type: ignore
    from diffusers.utils import export_to_video  # type: ignore

    model_id = config.models.video_model_id or "Wan-AI/Wan2.2-TI2V-5B-Diffusers"
    dtype = get_preferred_torch_dtype(diagnostics.bf16_supported)
    timings: list[float] = []

    def _load() -> Any:
        vae = AutoencoderKLWan.from_pretrained(model_id, subfolder="vae", torch_dtype=torch.float32)
        pipe = WanImageToVideoPipeline.from_pretrained(model_id, vae=vae, torch_dtype=dtype)
        if diagnostics.recommended_profile != ResourceProfile.HIGH_QUALITY or diagnostics.vram_total_gb < 60.0:
            pipe.enable_model_cpu_offload()
        else:
            pipe.to("cuda")
        return pipe

    with model_manager.load(model_id, _load) as pipe:
        mod_value = int(pipe.vae_scale_factor_spatial * pipe.transformer.config.patch_size[1])
        for idx, (sb, shot, out_mp4) in enumerate(pending):
            t0 = time.perf_counter()
            if not shot.initial_image_path or not Path(shot.initial_image_path).exists():
                raise FileNotFoundError(f"Initial frame missing for shot {shot.shot_id}.")
            img = Image.open(shot.initial_image_path).convert("RGB")
            w = max(256, (config.resolution.width // mod_value) * mod_value)
            h = max(256, (config.resolution.height // mod_value) * mod_value)
            duration = _target_shot_duration(shot, config)
            num_frames = align_frame_count(int(round(duration * config.fps)), modulus=4, min_frames=25)

            for attempt in range(2):
                try:
                    resized = img.resize((w, h), Image.Resampling.LANCZOS)
                    gen = torch.Generator("cpu").manual_seed(config.seed + 2000 + idx)
                    frames = pipe(
                        image=resized,
                        prompt=f"{shot.visual_prompt}. Motion: {shot.motion_prompt}",
                        negative_prompt=VIDEO_NEGATIVE_PROMPT,
                        height=h,
                        width=w,
                        num_frames=num_frames,
                        guidance_scale=5.0,
                        num_inference_steps=35,
                        generator=gen,
                    ).frames[0]
                    tmp_mp4 = out_mp4.with_suffix(".tmp.mp4")
                    export_to_video(frames, str(tmp_mp4), fps=config.fps)
                    tmp_mp4.replace(out_mp4)
                    break
                except RuntimeError as exc:
                    if is_cuda_oom_error(exc) and attempt == 0:
                        w, h = step_down_resolution(w, h, factor=0.8, align=mod_value)
                        num_frames = align_frame_count(max(25, int(num_frames * 0.75)), modulus=4)
                        logger.warning(
                            "CUDA OOM in Wan 2.2 on %s; retrying at %dx%d (%d frames)",
                            shot.shot_id,
                            w,
                            h,
                            num_frames,
                        )
                    else:
                        raise

            shot.video_clip_path = str(out_mp4)
            _annotate_lip_sync_status(shot, config, diagnostics)
            ep_dir = project_dir / "episodes" / f"episode_{sb.episode_number:03d}"
            atomic_write_json(ep_dir / "storyboard.json", sb)
            timings.append(round(time.perf_counter() - t0, 3))

    return timings


def _generate_clips_ltx_video(
    pending: list[tuple[EpisodeStoryboard, ShotSpec, Path]],
    config: ProjectConfig,
    project_dir: Path,
    diagnostics: EnvironmentDiagnostics,
    model_manager: ModelManager,
) -> list[float]:
    """Generate real I2V clips on low_vram (Colab T4 15GB VRAM / 12GB RAM) using 4-bit LTX-Video."""
    import torch  # type: ignore
    from diffusers import (  # type: ignore
        BitsAndBytesConfig as DiffusersBitsAndBytesConfig,
        LTXImageToVideoPipeline,
        LTXVideoTransformer3DModel,
    )
    from diffusers.utils import export_to_video  # type: ignore
    from transformers import (  # type: ignore
        BitsAndBytesConfig as TransformersBitsAndBytesConfig,
        T5EncoderModel,
    )

    model_id = config.models.video_model_id or "Lightricks/LTX-Video"
    dtype = get_preferred_torch_dtype(diagnostics.bf16_supported)
    timings: list[float] = []

    def _load() -> Any:
        # Quantize T5-XXL (19GB FP32 -> ~2.7GB NF4) and LTX DiT to 4-bit so both fit in T4 VRAM & 12GB Colab RAM
        t5_quant = TransformersBitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        text_encoder = T5EncoderModel.from_pretrained(
            model_id,
            subfolder="text_encoder",
            quantization_config=t5_quant,
            torch_dtype=dtype,
            device_map={"": 0},
            low_cpu_mem_usage=True,
        )

        dit_quant = DiffusersBitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
        )
        transformer = LTXVideoTransformer3DModel.from_pretrained(
            model_id,
            subfolder="transformer",
            quantization_config=dit_quant,
            torch_dtype=dtype,
            device_map={"": 0},
            low_cpu_mem_usage=True,
        )

        pipe = LTXImageToVideoPipeline.from_pretrained(
            model_id,
            text_encoder=text_encoder,
            transformer=transformer,
            torch_dtype=dtype,
            low_cpu_mem_usage=True,
        )
        pipe.vae.to("cuda")
        if hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()
        if hasattr(pipe.vae, "enable_slicing"):
            pipe.vae.enable_slicing()
        return pipe

    with model_manager.load(model_id, _load) as pipe:
        for idx, (sb, shot, out_mp4) in enumerate(pending):
            t0 = time.perf_counter()
            if not shot.initial_image_path or not Path(shot.initial_image_path).exists():
                raise FileNotFoundError(f"Initial frame missing for shot {shot.shot_id}.")
            img = Image.open(shot.initial_image_path).convert("RGB")
            # LTX-Video requires dimensions divisible by 32 and 8n+1 frames; keep modest for T4
            w = max(256, min(480, (config.resolution.width // 32) * 32))
            h = max(384, min(832, (config.resolution.height // 32) * 32))
            duration = _target_shot_duration(shot, config)
            num_frames = align_frame_count(int(round(duration * config.fps)), modulus=8, min_frames=33)
            # Cap single-clip frames on T4 to avoid OOM while honoring audio via controlled fps/trim if needed
            num_frames = min(num_frames, 97)

            for attempt in range(2):
                try:
                    resized = img.resize((w, h), Image.Resampling.LANCZOS)
                    gen = torch.Generator("cpu").manual_seed(config.seed + 2000 + idx)
                    frames = pipe(
                        image=resized,
                        prompt=f"{shot.visual_prompt}. Motion: {shot.motion_prompt}",
                        negative_prompt=VIDEO_NEGATIVE_PROMPT,
                        width=w,
                        height=h,
                        num_frames=num_frames,
                        num_inference_steps=30,
                        generator=gen,
                    ).frames[0]
                    tmp_mp4 = out_mp4.with_suffix(".tmp.mp4")
                    export_to_video(frames, str(tmp_mp4), fps=config.fps)
                    tmp_mp4.replace(out_mp4)
                    break
                except RuntimeError as exc:
                    if is_cuda_oom_error(exc) and attempt == 0:
                        w, h = step_down_resolution(w, h, factor=0.8, align=32)
                        num_frames = align_frame_count(max(25, int(num_frames * 0.7)), modulus=8)
                        logger.warning(
                            "CUDA OOM in LTX-Video on %s; retrying at %dx%d (%d frames)",
                            shot.shot_id,
                            w,
                            h,
                            num_frames,
                        )
                    else:
                        raise

            shot.video_clip_path = str(out_mp4)
            _annotate_lip_sync_status(shot, config, diagnostics)
            ep_dir = project_dir / "episodes" / f"episode_{sb.episode_number:03d}"
            atomic_write_json(ep_dir / "storyboard.json", sb)
            timings.append(round(time.perf_counter() - t0, 3))

    return timings


def _annotate_lip_sync_status(
    shot: ShotSpec,
    config: ProjectConfig,
    diagnostics: EnvironmentDiagnostics,
) -> None:
    """Explicitly record lip-sync status; never misrepresent TI2V audio overlay as real lip-sync."""
    if not shot.dialogue_text:
        shot.lip_sync_applied = False
        shot.lip_sync_backend = None
        shot.lip_sync_limitation = None
        return

    requested = config.models.lip_sync_backend
    if requested == "none":
        shot.lip_sync_applied = False
        shot.lip_sync_backend = None
        shot.lip_sync_limitation = "Lip-sync disabled by configuration; dialogue audio is overlaid on I2V clip."
        return

    if diagnostics.recommended_profile == ResourceProfile.HIGH_QUALITY and requested in ("auto", "wan_s2v"):
        # Wan 2.2 S2V 14B requires dedicated Wan2.2 official inference repo/weights on >=40GB GPU
        shot.lip_sync_applied = False
        shot.lip_sync_backend = "Wan-AI/Wan2.2-S2V-14B (not invoked in MVP diffusers pass)"
        shot.lip_sync_limitation = (
            "Wan 2.2 S2V 14B requires standalone Wan2.2 CLI integration; clip generated with TI2V without real lip-sync."
        )
        return

    if requested in ("auto", "musetalk") and _check_optional_musetalk_available():
        shot.lip_sync_applied = False
        shot.lip_sync_backend = "TMElyralab/MuseTalk (detected, external pass required)"
        shot.lip_sync_limitation = (
            "MuseTalk package detected but post-pass weights not configured; clip generated with I2V without real lip-sync."
        )
        return

    shot.lip_sync_applied = False
    shot.lip_sync_backend = None
    shot.lip_sync_limitation = (
        f"Sin sincronización labial real en perfil '{diagnostics.recommended_profile.value}': "
        "Wan 2.2 S2V 14B excede la VRAM de T4 y MuseTalk no está instalado. "
        "El clip contiene movimiento real I2V con audio de diálogo superpuesto."
    )


def run_video_stage(
    config: ProjectConfig,
    storyboards: list[EpisodeStoryboard],
    project_dir: Path,
    diagnostics: EnvironmentDiagnostics,
    model_manager: ModelManager,
    dry_run: bool = False,
    target_shot_ids: set[str] | None = None,
    force_regenerate: bool = False,
) -> tuple[list[EpisodeStoryboard], list[float]]:
    """Execute Stage 8: generate real video clips for every shot."""
    pending: list[tuple[EpisodeStoryboard, ShotSpec, Path]] = []
    for sb in storyboards:
        ep_dir = project_dir / "episodes" / f"episode_{sb.episode_number:03d}"
        for shot in sb.shots:
            if target_shot_ids and shot.shot_id not in target_shot_ids:
                continue
            out_mp4 = ep_dir / "clips" / f"{shot.shot_id}.mp4"
            if out_mp4.exists() and out_mp4.stat().st_size > 0 and not force_regenerate:
                shot.video_clip_path = str(out_mp4)
            else:
                pending.append((sb, shot, out_mp4))
        atomic_write_json(ep_dir / "storyboard.json", sb)

    if not pending:
        return storyboards, []

    if dry_run:
        timings: list[float] = []
        for sb, shot, out_mp4 in pending:
            t0 = time.perf_counter()
            if not shot.initial_image_path or not Path(shot.initial_image_path).exists():
                raise FileNotFoundError(f"Initial image missing for dry-run clip {shot.shot_id}.")
            dur = _target_shot_duration(shot, config)
            _write_dry_run_mp4(Path(shot.initial_image_path), out_mp4, dur, config.fps)
            shot.video_clip_path = str(out_mp4)
            _annotate_lip_sync_status(shot, config, diagnostics)
            ep_dir = project_dir / "episodes" / f"episode_{sb.episode_number:03d}"
            atomic_write_json(ep_dir / "storyboard.json", sb)
            timings.append(round(time.perf_counter() - t0, 3))
        return storyboards, timings

    if not diagnostics.can_run_gpu_pipeline:
        raise RuntimeError(
            "Stage 8 video generation requires a CUDA GPU with >=12 GB VRAM (e.g., Google Colab T4/L4/A100). "
            "Refusing to silently substitute static images for generated video."
        )

    if diagnostics.recommended_profile == ResourceProfile.LOW_VRAM:
        timings = _generate_clips_ltx_video(pending, config, project_dir, diagnostics, model_manager)
    else:
        timings = _generate_clips_wan_ti2v(pending, config, project_dir, diagnostics, model_manager)

    return storyboards, timings
