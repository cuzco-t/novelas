"""Stage 7: Identity-conditioned initial frame generation for each storyboard shot."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from PIL import Image

from ai_novel_studio.config import ProjectConfig
from ai_novel_studio.persistence import atomic_write_json
from ai_novel_studio.resource_manager import (
    ModelManager,
    get_preferred_torch_dtype,
    is_cuda_oom_error,
    step_down_resolution,
)
from ai_novel_studio.schemas import (
    EpisodeStoryboard,
    EnvironmentDiagnostics,
    ProductionBible,
    ResourceProfile,
    ShotSpec,
)
from ai_novel_studio.stages.stage03_characters import (
    NEGATIVE_PROMPT,
    _render_dry_run_card,
    _save_image_atomic,
)

logger = logging.getLogger(__name__)


def _pick_primary_character_ref(shot: ShotSpec, bible: ProductionBible) -> Path | None:
    target_cid = shot.speaking_character_id or (shot.characters_present[0] if shot.characters_present else None)
    if not target_cid or target_cid not in bible.characters:
        return None
    refs = bible.characters[target_cid].visual_references
    for key in ("frontal", "three_quarter"):
        if key in refs and Path(refs[key]).exists():
            return Path(refs[key])
    return None


def run_scene_images_stage(
    config: ProjectConfig,
    bible: ProductionBible,
    storyboards: list[EpisodeStoryboard],
    project_dir: Path,
    diagnostics: EnvironmentDiagnostics,
    model_manager: ModelManager,
    dry_run: bool = False,
    target_shot_ids: set[str] | None = None,
    force_regenerate: bool = False,
) -> list[EpisodeStoryboard]:
    """Execute Stage 7: generate initial keyframe PNG per shot, reusing approved images."""
    pending: list[tuple[EpisodeStoryboard, ShotSpec, Path]] = []
    for sb in storyboards:
        ep_dir = project_dir / "episodes" / f"episode_{sb.episode_number:03d}"
        for shot in sb.shots:
            if target_shot_ids and shot.shot_id not in target_shot_ids:
                continue
            out_path = ep_dir / "images" / f"{shot.shot_id}.png"
            if out_path.exists() and not force_regenerate:
                shot.initial_image_path = str(out_path)
            else:
                pending.append((sb, shot, out_path))
        atomic_write_json(ep_dir / "storyboard.json", sb)

    if not pending:
        return storyboards

    if dry_run:
        for idx, (sb, shot, out_path) in enumerate(pending):
            _render_dry_run_card(
                out_path,
                config.resolution.width,
                config.resolution.height,
                f"SHOT {shot.shot_id} ({shot.shot_type})",
                shot.dialogue_text or shot.physical_action,
                seed=config.seed + 1000 + idx,
            )
            shot.initial_image_path = str(out_path)
            ep_dir = project_dir / "episodes" / f"episode_{sb.episode_number:03d}"
            atomic_write_json(ep_dir / "storyboard.json", sb)
        return storyboards

    import torch  # type: ignore

    dtype = get_preferred_torch_dtype(diagnostics.bf16_supported)
    use_sdxl = diagnostics.recommended_profile == ResourceProfile.LOW_VRAM
    width = (config.resolution.width // 8) * 8
    height = (config.resolution.height // 8) * 8

    if use_sdxl:
        from diffusers import AutoPipelineForText2Image  # type: ignore
        from transformers import CLIPVisionModelWithProjection  # type: ignore

        base_id = config.models.image_model_id or "stabilityai/stable-diffusion-xl-base-1.0"

        def _load_sdxl_ip() -> Any:
            image_encoder = CLIPVisionModelWithProjection.from_pretrained(
                "h94/IP-Adapter",
                subfolder="models/image_encoder",
                torch_dtype=dtype,
                low_cpu_mem_usage=True,
            )
            pipe = AutoPipelineForText2Image.from_pretrained(
                base_id,
                image_encoder=image_encoder,
                torch_dtype=dtype,
                variant="fp16",
                use_safetensors=True,
                low_cpu_mem_usage=True,
            ).to("cuda")
            pipe.load_ip_adapter(
                "h94/IP-Adapter",
                subfolder="sdxl_models",
                weight_name="ip-adapter-plus-face_sdxl_vit-h.safetensors",
            )
            if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
                pipe.vae.enable_slicing()
            if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling()
            return pipe

        with model_manager.load(f"{base_id}+IP-Adapter-Face", _load_sdxl_ip) as pipe:
            for idx, (sb, shot, out_path) in enumerate(pending):
                char_ref_path = _pick_primary_character_ref(shot, bible)
                w, h = width, height
                for attempt in range(2):
                    try:
                        gen = torch.Generator("cpu").manual_seed(config.seed + 1000 + idx)
                        call_kwargs: dict[str, Any] = {
                            "prompt": shot.visual_prompt,
                            "negative_prompt": NEGATIVE_PROMPT,
                            "width": w,
                            "height": h,
                            "num_inference_steps": 28,
                            "guidance_scale": 6.5,
                            "generator": gen,
                        }
                        if char_ref_path is not None:
                            pipe.set_ip_adapter_scale(0.72)
                            call_kwargs["ip_adapter_image"] = Image.open(char_ref_path).convert("RGB")
                        else:
                            pipe.set_ip_adapter_scale(0.0)
                            call_kwargs["ip_adapter_image"] = Image.new("RGB", (224, 224), (128, 128, 128))
                        img = pipe(**call_kwargs).images[0]
                        _save_image_atomic(img, out_path)
                        shot.initial_image_path = str(out_path)
                        break
                    except RuntimeError as exc:
                        if is_cuda_oom_error(exc) and attempt == 0:
                            w, h = step_down_resolution(w, h, factor=0.8, align=8)
                            logger.warning("CUDA OOM on %s; retrying at %dx%d", shot.shot_id, w, h)
                        else:
                            raise
                ep_dir = project_dir / "episodes" / f"episode_{sb.episode_number:03d}"
                atomic_write_json(ep_dir / "storyboard.json", sb)
    else:
        from diffusers import QwenImageEditPipeline  # type: ignore

        edit_id = config.models.image_edit_model_id or "Qwen/Qwen-Image-Edit"

        def _load_qwen_edit() -> Any:
            pipe = QwenImageEditPipeline.from_pretrained(edit_id, torch_dtype=dtype)
            pipe.enable_model_cpu_offload()
            return pipe

        with model_manager.load(edit_id, _load_qwen_edit) as pipe:
            for idx, (sb, shot, out_path) in enumerate(pending):
                char_ref_path = _pick_primary_character_ref(shot, bible)
                env = bible.environments.get(shot.environment_id)
                env_ref = next(iter(env.reference_images.values()), None) if env else None
                cond_path = char_ref_path or (Path(env_ref) if env_ref and Path(env_ref).exists() else None)
                if cond_path is None:
                    raise FileNotFoundError(f"No reference image available to condition shot {shot.shot_id}.")
                cond_img = Image.open(cond_path).convert("RGB")
                gen = torch.Generator("cpu").manual_seed(config.seed + 1000 + idx)
                img = pipe(
                    image=cond_img,
                    prompt=shot.visual_prompt,
                    num_inference_steps=30,
                    generator=gen,
                ).images[0]
                _save_image_atomic(img, out_path)
                shot.initial_image_path = str(out_path)
                ep_dir = project_dir / "episodes" / f"episode_{sb.episode_number:03d}"
                atomic_write_json(ep_dir / "storyboard.json", sb)

    return storyboards
