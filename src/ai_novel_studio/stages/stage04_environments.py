"""Stage 4: Recurrent environment reference generation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from ai_novel_studio.config import ProjectConfig
from ai_novel_studio.resource_manager import ModelManager, get_preferred_torch_dtype
from ai_novel_studio.schemas import BibleEnvironment, EnvironmentDiagnostics, ProductionBible, ResourceProfile
from ai_novel_studio.stages.stage02_bible import save_production_bible
from ai_novel_studio.stages.stage03_characters import _render_dry_run_card, _save_image_atomic

logger = logging.getLogger(__name__)

ENV_NEGATIVE_PROMPT = (
    "people, person, face, crowd, cartoon, anime, 3d render, text, watermark, logo, distorted architecture, blurry"
)


def _environment_prompt(env: BibleEnvironment, bible: ProductionBible, time_variant: str) -> str:
    elements = ", ".join(env.permanent_elements) if env.permanent_elements else "arquitectura contemporánea"
    return (
        f"Empty cinematic film location photograph, vertical 9:16 framing, no people. "
        f"Location: {env.name}. {env.description}. Spatial layout: {env.spatial_layout}. "
        f"Architectural style: {env.architectural_style}. Permanent elements: {elements}. "
        f"Time of day: {time_variant}. Lighting: {env.lighting}. "
        f"Style: {bible.art_style}, {bible.cultural_setting}, 35mm cinema lens, ultra realistic."
    )


def run_environment_design_stage(
    config: ProjectConfig,
    bible: ProductionBible,
    project_dir: Path,
    diagnostics: EnvironmentDiagnostics,
    model_manager: ModelManager,
    dry_run: bool = False,
) -> ProductionBible:
    """Execute Stage 4: generate & persist environment reference images."""
    pending_jobs: list[tuple[BibleEnvironment, str, Path]] = []
    for env in bible.environments.values():
        variants = env.time_variants or ["day"]
        for tv in variants:
            out_path = project_dir / "environments" / env.environment_id / f"{tv}.png"
            if out_path.exists():
                env.reference_images[tv] = str(out_path)
            else:
                pending_jobs.append((env, tv, out_path))

    if not pending_jobs:
        save_production_bible(bible, project_dir)
        return bible

    if dry_run:
        for idx, (env, tv, out_path) in enumerate(pending_jobs):
            _render_dry_run_card(
                out_path,
                config.resolution.width,
                config.resolution.height,
                f"ENV: {env.name} ({tv})",
                env.lighting,
                seed=config.seed + 500 + idx,
            )
            env.reference_images[tv] = str(out_path)
        save_production_bible(bible, project_dir)
        return bible

    import torch  # type: ignore

    dtype = get_preferred_torch_dtype(diagnostics.bf16_supported)
    use_sdxl = diagnostics.recommended_profile == ResourceProfile.LOW_VRAM
    model_id = (
        config.models.image_model_id
        or ("stabilityai/stable-diffusion-xl-base-1.0" if use_sdxl else "Qwen/Qwen-Image")
    )
    width = (config.resolution.width // 8) * 8
    height = (config.resolution.height // 8) * 8

    def _load() -> Any:
        if use_sdxl:
            from diffusers import AutoPipelineForText2Image  # type: ignore

            pipe = AutoPipelineForText2Image.from_pretrained(
                model_id,
                torch_dtype=dtype,
                variant="fp16",
                use_safetensors=True,
                low_cpu_mem_usage=True,
            ).to("cuda")
        else:
            from diffusers import QwenImagePipeline  # type: ignore

            pipe = QwenImagePipeline.from_pretrained(model_id, torch_dtype=dtype, low_cpu_mem_usage=True)
            pipe.enable_model_cpu_offload()
        if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
            pipe.vae.enable_slicing()
        if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()
        return pipe

    with model_manager.load(model_id, _load) as pipe:
        for idx, (env, tv, out_path) in enumerate(pending_jobs):
            prompt = _environment_prompt(env, bible, tv)
            gen = torch.Generator("cpu").manual_seed(config.seed + 500 + idx)
            img = pipe(
                prompt=prompt,
                negative_prompt=ENV_NEGATIVE_PROMPT,
                width=width,
                height=height,
                num_inference_steps=28,
                generator=gen,
            ).images[0]
            _save_image_atomic(img, out_path)
            env.reference_images[tv] = str(out_path)
            save_production_bible(bible, project_dir)

    return bible
