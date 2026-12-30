"""Stage 3: Identity-consistent character reference sheet generation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from ai_novel_studio.config import ProjectConfig
from ai_novel_studio.resource_manager import (
    ModelManager,
    clear_gpu_memory,
    get_preferred_torch_dtype,
    is_cuda_oom_error,
    step_down_resolution,
)
from ai_novel_studio.schemas import BibleCharacter, EnvironmentDiagnostics, ProductionBible, ResourceProfile
from ai_novel_studio.stages.stage02_bible import save_production_bible

logger = logging.getLogger(__name__)

NEGATIVE_PROMPT = (
    "cartoon, anime, 3d render, cgi, illustration, plastic skin, deformed face, extra fingers, "
    "blurry, low quality, watermark, text, logo, split screen, multiple people"
)

CHARACTER_VIEWS: list[tuple[str, str]] = [
    ("frontal", "front-facing studio portrait, looking directly at camera, neutral calm expression, head and shoulders"),
    ("three_quarter", "three-quarter angle portrait, natural soft studio lighting, consistent facial identity"),
    ("side_profile", "clean side profile portrait, soft rim lighting, consistent facial structure"),
    ("full_body", "full-body standing portrait showing complete wardrobe and posture, vertical 9:16 framing"),
    ("wardrobe", "medium shot highlighting detailed wardrobe and accessories, photorealistic lighting"),
]


def _save_image_atomic(img: Image.Image, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.png")
    img.save(tmp, format="PNG")
    tmp.replace(path)
    return path


def _render_dry_run_card(path: Path, width: int, height: int, title: str, subtitle: str, seed: int) -> Path:
    """Create a deterministic labeled PNG solely for local dry-run pipeline tests (never used in GPU mode)."""
    r = (seed * 53) % 120 + 60
    g = (seed * 97) % 120 + 60
    b = (seed * 131) % 120 + 70
    img = Image.new("RGB", (width, height), color=(r, g, b))
    draw = ImageDraw.Draw(img)
    draw.rectangle([(20, 20), (width - 20, height - 20)], outline=(240, 240, 240), width=3)
    draw.text((36, 40), f"[DRY-RUN] {title}", fill=(255, 255, 255))
    draw.text((36, 72), subtitle[:64], fill=(230, 230, 230))
    return _save_image_atomic(img, path)


def _character_base_prompt(char: BibleCharacter, bible: ProductionBible, view_desc: str) -> str:
    # Keep concise (~60 tokens) with framing & K-drama style first so CLIP (77-token limit) never truncates them
    return (
        f"Photorealistic K-drama film still, {view_desc}, {char.name}, "
        f"{char.physical_appearance}, {char.facial_features}, {char.hairstyle}, "
        f"wearing {char.wardrobe}, 35mm cinematic lighting, natural skin texture."
    )


def _generate_with_qwen_image(
    bible: ProductionBible,
    config: ProjectConfig,
    project_dir: Path,
    diagnostics: EnvironmentDiagnostics,
    model_manager: ModelManager,
    views_to_generate: list[tuple[str, str]],
) -> None:
    """Generate frontal anchor with Qwen-Image and conditioned views with Qwen-Image-Edit."""
    import torch  # type: ignore
    from diffusers import QwenImageEditPipeline, QwenImagePipeline  # type: ignore

    dtype = get_preferred_torch_dtype(diagnostics.bf16_supported)
    base_id = config.models.image_model_id or "Qwen/Qwen-Image"
    edit_id = config.models.image_edit_model_id or "Qwen/Qwen-Image-Edit"
    width, height = config.resolution.width, config.resolution.height

    # Pass 1: Frontal anchor portraits
    needed_frontals = [
        char
        for char in bible.characters.values()
        if not (project_dir / "characters" / char.character_id / "references" / "frontal.png").exists()
    ]
    if needed_frontals:
        def _load_base() -> Any:
            pipe = QwenImagePipeline.from_pretrained(base_id, torch_dtype=dtype)
            pipe.enable_model_cpu_offload()
            return pipe

        with model_manager.load(base_id, _load_base) as pipe:
            for idx, char in enumerate(needed_frontals):
                out_path = project_dir / "characters" / char.character_id / "references" / "frontal.png"
                prompt = _character_base_prompt(char, bible, CHARACTER_VIEWS[0][1])
                gen = torch.Generator("cpu").manual_seed(config.seed + idx * 101)
                img = pipe(
                    prompt=prompt,
                    negative_prompt=NEGATIVE_PROMPT,
                    width=width,
                    height=height,
                    num_inference_steps=30,
                    generator=gen,
                ).images[0]
                _save_image_atomic(img, out_path)
                char.visual_references["frontal"] = str(out_path)
                save_production_bible(bible, project_dir)
        del pipe
        clear_gpu_memory()

    # Pass 2: Reference-conditioned additional views via Qwen-Image-Edit
    secondary_views = [v for v in views_to_generate if v[0] != "frontal"]
    if not secondary_views:
        return

    def _load_edit() -> Any:
        pipe = QwenImageEditPipeline.from_pretrained(edit_id, torch_dtype=dtype)
        pipe.enable_model_cpu_offload()
        return pipe

    with model_manager.load(edit_id, _load_edit) as edit_pipe:
        for idx, char in enumerate(bible.characters.values()):
            frontal_path = Path(
                char.visual_references.get(
                    "frontal",
                    str(project_dir / "characters" / char.character_id / "references" / "frontal.png"),
                )
            )
            anchor_img = Image.open(frontal_path).convert("RGB")
            for v_idx, (view_name, view_desc) in enumerate(secondary_views):
                out_path = project_dir / "characters" / char.character_id / "references" / f"{view_name}.png"
                if out_path.exists():
                    char.visual_references[view_name] = str(out_path)
                    continue
                edit_prompt = (
                    f"Keep the exact same person's facial identity, hair, and features from the reference image. "
                    f"Re-frame into: {view_desc}. Wardrobe: {char.wardrobe}. {bible.art_style}."
                )
                gen = torch.Generator("cpu").manual_seed(config.seed + idx * 101 + v_idx + 1)
                img = edit_pipe(
                    image=anchor_img,
                    prompt=edit_prompt,
                    num_inference_steps=28,
                    generator=gen,
                ).images[0]
                _save_image_atomic(img, out_path)
                char.visual_references[view_name] = str(out_path)
                save_production_bible(bible, project_dir)


def _generate_with_sdxl_ip_adapter(
    bible: ProductionBible,
    config: ProjectConfig,
    project_dir: Path,
    diagnostics: EnvironmentDiagnostics,
    model_manager: ModelManager,
    views_to_generate: list[tuple[str, str]],
) -> None:
    """Low-VRAM T4 (FP16) character reference generation using SDXL + IP-Adapter Plus Face."""
    import torch  # type: ignore
    from diffusers import AutoPipelineForText2Image  # type: ignore
    from transformers import CLIPVisionModelWithProjection  # type: ignore

    dtype = get_preferred_torch_dtype(diagnostics.bf16_supported)
    base_id = config.models.image_model_id or "stabilityai/stable-diffusion-xl-base-1.0"
    width = (config.resolution.width // 8) * 8
    height = (config.resolution.height // 8) * 8

    # Pass 1: Frontal anchor portrait (text-to-image)
    needed_frontals = [
        char
        for char in bible.characters.values()
        if not (project_dir / "characters" / char.character_id / "references" / "frontal.png").exists()
    ]
    if needed_frontals:
        def _load_sdxl() -> Any:
            pipe = AutoPipelineForText2Image.from_pretrained(
                base_id,
                torch_dtype=dtype,
                variant="fp16",
                use_safetensors=True,
                low_cpu_mem_usage=True,
            ).to("cuda")
            if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
                pipe.vae.enable_slicing()
            if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
                pipe.vae.enable_tiling()
            return pipe

        with model_manager.load(base_id, _load_sdxl) as pipe:
            for idx, char in enumerate(needed_frontals):
                out_path = project_dir / "characters" / char.character_id / "references" / "frontal.png"
                prompt = _character_base_prompt(char, bible, CHARACTER_VIEWS[0][1])
                w, h = width, height
                for attempt in range(2):
                    try:
                        gen = torch.Generator("cpu").manual_seed(config.seed + idx * 101)
                        img = pipe(
                            prompt=prompt,
                            negative_prompt=NEGATIVE_PROMPT,
                            width=w,
                            height=h,
                            num_inference_steps=28,
                            guidance_scale=6.5,
                            generator=gen,
                        ).images[0]
                        _save_image_atomic(img, out_path)
                        char.visual_references["frontal"] = str(out_path)
                        save_production_bible(bible, project_dir)
                        break
                    except RuntimeError as exc:
                        if is_cuda_oom_error(exc) and attempt == 0:
                            w, h = step_down_resolution(w, h, factor=0.8, align=8)
                            logger.warning("CUDA OOM in SDXL frontal; stepping down to %dx%d", w, h)
                        else:
                            raise
        del pipe
        clear_gpu_memory()

    # Pass 2: Secondary views conditioned on frontal face via IP-Adapter Plus Face (ViT-H)
    secondary_views = [v for v in views_to_generate if v[0] != "frontal"]
    if not secondary_views:
        return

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
        pipe.set_ip_adapter_scale(0.75)
        if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_slicing"):
            pipe.vae.enable_slicing()
        if hasattr(pipe, "vae") and hasattr(pipe.vae, "enable_tiling"):
            pipe.vae.enable_tiling()
        return pipe

    with model_manager.load(f"{base_id}+IP-Adapter-Face", _load_sdxl_ip) as ip_pipe:
        for idx, char in enumerate(bible.characters.values()):
            frontal_path = Path(
                char.visual_references.get(
                    "frontal",
                    str(project_dir / "characters" / char.character_id / "references" / "frontal.png"),
                )
            )
            face_ref = Image.open(frontal_path).convert("RGB")
            for v_idx, (view_name, view_desc) in enumerate(secondary_views):
                out_path = project_dir / "characters" / char.character_id / "references" / f"{view_name}.png"
                if out_path.exists():
                    char.visual_references[view_name] = str(out_path)
                    continue
                prompt = _character_base_prompt(char, bible, view_desc)
                gen = torch.Generator("cpu").manual_seed(config.seed + idx * 101 + v_idx + 1)
                img = ip_pipe(
                    prompt=prompt,
                    negative_prompt=NEGATIVE_PROMPT,
                    ip_adapter_image=face_ref,
                    width=width,
                    height=height,
                    num_inference_steps=28,
                    guidance_scale=6.5,
                    generator=gen,
                ).images[0]
                _save_image_atomic(img, out_path)
                char.visual_references[view_name] = str(out_path)
                save_production_bible(bible, project_dir)


def run_character_design_stage(
    config: ProjectConfig,
    bible: ProductionBible,
    project_dir: Path,
    diagnostics: EnvironmentDiagnostics,
    model_manager: ModelManager,
    dry_run: bool = False,
) -> ProductionBible:
    """Execute Stage 3: generate & persist character visual references."""
    # In low_vram generate core 3 views to stay fast on Colab Free T4; full 5 views on standard/high_quality
    views = (
        CHARACTER_VIEWS[:3]
        if diagnostics.recommended_profile == ResourceProfile.LOW_VRAM
        else CHARACTER_VIEWS
    )

    if dry_run:
        for idx, char in enumerate(bible.characters.values()):
            for v_idx, (view_name, _) in enumerate(views):
                out_path = project_dir / "characters" / char.character_id / "references" / f"{view_name}.png"
                if not out_path.exists():
                    _render_dry_run_card(
                        out_path,
                        config.resolution.width,
                        config.resolution.height,
                        f"{char.name} ({view_name})",
                        char.wardrobe,
                        seed=config.seed + idx * 31 + v_idx,
                    )
                char.visual_references[view_name] = str(out_path)
        save_production_bible(bible, project_dir)
        return bible

    if diagnostics.recommended_profile == ResourceProfile.LOW_VRAM:
        _generate_with_sdxl_ip_adapter(bible, config, project_dir, diagnostics, model_manager, views)
    else:
        _generate_with_qwen_image(bible, config, project_dir, diagnostics, model_manager, views)

    return bible
