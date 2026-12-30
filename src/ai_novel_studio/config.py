"""Centralized YAML configuration schema and loader."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator

from ai_novel_studio.schemas import EndingType, InputType, ResourceProfile


class InputConfig(BaseModel):
    type: InputType = InputType.THEME
    content: str = Field(min_length=10, description="Theme, synopsis, long story, or full screenplay")
    allow_screenplay_edits: bool = False


class ResolutionConfig(BaseModel):
    width: int = Field(default=540, ge=256, le=2160)
    height: int = Field(default=960, ge=256, le=3840)

    @field_validator("width", "height")
    @classmethod
    def must_be_even(cls, value: int) -> int:
        if value % 2 != 0:
            raise ValueError("Resolution width and height must be even numbers for H.264/diffusion.")
        return value


class ModelOverridesConfig(BaseModel):
    llm_model_id: str | None = None
    image_model_id: str | None = None
    image_edit_model_id: str | None = None
    video_model_id: str | None = None
    voice_design_model_id: str | None = None
    voice_synth_backend: str = "chatterbox"  # "chatterbox" or "qwen3_tts"
    lip_sync_backend: str = "auto"  # "auto", "wan_s2v", "musetalk", "none"
    whisper_model_size: str = "small"


class QAConfig(BaseModel):
    max_wer: float = Field(default=0.35, ge=0.0, le=1.0)
    max_cer: float = Field(default=0.25, ge=0.0, le=1.0)
    max_retries_per_shot: int = Field(default=2, ge=0, le=5)
    clipping_threshold_db: float = -0.3
    silence_threshold_db: float = -50.0
    enable_visual_consistency_check: bool = True


class PostProdConfig(BaseModel):
    burn_subtitles: bool = True
    music_volume_db: float = -18.0
    music_duck_db: float = -10.0
    target_lufs: float = -14.0
    combine_all_episodes: bool = False


class ProjectConfig(BaseModel):
    novel_id: str = Field(default="pilot_novel", pattern=r"^[a-zA-Z0-9_\-]+$")
    title: str = "Amor en Secreto"
    genre: str = "drama romántico contemporáneo"
    theme: str = ""
    cultural_setting: str = "Corea del Sur contemporánea (Seúl)"
    era: str = "época actual (2025)"
    num_episodes: int = Field(default=1, ge=1, le=100)
    target_episode_duration_sec: int = Field(default=30, ge=15, le=600)
    cinematic_style: str = (
        "estética cinematográfica coreana fotorrealista, iluminación suave de K-drama, "
        "poca profundidad de campo, encuadre vertical 9:16"
    )
    ending_type: EndingType = EndingType.CLIFFHANGER
    language: str = "es"
    language_variant: str = "es-419"
    max_main_characters: int = Field(default=3, ge=1, le=10)
    clip_min_sec: float = Field(default=3.0, ge=2.0, le=6.0)
    clip_max_sec: float = Field(default=6.0, ge=3.0, le=10.0)
    resolution: ResolutionConfig = Field(default_factory=ResolutionConfig)
    aspect_ratio: str = "9:16"
    fps: int = Field(default=24, ge=12, le=60)
    seed: int = 42
    resource_profile: ResourceProfile = ResourceProfile.AUTO
    storage_dir: str = "./projects"
    local_scratch_dir: str | None = None
    drive_sync_dir: str | None = None
    audio_library_dir: str = "./assets/audio"
    execution_mode: str = "auto"  # "auto" | "gpu" | "dry_run"
    input: InputConfig
    models: ModelOverridesConfig = Field(default_factory=ModelOverridesConfig)
    qa: QAConfig = Field(default_factory=QAConfig)
    postprod: PostProdConfig = Field(default_factory=PostProdConfig)

    @property
    def project_dir(self) -> Path:
        return Path(self.storage_dir).expanduser().resolve() / self.novel_id


def load_config(config_path: str | Path) -> ProjectConfig:
    path = Path(config_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}
    return ProjectConfig.model_validate(raw)


def save_config(config: ProjectConfig, output_path: str | Path) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = config.model_dump(mode="json")
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(data, fh, allow_unicode=True, sort_keys=False)
    tmp_path.replace(path)
    return path
