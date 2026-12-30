"""Pydantic data contracts shared across every stage of AI Novel Studio."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class InputType(str, Enum):
    THEME = "theme"
    SYNOPSIS = "synopsis"
    LONG_STORY = "long_story"
    SCREENPLAY = "screenplay"


class ResourceProfile(str, Enum):
    AUTO = "auto"
    LOW_VRAM = "low_vram"
    STANDARD = "standard"
    HIGH_QUALITY = "high_quality"


class StageStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    SKIPPED = "skipped"


class EndingType(str, Enum):
    CLIFFHANGER = "cliffhanger"
    CLOSED = "closed"
    OPEN = "open"
    BITTERSWEET = "bittersweet"


# ---------------------------------------------------------------------------
# Stage 0: Environment Diagnostics
# ---------------------------------------------------------------------------


class EnvironmentDiagnostics(BaseModel):
    timestamp: str = Field(default_factory=utc_now_iso)
    python_version: str
    platform: str
    torch_version: str | None = None
    cuda_available: bool = False
    cuda_version: str | None = None
    gpu_name: str | None = None
    gpu_compute_capability: str | None = None
    vram_total_gb: float = 0.0
    vram_free_gb: float = 0.0
    ram_total_gb: float = 0.0
    ram_available_gb: float = 0.0
    disk_free_gb: float = 0.0
    bf16_supported: bool = False
    fp16_supported: bool = False
    flash_attn_supported: bool = False
    ffmpeg_available: bool = False
    ffprobe_available: bool = False
    recommended_profile: ResourceProfile = ResourceProfile.LOW_VRAM
    selected_models: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    can_run_gpu_pipeline: bool = False


# ---------------------------------------------------------------------------
# Stage 1: Narrative & Screenplay
# ---------------------------------------------------------------------------


class CharacterRelationship(BaseModel):
    target_character_id: str
    relation_type: str
    description: str


class StoryCharacter(BaseModel):
    character_id: str
    name: str
    age: int = Field(ge=18, description="Adult age when applicable")
    role: str
    personality: str
    physical_appearance: str
    facial_features: str
    eye_color: str
    hairstyle: str
    wardrobe: str
    accessories: list[str] = Field(default_factory=list)
    backstory: str
    relationships: list[CharacterRelationship] = Field(default_factory=list)


class DialogueLine(BaseModel):
    line_id: str
    character_id: str
    text: str
    emotion: str = "neutral"
    estimated_duration_sec: float = Field(gt=0.0)


class StoryScene(BaseModel):
    scene_id: str
    episode_number: int = Field(ge=1)
    scene_number: int = Field(ge=1)
    environment_id: str
    time_of_day: str = "day"
    summary: str
    emotional_beat: str
    revelation: str | None = None
    characters_present: list[str] = Field(default_factory=list)
    dialogues: list[DialogueLine] = Field(default_factory=list)
    target_duration_sec: float = Field(gt=0.0)


class StoryEpisode(BaseModel):
    episode_number: int = Field(ge=1)
    title: str
    synopsis: str
    target_duration_sec: float = Field(gt=0.0)
    ending_type: EndingType = EndingType.CLIFFHANGER
    scenes: list[StoryScene] = Field(default_factory=list)


class StoryEnvironmentSeed(BaseModel):
    environment_id: str
    name: str
    description: str
    spatial_layout: str
    architectural_style: str
    lighting: str
    permanent_elements: list[str] = Field(default_factory=list)
    time_variants: list[str] = Field(default_factory=lambda: ["day"])


class NarrativePackage(BaseModel):
    novel_id: str
    title: str
    synopsis: str
    genre: str
    central_theme: str
    narrative_conflict: str
    story_arc: str
    cultural_setting: str
    era: str
    language: str = "es"
    language_variant: str = "es-419"
    ending_type: EndingType = EndingType.CLIFFHANGER
    preserved_user_screenplay: bool = False
    characters: list[StoryCharacter] = Field(default_factory=list)
    environments: list[StoryEnvironmentSeed] = Field(default_factory=list)
    episodes: list[StoryEpisode] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage 2: Production Bible
# ---------------------------------------------------------------------------


class VoiceProfile(BaseModel):
    character_id: str
    vocal_gender: Literal["female", "male", "neutral"]
    apparent_age: str
    timbre: str
    pitch: str
    speed: str
    personality: str
    accent: str = "español latinoamericano neutro"
    emotional_intensity: str = "moderada"
    voice_design_prompt: str = ""
    reference_wav_path: str | None = None
    sample_rate: int | None = None
    reference_duration_sec: float | None = None
    generator_model: str | None = None


class BibleCharacter(BaseModel):
    character_id: str
    name: str
    age: int = Field(ge=18)
    personality: str
    physical_appearance: str
    facial_features: str
    eye_color: str
    hairstyle: str
    wardrobe: str
    accessories: list[str] = Field(default_factory=list)
    voice_profile: VoiceProfile
    relationships: list[CharacterRelationship] = Field(default_factory=list)
    backstory: str
    narrative_state: str = "initial"
    visual_references: dict[str, str] = Field(default_factory=dict)


class BibleEnvironment(BaseModel):
    environment_id: str
    name: str
    description: str
    spatial_layout: str
    architectural_style: str
    lighting: str
    permanent_elements: list[str] = Field(default_factory=list)
    reference_images: dict[str, str] = Field(default_factory=dict)
    time_variants: list[str] = Field(default_factory=lambda: ["day"])


class ContinuityEvent(BaseModel):
    episode_number: int
    scene_id: str
    description: str
    affected_characters: list[str] = Field(default_factory=list)
    state_change: str


class ProductionBible(BaseModel):
    novel_id: str
    title: str
    art_style: str
    cinematic_style: str
    cultural_setting: str
    era: str
    lighting_guidelines: str
    aspect_ratio: str = "9:16"
    characters: dict[str, BibleCharacter] = Field(default_factory=dict)
    environments: dict[str, BibleEnvironment] = Field(default_factory=dict)
    key_props: list[str] = Field(default_factory=list)
    continuity_log: list[ContinuityEvent] = Field(default_factory=list)
    updated_at: str = Field(default_factory=utc_now_iso)


# ---------------------------------------------------------------------------
# Stage 5: Cinematic Storyboard
# ---------------------------------------------------------------------------


class ShotSpec(BaseModel):
    shot_id: str
    episode_number: int = Field(ge=1)
    scene_id: str
    shot_index: int = Field(ge=1)
    characters_present: list[str] = Field(default_factory=list)
    speaking_character_id: str | None = None
    dialogue_text: str | None = None
    emotion: str = "neutral"
    physical_action: str
    environment_id: str
    visual_references: list[str] = Field(default_factory=list)
    wardrobe: dict[str, str] = Field(default_factory=dict)
    shot_type: str = "medium_close_up"
    camera_movement: str = "slow_push_in"
    lighting: str = "cinematic_soft_key"
    estimated_duration_sec: float = Field(ge=2.0, le=10.0, default=4.5)
    actual_audio_duration_sec: float | None = None
    visual_prompt: str
    motion_prompt: str
    transition: str = "cut"
    sound_effects: list[str] = Field(default_factory=list)
    narrative_intent: str
    # Runtime artifact paths populated by later stages
    dialogue_wav_path: str | None = None
    initial_image_path: str | None = None
    video_clip_path: str | None = None
    lip_sync_applied: bool = False
    lip_sync_backend: str | None = None
    lip_sync_limitation: str | None = None


class EpisodeStoryboard(BaseModel):
    novel_id: str
    episode_number: int = Field(ge=1)
    title: str
    target_duration_sec: float
    shots: list[ShotSpec] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage 9: Audio / Music / SFX Attribution
# ---------------------------------------------------------------------------


class AudioAssetAttribution(BaseModel):
    asset_id: str
    kind: Literal["music", "sfx"]
    file_path: str
    source: str
    author: str
    license: str
    scene_ids: list[str] = Field(default_factory=list)
    mood_or_tag: str = ""


class EpisodeSoundtrackPlan(BaseModel):
    episode_number: int
    music_track: AudioAssetAttribution | None = None
    sfx_cues: list[dict[str, Any]] = Field(default_factory=list)
    attributions: list[AudioAssetAttribution] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage 10 & 11: Quality Report, Performance Report, Licenses, Manifest
# ---------------------------------------------------------------------------


class ShotQAResult(BaseModel):
    shot_id: str
    passed: bool = True
    audio_exists: bool = False
    audio_duration_sec: float | None = None
    audio_rms_db: float | None = None
    audio_peak_db: float | None = None
    audio_clipping: bool = False
    audio_unexpected_silence: bool = False
    expected_dialogue: str | None = None
    transcribed_dialogue: str | None = None
    wer: float | None = None
    cer: float | None = None
    image_exists: bool = False
    video_exists: bool = False
    video_duration_sec: float | None = None
    video_resolution: str | None = None
    visual_consistency_score: float | None = None
    visual_consistency_method: str | None = None
    lip_sync_applied: bool = False
    issues: list[str] = Field(default_factory=list)


class QualityReport(BaseModel):
    novel_id: str
    episode_number: int
    generated_at: str = Field(default_factory=utc_now_iso)
    overall_passed: bool = False
    total_shots: int = 0
    passed_shots: int = 0
    regenerated_shots: int = 0
    mean_wer: float | None = None
    mean_cer: float | None = None
    target_duration_sec: float = 0.0
    actual_duration_sec: float = 0.0
    duration_diff_sec: float = 0.0
    limitations: list[str] = Field(default_factory=list)
    shot_results: list[ShotQAResult] = Field(default_factory=list)


class StageExecutionRecord(BaseModel):
    stage_name: str
    status: StageStatus = StageStatus.PENDING
    input_hash: str | None = None
    config_hash: str | None = None
    model_name: str | None = None
    model_version: str | None = None
    seed: int | None = None
    inputs: dict[str, Any] = Field(default_factory=dict)
    outputs: dict[str, Any] = Field(default_factory=dict)
    elapsed_sec: float = 0.0
    peak_vram_gb: float = 0.0
    attempts: int = 0
    cache_hit: bool = False
    errors: list[str] = Field(default_factory=list)
    started_at: str | None = None
    finished_at: str | None = None


class ProjectManifest(BaseModel):
    novel_id: str
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    config_path: str
    config_hash: str
    resource_profile: ResourceProfile = ResourceProfile.LOW_VRAM
    stages: dict[str, StageExecutionRecord] = Field(default_factory=dict)


class PerformanceReport(BaseModel):
    novel_id: str
    generated_at: str = Field(default_factory=utc_now_iso)
    total_elapsed_sec: float = 0.0
    stage_timings_sec: dict[str, float] = Field(default_factory=dict)
    average_clip_generation_sec: float | None = None
    peak_vram_gb: float = 0.0
    storage_usage_mb: float = 0.0
    shots_succeeded_pct: float = 0.0
    total_regenerations: int = 0
    cache_reuse_pct: float = 0.0
    mean_wer: float | None = None
    mean_cer: float | None = None
    duration_diff_sec: float | None = None
    errors_and_limitations: list[str] = Field(default_factory=list)


class LicenseRecord(BaseModel):
    component: str
    name: str
    source_url: str
    code_license: str
    weights_or_asset_license: str
    commercial_notes: str
    used_in_run: bool = True
