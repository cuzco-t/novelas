"""Stage 9: Local CC0/public-domain music & SFX selection with full license attribution."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from ai_novel_studio.config import ProjectConfig
from ai_novel_studio.persistence import atomic_write_json
from ai_novel_studio.schemas import (
    AudioAssetAttribution,
    EpisodeSoundtrackPlan,
    EpisodeStoryboard,
    LicenseRecord,
)


def _generate_procedural_cc0_ambient(path: Path, duration_sec: float = 45.0, sample_rate: int = 24000) -> Path:
    """Create a warm, dramatic CC0 cinematic pad WAV when no external CC0 track is supplied."""
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0.0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    # Soft minor-key dramatic chord progression (Am - F - C - G feel) using gentle sine harmonics
    freqs = [220.0, 261.63, 329.63, 440.0]
    wave = np.zeros_like(t, dtype=np.float32)
    for i, f in enumerate(freqs):
        slow_lfo = 0.55 + 0.45 * np.sin(2.0 * np.pi * (0.07 + i * 0.02) * t)
        wave += (0.035 / (i + 1)) * slow_lfo * np.sin(2.0 * np.pi * f * t)
    # Smooth fade-in and fade-out
    fade_samples = min(int(sample_rate * 2.0), len(wave) // 4)
    if fade_samples > 0:
        wave[:fade_samples] *= np.linspace(0.0, 1.0, fade_samples)
        wave[-fade_samples:] *= np.linspace(1.0, 0.0, fade_samples)
    tmp = path.with_suffix(".tmp.wav")
    sf.write(str(tmp), wave, sample_rate, subtype="PCM_16")
    tmp.replace(path)
    return path


def _generate_procedural_cc0_sfx(path: Path, tag: str, sample_rate: int = 24000) -> Path:
    """Create a short original CC0 cinematic SFX cue (room tone / dramatic swell / subtle hit)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    dur = 1.6 if "swell" in tag else 0.8
    t = np.linspace(0.0, dur, int(sample_rate * dur), endpoint=False)
    if "hit" in tag:
        env = np.exp(-5.0 * t)
        wave = 0.14 * env * np.sin(2.0 * np.pi * 85.0 * t)
    elif "swell" in tag:
        env = np.power(t / dur, 2.0) * np.exp(-1.5 * np.maximum(0.0, t - dur * 0.75))
        wave = 0.10 * env * (np.sin(2.0 * np.pi * 130.81 * t) + 0.5 * np.sin(2.0 * np.pi * 196.0 * t))
    else:
        rng = np.random.default_rng(42)
        wave = 0.008 * rng.standard_normal(len(t))
    tmp = path.with_suffix(".tmp.wav")
    sf.write(str(tmp), wave.astype(np.float32), sample_rate, subtype="PCM_16")
    tmp.replace(path)
    return path


def _load_audio_catalog(audio_lib_dir: Path) -> list[dict[str, Any]]:
    catalog_path = audio_lib_dir / "catalog.json"
    if not catalog_path.exists():
        return []
    with catalog_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data.get("assets", []) if isinstance(data, dict) else []


def run_audio_sfx_stage(
    config: ProjectConfig,
    storyboards: list[EpisodeStoryboard],
    project_dir: Path,
) -> tuple[list[EpisodeSoundtrackPlan], list[LicenseRecord]]:
    """Execute Stage 9: select CC0 music & SFX per episode and record attributions."""
    audio_lib_dir = Path(config.audio_library_dir).expanduser().resolve()
    catalog = _load_audio_catalog(audio_lib_dir)
    plans: list[EpisodeSoundtrackPlan] = []
    license_records: list[LicenseRecord] = []

    music_candidates = [a for a in catalog if a.get("kind") == "music" and (audio_lib_dir / a["file"]).exists()]
    sfx_by_tag = {
        a.get("tag", ""): a
        for a in catalog
        if a.get("kind") == "sfx" and (audio_lib_dir / a["file"]).exists()
    }

    for sb in storyboards:
        ep_dir = project_dir / "episodes" / f"episode_{sb.episode_number:03d}"
        st_dir = ep_dir / "soundtrack"
        st_dir.mkdir(parents=True, exist_ok=True)
        attributions: list[AudioAssetAttribution] = []
        scene_ids = sorted({s.scene_id for s in sb.shots})

        # 1. Ambient music track
        if music_candidates:
            chosen = music_candidates[0]
            music_file = audio_lib_dir / chosen["file"]
            music_attr = AudioAssetAttribution(
                asset_id=chosen.get("id", "music_001"),
                kind="music",
                file_path=str(music_file),
                source=chosen.get("source", "Local CC0 Audio Library"),
                author=chosen.get("author", "Unknown CC0 Author"),
                license=chosen.get("license", "CC0-1.0"),
                scene_ids=scene_ids,
                mood_or_tag=chosen.get("mood", "dramatic_romance"),
            )
        else:
            fallback_music = st_dir / "ambient_drama_cc0.wav"
            total_est = sum(s.actual_audio_duration_sec or s.estimated_duration_sec for s in sb.shots) + 10.0
            if not fallback_music.exists():
                _generate_procedural_cc0_ambient(fallback_music, duration_sec=max(35.0, total_est))
            music_attr = AudioAssetAttribution(
                asset_id="procedural_ambient_drama",
                kind="music",
                file_path=str(fallback_music),
                source="AI Novel Studio Procedural Synthesizer",
                author="AI Novel Studio (generated locally)",
                license="CC0-1.0",
                scene_ids=scene_ids,
                mood_or_tag="dramatic_romance",
            )
        attributions.append(music_attr)

        # 2. SFX cues aligned to shot timeline
        sfx_cues: list[dict[str, Any]] = []
        cursor_sec = 0.0
        for shot in sb.shots:
            shot_dur = shot.actual_audio_duration_sec or shot.estimated_duration_sec
            for tag in shot.sound_effects:
                if tag in sfx_by_tag:
                    item = sfx_by_tag[tag]
                    sfx_file = audio_lib_dir / item["file"]
                    attr = AudioAssetAttribution(
                        asset_id=item.get("id", tag),
                        kind="sfx",
                        file_path=str(sfx_file),
                        source=item.get("source", "Local CC0 Audio Library"),
                        author=item.get("author", "Unknown CC0 Author"),
                        license=item.get("license", "CC0-1.0"),
                        scene_ids=[shot.scene_id],
                        mood_or_tag=tag,
                    )
                else:
                    sfx_file = st_dir / f"sfx_{tag}.wav"
                    if not sfx_file.exists():
                        _generate_procedural_cc0_sfx(sfx_file, tag)
                    attr = AudioAssetAttribution(
                        asset_id=f"procedural_{tag}",
                        kind="sfx",
                        file_path=str(sfx_file),
                        source="AI Novel Studio Procedural Synthesizer",
                        author="AI Novel Studio (generated locally)",
                        license="CC0-1.0",
                        scene_ids=[shot.scene_id],
                        mood_or_tag=tag,
                    )
                attributions.append(attr)
                sfx_cues.append(
                    {
                        "shot_id": shot.shot_id,
                        "scene_id": shot.scene_id,
                        "tag": tag,
                        "start_sec": round(cursor_sec, 3),
                        "file_path": str(sfx_file),
                    }
                )
            cursor_sec += shot_dur

        plan = EpisodeSoundtrackPlan(
            episode_number=sb.episode_number,
            music_track=music_attr,
            sfx_cues=sfx_cues,
            attributions=attributions,
        )
        atomic_write_json(st_dir / "soundtrack_plan.json", plan)
        plans.append(plan)

        for attr in attributions:
            license_records.append(
                LicenseRecord(
                    component=f"audio_{attr.kind}",
                    name=f"{attr.asset_id} ({Path(attr.file_path).name})",
                    source_url=attr.source,
                    code_license="N/A",
                    weights_or_asset_license=attr.license,
                    commercial_notes=f"Author: {attr.author}; Scenes: {', '.join(attr.scene_ids)}",
                    used_in_run=True,
                )
            )

    return plans, license_records
