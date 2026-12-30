"""Stage 2: Persistent Production Bible (production_bible.json) builder and updater."""

from __future__ import annotations

from pathlib import Path

from ai_novel_studio.config import ProjectConfig
from ai_novel_studio.persistence import atomic_write_json, read_json_model
from ai_novel_studio.schemas import (
    BibleCharacter,
    BibleEnvironment,
    ContinuityEvent,
    NarrativePackage,
    ProductionBible,
    StoryCharacter,
    VoiceProfile,
    utc_now_iso,
)


def _infer_voice_profile(char: StoryCharacter, accent_variant: str) -> VoiceProfile:
    appearance_lower = f"{char.physical_appearance} {char.backstory} {char.role}".lower()
    if any(tok in appearance_lower for tok in ("mujer", "joven trabajadora", "esposa", "femenin")):
        gender = "female"
        timbre = "cálido, claro y expresivo"
        pitch = "medio-agudo natural"
    elif any(tok in appearance_lower for tok in ("hombre", "esposo", "heredero", "masculin")):
        gender = "male"
        timbre = "grave suave, sereno y resonante"
        pitch = "medio-grave firme"
    else:
        gender = "neutral"
        timbre = "claro y equilibrado"
        pitch = "medio"

    accent = (
        "español latinoamericano neutro de doblaje profesional (sin acento peninsular)"
        if accent_variant.startswith("es")
        else accent_variant
    )
    instruct = (
        f"Voz {'femenina' if gender == 'female' else 'masculina' if gender == 'male' else 'neutra'} "
        f"de adulto de {char.age} años, timbre {timbre}, tono {pitch}, ritmo natural y cinematográfico, "
        f"personalidad {char.personality}, {accent}."
    )
    return VoiceProfile(
        character_id=char.character_id,
        vocal_gender=gender,
        apparent_age=f"{char.age} años",
        timbre=timbre,
        pitch=pitch,
        speed="natural conversacional",
        personality=char.personality,
        accent=accent,
        emotional_intensity="expresiva contenida de drama cinematográfico",
        voice_design_prompt=instruct,
    )


def build_production_bible(
    config: ProjectConfig,
    narrative: NarrativePackage,
    project_dir: Path,
) -> ProductionBible:
    """Create and persist production_bible.json from validated narrative package."""
    bible_path = project_dir / "production_bible.json"
    existing: ProductionBible | None = (
        read_json_model(bible_path, ProductionBible) if bible_path.exists() else None
    )

    characters: dict[str, BibleCharacter] = {}
    for char in narrative.characters:
        prev = existing.characters.get(char.character_id) if existing else None
        voice_profile = prev.voice_profile if prev else _infer_voice_profile(char, config.language_variant)
        visual_refs = dict(prev.visual_references) if prev else {}
        characters[char.character_id] = BibleCharacter(
            character_id=char.character_id,
            name=char.name,
            age=char.age,
            personality=char.personality,
            physical_appearance=char.physical_appearance,
            facial_features=char.facial_features,
            eye_color=char.eye_color,
            hairstyle=char.hairstyle,
            wardrobe=char.wardrobe,
            accessories=list(char.accessories),
            voice_profile=voice_profile,
            relationships=list(char.relationships),
            backstory=char.backstory,
            narrative_state=prev.narrative_state if prev else "estado_inicial",
            visual_references=visual_refs,
        )

    environments: dict[str, BibleEnvironment] = {}
    for env in narrative.environments:
        prev_env = existing.environments.get(env.environment_id) if existing else None
        environments[env.environment_id] = BibleEnvironment(
            environment_id=env.environment_id,
            name=env.name,
            description=env.description,
            spatial_layout=env.spatial_layout,
            architectural_style=env.architectural_style,
            lighting=env.lighting,
            permanent_elements=list(env.permanent_elements),
            reference_images=dict(prev_env.reference_images) if prev_env else {},
            time_variants=list(env.time_variants),
        )

    continuity_log: list[ContinuityEvent] = []
    key_props: list[str] = []
    for char in narrative.characters:
        for acc in char.accessories:
            if acc not in key_props:
                key_props.append(acc)

    for ep in narrative.episodes:
        for sc in ep.scenes:
            if sc.revelation:
                continuity_log.append(
                    ContinuityEvent(
                        episode_number=ep.episode_number,
                        scene_id=sc.scene_id,
                        description=sc.revelation,
                        affected_characters=list(sc.characters_present),
                        state_change=f"Tras {sc.scene_id}: {sc.revelation}",
                    )
                )

    bible = ProductionBible(
        novel_id=config.novel_id,
        title=narrative.title,
        art_style="fotografía cinematográfica realista, piel natural, lentes anamórficos de drama coreano",
        cinematic_style=config.cinematic_style,
        cultural_setting=narrative.cultural_setting,
        era=narrative.era,
        lighting_guidelines="iluminación naturalista con separación de fondo, contraluz suave y paleta cálida-fría dramática",
        aspect_ratio=config.aspect_ratio,
        characters=characters,
        environments=environments,
        key_props=key_props,
        continuity_log=continuity_log,
    )

    save_production_bible(bible, project_dir)
    return bible


def save_production_bible(bible: ProductionBible, project_dir: Path) -> Path:
    bible.updated_at = utc_now_iso()
    bible_path = project_dir / "production_bible.json"
    atomic_write_json(bible_path, bible)
    # Also persist per-character profile.json as specified in Section 9
    for cid, char in bible.characters.items():
        char_profile_path = project_dir / "characters" / cid / "profile.json"
        atomic_write_json(char_profile_path, char)
    return bible_path


def update_bible_continuity(
    bible: ProductionBible,
    project_dir: Path,
    episode_number: int,
    scene_id: str,
    description: str,
    affected_characters: list[str],
    state_change: str,
) -> ProductionBible:
    """Record a story state transition in production_bible.json."""
    bible.continuity_log.append(
        ContinuityEvent(
            episode_number=episode_number,
            scene_id=scene_id,
            description=description,
            affected_characters=affected_characters,
            state_change=state_change,
        )
    )
    for cid in affected_characters:
        if cid in bible.characters:
            bible.characters[cid].narrative_state = state_change
    save_production_bible(bible, project_dir)
    return bible
