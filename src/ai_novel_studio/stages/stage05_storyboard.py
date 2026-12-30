"""Stage 5: Cinematic screenplay-to-storyboard planner (vertical 9:16 shots)."""

from __future__ import annotations

from pathlib import Path

from ai_novel_studio.config import ProjectConfig
from ai_novel_studio.persistence import atomic_write_json
from ai_novel_studio.schemas import (
    EpisodeStoryboard,
    NarrativePackage,
    ProductionBible,
    ShotSpec,
)


def _split_long_dialogue(text: str, max_words: int = 16) -> list[str]:
    """Split overly long dialogue lines across multiple single-speaker shots."""
    words = text.split()
    if len(words) <= max_words:
        return [text]
    chunks: list[str] = []
    current: list[str] = []
    for word in words:
        current.append(word)
        if len(current) >= max_words or (len(current) >= 8 and word.endswith((".", "?", "!", ","))):
            chunks.append(" ".join(current))
            current = []
    if current:
        chunks.append(" ".join(current))
    return chunks


def _build_visual_prompt(
    bible: ProductionBible,
    env_id: str,
    character_ids: list[str],
    shot_type: str,
    emotion: str,
    action: str,
    lighting: str,
) -> str:
    env = bible.environments.get(env_id)
    env_desc = f"{env.name}, {env.description}" if env else bible.cultural_setting
    char_parts: list[str] = []
    for cid in character_ids:
        c = bible.characters.get(cid)
        if c:
            char_parts.append(
                f"{c.name} ({c.physical_appearance}, {c.facial_features}, {c.hairstyle}, vestuario: {c.wardrobe})"
            )
    chars_desc = "; ".join(char_parts) if char_parts else "ambiente cinematográfico sin primer plano facial"
    return (
        f"Vertical 9:16 cinematic film still, {bible.art_style}, {bible.cinematic_style}. "
        f"Shot type: {shot_type}. Location: {env_desc}. Subjects: {chars_desc}. "
        f"Action: {action}. Facial expression and mood: {emotion}. Lighting: {lighting}. "
        f"Photorealistic 35mm lens, shallow depth of field, natural skin texture, no text, no watermark."
    )


def build_episode_storyboards(
    config: ProjectConfig,
    narrative: NarrativePackage,
    bible: ProductionBible,
    project_dir: Path,
) -> list[EpisodeStoryboard]:
    """Generate ordered vertical 9:16 shot lists for every episode."""
    storyboards: list[EpisodeStoryboard] = []

    for episode in narrative.episodes:
        shots: list[ShotSpec] = []
        shot_counter = 0

        for scene in episode.scenes:
            env = bible.environments.get(scene.environment_id)
            env_lighting = env.lighting if env else bible.lighting_guidelines
            env_refs = list(env.reference_images.values()) if env else []

            # 1. Establishing shot (wide / medium_wide) without dialogue
            shot_counter += 1
            est_chars = list(scene.characters_present)
            est_refs = list(env_refs)
            est_wardrobe: dict[str, str] = {}
            for cid in est_chars:
                if cid in bible.characters:
                    est_wardrobe[cid] = bible.characters[cid].wardrobe
                    front_ref = bible.characters[cid].visual_references.get("frontal")
                    if front_ref:
                        est_refs.append(front_ref)

            est_action = f"Plano de situación inicial: {scene.summary}"
            shots.append(
                ShotSpec(
                    shot_id=f"ep{episode.episode_number:03d}_shot{shot_counter:03d}",
                    episode_number=episode.episode_number,
                    scene_id=scene.scene_id,
                    shot_index=shot_counter,
                    characters_present=est_chars,
                    speaking_character_id=None,
                    dialogue_text=None,
                    emotion=scene.emotional_beat,
                    physical_action=est_action,
                    environment_id=scene.environment_id,
                    visual_references=est_refs,
                    wardrobe=est_wardrobe,
                    shot_type="establishing_medium_wide",
                    camera_movement="slow_dolly_in",
                    lighting=env_lighting,
                    estimated_duration_sec=max(config.clip_min_sec, 3.5),
                    visual_prompt=_build_visual_prompt(
                        bible,
                        scene.environment_id,
                        est_chars,
                        "establishing medium-wide vertical shot",
                        scene.emotional_beat,
                        est_action,
                        env_lighting,
                    ),
                    motion_prompt=(
                        "Subtle cinematic slow dolly-in camera movement, ambient light shimmer, "
                        "natural breathing and subtle posture shift, photorealistic K-drama cinematography."
                    ),
                    transition="fade_in" if shot_counter == 1 else "cut",
                    sound_effects=["ambient_room_tone"],
                    narrative_intent="Establecer espacio, atmósfera y tensión inicial de la escena.",
                )
            )

            # 2. Dialogue shots (single speaker per shot for v1 lip-sync compatibility, shot/reverse-shot)
            shot_types_cycle = ["medium_close_up", "close_up", "over_the_shoulder_reverse", "close_up"]
            camera_cycle = ["slow_push_in", "static_intimate", "subtle_handheld_drift", "slow_push_in"]

            for dl_idx, dl in enumerate(scene.dialogues):
                chunks = _split_long_dialogue(dl.text)
                per_chunk_dur = max(
                    config.clip_min_sec,
                    min(config.clip_max_sec, round(dl.estimated_duration_sec / len(chunks), 2)),
                )
                speaker = bible.characters.get(dl.character_id)
                refs = list(env_refs)
                wardrobe: dict[str, str] = {}
                if speaker:
                    wardrobe[speaker.character_id] = speaker.wardrobe
                    for key in ("frontal", "three_quarter"):
                        if key in speaker.visual_references:
                            refs.append(speaker.visual_references[key])

                for chunk in chunks:
                    shot_counter += 1
                    st = shot_types_cycle[(shot_counter - 2) % len(shot_types_cycle)]
                    cam = camera_cycle[(shot_counter - 2) % len(camera_cycle)]
                    action = (
                        f"{speaker.name if speaker else dl.character_id} habla con expresión de {dl.emotion}, "
                        f"manteniendo contacto visual intenso."
                    )
                    shots.append(
                        ShotSpec(
                            shot_id=f"ep{episode.episode_number:03d}_shot{shot_counter:03d}",
                            episode_number=episode.episode_number,
                            scene_id=scene.scene_id,
                            shot_index=shot_counter,
                            characters_present=[dl.character_id],
                            speaking_character_id=dl.character_id,
                            dialogue_text=chunk,
                            emotion=dl.emotion,
                            physical_action=action,
                            environment_id=scene.environment_id,
                            visual_references=refs,
                            wardrobe=wardrobe,
                            shot_type=st,
                            camera_movement=cam,
                            lighting=env_lighting,
                            estimated_duration_sec=per_chunk_dur,
                            visual_prompt=_build_visual_prompt(
                                bible,
                                scene.environment_id,
                                [dl.character_id],
                                st.replace("_", " "),
                                dl.emotion,
                                action,
                                env_lighting,
                            ),
                            motion_prompt=(
                                f"Natural subtle facial micro-expressions ({dl.emotion}), realistic eye blinks, "
                                f"gentle head movement while speaking, camera movement: {cam.replace('_', ' ')}."
                            ),
                            transition="cut",
                            sound_effects=["subtle_dramatic_hit"] if dl_idx == len(scene.dialogues) - 1 else [],
                            narrative_intent=f"Entregar línea dramática clave con emoción: {dl.emotion}.",
                        )
                    )

            # 3. Final emotional reaction / cliffhanger shot
            shot_counter += 1
            react_char_id = (
                scene.characters_present[0]
                if scene.characters_present
                else next(iter(bible.characters.keys()), None)
            )
            react_chars = [react_char_id] if react_char_id else []
            react_refs = list(env_refs)
            react_wardrobe: dict[str, str] = {}
            if react_char_id and react_char_id in bible.characters:
                react_wardrobe[react_char_id] = bible.characters[react_char_id].wardrobe
                front_ref = bible.characters[react_char_id].visual_references.get("frontal")
                if front_ref:
                    react_refs.append(front_ref)

            react_action = (
                "Primer plano de reacción silenciosa cargada de emoción contenida antes del corte final."
            )
            shots.append(
                ShotSpec(
                    shot_id=f"ep{episode.episode_number:03d}_shot{shot_counter:03d}",
                    episode_number=episode.episode_number,
                    scene_id=scene.scene_id,
                    shot_index=shot_counter,
                    characters_present=react_chars,
                    speaking_character_id=None,
                    dialogue_text=None,
                    emotion="tensión contenida y decisión",
                    physical_action=react_action,
                    environment_id=scene.environment_id,
                    visual_references=react_refs,
                    wardrobe=react_wardrobe,
                    shot_type="extreme_close_up_reaction",
                    camera_movement="slow_push_in_dramatic",
                    lighting=env_lighting,
                    estimated_duration_sec=max(config.clip_min_sec, 4.0),
                    visual_prompt=_build_visual_prompt(
                        bible,
                        scene.environment_id,
                        react_chars,
                        "intimate close-up reaction shot",
                        "tensión contenida y emoción profunda",
                        react_action,
                        env_lighting,
                    ),
                    motion_prompt=(
                        "Slow dramatic push-in on emotional eyes, subtle breath and micro-expression shift, "
                        "cinematic cliffhanger hold."
                    ),
                    transition="fade_out",
                    sound_effects=["dramatic_cliffhanger_swell"],
                    narrative_intent=f"Cerrar episodio con impacto ({episode.ending_type.value}).",
                )
            )

        sb = EpisodeStoryboard(
            novel_id=config.novel_id,
            episode_number=episode.episode_number,
            title=episode.title,
            target_duration_sec=episode.target_duration_sec,
            shots=shots,
        )
        sb_path = project_dir / "episodes" / f"episode_{episode.episode_number:03d}" / "storyboard.json"
        atomic_write_json(sb_path, sb)
        storyboards.append(sb)

    return storyboards
