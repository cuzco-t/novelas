"""Stage 1: Structured narrative generation using Qwen3-4B (or screenplay preservation)."""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any

from ai_novel_studio.config import ProjectConfig
from ai_novel_studio.persistence import atomic_write_json
from ai_novel_studio.resource_manager import ModelManager, get_preferred_torch_dtype
from ai_novel_studio.schemas import (
    CharacterRelationship,
    DialogueLine,
    EnvironmentDiagnostics,
    InputType,
    NarrativePackage,
    ResourceProfile,
    StoryCharacter,
    StoryEnvironmentSeed,
    StoryEpisode,
    StoryScene,
)

logger = logging.getLogger(__name__)

# Average Latin American Spanish dramatic speaking rate (~2.4 words/sec)
WORDS_PER_SECOND_ES = 2.4


def estimate_dialogue_duration_sec(text: str) -> float:
    words = max(1, len(text.split()))
    return round(max(2.2, min(8.0, words / WORDS_PER_SECOND_ES + 0.6)), 2)


def _extract_json_block(raw_text: str) -> dict[str, Any]:
    """Extract the first valid JSON object from LLM output."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.DOTALL).strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    candidate = fence_match.group(1) if fence_match else cleaned
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("LLM output did not contain a valid JSON object.")
    return json.loads(candidate[start : end + 1])


def _parse_user_screenplay(config: ProjectConfig) -> NarrativePackage:
    """Parse a user-supplied screenplay while preserving dialogues and events verbatim."""
    lines = [ln.strip() for ln in config.input.content.splitlines() if ln.strip()]
    char_map: dict[str, str] = {}
    dialogues: list[DialogueLine] = []
    scene_notes: list[str] = []

    dialogue_pattern = re.compile(r"^([A-ZÁÉÍÓÚÑ][A-ZÁÉÍÓÚÑa-záéíóúñ0-9 _\-]{1,30}):\s*(.+)$")
    for idx, line in enumerate(lines, start=1):
        match = dialogue_pattern.match(line)
        if match:
            speaker_name = match.group(1).strip()
            spoken_text = match.group(2).strip()
            if speaker_name not in char_map:
                char_id = f"character_{len(char_map) + 1:03d}"
                char_map[speaker_name] = char_id
            dialogues.append(
                DialogueLine(
                    line_id=f"ep001_sc001_dl{len(dialogues) + 1:03d}",
                    character_id=char_map[speaker_name],
                    text=spoken_text,
                    emotion="dramatic",
                    estimated_duration_sec=estimate_dialogue_duration_sec(spoken_text),
                )
            )
        else:
            scene_notes.append(line)

    if not char_map:
        char_map["Protagonista"] = "character_001"

    characters = [
        StoryCharacter(
            character_id=cid,
            name=name,
            age=26,
            role="protagonista" if i == 0 else "coprotagonista",
            personality="determinado y expresivo",
            physical_appearance="adulto joven de rasgos coreanos contemporáneos, aspecto natural",
            facial_features="rostro expresivo, piel natural, mirada intensa",
            eye_color="castaño oscuro",
            hairstyle="cabello oscuro peinado con estilo moderno de Seúl",
            wardrobe="vestuario contemporáneo acorde al guion del usuario",
            accessories=[],
            backstory="Personaje definido directamente en el guion del usuario.",
        )
        for i, (name, cid) in enumerate(char_map.items())
    ]

    env = StoryEnvironmentSeed(
        environment_id="env_001",
        name="Escenario Principal del Guion",
        description=" ".join(scene_notes[:3]) or f"Escenario contemporáneo en {config.cultural_setting}.",
        spatial_layout="Espacio interior amplio con profundidad para planos medios y primeros planos.",
        architectural_style="arquitectura urbana contemporánea coreana",
        lighting="iluminación cinematográfica dramática con luz clave suave y contraluz cálido",
        permanent_elements=["ventanales amplios", "mobiliario minimalista moderno"],
        time_variants=["evening"],
    )

    scene = StoryScene(
        scene_id="ep001_sc001",
        episode_number=1,
        scene_number=1,
        environment_id=env.environment_id,
        time_of_day="evening",
        summary=" ".join(scene_notes) or "Escena preservada fielmente del guion proporcionado.",
        emotional_beat="tensión dramática",
        characters_present=list(char_map.values()),
        dialogues=dialogues,
        target_duration_sec=float(config.target_episode_duration_sec),
    )

    episode = StoryEpisode(
        episode_number=1,
        title=f"{config.title} — Episodio 1",
        synopsis=scene.summary,
        target_duration_sec=float(config.target_episode_duration_sec),
        ending_type=config.ending_type,
        scenes=[scene],
    )

    return NarrativePackage(
        novel_id=config.novel_id,
        title=config.title,
        synopsis=scene.summary,
        genre=config.genre,
        central_theme=config.theme or config.genre,
        narrative_conflict="Conflicto principal establecido en el guion del usuario.",
        story_arc="Desarrollo fiel al guion original proporcionado por el usuario.",
        cultural_setting=config.cultural_setting,
        era=config.era,
        language=config.language,
        language_variant=config.language_variant,
        ending_type=config.ending_type,
        preserved_user_screenplay=True,
        characters=characters[: config.max_main_characters],
        environments=[env],
        episodes=[episode],
    )


def _build_llm_prompt(config: ProjectConfig) -> str:
    max_words_per_ep = int(config.target_episode_duration_sec * WORDS_PER_SECOND_ES * 0.72)
    return f"""Eres un guionista experto en mininovelas verticales coreanas (formato TikTok/Reels/Shorts, 9:16) dobladas al español latinoamericano neutro (sin modismos de España como "vosotros", "vale" o "tío").

Transforma la siguiente entrada ({config.input.type.value}) en un objeto JSON estricto que cumpla exactamente el esquema solicitado.

ENTRADA DEL USUARIO:
{config.input.content}

PARÁMETROS OBLIGATORIOS:
- Título sugerido: {config.title}
- Género: {config.genre}
- Ambientación cultural: {config.cultural_setting}
- Época: {config.era}
- Número de episodios: {config.num_episodes}
- Duración objetivo por episodio: {config.target_episode_duration_sec} segundos
- Máximo de palabras habladas totales por episodio: {max_words_per_ep} palabras (para que el audio quepa en {config.target_episode_duration_sec}s)
- Tipo de final: {config.ending_type.value}
- Máximo de personajes principales adultos (>=18 años): {config.max_main_characters}
- Todos los personajes deben ser 100% ficticios y adultos.
- Cada diálogo debe ser breve (6 a 16 palabras), emotivo, natural para doblaje latinoamericano.

Devuelve ÚNICAMENTE un JSON válido (sin texto adicional) con esta estructura exacta:
{{
  "novel_id": "{config.novel_id}",
  "title": "...",
  "synopsis": "...",
  "genre": "{config.genre}",
  "central_theme": "...",
  "narrative_conflict": "...",
  "story_arc": "...",
  "cultural_setting": "{config.cultural_setting}",
  "era": "{config.era}",
  "language": "{config.language}",
  "language_variant": "{config.language_variant}",
  "ending_type": "{config.ending_type.value}",
  "preserved_user_screenplay": false,
  "characters": [
    {{
      "character_id": "character_001",
      "name": "...",
      "age": 26,
      "role": "protagonista",
      "personality": "...",
      "physical_appearance": "...",
      "facial_features": "...",
      "eye_color": "...",
      "hairstyle": "...",
      "wardrobe": "...",
      "accessories": ["..."],
      "backstory": "...",
      "relationships": [{{"target_character_id": "character_002", "relation_type": "esposo", "description": "..."}}]
    }}
  ],
  "environments": [
    {{
      "environment_id": "env_001",
      "name": "...",
      "description": "...",
      "spatial_layout": "...",
      "architectural_style": "...",
      "lighting": "...",
      "permanent_elements": ["..."],
      "time_variants": ["night"]
    }}
  ],
  "episodes": [
    {{
      "episode_number": 1,
      "title": "...",
      "synopsis": "...",
      "target_duration_sec": {config.target_episode_duration_sec},
      "ending_type": "{config.ending_type.value}",
      "scenes": [
        {{
          "scene_id": "ep001_sc001",
          "episode_number": 1,
          "scene_number": 1,
          "environment_id": "env_001",
          "time_of_day": "night",
          "summary": "...",
          "emotional_beat": "...",
          "revelation": "...",
          "characters_present": ["character_001", "character_002"],
          "target_duration_sec": {config.target_episode_duration_sec},
          "dialogues": [
            {{
              "line_id": "ep001_sc001_dl001",
              "character_id": "character_001",
              "text": "...",
              "emotion": "sorpresa",
              "estimated_duration_sec": 4.0
            }}
          ]
        }}
      ]
    }}
  ]
}}"""


def _generate_with_qwen3(
    config: ProjectConfig,
    diagnostics: EnvironmentDiagnostics,
    model_manager: ModelManager,
) -> NarrativePackage:
    """Run real Qwen/Qwen3-4B inference via Hugging Face transformers."""
    import torch  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    model_id = config.models.llm_model_id or diagnostics.selected_models.get("llm", "Qwen/Qwen3-4B")
    dtype = get_preferred_torch_dtype(diagnostics.bf16_supported)

    def _load() -> tuple[Any, Any]:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        load_kwargs: dict[str, Any] = {"device_map": "auto"}
        if diagnostics.recommended_profile == ResourceProfile.LOW_VRAM and diagnostics.cuda_available:
            try:
                from transformers import BitsAndBytesConfig  # type: ignore

                load_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=dtype,
                    bnb_4bit_use_double_quant=True,
                )
            except Exception as exc:
                logger.warning("4-bit quantization unavailable (%s); falling back to %s.", exc, dtype)
                load_kwargs["torch_dtype"] = dtype
        else:
            load_kwargs["torch_dtype"] = dtype

        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
        return tokenizer, model

    prompt = _build_llm_prompt(config)
    with model_manager.load(model_id, _load) as (tokenizer, model):
        messages = [
            {"role": "system", "content": "Responde únicamente con JSON válido en español latinoamericano."},
            {"role": "user", "content": prompt},
        ]
        try:
            text_input = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            text_input = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        inputs = tokenizer([text_input], return_tensors="pt").to(model.device)
        torch.manual_seed(config.seed)
        with torch.inference_mode():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=2048,
                do_sample=True,
                temperature=0.6,
                top_p=0.9,
            )
        output_ids = generated_ids[0][len(inputs.input_ids[0]) :]
        decoded = tokenizer.decode(output_ids, skip_special_tokens=True)

    raw_dict = _extract_json_block(decoded)
    return NarrativePackage.model_validate(raw_dict)


def _generate_dry_run_narrative(config: ProjectConfig) -> NarrativePackage:
    """Deterministic structured narrative for local dry-run verification without GPU."""
    c1 = StoryCharacter(
        character_id="character_001",
        name="Hana Seo",
        age=26,
        role="protagonista",
        personality="trabajadora, noble, resiliente y directa",
        physical_appearance="mujer coreana adulta de 26 años, complexión delgada, porte sencillo y elegante",
        facial_features="rostro ovalado fotorrealista, expresión cálida y decidida, maquillaje muy natural",
        eye_color="castaño oscuro",
        hairstyle="cabello negro lacio hasta los hombros con flequillo ligero",
        wardrobe="abrigo beige modesto sobre blusa blanca de algodón y pantalón oscuro",
        accessories=["anillo de matrimonio plateado sencillo", "bolso de tela"],
        backstory="Trabaja largas jornadas en una cafetería de Seúl mientras apoya a su esposo creyendo que ambos luchan por salir adelante.",
        relationships=[
            CharacterRelationship(
                target_character_id="character_002",
                relation_type="esposo",
                description="Casada hace un año con Minho, a quien ama por su humildad y lealtad.",
            )
        ],
    )
    c2 = StoryCharacter(
        character_id="character_002",
        name="Minho Han",
        age=29,
        role="coprotagonista",
        personality="sereno, protector, discreto y leal",
        physical_appearance="hombre coreano adulto de 29 años, estatura alta, postura firme",
        facial_features="mandíbula definida, mirada profunda y serena, rasgos fotorrealistas",
        eye_color="castaño oscuro",
        hairstyle="cabello negro corto ligeramente peinado hacia un lado",
        wardrobe="suéter oscuro sencillo que contrasta con un reloj clásico oculto bajo la manga",
        accessories=["anillo de matrimonio plateado a juego", "sobre negro con sello corporativo"],
        backstory="Heredero secreto del Grupo Han, ocultó su fortuna para encontrar un amor sincero lejos de los intereses familiares.",
        relationships=[
            CharacterRelationship(
                target_character_id="character_001",
                relation_type="esposa",
                description="Ama profundamente a Hana y está dispuesto a enfrentar a su familia por ella.",
            )
        ],
    )

    env = StoryEnvironmentSeed(
        environment_id="env_001",
        name="Lobby del Hotel Imperial de Seúl",
        description="Vestíbulo lujoso de mármol cálido y ventanales nocturnos con luces de la ciudad de Seúl reflejadas.",
        spatial_layout="Pasillo central amplio con columnas de mármol, lámparas de araña modernas y ventanal panorámico al fondo.",
        architectural_style="lujo contemporáneo coreano de alta gama",
        lighting="iluminación nocturna cinematográfica cálida con reflejos dorados y bokeh urbano",
        permanent_elements=[
            "columnas de mármol crema",
            "ventanales altos con vista nocturna a Seúl",
            "iluminación cálida empotrada",
        ],
        time_variants=["night"],
    )

    episodes: list[StoryEpisode] = []
    for ep_num in range(1, config.num_episodes + 1):
        dialogues = [
            DialogueLine(
                line_id=f"ep{ep_num:03d}_sc001_dl001",
                character_id="character_001",
                text="Minho, ¿por qué todos los directivos te llaman señor heredero?",
                emotion="sorpresa y confusión",
                estimated_duration_sec=4.2,
            ),
            DialogueLine(
                line_id=f"ep{ep_num:03d}_sc001_dl002",
                character_id="character_002",
                text="Hana, te oculté quién soy porque quería que me amaras de verdad.",
                emotion="vulnerabilidad y sinceridad",
                estimated_duration_sec=4.5,
            ),
            DialogueLine(
                line_id=f"ep{ep_num:03d}_sc001_dl003",
                character_id="character_001",
                text="Tu familia me pidió que firme el divorcio esta misma noche.",
                emotion="dolor contenido y firmeza",
                estimated_duration_sec=4.3,
            ),
            DialogueLine(
                line_id=f"ep{ep_num:03d}_sc001_dl004",
                character_id="character_002",
                text="Prefiero renunciar a toda la fortuna antes que perderte a ti.",
                emotion="determinación apasionada",
                estimated_duration_sec=4.2,
            ),
        ]
        scene = StoryScene(
            scene_id=f"ep{ep_num:03d}_sc001",
            episode_number=ep_num,
            scene_number=1,
            environment_id=env.environment_id,
            time_of_day="night",
            summary=(
                "En el lujoso lobby donde Hana realiza una entrega, descubre que su humilde esposo Minho "
                "es el heredero secreto del Grupo Han justo cuando su familia exige separarlos."
            ),
            emotional_beat="revelación impactante y promesa de lealtad",
            revelation="Minho es el heredero secreto del Grupo Han y su familia exige el divorcio.",
            characters_present=["character_001", "character_002"],
            dialogues=dialogues,
            target_duration_sec=float(config.target_episode_duration_sec),
        )
        episodes.append(
            StoryEpisode(
                episode_number=ep_num,
                title=f"{config.title} — Episodio {ep_num}",
                synopsis=scene.summary,
                target_duration_sec=float(config.target_episode_duration_sec),
                ending_type=config.ending_type,
                scenes=[scene],
            )
        )

    return NarrativePackage(
        novel_id=config.novel_id,
        title=config.title,
        synopsis=config.input.content.strip(),
        genre=config.genre,
        central_theme=config.theme or "El amor verdadero frente al poder y el dinero",
        narrative_conflict="La familia empresarial de Minho intenta comprar y destruir su matrimonio con Hana.",
        story_arc="Descubrimiento de la identidad secreta, ultimátum familiar y decisión definitiva por el amor.",
        cultural_setting=config.cultural_setting,
        era=config.era,
        language=config.language,
        language_variant=config.language_variant,
        ending_type=config.ending_type,
        preserved_user_screenplay=False,
        characters=[c1, c2][: config.max_main_characters],
        environments=[env],
        episodes=episodes,
    )


def run_narrative_stage(
    config: ProjectConfig,
    project_dir: Path,
    diagnostics: EnvironmentDiagnostics,
    model_manager: ModelManager,
    dry_run: bool = False,
) -> NarrativePackage:
    """Execute Stage 1 and persist synopsis.json, characters.json, and screenplay.json."""
    if config.input.type == InputType.SCREENPLAY and not config.input.allow_screenplay_edits:
        logger.info("Preserving user-supplied screenplay dialogues and events verbatim.")
        narrative = _parse_user_screenplay(config)
    elif dry_run:
        logger.info("Running Stage 1 in dry-run mode (structured template without LLM download).")
        narrative = _generate_dry_run_narrative(config)
    else:
        narrative = _generate_with_qwen3(config, diagnostics, model_manager)

    # Enforce character cap and consistent duration estimates
    narrative.characters = narrative.characters[: config.max_main_characters]
    for ep in narrative.episodes:
        for sc in ep.scenes:
            for dl in sc.dialogues:
                dl.estimated_duration_sec = estimate_dialogue_duration_sec(dl.text)

    story_dir = project_dir / "story"
    atomic_write_json(
        story_dir / "synopsis.json",
        {
            "novel_id": narrative.novel_id,
            "title": narrative.title,
            "synopsis": narrative.synopsis,
            "genre": narrative.genre,
            "central_theme": narrative.central_theme,
            "narrative_conflict": narrative.narrative_conflict,
            "story_arc": narrative.story_arc,
            "cultural_setting": narrative.cultural_setting,
            "era": narrative.era,
            "ending_type": narrative.ending_type.value,
            "preserved_user_screenplay": narrative.preserved_user_screenplay,
        },
    )
    atomic_write_json(
        story_dir / "characters.json",
        [c.model_dump(mode="json") for c in narrative.characters],
    )
    atomic_write_json(story_dir / "screenplay.json", narrative)
    return narrative
