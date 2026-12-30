"""Stage 6: Voice design (Qwen3-TTS VoiceDesign) and LatAm Spanish synthesis (Chatterbox / fallback)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from ai_novel_studio.config import ProjectConfig
from ai_novel_studio.persistence import atomic_write_json
from ai_novel_studio.resource_manager import ModelManager, get_preferred_torch_dtype
from ai_novel_studio.schemas import (
    EpisodeStoryboard,
    EnvironmentDiagnostics,
    ProductionBible,
)
from ai_novel_studio.stages.stage02_bible import save_production_bible

logger = logging.getLogger(__name__)

# Reference sample phrase in neutral Latin American Spanish for Qwen3-TTS VoiceDesign
VOICE_DESIGN_SAMPLE_ES = (
    "Hola, esta noche todo va a cambiar para siempre. Necesito que escuches la verdad con calma y sin miedo."
)


def measure_wav_metadata(wav_path: Path) -> tuple[float, int, float]:
    """Return (duration_sec, sample_rate, rms_db) for an existing WAV file."""
    data, sr = sf.read(str(wav_path), dtype="float32")
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    duration = float(len(data) / sr) if sr > 0 else 0.0
    rms = float(np.sqrt(np.mean(np.square(data))) + 1e-12)
    rms_db = float(20.0 * np.log10(rms))
    return round(duration, 3), int(sr), round(rms_db, 2)


def validate_voice_reference_for_chatterbox(wav_path: Path) -> tuple[bool, str]:
    """Verify that a VoiceDesign reference WAV is compatible with Chatterbox voice prompting."""
    if not wav_path.exists() or wav_path.stat().st_size == 0:
        return False, "Reference WAV file missing or empty."
    dur, sr, rms_db = measure_wav_metadata(wav_path)
    if sr < 16000:
        return False, f"Reference sample rate too low ({sr} Hz < 16000 Hz)."
    if dur < 1.5:
        return False, f"Reference audio too short ({dur:.2f}s < 1.5s)."
    if rms_db < -48.0:
        return False, f"Reference audio nearly silent (RMS {rms_db:.1f} dB)."
    return True, f"Valid reference ({dur:.2f}s, {sr} Hz, {rms_db:.1f} dB)."


def _write_wav_atomic(path: Path, samples: np.ndarray, sample_rate: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.wav")
    sf.write(str(tmp), samples.astype(np.float32), sample_rate, subtype="PCM_16")
    tmp.replace(path)
    return path


def _synthesize_dry_run_wav(path: Path, text: str, base_freq_hz: float, sample_rate: int = 24000) -> Path:
    """Generate a clean synthetic tone-modulated WAV solely for dry-run local tests."""
    words = max(2, len(text.split()))
    dur = max(2.2, min(6.0, words / 2.5 + 0.5))
    t = np.linspace(0.0, dur, int(sample_rate * dur), endpoint=False)
    envelope = np.sin(np.pi * np.clip(t / dur, 0.0, 1.0)) * (0.6 + 0.4 * np.sin(2 * np.pi * 3.0 * t))
    wave = 0.18 * envelope * np.sin(2 * np.pi * base_freq_hz * t)
    return _write_wav_atomic(path, wave, sample_rate)


def _design_voices_qwen3_tts(
    bible: ProductionBible,
    config: ProjectConfig,
    project_dir: Path,
    diagnostics: EnvironmentDiagnostics,
    model_manager: ModelManager,
) -> None:
    """Create persistent original synthetic reference voice per character with Qwen3-TTS VoiceDesign."""
    from qwen_tts import Qwen3TTSModel  # type: ignore

    model_id = config.models.voice_design_model_id or "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
    dtype = get_preferred_torch_dtype(diagnostics.bf16_supported)

    pending_chars = [
        char
        for char in bible.characters.values()
        if not (project_dir / "characters" / char.character_id / "voice.wav").exists()
    ]
    if not pending_chars:
        return

    def _load() -> Any:
        kwargs: dict[str, Any] = {
            "device_map": "cuda:0" if diagnostics.cuda_available else "cpu",
            "dtype": dtype,
        }
        if diagnostics.flash_attn_supported:
            kwargs["attn_implementation"] = "flash_attention_2"
        return Qwen3TTSModel.from_pretrained(model_id, **kwargs)

    with model_manager.load(model_id, _load) as tts_model:
        for char in pending_chars:
            out_wav = project_dir / "characters" / char.character_id / "voice.wav"
            wavs, sr = tts_model.generate_voice_design(
                text=VOICE_DESIGN_SAMPLE_ES,
                language="Spanish",
                instruct=char.voice_profile.voice_design_prompt,
            )
            _write_wav_atomic(out_wav, np.asarray(wavs[0], dtype=np.float32), int(sr))
            dur, real_sr, _ = measure_wav_metadata(out_wav)
            char.voice_profile.reference_wav_path = str(out_wav)
            char.voice_profile.sample_rate = real_sr
            char.voice_profile.reference_duration_sec = dur
            char.voice_profile.generator_model = model_id
            save_production_bible(bible, project_dir)


def _synthesize_dialogues_chatterbox(
    storyboards: list[EpisodeStoryboard],
    bible: ProductionBible,
    project_dir: Path,
    diagnostics: EnvironmentDiagnostics,
    model_manager: ModelManager,
) -> bool:
    """Synthesize dialogue WAVs with Chatterbox LatAm Spanish using character reference WAVs.

    Preserves Resemble AI's embedded provenance watermark without modification.
    Returns True on success, False if Chatterbox cannot run and fallback is needed.
    """
    try:
        from chatterbox.mtl_tts import ChatterboxMultilingualTTS  # type: ignore
    except ImportError as exc:
        logger.warning("chatterbox-tts not installed (%s); falling back to Qwen3-TTS standalone.", exc)
        return False

    device = "cuda" if diagnostics.cuda_available else "cpu"

    # Verify reference compatibility before loading Chatterbox
    for char in bible.characters.values():
        ref = char.voice_profile.reference_wav_path
        if ref:
            ok, msg = validate_voice_reference_for_chatterbox(Path(ref))
            if not ok:
                logger.warning("Voice reference for %s failed Chatterbox check: %s", char.character_id, msg)
                return False

    def _load() -> Any:
        return ChatterboxMultilingualTTS.from_pretrained(device=device)

    with model_manager.load("ResembleAI/Chatterbox-Multilingual-es-mx-latam", _load) as model:
        sr = int(getattr(model, "sr", 24000))
        for sb in storyboards:
            ep_dir = project_dir / "episodes" / f"episode_{sb.episode_number:03d}"
            for shot in sb.shots:
                if not shot.dialogue_text or not shot.speaking_character_id:
                    continue
                out_wav = ep_dir / "dialogues" / f"{shot.shot_id}.wav"
                if not out_wav.exists():
                    char = bible.characters.get(shot.speaking_character_id)
                    ref_path = char.voice_profile.reference_wav_path if char else None
                    gen_kwargs: dict[str, Any] = {}
                    if ref_path:
                        gen_kwargs["audio_prompt_path"] = ref_path
                    try:
                        wav_tensor = model.generate(shot.dialogue_text, language_id="es", **gen_kwargs)
                    except TypeError:
                        wav_tensor = model.generate(shot.dialogue_text, **gen_kwargs)
                    wav_np = wav_tensor.detach().cpu().numpy().squeeze()
                    _write_wav_atomic(out_wav, wav_np, sr)

                dur, _, _ = measure_wav_metadata(out_wav)
                shot.dialogue_wav_path = str(out_wav)
                shot.actual_audio_duration_sec = dur
            atomic_write_json(ep_dir / "storyboard.json", sb)
    return True


def _synthesize_dialogues_qwen3_fallback(
    storyboards: list[EpisodeStoryboard],
    bible: ProductionBible,
    config: ProjectConfig,
    project_dir: Path,
    diagnostics: EnvironmentDiagnostics,
    model_manager: ModelManager,
) -> None:
    """Standalone Qwen3-TTS VoiceDesign synthesis fallback when Chatterbox is disabled or incompatible."""
    from qwen_tts import Qwen3TTSModel  # type: ignore

    model_id = config.models.voice_design_model_id or "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign"
    dtype = get_preferred_torch_dtype(diagnostics.bf16_supported)

    def _load() -> Any:
        kwargs: dict[str, Any] = {
            "device_map": "cuda:0" if diagnostics.cuda_available else "cpu",
            "dtype": dtype,
        }
        if diagnostics.flash_attn_supported:
            kwargs["attn_implementation"] = "flash_attention_2"
        return Qwen3TTSModel.from_pretrained(model_id, **kwargs)

    with model_manager.load(model_id, _load) as tts_model:
        for sb in storyboards:
            ep_dir = project_dir / "episodes" / f"episode_{sb.episode_number:03d}"
            for shot in sb.shots:
                if not shot.dialogue_text or not shot.speaking_character_id:
                    continue
                out_wav = ep_dir / "dialogues" / f"{shot.shot_id}.wav"
                if not out_wav.exists():
                    char = bible.characters.get(shot.speaking_character_id)
                    instruct = (
                        f"{char.voice_profile.voice_design_prompt} Emoción actual: {shot.emotion}."
                        if char
                        else f"Voz cinematográfica en español latinoamericano, emoción: {shot.emotion}."
                    )
                    wavs, sr = tts_model.generate_voice_design(
                        text=shot.dialogue_text,
                        language="Spanish",
                        instruct=instruct,
                    )
                    _write_wav_atomic(out_wav, np.asarray(wavs[0], dtype=np.float32), int(sr))
                dur, _, _ = measure_wav_metadata(out_wav)
                shot.dialogue_wav_path = str(out_wav)
                shot.actual_audio_duration_sec = dur
            atomic_write_json(ep_dir / "storyboard.json", sb)


def run_voice_stage(
    config: ProjectConfig,
    bible: ProductionBible,
    storyboards: list[EpisodeStoryboard],
    project_dir: Path,
    diagnostics: EnvironmentDiagnostics,
    model_manager: ModelManager,
    dry_run: bool = False,
) -> tuple[ProductionBible, list[EpisodeStoryboard]]:
    """Execute Stage 6: create character voice references and per-shot dialogue WAVs."""
    if dry_run:
        freqs = {"female": 310.0, "male": 165.0, "neutral": 230.0}
        for idx, char in enumerate(bible.characters.values()):
            ref_wav = project_dir / "characters" / char.character_id / "voice.wav"
            freq = freqs.get(char.voice_profile.vocal_gender, 220.0) + idx * 15.0
            if not ref_wav.exists():
                _synthesize_dry_run_wav(ref_wav, VOICE_DESIGN_SAMPLE_ES, freq)
            dur, sr, _ = measure_wav_metadata(ref_wav)
            char.voice_profile.reference_wav_path = str(ref_wav)
            char.voice_profile.sample_rate = sr
            char.voice_profile.reference_duration_sec = dur
            char.voice_profile.generator_model = "dry_run_synthetic"
        save_production_bible(bible, project_dir)

        for sb in storyboards:
            ep_dir = project_dir / "episodes" / f"episode_{sb.episode_number:03d}"
            for shot in sb.shots:
                if not shot.dialogue_text or not shot.speaking_character_id:
                    continue
                out_wav = ep_dir / "dialogues" / f"{shot.shot_id}.wav"
                char = bible.characters.get(shot.speaking_character_id)
                freq = freqs.get(char.voice_profile.vocal_gender, 220.0) if char else 220.0
                if not out_wav.exists():
                    _synthesize_dry_run_wav(out_wav, shot.dialogue_text, freq)
                dur, _, _ = measure_wav_metadata(out_wav)
                shot.dialogue_wav_path = str(out_wav)
                shot.actual_audio_duration_sec = dur
            atomic_write_json(ep_dir / "storyboard.json", sb)
        return bible, storyboards

    # Real GPU execution
    _design_voices_qwen3_tts(bible, config, project_dir, diagnostics, model_manager)

    used_chatterbox = False
    if config.models.voice_synth_backend == "chatterbox":
        used_chatterbox = _synthesize_dialogues_chatterbox(
            storyboards, bible, project_dir, diagnostics, model_manager
        )

    if not used_chatterbox:
        logger.info("Synthesizing dialogue tracks using Qwen3-TTS standalone backend.")
        _synthesize_dialogues_qwen3_fallback(
            storyboards, bible, config, project_dir, diagnostics, model_manager
        )

    return bible, storyboards
