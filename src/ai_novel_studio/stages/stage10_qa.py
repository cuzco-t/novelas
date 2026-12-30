"""Stage 10: Automated Quality Assurance (Faster-Whisper WER/CER, audio, video, visual consistency)."""

from __future__ import annotations

import json
import logging
import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from PIL import Image

from ai_novel_studio.config import ProjectConfig
from ai_novel_studio.persistence import atomic_write_json
from ai_novel_studio.resource_manager import ModelManager
from ai_novel_studio.schemas import (
    EpisodeStoryboard,
    EnvironmentDiagnostics,
    ProductionBible,
    QualityReport,
    ShotQAResult,
    ShotSpec,
)

logger = logging.getLogger(__name__)


def _normalize_text_es(text: str) -> str:
    cleaned = re.sub(r"[^\w\sáéíóúñü]", "", text.lower(), flags=re.UNICODE)
    return re.sub(r"\s+", " ", cleaned).strip()


def _levenshtein(seq_a: list[str] | str, seq_b: list[str] | str) -> int:
    m, n = len(seq_a), len(seq_b)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        curr = [i] + [0] * n
        for j in range(1, n + 1):
            cost = 0 if seq_a[i - 1] == seq_b[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[n]


def compute_wer_cer(reference: str, hypothesis: str) -> tuple[float, float]:
    """Compute exact Word Error Rate (WER) and Character Error Rate (CER)."""
    ref_norm = _normalize_text_es(reference)
    hyp_norm = _normalize_text_es(hypothesis)
    ref_words = ref_norm.split()
    hyp_words = hyp_norm.split()
    wer = _levenshtein(ref_words, hyp_words) / max(1, len(ref_words))
    cer = _levenshtein(ref_norm, hyp_norm) / max(1, len(ref_norm))
    return round(min(1.0, wer), 4), round(min(1.0, cer), 4)


def inspect_audio_file(wav_path: Path) -> tuple[float, float, float]:
    """Return (duration_sec, rms_db, peak_db) from a WAV file."""
    data, sr = sf.read(str(wav_path), dtype="float32")
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    duration = float(len(data) / sr) if sr > 0 else 0.0
    rms = float(np.sqrt(np.mean(np.square(data))) + 1e-12)
    peak = float(np.max(np.abs(data)) + 1e-12)
    return round(duration, 3), round(float(20.0 * np.log10(rms)), 2), round(float(20.0 * np.log10(peak)), 2)


def probe_video_file(video_path: Path) -> tuple[float | None, str | None]:
    """Return (duration_sec, 'WxH') using ffprobe or OpenCV without fabricating values."""
    try:
        res = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height:format=duration",
                "-of",
                "json",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
        )
        if res.returncode == 0 and res.stdout.strip():
            payload = json.loads(res.stdout)
            streams = payload.get("streams", [])
            fmt = payload.get("format", {})
            dur = float(fmt["duration"]) if "duration" in fmt else None
            resolution = (
                f"{streams[0]['width']}x{streams[0]['height']}"
                if streams and "width" in streams[0] and "height" in streams[0]
                else None
            )
            return (round(dur, 3) if dur is not None else None), resolution
    except Exception:
        pass

    try:
        import cv2  # type: ignore

        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
            cap.release()
            dur = round(frames / fps, 3) if fps > 0 and frames > 0 else None
            return dur, f"{w}x{h}" if w > 0 and h > 0 else None
    except Exception:
        pass

    return None, None


def compute_rgb_histogram_similarity(img_a_path: Path, img_b_path: Path) -> float:
    """Compute cosine similarity between normalized 3D RGB histograms (transparent real metric)."""
    a = np.asarray(Image.open(img_a_path).convert("RGB").resize((128, 128)), dtype=np.float32)
    b = np.asarray(Image.open(img_b_path).convert("RGB").resize((128, 128)), dtype=np.float32)
    hist_a = np.concatenate([np.histogram(a[:, :, c], bins=32, range=(0, 256))[0] for c in range(3)]).astype(
        np.float32
    )
    hist_b = np.concatenate([np.histogram(b[:, :, c], bins=32, range=(0, 256))[0] for c in range(3)]).astype(
        np.float32
    )
    denom = float(np.linalg.norm(hist_a) * np.linalg.norm(hist_b)) + 1e-12
    return round(float(np.dot(hist_a, hist_b) / denom), 4)


def _transcribe_with_faster_whisper(
    wav_paths: dict[str, Path],
    config: ProjectConfig,
    diagnostics: EnvironmentDiagnostics,
    model_manager: ModelManager,
) -> dict[str, str]:
    """Transcribe all dialogue WAVs using SYSTRAN/faster-whisper."""
    if not wav_paths:
        return {}
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError:
        logger.warning("faster-whisper not installed; skipping ASR WER/CER verification.")
        return {}

    def _load_wav_16k_mono(wav_path: Path) -> np.ndarray:
        audio, sr = sf.read(str(wav_path), dtype="float32")
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)
        if sr != 16000 and len(audio) > 0:
            # Linear resample to 16 kHz required by Whisper without relying on PyAV
            target_len = max(1, int(round(len(audio) * 16000.0 / sr)))
            x_old = np.linspace(0.0, 1.0, len(audio), endpoint=False)
            x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
            audio = np.interp(x_new, x_old, audio).astype(np.float32)
        return np.ascontiguousarray(audio, dtype=np.float32)

    def _run_transcribe(dev: str, ctype: str) -> dict[str, str]:
        def _load() -> Any:
            return WhisperModel(config.models.whisper_model_size, device=dev, compute_type=ctype)

        out: dict[str, str] = {}
        with model_manager.load(f"faster-whisper-{config.models.whisper_model_size}-{dev}", _load) as model:
            for shot_id, path in wav_paths.items():
                audio_16k = _load_wav_16k_mono(path)
                segments, _ = model.transcribe(audio_16k, language=config.language, beam_size=3)
                out[shot_id] = " ".join(seg.text.strip() for seg in segments).strip()
        return out

    if diagnostics.cuda_available:
        try:
            return _run_transcribe("cuda", "float16")
        except RuntimeError as exc:
            logger.warning(
                "faster-whisper CUDA failed (%s; e.g. CUDA 13 vs libcublas.so.12). Falling back to CPU int8.",
                exc,
            )

    return _run_transcribe("cpu", "int8")


def run_qa_stage(
    config: ProjectConfig,
    bible: ProductionBible,
    storyboard: EpisodeStoryboard,
    project_dir: Path,
    diagnostics: EnvironmentDiagnostics,
    model_manager: ModelManager,
    dry_run: bool = False,
    regenerated_shots: int = 0,
) -> QualityReport:
    """Execute Stage 10 automated checks on a single episode storyboard."""
    dialogue_wavs: dict[str, Path] = {}
    for shot in storyboard.shots:
        if shot.dialogue_text and shot.dialogue_wav_path and Path(shot.dialogue_wav_path).exists():
            dialogue_wavs[shot.shot_id] = Path(shot.dialogue_wav_path)

    transcripts: dict[str, str] = {}
    limitations: list[str] = []
    if not dry_run and dialogue_wavs:
        transcripts = _transcribe_with_faster_whisper(dialogue_wavs, config, diagnostics, model_manager)
        if not transcripts:
            limitations.append(
                "faster-whisper not available in runtime; WER/CER were not computed."
            )
    elif dry_run:
        limitations.append(
            "Dry-run mode: synthetic tone WAVs cannot be transcribed as speech; WER/CER omitted rather than fabricated."
        )

    shot_results: list[ShotQAResult] = []
    wer_values: list[float] = []
    cer_values: list[float] = []
    actual_total_dur = 0.0

    for shot in storyboard.shots:
        issues: list[str] = []

        # Reference integrity checks
        if shot.environment_id not in bible.environments:
            issues.append(f"Unknown environment reference: {shot.environment_id}")
        for cid in shot.characters_present:
            if cid not in bible.characters:
                issues.append(f"Unknown character reference: {cid}")
        if shot.speaking_character_id and shot.speaking_character_id not in bible.characters:
            issues.append(f"Unknown speaking character: {shot.speaking_character_id}")

        # Image check
        img_exists = bool(shot.initial_image_path and Path(shot.initial_image_path).exists())
        if not img_exists:
            issues.append("Missing initial scene image.")

        # Visual consistency check (real histogram cosine metric, never fabricated)
        vis_score: float | None = None
        vis_method: str | None = None
        if config.qa.enable_visual_consistency_check and img_exists and shot.characters_present:
            primary_cid = shot.speaking_character_id or shot.characters_present[0]
            ref_str = bible.characters.get(primary_cid).visual_references.get("frontal") if primary_cid in bible.characters else None
            if ref_str and Path(ref_str).exists():
                vis_score = compute_rgb_histogram_similarity(Path(ref_str), Path(shot.initial_image_path))  # type: ignore[arg-type]
                vis_method = "rgb_histogram_cosine"

        # Audio check
        audio_exists = False
        audio_dur: float | None = None
        rms_db: float | None = None
        peak_db: float | None = None
        clipping = False
        unexpected_silence = False
        wer: float | None = None
        cer: float | None = None
        transcribed: str | None = None

        if shot.dialogue_text:
            if shot.dialogue_wav_path and Path(shot.dialogue_wav_path).exists():
                audio_exists = True
                audio_dur, rms_db, peak_db = inspect_audio_file(Path(shot.dialogue_wav_path))
                clipping = peak_db >= config.qa.clipping_threshold_db
                unexpected_silence = rms_db <= config.qa.silence_threshold_db
                if clipping:
                    issues.append(f"Audio clipping detected (peak {peak_db:.2f} dB).")
                if unexpected_silence:
                    issues.append(f"Unexpected silence in dialogue (RMS {rms_db:.2f} dB).")
                if shot.shot_id in transcripts:
                    transcribed = transcripts[shot.shot_id]
                    wer, cer = compute_wer_cer(shot.dialogue_text, transcribed)
                    wer_values.append(wer)
                    cer_values.append(cer)
                    if wer > config.qa.max_wer:
                        issues.append(f"Dialogue WER too high ({wer:.2f} > {config.qa.max_wer:.2f}).")
            else:
                issues.append("Missing dialogue WAV file for speaking shot.")

        # Video check
        video_exists = bool(shot.video_clip_path and Path(shot.video_clip_path).exists() and Path(shot.video_clip_path).stat().st_size > 0)
        video_dur: float | None = None
        video_res: str | None = None
        if video_exists:
            video_dur, video_res = probe_video_file(Path(shot.video_clip_path))  # type: ignore[arg-type]
            if video_dur is not None and audio_dur is not None and video_dur + 0.25 < audio_dur:
                issues.append(
                    f"Video clip ({video_dur:.2f}s) shorter than dialogue audio ({audio_dur:.2f}s)."
                )
            actual_total_dur += video_dur or audio_dur or shot.estimated_duration_sec
        else:
            issues.append("Missing or empty video clip file.")

        if shot.lip_sync_limitation and shot.lip_sync_limitation not in limitations:
            limitations.append(shot.lip_sync_limitation)

        shot_results.append(
            ShotQAResult(
                shot_id=shot.shot_id,
                passed=len(issues) == 0,
                audio_exists=audio_exists,
                audio_duration_sec=audio_dur,
                audio_rms_db=rms_db,
                audio_peak_db=peak_db,
                audio_clipping=clipping,
                audio_unexpected_silence=unexpected_silence,
                expected_dialogue=shot.dialogue_text,
                transcribed_dialogue=transcribed,
                wer=wer,
                cer=cer,
                image_exists=img_exists,
                video_exists=video_exists,
                video_duration_sec=video_dur,
                video_resolution=video_res,
                visual_consistency_score=vis_score,
                visual_consistency_method=vis_method,
                lip_sync_applied=shot.lip_sync_applied,
                issues=issues,
            )
        )

    passed_count = sum(1 for r in shot_results if r.passed)
    report = QualityReport(
        novel_id=config.novel_id,
        episode_number=storyboard.episode_number,
        overall_passed=passed_count == len(shot_results) and len(shot_results) > 0,
        total_shots=len(shot_results),
        passed_shots=passed_count,
        regenerated_shots=regenerated_shots,
        mean_wer=round(float(np.mean(wer_values)), 4) if wer_values else None,
        mean_cer=round(float(np.mean(cer_values)), 4) if cer_values else None,
        target_duration_sec=storyboard.target_duration_sec,
        actual_duration_sec=round(actual_total_dur, 3),
        duration_diff_sec=round(actual_total_dur - storyboard.target_duration_sec, 3),
        limitations=limitations,
        shot_results=shot_results,
    )

    report_path = project_dir / "reports" / "quality_report.json"
    atomic_write_json(report_path, report)
    return report
