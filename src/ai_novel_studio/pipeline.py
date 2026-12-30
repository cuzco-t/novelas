"""End-to-end pipeline orchestrator with resumability, caching, metrics, and shot regeneration."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from ai_novel_studio.config import ProjectConfig, load_config, save_config
from ai_novel_studio.licenses import export_licenses_report
from ai_novel_studio.persistence import (
    ManifestManager,
    atomic_write_json,
    atomic_write_text,
    compute_dict_hash,
    ensure_project_structure,
    get_directory_size_mb,
    read_json_model,
    restore_from_drive,
    sync_to_drive,
)
from ai_novel_studio.resource_manager import ModelManager, get_peak_vram_gb
from ai_novel_studio.schemas import (
    EpisodeSoundtrackPlan,
    EpisodeStoryboard,
    EnvironmentDiagnostics,
    NarrativePackage,
    PerformanceReport,
    ProductionBible,
    QualityReport,
    StageStatus,
)
from ai_novel_studio.stages.stage00_diagnostics import run_diagnostics
from ai_novel_studio.stages.stage01_narrative import run_narrative_stage
from ai_novel_studio.stages.stage02_bible import build_production_bible
from ai_novel_studio.stages.stage03_characters import run_character_design_stage
from ai_novel_studio.stages.stage04_environments import run_environment_design_stage
from ai_novel_studio.stages.stage05_storyboard import build_episode_storyboards
from ai_novel_studio.stages.stage06_voices import run_voice_stage
from ai_novel_studio.stages.stage07_scene_images import run_scene_images_stage
from ai_novel_studio.stages.stage08_video import run_video_stage
from ai_novel_studio.stages.stage09_audio_sfx import run_audio_sfx_stage
from ai_novel_studio.stages.stage10_qa import run_qa_stage
from ai_novel_studio.stages.stage11_postprod import run_postprod_stage

logger = logging.getLogger(__name__)

ORDERED_STAGES = [
    "stage00_diagnostics",
    "stage01_narrative",
    "stage02_bible",
    "stage03_characters",
    "stage04_environments",
    "stage05_storyboard",
    "stage06_voices",
    "stage07_scene_images",
    "stage08_video",
    "stage09_audio_sfx",
    "stage10_qa",
    "stage11_postprod",
]


def _setup_logging(project_dir: Path) -> None:
    log_file = project_dir / "logs" / "pipeline.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_file, encoding="utf-8")],
        force=True,
    )


def _resolve_dry_run(config: ProjectConfig, diagnostics: EnvironmentDiagnostics) -> bool:
    if config.execution_mode == "dry_run":
        return True
    if config.execution_mode == "gpu":
        return False
    return not diagnostics.can_run_gpu_pipeline


def _write_performance_reports(
    config: ProjectConfig,
    project_dir: Path,
    manifest_mgr: ManifestManager,
    clip_timings: list[float],
    qa_report: QualityReport | None,
    total_elapsed: float,
    total_regenerations: int,
    max_vram_gb: float,
    limitations: list[str],
) -> PerformanceReport:
    stages = manifest_mgr.manifest.stages
    stage_timings = {name: rec.elapsed_sec for name, rec in stages.items()}
    completed_stages = [rec for rec in stages.values() if rec.status == StageStatus.COMPLETED]
    cache_hits = sum(1 for rec in completed_stages if rec.cache_hit)
    cache_reuse_pct = round((cache_hits / max(1, len(completed_stages))) * 100.0, 2)
    shots_pct = (
        round((qa_report.passed_shots / max(1, qa_report.total_shots)) * 100.0, 2)
        if qa_report
        else 0.0
    )

    perf = PerformanceReport(
        novel_id=config.novel_id,
        total_elapsed_sec=round(total_elapsed, 3),
        stage_timings_sec=stage_timings,
        average_clip_generation_sec=(
            round(sum(clip_timings) / len(clip_timings), 3) if clip_timings else None
        ),
        peak_vram_gb=round(max_vram_gb, 3),
        storage_usage_mb=get_directory_size_mb(project_dir),
        shots_succeeded_pct=shots_pct,
        total_regenerations=total_regenerations,
        cache_reuse_pct=cache_reuse_pct,
        mean_wer=qa_report.mean_wer if qa_report else None,
        mean_cer=qa_report.mean_cer if qa_report else None,
        duration_diff_sec=qa_report.duration_diff_sec if qa_report else None,
        errors_and_limitations=limitations,
    )
    atomic_write_json(project_dir / "reports" / "performance_report.json", perf)

    md_lines = [
        f"# Informe de Rendimiento y Calidad — `{config.novel_id}`",
        "",
        f"- **Tiempo total:** {perf.total_elapsed_sec:.2f} s",
        f"- **Consumo máximo de VRAM:** {perf.peak_vram_gb:.2f} GB",
        f"- **Almacenamiento usado:** {perf.storage_usage_mb:.2f} MB",
        f"- **Escenas aprobadas en QA:** {perf.shots_succeeded_pct:.1f}%",
        f"- **Regeneraciones:** {perf.total_regenerations}",
        f"- **Reutilización de caché por etapa:** {perf.cache_reuse_pct:.1f}%",
        f"- **Tiempo promedio por clip:** {perf.average_clip_generation_sec if perf.average_clip_generation_sec is not None else 'N/A'} s",
        f"- **WER medio:** {perf.mean_wer if perf.mean_wer is not None else 'N/A (no calculado)'}",
        f"- **CER medio:** {perf.mean_cer if perf.mean_cer is not None else 'N/A (no calculado)'}",
        f"- **Diferencia duración objetivo vs real:** {perf.duration_diff_sec if perf.duration_diff_sec is not None else 'N/A'} s",
        "",
        "## Tiempos por etapa",
        "",
        "| Etapa | Estado | Tiempo (s) | Caché |",
        "|---|---|---|---|",
    ]
    for name, rec in stages.items():
        md_lines.append(f"| `{name}` | `{rec.status.value}` | {rec.elapsed_sec:.2f} | {'Sí' if rec.cache_hit else 'No'} |")

    if limitations:
        md_lines.extend(["", "## Errores y limitaciones detectadas", ""])
        for lim in limitations:
            md_lines.append(f"- {lim}")

    atomic_write_text(project_dir / "reports" / "performance_summary.md", "\n".join(md_lines) + "\n")
    return perf


def _sync_if_configured(project_dir: Path, config: ProjectConfig) -> None:
    if config.drive_sync_dir:
        try:
            sync_to_drive(project_dir, config.drive_sync_dir)
        except Exception as exc:
            logger.warning("Drive sync failed (non-fatal): %s", exc)


def generate_novel(
    config_path: str | Path,
    resume: bool = True,
    stop_after_stage: str | None = None,
) -> dict[str, Any]:
    """Main entry point: execute the full AI Novel Studio pipeline with resumability."""
    pipeline_t0 = time.perf_counter()
    config = load_config(config_path)
    project_dir = config.project_dir
    if resume and config.drive_sync_dir and not (project_dir / "manifest.json").exists():
        if restore_from_drive(project_dir, config.drive_sync_dir):
            logger.info("Restored existing project state from Google Drive into %s", project_dir)
    ensure_project_structure(project_dir, config.num_episodes)
    _setup_logging(project_dir)

    # Persist resolved config inside project directory
    save_config(config, project_dir / "config.yaml")
    config_hash = compute_dict_hash(config.model_dump(mode="json"))

    # Stage 0: Diagnostics (always run to know current session hardware)
    t0 = time.perf_counter()
    diag_path = project_dir / "reports" / "diagnostics.json"
    diagnostics = run_diagnostics(
        storage_dir=project_dir,
        requested_profile=config.resource_profile,
        report_path=diag_path,
    )
    dry_run = _resolve_dry_run(config, diagnostics)
    if dry_run and config.execution_mode == "auto":
        logger.warning(
            "No suitable CUDA GPU detected in current session. Running in dry_run mode for structural validation."
        )

    manifest_mgr = ManifestManager(
        project_dir=project_dir,
        novel_id=config.novel_id,
        config_path=str(Path(config_path).resolve()),
        config_hash=config_hash,
        resource_profile=diagnostics.recommended_profile,
    )
    manifest_mgr.mark_running(
        "stage00_diagnostics",
        input_hash=config_hash,
        config_hash=config_hash,
        inputs={"requested_profile": config.resource_profile.value},
    )
    manifest_mgr.mark_completed(
        "stage00_diagnostics",
        outputs={"diagnostics": str(diag_path), "profile": diagnostics.recommended_profile.value},
        elapsed_sec=time.perf_counter() - t0,
    )

    if stop_after_stage == "stage00_diagnostics":
        return {"diagnostics": diagnostics, "project_dir": str(project_dir)}

    model_manager = ModelManager(bf16_supported=diagnostics.bf16_supported)
    limitations: list[str] = list(diagnostics.warnings)
    if dry_run:
        limitations.append(
            "Ejecución en modo dry_run (sin GPU Colab): los artefactos visuales/vocales son marcadores "
            "sintéticos para validación local; ejecutar en Google Colab GPU para generación real."
        )

    # Stage 1: Narrative
    s1_hash = compute_dict_hash(
        {
            "input": config.input.model_dump(mode="json"),
            "title": config.title,
            "genre": config.genre,
            "num_episodes": config.num_episodes,
            "target_duration": config.target_episode_duration_sec,
            "max_chars": config.max_main_characters,
            "seed": config.seed,
            "dry_run": dry_run,
        }
    )
    screenplay_path = project_dir / "story" / "screenplay.json"
    if resume and manifest_mgr.can_reuse_stage("stage01_narrative", s1_hash, config_hash, [screenplay_path]):
        logger.info("[CACHE HIT] stage01_narrative")
        manifest_mgr.mark_cache_hit("stage01_narrative")
        narrative = read_json_model(screenplay_path, NarrativePackage)
    else:
        t0 = time.perf_counter()
        manifest_mgr.mark_running(
            "stage01_narrative",
            input_hash=s1_hash,
            config_hash=config_hash,
            inputs={"input_type": config.input.type.value},
            model_name=diagnostics.selected_models.get("llm"),
            seed=config.seed,
        )
        try:
            narrative = run_narrative_stage(config, project_dir, diagnostics, model_manager, dry_run=dry_run)
            manifest_mgr.mark_completed(
                "stage01_narrative",
                outputs={"screenplay": str(screenplay_path)},
                elapsed_sec=time.perf_counter() - t0,
                peak_vram_gb=get_peak_vram_gb(),
            )
            _sync_if_configured(project_dir, config)
        except Exception as exc:
            manifest_mgr.mark_failed("stage01_narrative", str(exc), time.perf_counter() - t0)
            raise

    if stop_after_stage == "stage01_narrative":
        return {"narrative": narrative, "project_dir": str(project_dir)}

    # Stage 2: Production Bible
    bible_path = project_dir / "production_bible.json"
    s2_hash = compute_dict_hash({"narrative": narrative.model_dump(mode="json"), "style": config.cinematic_style})
    if resume and manifest_mgr.can_reuse_stage("stage02_bible", s2_hash, config_hash, [bible_path]):
        logger.info("[CACHE HIT] stage02_bible")
        manifest_mgr.mark_cache_hit("stage02_bible")
        bible = read_json_model(bible_path, ProductionBible)
    else:
        t0 = time.perf_counter()
        manifest_mgr.mark_running("stage02_bible", s2_hash, config_hash, inputs={"screenplay": str(screenplay_path)})
        bible = build_production_bible(config, narrative, project_dir)
        manifest_mgr.mark_completed(
            "stage02_bible",
            outputs={"production_bible": str(bible_path)},
            elapsed_sec=time.perf_counter() - t0,
        )
        _sync_if_configured(project_dir, config)

    if stop_after_stage == "stage02_bible":
        return {"bible": bible, "project_dir": str(project_dir)}

    # Stage 3: Characters
    s3_hash = compute_dict_hash(
        {
            "chars": {k: v.model_dump(exclude={"visual_references", "voice_profile"}) for k, v in bible.characters.items()},
            "res": config.resolution.model_dump(),
            "seed": config.seed,
            "profile": diagnostics.recommended_profile.value,
            "dry_run": dry_run,
        }
    )
    char_frontals = [
        project_dir / "characters" / cid / "references" / "frontal.png" for cid in bible.characters
    ]
    if resume and manifest_mgr.can_reuse_stage("stage03_characters", s3_hash, config_hash, char_frontals):
        logger.info("[CACHE HIT] stage03_characters")
        manifest_mgr.mark_cache_hit("stage03_characters")
        bible = read_json_model(bible_path, ProductionBible)
    else:
        t0 = time.perf_counter()
        manifest_mgr.mark_running(
            "stage03_characters",
            s3_hash,
            config_hash,
            inputs={"characters": list(bible.characters.keys())},
            model_name=diagnostics.selected_models.get("image"),
            seed=config.seed,
        )
        try:
            bible = run_character_design_stage(config, bible, project_dir, diagnostics, model_manager, dry_run=dry_run)
            manifest_mgr.mark_completed(
                "stage03_characters",
                outputs={"references": {k: v.visual_references for k, v in bible.characters.items()}},
                elapsed_sec=time.perf_counter() - t0,
                peak_vram_gb=model_manager.max_observed_vram_gb,
            )
            _sync_if_configured(project_dir, config)
        except Exception as exc:
            manifest_mgr.mark_failed("stage03_characters", str(exc), time.perf_counter() - t0)
            raise

    if stop_after_stage == "stage03_characters":
        return {"bible": bible, "project_dir": str(project_dir)}

    # Stage 4: Environments
    s4_hash = compute_dict_hash(
        {
            "envs": {k: v.model_dump(exclude={"reference_images"}) for k, v in bible.environments.items()},
            "res": config.resolution.model_dump(),
            "seed": config.seed,
            "dry_run": dry_run,
        }
    )
    env_outputs = [
        project_dir / "environments" / eid / f"{(env.time_variants or ['day'])[0]}.png"
        for eid, env in bible.environments.items()
    ]
    if resume and manifest_mgr.can_reuse_stage("stage04_environments", s4_hash, config_hash, env_outputs):
        logger.info("[CACHE HIT] stage04_environments")
        manifest_mgr.mark_cache_hit("stage04_environments")
        bible = read_json_model(bible_path, ProductionBible)
    else:
        t0 = time.perf_counter()
        manifest_mgr.mark_running(
            "stage04_environments",
            s4_hash,
            config_hash,
            inputs={"environments": list(bible.environments.keys())},
            model_name=diagnostics.selected_models.get("image"),
            seed=config.seed,
        )
        try:
            bible = run_environment_design_stage(
                config, bible, project_dir, diagnostics, model_manager, dry_run=dry_run
            )
            manifest_mgr.mark_completed(
                "stage04_environments",
                outputs={"environments": {k: v.reference_images for k, v in bible.environments.items()}},
                elapsed_sec=time.perf_counter() - t0,
                peak_vram_gb=model_manager.max_observed_vram_gb,
            )
            _sync_if_configured(project_dir, config)
        except Exception as exc:
            manifest_mgr.mark_failed("stage04_environments", str(exc), time.perf_counter() - t0)
            raise

    if stop_after_stage == "stage04_environments":
        return {"bible": bible, "project_dir": str(project_dir)}

    # Stage 5: Storyboard
    sb_paths = [
        project_dir / "episodes" / f"episode_{ep.episode_number:03d}" / "storyboard.json"
        for ep in narrative.episodes
    ]
    s5_hash = compute_dict_hash({"screenplay_hash": s1_hash, "bible_hash": s2_hash})
    if resume and manifest_mgr.can_reuse_stage("stage05_storyboard", s5_hash, config_hash, sb_paths):
        logger.info("[CACHE HIT] stage05_storyboard")
        manifest_mgr.mark_cache_hit("stage05_storyboard")
        storyboards = [read_json_model(p, EpisodeStoryboard) for p in sb_paths]
    else:
        t0 = time.perf_counter()
        manifest_mgr.mark_running("stage05_storyboard", s5_hash, config_hash, inputs={"episodes": len(sb_paths)})
        storyboards = build_episode_storyboards(config, narrative, bible, project_dir)
        manifest_mgr.mark_completed(
            "stage05_storyboard",
            outputs={"storyboards": [str(p) for p in sb_paths]},
            elapsed_sec=time.perf_counter() - t0,
        )
        _sync_if_configured(project_dir, config)

    if stop_after_stage == "stage05_storyboard":
        return {"storyboards": storyboards, "project_dir": str(project_dir)}

    # Stage 6: Voices & Dialogue WAVs
    s6_hash = compute_dict_hash(
        {
            "dialogues": [[(s.shot_id, s.speaking_character_id, s.dialogue_text) for s in sb.shots] for sb in storyboards],
            "backend": config.models.voice_synth_backend,
            "dry_run": dry_run,
        }
    )
    voice_outputs = [project_dir / "characters" / cid / "voice.wav" for cid in bible.characters]
    for sb in storyboards:
        ep_dir = project_dir / "episodes" / f"episode_{sb.episode_number:03d}"
        for shot in sb.shots:
            if shot.dialogue_text:
                voice_outputs.append(ep_dir / "dialogues" / f"{shot.shot_id}.wav")

    if resume and manifest_mgr.can_reuse_stage("stage06_voices", s6_hash, config_hash, voice_outputs):
        logger.info("[CACHE HIT] stage06_voices")
        manifest_mgr.mark_cache_hit("stage06_voices")
        bible = read_json_model(bible_path, ProductionBible)
        storyboards = [read_json_model(p, EpisodeStoryboard) for p in sb_paths]
    else:
        t0 = time.perf_counter()
        manifest_mgr.mark_running(
            "stage06_voices",
            s6_hash,
            config_hash,
            inputs={"dialogue_shots": len(voice_outputs) - len(bible.characters)},
            model_name=f"{diagnostics.selected_models.get('voice_design')} + {diagnostics.selected_models.get('voice_synth')}",
            seed=config.seed,
        )
        try:
            bible, storyboards = run_voice_stage(
                config, bible, storyboards, project_dir, diagnostics, model_manager, dry_run=dry_run
            )
            manifest_mgr.mark_completed(
                "stage06_voices",
                outputs={"voice_files": len(voice_outputs)},
                elapsed_sec=time.perf_counter() - t0,
                peak_vram_gb=model_manager.max_observed_vram_gb,
            )
            _sync_if_configured(project_dir, config)
        except Exception as exc:
            manifest_mgr.mark_failed("stage06_voices", str(exc), time.perf_counter() - t0)
            raise

    if stop_after_stage == "stage06_voices":
        return {"storyboards": storyboards, "project_dir": str(project_dir)}

    # Stage 7: Scene Initial Images
    s7_hash = compute_dict_hash(
        {
            "prompts": [[(s.shot_id, s.visual_prompt) for s in sb.shots] for sb in storyboards],
            "res": config.resolution.model_dump(),
            "seed": config.seed,
            "dry_run": dry_run,
        }
    )
    img_outputs = [
        project_dir / "episodes" / f"episode_{sb.episode_number:03d}" / "images" / f"{s.shot_id}.png"
        for sb in storyboards
        for s in sb.shots
    ]
    if resume and manifest_mgr.can_reuse_stage("stage07_scene_images", s7_hash, config_hash, img_outputs):
        logger.info("[CACHE HIT] stage07_scene_images")
        manifest_mgr.mark_cache_hit("stage07_scene_images")
        storyboards = [read_json_model(p, EpisodeStoryboard) for p in sb_paths]
    else:
        t0 = time.perf_counter()
        manifest_mgr.mark_running(
            "stage07_scene_images",
            s7_hash,
            config_hash,
            inputs={"shots": len(img_outputs)},
            model_name=diagnostics.selected_models.get("image_edit"),
            seed=config.seed,
        )
        try:
            storyboards = run_scene_images_stage(
                config, bible, storyboards, project_dir, diagnostics, model_manager, dry_run=dry_run
            )
            manifest_mgr.mark_completed(
                "stage07_scene_images",
                outputs={"images": len(img_outputs)},
                elapsed_sec=time.perf_counter() - t0,
                peak_vram_gb=model_manager.max_observed_vram_gb,
            )
            _sync_if_configured(project_dir, config)
        except Exception as exc:
            manifest_mgr.mark_failed("stage07_scene_images", str(exc), time.perf_counter() - t0)
            raise

    if stop_after_stage == "stage07_scene_images":
        return {"storyboards": storyboards, "project_dir": str(project_dir)}

    # Stage 8: Video Generation
    s8_hash = compute_dict_hash(
        {
            "shots": [[(s.shot_id, s.motion_prompt, s.actual_audio_duration_sec) for s in sb.shots] for sb in storyboards],
            "fps": config.fps,
            "res": config.resolution.model_dump(),
            "profile": diagnostics.recommended_profile.value,
            "dry_run": dry_run,
        }
    )
    clip_outputs = [
        project_dir / "episodes" / f"episode_{sb.episode_number:03d}" / "clips" / f"{s.shot_id}.mp4"
        for sb in storyboards
        for s in sb.shots
    ]
    clip_timings: list[float] = []
    if resume and manifest_mgr.can_reuse_stage("stage08_video", s8_hash, config_hash, clip_outputs):
        logger.info("[CACHE HIT] stage08_video")
        manifest_mgr.mark_cache_hit("stage08_video")
        storyboards = [read_json_model(p, EpisodeStoryboard) for p in sb_paths]
    else:
        t0 = time.perf_counter()
        manifest_mgr.mark_running(
            "stage08_video",
            s8_hash,
            config_hash,
            inputs={"clips": len(clip_outputs)},
            model_name=diagnostics.selected_models.get("video"),
            seed=config.seed,
        )
        try:
            storyboards, clip_timings = run_video_stage(
                config, storyboards, project_dir, diagnostics, model_manager, dry_run=dry_run
            )
            manifest_mgr.mark_completed(
                "stage08_video",
                outputs={"clips": len(clip_outputs), "clip_timings_sec": clip_timings},
                elapsed_sec=time.perf_counter() - t0,
                peak_vram_gb=model_manager.max_observed_vram_gb,
            )
            _sync_if_configured(project_dir, config)
        except Exception as exc:
            manifest_mgr.mark_failed("stage08_video", str(exc), time.perf_counter() - t0)
            raise

    if stop_after_stage == "stage08_video":
        return {"storyboards": storyboards, "project_dir": str(project_dir)}

    # Stage 9: Music & SFX
    t0 = time.perf_counter()
    s9_hash = compute_dict_hash({"episodes": len(storyboards), "audio_lib": config.audio_library_dir})
    manifest_mgr.mark_running("stage09_audio_sfx", s9_hash, config_hash, inputs={"episodes": len(storyboards)})
    soundtrack_plans, audio_license_records = run_audio_sfx_stage(config, storyboards, project_dir)
    manifest_mgr.mark_completed(
        "stage09_audio_sfx",
        outputs={"plans": len(soundtrack_plans)},
        elapsed_sec=time.perf_counter() - t0,
    )

    # Export verified licenses report
    used_models = list(diagnostics.selected_models.values())
    export_licenses_report(
        project_dir / "reports" / "licenses.json",
        used_model_ids=used_models,
        extra_asset_records=audio_license_records,
    )

    if stop_after_stage == "stage09_audio_sfx":
        return {"soundtrack_plans": soundtrack_plans, "project_dir": str(project_dir)}

    # Stage 10: Quality Assurance + bounded regeneration of rejected shots
    t0 = time.perf_counter()
    manifest_mgr.mark_running(
        "stage10_qa",
        s8_hash,
        config_hash,
        inputs={"episodes": len(storyboards)},
        model_name=diagnostics.selected_models.get("whisper"),
    )
    total_regenerations = 0
    latest_qa: QualityReport | None = None
    for sb in storyboards:
        qa_rep = run_qa_stage(
            config, bible, sb, project_dir, diagnostics, model_manager, dry_run=dry_run
        )
        retries = 0
        while not qa_rep.overall_passed and retries < config.qa.max_retries_per_shot:
            failed_ids = {r.shot_id for r in qa_rep.shot_results if not r.passed}
            if not failed_ids:
                break
            retries += 1
            total_regenerations += len(failed_ids)
            logger.warning("Regenerating failed shots %s (attempt %d)", sorted(failed_ids), retries)
            run_video_stage(
                config,
                [sb],
                project_dir,
                diagnostics,
                model_manager,
                dry_run=dry_run,
                target_shot_ids=failed_ids,
                force_regenerate=True,
            )
            qa_rep = run_qa_stage(
                config,
                bible,
                sb,
                project_dir,
                diagnostics,
                model_manager,
                dry_run=dry_run,
                regenerated_shots=total_regenerations,
            )
        latest_qa = qa_rep
        for lim in qa_rep.limitations:
            if lim not in limitations:
                limitations.append(lim)

    manifest_mgr.mark_completed(
        "stage10_qa",
        outputs={
            "overall_passed": latest_qa.overall_passed if latest_qa else False,
            "regenerations": total_regenerations,
        },
        elapsed_sec=time.perf_counter() - t0,
        peak_vram_gb=model_manager.max_observed_vram_gb,
    )

    if stop_after_stage == "stage10_qa":
        return {"quality_report": latest_qa, "project_dir": str(project_dir)}

    # Stage 11: FFmpeg Postproduction
    t0 = time.perf_counter()
    manifest_mgr.mark_running("stage11_postprod", s8_hash, config_hash, inputs={"episodes": len(storyboards)})
    try:
        exported_videos = run_postprod_stage(config, storyboards, soundtrack_plans, project_dir, dry_run=dry_run)
        manifest_mgr.mark_completed(
            "stage11_postprod",
            outputs={"exported_videos": [str(p) for p in exported_videos]},
            elapsed_sec=time.perf_counter() - t0,
        )
    except Exception as exc:
        manifest_mgr.mark_failed("stage11_postprod", str(exc), time.perf_counter() - t0)
        raise

    perf_report = _write_performance_reports(
        config=config,
        project_dir=project_dir,
        manifest_mgr=manifest_mgr,
        clip_timings=clip_timings,
        qa_report=latest_qa,
        total_elapsed=time.perf_counter() - pipeline_t0,
        total_regenerations=total_regenerations,
        max_vram_gb=model_manager.max_observed_vram_gb,
        limitations=limitations,
    )
    _sync_if_configured(project_dir, config)

    return {
        "project_dir": str(project_dir),
        "diagnostics": diagnostics,
        "exported_videos": [str(p) for p in exported_videos],
        "quality_report": latest_qa,
        "performance_report": perf_report,
    }


def run_single_stage(config_path: str | Path, stage_name: str, resume: bool = True) -> dict[str, Any]:
    """Run the pipeline up to and including a specific stage."""
    if stage_name not in ORDERED_STAGES:
        raise ValueError(f"Unknown stage '{stage_name}'. Valid stages: {', '.join(ORDERED_STAGES)}")
    return generate_novel(config_path=config_path, resume=resume, stop_after_stage=stage_name)


def regenerate_shot(
    config_path: str | Path,
    episode_number: int,
    shot_id: str,
    regenerate_image: bool = False,
) -> Path | None:
    """Regenerate a single shot (video and optionally its initial image) and re-run postproduction."""
    config = load_config(config_path)
    project_dir = config.project_dir
    diagnostics = run_diagnostics(project_dir, requested_profile=config.resource_profile)
    dry_run = _resolve_dry_run(config, diagnostics)
    model_manager = ModelManager(bf16_supported=diagnostics.bf16_supported)

    bible = read_json_model(project_dir / "production_bible.json", ProductionBible)
    sb_path = project_dir / "episodes" / f"episode_{episode_number:03d}" / "storyboard.json"
    sb = read_json_model(sb_path, EpisodeStoryboard)

    if regenerate_image:
        run_scene_images_stage(
            config,
            bible,
            [sb],
            project_dir,
            diagnostics,
            model_manager,
            dry_run=dry_run,
            target_shot_ids={shot_id},
            force_regenerate=True,
        )

    run_video_stage(
        config,
        [sb],
        project_dir,
        diagnostics,
        model_manager,
        dry_run=dry_run,
        target_shot_ids={shot_id},
        force_regenerate=True,
    )

    plan_path = (
        project_dir / "episodes" / f"episode_{episode_number:03d}" / "soundtrack" / "soundtrack_plan.json"
    )
    plans = [read_json_model(plan_path, EpisodeSoundtrackPlan)] if plan_path.exists() else []
    exported = run_postprod_stage(config, [sb], plans, project_dir, dry_run=dry_run)
    _sync_if_configured(project_dir, config)
    return exported[0] if exported else None
