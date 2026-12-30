"""Tests for screenplay preservation, production bible, storyboard, QA metrics, and SRT."""

from __future__ import annotations

from pathlib import Path

from ai_novel_studio.config import InputConfig, ProjectConfig
from ai_novel_studio.resource_manager import ModelManager
from ai_novel_studio.schemas import InputType
from ai_novel_studio.stages.stage00_diagnostics import run_diagnostics
from ai_novel_studio.stages.stage01_narrative import run_narrative_stage
from ai_novel_studio.stages.stage02_bible import build_production_bible
from ai_novel_studio.stages.stage05_storyboard import build_episode_storyboards
from ai_novel_studio.stages.stage10_qa import compute_wer_cer
from ai_novel_studio.stages.stage11_postprod import build_srt_from_storyboard, format_srt_timestamp


def test_user_screenplay_preserved_verbatim(tmp_path: Path) -> None:
    script = (
        "INT. OFICINA EN SEÚL - NOCHE\n"
        "HANA: ¿Por qué me ocultaste la verdad durante todo un año?\n"
        "MINHO: Porque contigo descubrí lo que significa un hogar real.\n"
    )
    cfg = ProjectConfig(
        novel_id="screenplay_test",
        storage_dir=str(tmp_path),
        input=InputConfig(type=InputType.SCREENPLAY, content=script, allow_screenplay_edits=False),
    )
    project_dir = cfg.project_dir
    (project_dir / "story").mkdir(parents=True)
    diag = run_diagnostics(project_dir)
    narrative = run_narrative_stage(cfg, project_dir, diag, ModelManager(), dry_run=True)

    assert narrative.preserved_user_screenplay is True
    dialogues = narrative.episodes[0].scenes[0].dialogues
    assert len(dialogues) == 2
    assert dialogues[0].text == "¿Por qué me ocultaste la verdad durante todo un año?"
    assert dialogues[1].text == "Porque contigo descubrí lo que significa un hogar real."

    bible = build_production_bible(cfg, narrative, project_dir)
    assert len(bible.characters) == 2
    sbs = build_episode_storyboards(cfg, narrative, bible, project_dir)
    assert len(sbs) == 1
    assert 4 <= len(sbs[0].shots) <= 6
    # Verify single speaker per dialogue shot
    for shot in sbs[0].shots:
        if shot.speaking_character_id:
            assert len(shot.characters_present) == 1


def test_wer_cer_and_srt_formatting() -> None:
    wer, cer = compute_wer_cer("Hola Minho, ¿por qué me ocultaste esto?", "Hola Minho por que me ocultaste esto")
    assert wer == 0.1429 or wer < 0.2
    assert cer < 0.1

    assert format_srt_timestamp(0.0) == "00:00:00,000"
    assert format_srt_timestamp(65.432) == "00:01:05,432"
