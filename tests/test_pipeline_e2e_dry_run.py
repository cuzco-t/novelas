"""End-to-end dry-run pipeline test verifying resumability, caching, reports, and project layout."""

from __future__ import annotations

from pathlib import Path

from ai_novel_studio.config import load_config, save_config
from ai_novel_studio.pipeline import generate_novel
from ai_novel_studio.stages import stage08_video


def test_end_to_end_dry_run_and_resume_cache(tmp_path: Path, monkeypatch) -> None:
    # Mock dry-run MP4 writer so test does not depend on local ffmpeg or opencv binaries
    def _fake_dry_run_mp4(image_path: Path, output_mp4: Path, duration_sec: float, fps: int) -> Path:
        output_mp4.parent.mkdir(parents=True, exist_ok=True)
        output_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42DRYRUN")
        return output_mp4

    monkeypatch.setattr(stage08_video, "_write_dry_run_mp4", _fake_dry_run_mp4)

    cfg = load_config(Path("configs/pilot_korean_heir.yaml"))
    cfg.storage_dir = str(tmp_path / "projects")
    cfg.drive_sync_dir = str(tmp_path / "mock_drive")
    cfg.execution_mode = "dry_run"
    cfg_path = tmp_path / "pilot_test.yaml"
    save_config(cfg, cfg_path)

    # First run
    res1 = generate_novel(cfg_path, resume=True)
    proj_dir = Path(res1["project_dir"])
    assert (proj_dir / "manifest.json").exists()
    assert (proj_dir / "production_bible.json").exists()
    assert (proj_dir / "story" / "screenplay.json").exists()
    assert (proj_dir / "episodes" / "episode_001" / "storyboard.json").exists()
    assert (proj_dir / "episodes" / "episode_001" / "subtitles.srt").exists()
    assert (proj_dir / "reports" / "quality_report.json").exists()
    assert (proj_dir / "reports" / "performance_report.json").exists()
    assert (proj_dir / "reports" / "performance_summary.md").exists()
    assert (proj_dir / "reports" / "licenses.json").exists()
    # Drive sync verified
    assert (tmp_path / "mock_drive" / cfg.novel_id / "manifest.json").exists()

    # Second run with resume=True should hit cache on completed stages
    res2 = generate_novel(cfg_path, resume=True)
    perf2 = res2["performance_report"]
    assert perf2.cache_reuse_pct > 0.0
