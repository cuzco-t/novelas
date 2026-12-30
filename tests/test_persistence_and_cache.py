"""Tests for atomic writes, manifest caching/invalidation, and Drive sync."""

from __future__ import annotations

from pathlib import Path

from ai_novel_studio.persistence import (
    ManifestManager,
    atomic_write_json,
    compute_dict_hash,
    sync_to_drive,
)
from ai_novel_studio.schemas import ResourceProfile, StageStatus


def test_manifest_cache_reuse_and_invalidation(tmp_path: Path) -> None:
    mgr = ManifestManager(
        project_dir=tmp_path,
        novel_id="test_novel",
        config_path="config.yaml",
        config_hash="cfg_v1",
        resource_profile=ResourceProfile.LOW_VRAM,
    )
    out_file = tmp_path / "artifact.json"
    atomic_write_json(out_file, {"ok": True})

    in_hash = compute_dict_hash({"a": 1})
    mgr.mark_running("stage01_narrative", in_hash, "cfg_v1", inputs={"a": 1})
    mgr.mark_completed("stage01_narrative", outputs={"file": str(out_file)}, elapsed_sec=1.2)

    assert mgr.manifest.stages["stage01_narrative"].status == StageStatus.COMPLETED
    assert mgr.can_reuse_stage("stage01_narrative", in_hash, "cfg_v1", [out_file]) is True
    # Hash change must invalidate cache
    assert mgr.can_reuse_stage("stage01_narrative", "other_hash", "cfg_v1", [out_file]) is False
    # Missing output file must invalidate cache
    out_file.unlink()
    assert mgr.can_reuse_stage("stage01_narrative", in_hash, "cfg_v1", [out_file]) is False


def test_sync_to_drive_copies_non_temp_files(tmp_path: Path) -> None:
    src = tmp_path / "src_project"
    drive = tmp_path / "mock_drive"
    (src / "story").mkdir(parents=True)
    atomic_write_json(src / "story" / "synopsis.json", {"title": "Prueba"})

    dest = sync_to_drive(src, drive)
    assert dest is not None
    assert (dest / "story" / "synopsis.json").exists()
