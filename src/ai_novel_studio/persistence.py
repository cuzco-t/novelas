"""Persistence, atomic writes, content hashing, manifest management, and Drive sync."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from typing import Any, TypeVar

from pydantic import BaseModel

from ai_novel_studio.schemas import (
    ProjectManifest,
    ResourceProfile,
    StageExecutionRecord,
    StageStatus,
    utc_now_iso,
)

TModel = TypeVar("TModel", bound=BaseModel)


def compute_dict_hash(data: Any) -> str:
    """Compute a deterministic SHA-256 hash of a JSON-serializable object."""
    canonical = json.dumps(data, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_file_hash(path: Path) -> str:
    """Compute SHA-256 hash of an existing file."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def atomic_write_text(path: Path, content: str) -> Path:
    """Safely write text to a temporary file and atomically replace target."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        tmp_path.replace(path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    return path


def atomic_write_json(path: Path, payload: Any) -> Path:
    """Atomically write JSON with UTF-8 encoding and pretty formatting."""
    if isinstance(payload, BaseModel):
        serialized = payload.model_dump_json(indent=2)
    else:
        serialized = json.dumps(payload, indent=2, ensure_ascii=False, default=str)
    return atomic_write_text(path, serialized + "\n")


def read_json_model(path: Path, model_cls: type[TModel]) -> TModel:
    """Load and validate a Pydantic model from a JSON file."""
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return model_cls.model_validate(data)


def ensure_project_structure(project_dir: Path, num_episodes: int = 1) -> dict[str, Path]:
    """Create the canonical project directory layout (Section 9)."""
    dirs = {
        "root": project_dir,
        "story": project_dir / "story",
        "characters": project_dir / "characters",
        "environments": project_dir / "environments",
        "episodes": project_dir / "episodes",
        "logs": project_dir / "logs",
        "reports": project_dir / "reports",
        "exports": project_dir / "exports",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    for ep in range(1, num_episodes + 1):
        ep_dir = dirs["episodes"] / f"episode_{ep:03d}"
        for sub in ("images", "dialogues", "clips", "soundtrack"):
            (ep_dir / sub).mkdir(parents=True, exist_ok=True)

    return dirs


def get_directory_size_mb(root: Path) -> float:
    """Compute total disk usage of a directory in MiB."""
    if not root.exists():
        return 0.0
    total_bytes = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    return round(total_bytes / (1024 * 1024), 3)


def sync_to_drive(source_dir: Path, drive_sync_dir: str | Path | None) -> Path | None:
    """Copy completed project artifacts from local Colab scratch to Google Drive safely."""
    if not drive_sync_dir:
        return None
    dest_root = Path(drive_sync_dir).expanduser().resolve() / source_dir.name
    dest_root.mkdir(parents=True, exist_ok=True)

    for src_file in source_dir.rglob("*"):
        if not src_file.is_file() or src_file.name.startswith("."):
            continue
        rel = src_file.relative_to(source_dir)
        dst_file = dest_root / rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        # Skip copy if identical size & mtime >= source
        if (
            dst_file.exists()
            and dst_file.stat().st_size == src_file.stat().st_size
            and dst_file.stat().st_mtime >= src_file.stat().st_mtime
        ):
            continue
        tmp_dst = dst_file.with_name(f".{dst_file.name}.tmp")
        shutil.copy2(src_file, tmp_dst)
        tmp_dst.replace(dst_file)
    return dest_root


def restore_from_drive(project_dir: Path, drive_sync_dir: str | Path | None) -> bool:
    """Restore previously synced project artifacts from Google Drive into local Colab scratch."""
    if not drive_sync_dir:
        return False
    src_root = Path(drive_sync_dir).expanduser().resolve() / project_dir.name
    if not src_root.exists() or not (src_root / "manifest.json").exists():
        return False
    project_dir.mkdir(parents=True, exist_ok=True)
    for src_file in src_root.rglob("*"):
        if not src_file.is_file() or src_file.name.startswith("."):
            continue
        rel = src_file.relative_to(src_root)
        dst_file = project_dir / rel
        if dst_file.exists() and dst_file.stat().st_size == src_file.stat().st_size:
            continue
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_dst = dst_file.with_name(f".{dst_file.name}.tmp")
        shutil.copy2(src_file, tmp_dst)
        tmp_dst.replace(dst_file)
    return True


class ManifestManager:
    """Manages project-level manifest.json for resumability and cache invalidation."""

    def __init__(
        self,
        project_dir: Path,
        novel_id: str,
        config_path: str,
        config_hash: str,
        resource_profile: ResourceProfile = ResourceProfile.LOW_VRAM,
    ) -> None:
        self.manifest_path = project_dir / "manifest.json"
        if self.manifest_path.exists():
            self.manifest = read_json_model(self.manifest_path, ProjectManifest)
            self.manifest.config_path = config_path
            self.manifest.config_hash = config_hash
            self.manifest.resource_profile = resource_profile
            self.save()
        else:
            self.manifest = ProjectManifest(
                novel_id=novel_id,
                config_path=config_path,
                config_hash=config_hash,
                resource_profile=resource_profile,
            )
            self.save()

    def save(self) -> None:
        self.manifest.updated_at = utc_now_iso()
        atomic_write_json(self.manifest_path, self.manifest)

    def can_reuse_stage(
        self,
        stage_name: str,
        input_hash: str,
        config_hash: str,
        required_outputs: list[Path],
    ) -> bool:
        """Return True if stage completed with identical hashes and all outputs exist."""
        record = self.manifest.stages.get(stage_name)
        if not record or record.status != StageStatus.COMPLETED:
            return False
        if record.input_hash != input_hash or record.config_hash != config_hash:
            return False
        return all(p.exists() and p.stat().st_size > 0 for p in required_outputs)

    def mark_running(
        self,
        stage_name: str,
        input_hash: str,
        config_hash: str,
        inputs: dict[str, Any],
        model_name: str | None = None,
        model_version: str | None = None,
        seed: int | None = None,
    ) -> StageExecutionRecord:
        existing = self.manifest.stages.get(stage_name)
        attempts = (existing.attempts if existing else 0) + 1
        record = StageExecutionRecord(
            stage_name=stage_name,
            status=StageStatus.RUNNING,
            input_hash=input_hash,
            config_hash=config_hash,
            model_name=model_name,
            model_version=model_version,
            seed=seed,
            inputs=inputs,
            attempts=attempts,
            cache_hit=False,
            started_at=utc_now_iso(),
        )
        self.manifest.stages[stage_name] = record
        self.save()
        return record

    def mark_completed(
        self,
        stage_name: str,
        outputs: dict[str, Any],
        elapsed_sec: float,
        peak_vram_gb: float = 0.0,
        cache_hit: bool = False,
        model_name: str | None = None,
    ) -> StageExecutionRecord:
        record = self.manifest.stages[stage_name]
        record.status = StageStatus.COMPLETED
        record.outputs = outputs
        record.elapsed_sec = round(elapsed_sec, 3)
        record.peak_vram_gb = round(peak_vram_gb, 3)
        record.cache_hit = cache_hit
        if model_name:
            record.model_name = model_name
        record.finished_at = utc_now_iso()
        self.save()
        return record

    def mark_cache_hit(self, stage_name: str) -> StageExecutionRecord:
        record = self.manifest.stages[stage_name]
        record.cache_hit = True
        self.save()
        return record

    def mark_failed(
        self,
        stage_name: str,
        error_msg: str,
        elapsed_sec: float,
        peak_vram_gb: float = 0.0,
    ) -> StageExecutionRecord:
        record = self.manifest.stages[stage_name]
        record.status = StageStatus.FAILED
        record.elapsed_sec = round(elapsed_sec, 3)
        record.peak_vram_gb = round(peak_vram_gb, 3)
        record.errors.append(error_msg)
        record.finished_at = utc_now_iso()
        self.save()
        return record

    def mark_skipped(self, stage_name: str, reason: str) -> StageExecutionRecord:
        record = StageExecutionRecord(
            stage_name=stage_name,
            status=StageStatus.SKIPPED,
            outputs={"reason": reason},
            started_at=utc_now_iso(),
            finished_at=utc_now_iso(),
        )
        self.manifest.stages[stage_name] = record
        self.save()
        return record
