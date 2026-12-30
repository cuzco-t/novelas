"""Tests for YAML config loading, defaults, and Pydantic data contracts."""

from __future__ import annotations

from pathlib import Path

import pytest

from ai_novel_studio.config import ProjectConfig, load_config, save_config
from ai_novel_studio.schemas import InputType, ResourceProfile


def test_pilot_config_loads_and_matches_defaults() -> None:
    cfg = load_config(Path("configs/pilot_korean_heir.yaml"))
    assert cfg.novel_id == "pilot_korean_heir_001"
    assert cfg.language == "es"
    assert cfg.language_variant == "es-419"
    assert cfg.aspect_ratio == "9:16"
    assert cfg.fps == 24
    assert cfg.max_main_characters == 2
    assert cfg.target_episode_duration_sec == 30
    assert cfg.input.type == InputType.THEME
    assert cfg.resource_profile == ResourceProfile.AUTO


def test_resolution_rejects_odd_dimensions() -> None:
    with pytest.raises(Exception):
        ProjectConfig.model_validate(
            {
                "resolution": {"width": 541, "height": 960},
                "input": {"type": "theme", "content": "Una historia de prueba suficientemente larga."},
            }
        )


def test_save_and_reload_config_roundtrip(tmp_path: Path) -> None:
    cfg = load_config(Path("configs/pilot_korean_heir.yaml"))
    out = tmp_path / "saved.yaml"
    save_config(cfg, out)
    reloaded = load_config(out)
    assert reloaded.model_dump() == cfg.model_dump()
