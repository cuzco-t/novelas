"""Tests for hardware profile selection and T4 BF16 safety."""

from __future__ import annotations

from pathlib import Path

from ai_novel_studio.schemas import ResourceProfile
from ai_novel_studio.stages.stage00_diagnostics import run_diagnostics, select_profile_from_hardware


def test_t4_without_bf16_selects_low_vram() -> None:
    profile, warnings = select_profile_from_hardware(
        cuda_available=True,
        vram_total_gb=15.0,
        bf16_supported=False,
        requested_profile=ResourceProfile.AUTO,
    )
    assert profile == ResourceProfile.LOW_VRAM
    assert any("BF16" in w for w in warnings)


def test_l4_24gb_with_bf16_selects_standard() -> None:
    profile, _ = select_profile_from_hardware(
        cuda_available=True,
        vram_total_gb=24.0,
        bf16_supported=True,
        requested_profile=ResourceProfile.AUTO,
    )
    assert profile == ResourceProfile.STANDARD


def test_a100_40gb_with_bf16_selects_high_quality() -> None:
    profile, _ = select_profile_from_hardware(
        cuda_available=True,
        vram_total_gb=40.0,
        bf16_supported=True,
        requested_profile=ResourceProfile.AUTO,
    )
    assert profile == ResourceProfile.HIGH_QUALITY


def test_requested_profile_downgrades_when_hardware_insufficient() -> None:
    profile, warnings = select_profile_from_hardware(
        cuda_available=True,
        vram_total_gb=15.0,
        bf16_supported=False,
        requested_profile=ResourceProfile.HIGH_QUALITY,
    )
    assert profile == ResourceProfile.LOW_VRAM
    assert any("Downgrading" in w for w in warnings)


def test_run_diagnostics_writes_valid_report(tmp_path: Path) -> None:
    rep_path = tmp_path / "diagnostics.json"
    diag = run_diagnostics(tmp_path, report_path=rep_path)
    assert rep_path.exists()
    assert diag.disk_free_gb > 0
    assert "llm" in diag.selected_models
