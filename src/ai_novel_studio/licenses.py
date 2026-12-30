"""Verified open-weights model & dependency license registry."""

from __future__ import annotations

from pathlib import Path

from ai_novel_studio.persistence import atomic_write_json
from ai_novel_studio.schemas import LicenseRecord

KNOWN_MODEL_LICENSES: dict[str, LicenseRecord] = {
    "Qwen/Qwen3-4B": LicenseRecord(
        component="llm",
        name="Qwen/Qwen3-4B",
        source_url="https://huggingface.co/Qwen/Qwen3-4B",
        code_license="Apache-2.0",
        weights_or_asset_license="Apache-2.0",
        commercial_notes="Permissive open-source license; commercial use allowed.",
    ),
    "Qwen/Qwen-Image": LicenseRecord(
        component="image_generation",
        name="Qwen/Qwen-Image",
        source_url="https://huggingface.co/Qwen/Qwen-Image",
        code_license="Apache-2.0",
        weights_or_asset_license="Apache-2.0",
        commercial_notes="Base 20B checkpoint under Apache-2.0. Do not swap to Qwen-Image-2.1 (research-only license).",
    ),
    "Qwen/Qwen-Image-Edit": LicenseRecord(
        component="image_editing",
        name="Qwen/Qwen-Image-Edit",
        source_url="https://huggingface.co/Qwen/Qwen-Image-Edit",
        code_license="Apache-2.0",
        weights_or_asset_license="Apache-2.0",
        commercial_notes="Base edit checkpoint under Apache-2.0.",
    ),
    "stabilityai/stable-diffusion-xl-base-1.0": LicenseRecord(
        component="image_generation_low_vram",
        name="stabilityai/stable-diffusion-xl-base-1.0",
        source_url="https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0",
        code_license="Apache-2.0 (Diffusers)",
        weights_or_asset_license="CreativeML Open RAIL++-M",
        commercial_notes="Low-VRAM FP16 fallback for Colab T4; subject to Open RAIL++ use restrictions.",
    ),
    "h94/IP-Adapter": LicenseRecord(
        component="identity_conditioning_low_vram",
        name="h94/IP-Adapter (ip-adapter-plus-face_sdxl_vit-h)",
        source_url="https://huggingface.co/h94/IP-Adapter",
        code_license="Apache-2.0",
        weights_or_asset_license="Apache-2.0",
        commercial_notes="Face identity conditioning adapter for SDXL in low_vram profile.",
    ),
    "Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign": LicenseRecord(
        component="voice_design",
        name="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        source_url="https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        code_license="Apache-2.0",
        weights_or_asset_license="Apache-2.0",
        commercial_notes="Permissive Apache-2.0; generates synthetic original reference voices.",
    ),
    "ResembleAI/Chatterbox-Multilingual-es-mx-latam": LicenseRecord(
        component="voice_synthesis",
        name="ResembleAI/Chatterbox-Multilingual-es-mx-latam",
        source_url="https://huggingface.co/ResembleAI/Chatterbox-Multilingual-es-mx-latam",
        code_license="MIT",
        weights_or_asset_license="MIT",
        commercial_notes="Permissive MIT license. Includes Resemble Perth provenance watermark (must be preserved).",
    ),
    "Wan-AI/Wan2.2-TI2V-5B-Diffusers": LicenseRecord(
        component="video_generation",
        name="Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        source_url="https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        code_license="Apache-2.0",
        weights_or_asset_license="Apache-2.0",
        commercial_notes="Permissive Apache-2.0. Requires >=24GB VRAM with CPU offload.",
    ),
    "Lightricks/LTX-Video": LicenseRecord(
        component="video_generation_low_vram",
        name="Lightricks/LTX-Video",
        source_url="https://huggingface.co/Lightricks/LTX-Video",
        code_license="Apache-2.0 (Diffusers)",
        weights_or_asset_license="LTX-Video Community License",
        commercial_notes="Low-VRAM T4 fallback. Verify Lightricks commercial revenue threshold before commercial deployment.",
    ),
    "Wan-AI/Wan2.2-S2V-14B": LicenseRecord(
        component="audio_driven_video",
        name="Wan-AI/Wan2.2-S2V-14B",
        source_url="https://github.com/Wan-Video/Wan2.2",
        code_license="Apache-2.0",
        weights_or_asset_license="Apache-2.0",
        commercial_notes="High-VRAM (>=40GB) audio-driven speech-to-video model.",
    ),
    "TMElyralab/MuseTalk": LicenseRecord(
        component="lip_sync_optional",
        name="TMElyralab/MuseTalk",
        source_url="https://github.com/TMElyralab/MuseTalk",
        code_license="MIT",
        weights_or_asset_license="MIT (third-party face detectors carry their own licenses)",
        commercial_notes="Optional lightweight lip-sync alternative compatible with T4.",
    ),
    "SYSTRAN/faster-whisper": LicenseRecord(
        component="qa_transcription",
        name="SYSTRAN/faster-whisper",
        source_url="https://github.com/SYSTRAN/faster-whisper",
        code_license="MIT",
        weights_or_asset_license="MIT (OpenAI Whisper weights)",
        commercial_notes="Used for dialogue intelligibility QA (WER/CER).",
    ),
}


def export_licenses_report(
    output_path: Path,
    used_model_ids: list[str],
    extra_asset_records: list[LicenseRecord] | None = None,
) -> list[LicenseRecord]:
    """Generate reports/licenses.json documenting every model and audio asset license."""
    records: list[LicenseRecord] = []
    used_set = set(used_model_ids)
    for model_id, rec in KNOWN_MODEL_LICENSES.items():
        if model_id in used_set:
            records.append(rec.model_copy(update={"used_in_run": True}))

    for model_id in used_model_ids:
        if model_id not in KNOWN_MODEL_LICENSES:
            records.append(
                LicenseRecord(
                    component="custom_override",
                    name=model_id,
                    source_url=f"https://huggingface.co/{model_id}",
                    code_license="Verify manually",
                    weights_or_asset_license="Verify manually",
                    commercial_notes="User-supplied model override; license must be verified prior to distribution.",
                    used_in_run=True,
                )
            )

    if extra_asset_records:
        records.extend(extra_asset_records)

    atomic_write_json(output_path, [r.model_dump(mode="json") for r in records])
    return records
