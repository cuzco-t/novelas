"""Stage 11: FFmpeg audiovisual postproduction (concat, audio ducking, SRT/burn-in, H.264/AAC MP4)."""

from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path

from ai_novel_studio.config import ProjectConfig
from ai_novel_studio.persistence import atomic_write_text
from ai_novel_studio.schemas import EpisodeSoundtrackPlan, EpisodeStoryboard, ShotSpec
from ai_novel_studio.stages.stage10_qa import probe_video_file

logger = logging.getLogger(__name__)


def format_srt_timestamp(seconds: float) -> str:
    """Format seconds as HH:MM:SS,mmm for SubRip (.srt)."""
    ms_total = max(0, int(round(seconds * 1000)))
    hours = ms_total // 3_600_000
    rem = ms_total % 3_600_000
    minutes = rem // 60_000
    rem = rem % 60_000
    secs = rem // 1000
    millis = rem % 1000
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def build_srt_from_storyboard(
    storyboard: EpisodeStoryboard,
    shot_durations: dict[str, float],
) -> str:
    """Generate SRT subtitles from original dialogues and real measured clip durations."""
    blocks: list[str] = []
    cursor = 0.0
    sub_idx = 0
    for shot in storyboard.shots:
        dur = shot_durations.get(shot.shot_id, shot.actual_audio_duration_sec or shot.estimated_duration_sec)
        if shot.dialogue_text:
            sub_idx += 1
            start_ts = format_srt_timestamp(cursor + 0.08)
            end_sec = cursor + min(dur - 0.08, (shot.actual_audio_duration_sec or dur))
            end_ts = format_srt_timestamp(max(cursor + 0.5, end_sec))
            blocks.append(f"{sub_idx}\n{start_ts} --> {end_ts}\n{shot.dialogue_text.strip()}\n")
        cursor += dur
    return "\n".join(blocks)


def _run_ffmpeg(args: list[str], desc: str) -> None:
    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg failed during '{desc}': {res.stderr.strip()}")


def _prepare_normalized_shot_clip(
    shot: ShotSpec,
    config: ProjectConfig,
    out_path: Path,
) -> float:
    """Normalize a single shot clip to target resolution, FPS, and mux its dialogue or silence."""
    if not shot.video_clip_path or not Path(shot.video_clip_path).exists():
        raise FileNotFoundError(f"Video clip missing for {shot.shot_id}: {shot.video_clip_path}")

    probed_dur, _ = probe_video_file(Path(shot.video_clip_path))
    target_dur = max(
        probed_dur or shot.estimated_duration_sec,
        (shot.actual_audio_duration_sec + 0.25) if shot.actual_audio_duration_sec else 0.0,
    )

    w, h = config.resolution.width, config.resolution.height
    vf = (
        f"scale={w}:{h}:force_original_aspect_ratio=increase,"
        f"crop={w}:{h},fps={config.fps},format=yuv420p"
    )
    if shot.transition == "fade_in":
        vf += ",fade=t=in:st=0:d=0.4"
    elif shot.transition == "fade_out":
        fade_start = max(0.0, target_dur - 0.5)
        vf += f",fade=t=out:st={fade_start:.2f}:d=0.5"

    tmp_out = out_path.with_suffix(".tmp.mp4")
    if shot.dialogue_wav_path and Path(shot.dialogue_wav_path).exists():
        _run_ffmpeg(
            [
                "-i",
                str(shot.video_clip_path),
                "-i",
                str(shot.dialogue_wav_path),
                "-vf",
                vf,
                "-af",
                "aresample=48000,apad",
                "-t",
                f"{target_dur:.3f}",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "20",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                "-ac",
                "2",
                str(tmp_out),
            ],
            desc=f"normalize shot {shot.shot_id} with dialogue",
        )
    else:
        _run_ffmpeg(
            [
                "-i",
                str(shot.video_clip_path),
                "-f",
                "lavfi",
                "-i",
                "anullsrc=channel_layout=stereo:sample_rate=48000",
                "-vf",
                vf,
                "-t",
                f"{target_dur:.3f}",
                "-c:v",
                "libx264",
                "-preset",
                "medium",
                "-crf",
                "20",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-shortest",
                str(tmp_out),
            ],
            desc=f"normalize silent shot {shot.shot_id}",
        )

    tmp_out.replace(out_path)
    final_dur, _ = probe_video_file(out_path)
    return final_dur or target_dur


def run_postprod_stage(
    config: ProjectConfig,
    storyboards: list[EpisodeStoryboard],
    soundtrack_plans: list[EpisodeSoundtrackPlan],
    project_dir: Path,
    dry_run: bool = False,
) -> list[Path]:
    """Execute Stage 11: assemble episodes into H.264/AAC MP4 with ducked music and SRT subtitles."""
    plan_by_ep = {p.episode_number: p for p in soundtrack_plans}
    ffmpeg_available = shutil.which("ffmpeg") is not None
    exported_episodes: list[Path] = []

    for sb in storyboards:
        ep_dir = project_dir / "episodes" / f"episode_{sb.episode_number:03d}"
        srt_path = ep_dir / "subtitles.srt"
        ep_mp4 = ep_dir / "episode.mp4"

        if not ffmpeg_available:
            # Always write SRT even if FFmpeg isn't installed locally
            est_durs = {
                s.shot_id: (s.actual_audio_duration_sec or s.estimated_duration_sec) for s in sb.shots
            }
            atomic_write_text(srt_path, build_srt_from_storyboard(sb, est_durs))
            if dry_run:
                logger.warning("FFmpeg not found locally; wrote SRT and skipped MP4 mux in dry-run.")
                continue
            raise RuntimeError("FFmpeg is required for Stage 11 postproduction but was not found in PATH.")

        norm_dir = ep_dir / "clips" / "_normalized"
        norm_dir.mkdir(parents=True, exist_ok=True)
        norm_files: list[Path] = []
        shot_durations: dict[str, float] = {}

        for shot in sb.shots:
            norm_mp4 = norm_dir / f"{shot.shot_id}_norm.mp4"
            dur = _prepare_normalized_shot_clip(shot, config, norm_mp4)
            norm_files.append(norm_mp4)
            shot_durations[shot.shot_id] = dur

        # Write SRT from exact normalized clip timings
        srt_content = build_srt_from_storyboard(sb, shot_durations)
        atomic_write_text(srt_path, srt_content)

        # Concatenate normalized clips
        concat_list = norm_dir / "concat.txt"
        concat_lines = [f"file '{p.resolve().as_posix()}'" for p in norm_files]
        atomic_write_text(concat_list, "\n".join(concat_lines) + "\n")

        concat_mp4 = norm_dir / "concat_video.mp4"
        _run_ffmpeg(
            ["-f", "concat", "-safe", "0", "-i", str(concat_list), "-c", "copy", str(concat_mp4)],
            desc=f"concat episode {sb.episode_number}",
        )

        # Mix ambient music with sidechain ducking under dialogue + loudness normalization
        plan = plan_by_ep.get(sb.episode_number)
        music_path = Path(plan.music_track.file_path) if plan and plan.music_track else None

        mixed_mp4 = norm_dir / "mixed.mp4"
        if music_path and music_path.exists():
            music_vol = f"{config.postprod.music_volume_db}dB"
            filter_complex = (
                f"[1:a]aloop=loop=-1:size=2e+09,volume={music_vol}[bg];"
                f"[0:a]asplit=2[dlg_main][dlg_sc];"
                f"[bg][dlg_sc]sidechaincompress=threshold=0.02:ratio=6:attack=30:release=350[bg_duck];"
                f"[dlg_main][bg_duck]amix=inputs=2:duration=first:dropout_transition=2,"
                f"loudnorm=I={config.postprod.target_lufs}:TP=-1.5:LRA=11[aout]"
            )
            _run_ffmpeg(
                [
                    "-i",
                    str(concat_mp4),
                    "-i",
                    str(music_path),
                    "-filter_complex",
                    filter_complex,
                    "-map",
                    "0:v:0",
                    "-map",
                    "[aout]",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-shortest",
                    str(mixed_mp4),
                ],
                desc=f"mix ducked music for episode {sb.episode_number}",
            )
        else:
            shutil.copy2(concat_mp4, mixed_mp4)

        # Optional subtitle burn-in
        tmp_final = ep_mp4.with_suffix(".tmp.mp4")
        if config.postprod.burn_subtitles and srt_content.strip():
            # Escape Windows/POSIX path for FFmpeg subtitles filter
            srt_escaped = srt_path.resolve().as_posix().replace(":", r"\:")
            style = "FontName=Arial,FontSize=18,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,Outline=2,Alignment=2,MarginV=42"
            _run_ffmpeg(
                [
                    "-i",
                    str(mixed_mp4),
                    "-vf",
                    f"subtitles='{srt_escaped}':force_style='{style}'",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "medium",
                    "-crf",
                    "20",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(tmp_final),
                ],
                desc=f"burn subtitles for episode {sb.episode_number}",
            )
        else:
            _run_ffmpeg(
                [
                    "-i",
                    str(mixed_mp4),
                    "-c:v",
                    "copy",
                    "-c:a",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(tmp_final),
                ],
                desc=f"finalize episode {sb.episode_number}",
            )

        tmp_final.replace(ep_mp4)
        exported_episodes.append(ep_mp4)

        # Also copy to exports/
        export_copy = project_dir / "exports" / f"{config.novel_id}_ep{sb.episode_number:03d}.mp4"
        shutil.copy2(ep_mp4, export_copy)

    # Optionally combine all episodes into one full novel export
    if config.postprod.combine_all_episodes and len(exported_episodes) > 1 and ffmpeg_available:
        combined_list = project_dir / "exports" / "_combined_list.txt"
        atomic_write_text(
            combined_list,
            "\n".join(f"file '{p.resolve().as_posix()}'" for p in exported_episodes) + "\n",
        )
        combined_mp4 = project_dir / "exports" / f"{config.novel_id}_complete.mp4"
        tmp_comb = combined_mp4.with_suffix(".tmp.mp4")
        _run_ffmpeg(
            ["-f", "concat", "-safe", "0", "-i", str(combined_list), "-c", "copy", str(tmp_comb)],
            desc="combine all episodes",
        )
        tmp_comb.replace(combined_mp4)
        combined_list.unlink(missing_ok=True)

    return exported_episodes
