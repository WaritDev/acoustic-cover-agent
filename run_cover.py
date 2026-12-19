"""Manual CLI Runner & Orchestrator for the Acoustic & Vocal Cover Short-Form Video Pipeline.

No auto-scheduler — triggered strictly manually via CLI or `telegram_bot.py`.

Examples:
    python run_cover.py --video cover_raw.mp4 --lyrics lyrics.txt --title "แสงจันทร์" --artist "มาลีฮวนน่า" --grade soft_warm
    python run_cover.py --video cover_raw.mp4 --lyrics "[solo] คืนนี้จันทร์สว่าง\\n[duet] ใจเราคิดถึงกัน" --grade golden_hour
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
from pathlib import Path
from typing import Any

from cover_utils import ffprobe_media, load_config, resolve_output_dimensions, sanitize_slug, setup_logger
from step1_onset_trim import analyze_trim_from_wav, extract_analysis_wav, measure_integrated_lufs
from step2_lyric_structurer import structure_lyrics
from step3_forced_aligner import align_lyrics_to_audio
from step4_subject_framing import detect_cover_framing
from step5_resolve_exporter import export_cover_package
from step6_cover_renderer import render_cover_video


def load_lyrics_input(lyrics_arg: str) -> str:
    """Resolve `--lyrics` either as a UTF-8 `.txt` file path or an inline lyric string."""
    raw = (lyrics_arg or "").strip()
    if not raw:
        return ""
    candidate = Path(raw)
    try:
        if candidate.is_file():
            return candidate.read_text(encoding="utf-8")
    except OSError:
        pass
    # Support literal "\n" escapes passed inline from Windows shells
    return raw.replace("\\n", "\n")


def run_cover_pipeline(
    video_path: Path,
    lyrics_text: str,
    title: str = "",
    artist: str = "",
    grade: str | None = None,
    aspect: str | None = None,
    lut_path: str | Path | None = None,
    config_path: Path | None = None,
    output_dir_override: Path | None = None,
    skip_llm: bool = False,
    skip_render: bool = False,
    align_engine_override: str | None = None,
    send_telegram: bool = False,
    upload_drive: bool | None = None,
    dry_run: bool = False,
    output_stem_override: str | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Run the full acoustic cover pipeline sequentially from source video + exact lyrics."""
    cfg_file = config_path or (Path(__file__).resolve().parent / "config.yaml")
    config = load_config(cfg_file)
    resolved_paths = config["resolved_paths"]
    log = logger or setup_logger("acoustic_cover", resolved_paths.get("log_dir"))

    video_file = Path(video_path).expanduser()
    if not video_file.exists() and not video_file.is_absolute():
        raw_dir = resolved_paths.get("raw_videos_dir")
        if raw_dir is not None:
            candidate = Path(raw_dir) / video_file
            if candidate.exists():
                video_file = candidate
    video_file = video_file.resolve()
    if not video_file.exists():
        raise FileNotFoundError(f"Input video not found: {video_file}")

    paths_cfg = config.get("paths") or {}
    audio_cfg = config.get("audio") or {}
    align_cfg = dict(config.get("alignment") or {})
    if align_engine_override:
        align_cfg["engine"] = align_engine_override

    chosen_grade = (grade or (config.get("grading") or {}).get("default_preset") or "soft_warm").strip().lower()
    ffmpeg_bin = str(paths_cfg.get("ffmpeg_bin", "ffmpeg"))
    ffprobe_bin = str(paths_cfg.get("ffprobe_bin", "ffprobe"))

    run_id = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    date_tag = dt.datetime.now().strftime("%Y-%m-%d")
    drive_cfg = config.get("google_drive") or {}
    if output_stem_override:
        package_name = sanitize_slug(output_stem_override, max_len=64)
    elif bool(drive_cfg.get("clean_output_filename", False)):
        package_name = sanitize_slug(title or video_file.stem, max_len=64)
    else:
        slug = sanitize_slug(title or video_file.stem, max_len=32)
        package_name = f"{date_tag}_{slug}_{run_id[-6:]}"

    run_dir = resolved_paths["workspace_dir"] / package_name
    run_dir.mkdir(parents=True, exist_ok=True)
    resolve_root = resolved_paths["resolve_imports_dir"]
    output_dir = output_dir_override or resolved_paths["output_dir"]

    log.info("=== Acoustic Cover Pipeline Start: %s (grade=%s) ===", package_name, chosen_grade)

    # 1. Probe source video & resolve output aspect ratio (auto preserves 16:9 with zero crop!)
    media_info = ffprobe_media(video_file, ffprobe_bin=ffprobe_bin, logger=log)
    output_spec = resolve_output_dimensions(media_info, config.get("resolve_export"), aspect_override=aspect)
    log.info(
        "Source %dx%d -> Output %s (%dx%d @ %dfps)",
        media_info["width"],
        media_info["height"],
        output_spec["aspect"],
        output_spec["width"],
        output_spec["height"],
        output_spec["fps"],
    )
    trim_info: dict[str, Any]
    wav_path: Path | None = None
    if media_info.get("has_audio", False):
        wav_path = run_dir / "analysis_16k.wav"
        extract_analysis_wav(
            video_path=video_file,
            wav_path=wav_path,
            ffmpeg_bin=ffmpeg_bin,
            sample_rate=int(audio_cfg.get("analysis_sample_rate", 16000)),
            logger=log,
        )
        trim_info = analyze_trim_from_wav(
            wav_path=wav_path,
            duration=float(media_info["duration"]),
            trim_cfg=audio_cfg.get("onset_trim"),
            logger=log,
        )
    else:
        log.warning("Source video has no audio track; skipping onset trim & acoustic mastering.")
        dur = float(media_info["duration"])
        trim_info = {
            "trim_start": 0.0,
            "trim_end": dur,
            "first_onset": 0.0,
            "last_musical_time": dur,
            "lead_in_applied": 0.0,
            "fade_in_seconds": 0.0,
            "fade_out_seconds": min(1.2, dur * 0.25),
            "trimmed_duration": dur,
        }

    # 2. Structure ground-truth lyrics via Ollama gemma4:12b (strict spelling-preserved)
    lyric_meta = structure_lyrics(
        raw_lyrics=lyrics_text,
        title=title,
        artist=artist,
        config=config,
        skip_llm=skip_llm,
        logger=log,
    )

    # 3. Exact lyric forced alignment (zero hallucination, -40ms anticipation)
    lyric_lines = lyric_meta.get("lines") or []
    if lyric_lines and wav_path is not None and wav_path.exists():
        subtitles = align_lyrics_to_audio(
            wav_path=wav_path,
            lyric_lines=lyric_lines,
            trim_start=float(trim_info["trim_start"]),
            trim_end=float(trim_info["trim_end"]),
            align_cfg=align_cfg,
            logger=log,
        )
    else:
        from step3_forced_aligner import align_lyrics_proportional

        subtitles = align_lyrics_proportional(
            lyric_lines=lyric_lines,
            start_time=0.0,
            end_time=float(trim_info["trimmed_duration"]),
            anticipation_ms=float(align_cfg.get("anticipation_ms", -40.0)),
            min_line_ms=float(align_cfg.get("min_line_duration_ms", 450.0)),
            max_line_ms=float(align_cfg.get("max_line_duration_ms", 9000.0)),
        )

    # 4. YuNet 1-2 performer subject framing (16:9 full-frame zero-crop or 9:16 balanced crop)
    framing = detect_cover_framing(
        video_path=video_file,
        media_info=media_info,
        trim_start=float(trim_info["trim_start"]),
        trim_end=float(trim_info["trim_end"]),
        config=config,
        sample_dir=run_dir / "framing_samples",
        output_spec=output_spec,
        logger=log,
    )

    # 5. Export DaVinci Resolve FCPXML 1.9 + SRT + ASS (clean & burned-in)
    package = export_cover_package(
        package_name=package_name,
        media_info=media_info,
        trim_info=trim_info,
        framing=framing,
        lyric_meta=lyric_meta,
        subtitles=subtitles,
        grade_preset=chosen_grade,
        config=config,
        resolve_root=resolve_root,
        output_spec=output_spec,
        logger=log,
    )

    # 6. Render 9:16 1080x1920 @ 60fps MP4 with Earth-Tone grade, push-in zoom, and -14 LUFS audio
    mp4_path: Path | None = None
    loudness_report: dict[str, float] | None = None
    if not skip_render and not dry_run:
        mp4_path = render_cover_video(
            package=package,
            config=config,
            output_dir=output_dir,
            lut_path_override=lut_path,
            logger=log,
        )
        if media_info.get("has_audio", False) and mp4_path.exists():
            loudness_report = measure_integrated_lufs(mp4_path, ffmpeg_bin=ffmpeg_bin, logger=log)
            if loudness_report:
                log.info(
                    "Final audio loudness check: I=%.2f LUFS, TP=%.2f dBTP, LRA=%.2f LU",
                    loudness_report["integrated_lufs"],
                    loudness_report["true_peak_dbtp"],
                    loudness_report["lra"],
                )
    else:
        log.info("Skipping video render (skip_render=%s, dry_run=%s).", skip_render, dry_run)

    result: dict[str, Any] = {
        "package_name": package_name,
        "run_dir": str(run_dir.resolve()),
        "mp4_path": str(mp4_path.resolve()) if mp4_path else "",
        "fcpxml_path": package["fcpxml_path"],
        "srt_path": package["srt_path"],
        "ass_path": package["ass_path"],
        "burn_ass_path": package["burn_ass_path"],
        "display_title": lyric_meta["display_title"],
        "artist": lyric_meta["artist"],
        "caption": lyric_meta["caption"],
        "grade_preset": chosen_grade,
        "output_spec": output_spec,
        "trim_info": trim_info,
        "framing": framing,
        "lyric_provider": lyric_meta["provider_used"],
        "spelling_verified": lyric_meta["spelling_verified"],
        "subtitles": subtitles,
        "loudness": loudness_report,
    }
    (run_dir / "cover_result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    drive_cfg = config.get("google_drive") or {}
    if upload_drive is True:
        should_upload_drive = True
    elif upload_drive is False:
        should_upload_drive = False
    else:
        should_upload_drive = bool(drive_cfg.get("enabled", False)) and bool(drive_cfg.get("auto_upload", False))
    if should_upload_drive and not skip_render and not dry_run:
        from drive_uploader import upload_cover_outputs

        try:
            upload_report = upload_cover_outputs(result, drive_cfg=drive_cfg, logger=log)
            result["drive_upload"] = upload_report
            (run_dir / "cover_result.json").write_text(
                json.dumps(result, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            if upload_report.get("uploaded"):
                log.info(
                    "Uploaded %d files to Google Drive -> %s",
                    len(upload_report.get("files") or []),
                    upload_report.get("folder_url", ""),
                )
        except Exception as exc:
            log.error("Google Drive upload failed (local outputs preserved): %s", exc)
            result["drive_upload"] = {"uploaded": False, "error": str(exc), "files": []}

    if send_telegram and not dry_run:
        from telegram_bot import deliver_result_to_chat

        chat_ids = (config.get("telegram") or {}).get("allowed_chat_ids") or []
        if chat_ids:
            deliver_result_to_chat(
                bot_token=str((config.get("telegram") or {}).get("bot_token", "")),
                chat_id=str(chat_ids[0]),
                result=result,
                config=config,
                logger=log,
            )
        else:
            log.warning("--send-telegram requested, but telegram.allowed_chat_ids is empty.")

    log.info("=== Acoustic Cover Pipeline Finished: %s ===", package_name)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Manual Acoustic & Vocal Cover Short-Form Video Pipeline (9:16, 1080x1920 @ 60fps)"
    )
    parser.add_argument("--video", required=True, help="Path to source cover video (.mp4/.mov/.mkv)")
    parser.add_argument(
        "--lyrics",
        default="",
        help="Path to UTF-8 .txt ground-truth lyrics file, OR inline lyric text",
    )
    parser.add_argument("--title", default="", help="Optional song title")
    parser.add_argument("--artist", default="", help="Optional original artist")
    parser.add_argument(
        "--grade",
        default=None,
        choices=["soft_warm", "cozy_wood", "golden_hour", "none"],
        help="Earth-Tone color grading preset",
    )
    parser.add_argument(
        "--aspect",
        default=None,
        choices=["auto", "16:9", "9:16"],
        help="Output aspect ratio ('auto' preserves 16:9 sources as 1920x1080 with zero crop)",
    )
    parser.add_argument("--lut", default=None, help="Optional .cube 3D LUT file path")
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parent / "config.yaml"),
        help="Path to config.yaml",
    )
    parser.add_argument("--output-dir", default=None, help="Override rendered MP4 output directory")
    parser.add_argument(
        "--align-engine",
        default=None,
        choices=["auto", "whisperx", "faster-whisper", "energy_dp"],
        help="Override forced alignment engine",
    )
    parser.add_argument("--skip-llm", action="store_true", help="Skip Ollama/LLM formatting (use deterministic split)")
    parser.add_argument("--skip-render", action="store_true", help="Export .fcpxml/.srt/.ass without rendering MP4")
    parser.add_argument("--send-telegram", action="store_true", help="Send rendered output to first allowed Telegram chat")
    parser.add_argument("--upload-drive", action="store_true", help="Upload rendered outputs to configured Google Drive folder")
    parser.add_argument("--dry-run", action="store_true", help="Run analysis & export only without rendering or Telegram")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    lyrics_text = load_lyrics_input(args.lyrics)
    run_cover_pipeline(
        video_path=Path(args.video),
        lyrics_text=lyrics_text,
        title=args.title,
        artist=args.artist,
        grade=args.grade,
        aspect=args.aspect,
        lut_path=args.lut,
        config_path=Path(args.config),
        output_dir_override=Path(args.output_dir) if args.output_dir else None,
        skip_llm=args.skip_llm,
        skip_render=args.skip_render,
        align_engine_override=args.align_engine,
        send_telegram=args.send_telegram,
        upload_drive=True if args.upload_drive else None,
        dry_run=args.dry_run,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
