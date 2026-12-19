"""Automatic Google Drive Watcher for Acoustic & Vocal Cover Pipeline (`@koforwarit`).

Scans the configured Google Drive folder (`google_drive.folder_id`) for ready
`<song>.<mov|mp4|mkv|webm>` + `<song>.txt` pairs that do NOT yet exist inside the
`Rendered/` subfolder, runs the full editing pipeline automatically, and uploads
**ONLY `<song>.mp4`** back to `Rendered/`.

Usage:
    # Single scan (recommended for Antigravity `/schedule` or `/automation` runs)
    python drive_watcher.py --once

    # Dry-run: show which songs are ready, waiting for .txt, or already rendered
    python drive_watcher.py --once --dry-run

    # Continuous polling loop (default interval from config.yaml)
    python drive_watcher.py --watch
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any

from cover_utils import load_config, sanitize_slug, setup_logger
from drive_uploader import (
    download_drive_file,
    find_or_create_subfolder,
    find_ready_drive_pairs,
    list_drive_folder,
    upload_file_to_folder,
)
from run_cover import run_cover_pipeline
from telegram_bot import parse_telegram_cover_message


def _scan_drive_state(
    config: dict[str, Any],
    gdrive_bin: str = "gdrive",
    logger: logging.Logger | None = None,
) -> tuple[str, dict[str, list[dict[str, Any]]]]:
    drive_cfg = config.get("google_drive") or {}
    parent_id = str(drive_cfg.get("folder_id", "")).strip()
    subfolder_name = str(drive_cfg.get("output_subfolder", "Rendered")).strip() or "Rendered"
    video_exts = set(drive_cfg.get("video_extensions") or [".mov", ".mp4", ".mkv", ".webm"])

    if not parent_id:
        raise ValueError("google_drive.folder_id is not configured in config.yaml.")

    source_items = list_drive_folder(parent_id, gdrive_bin=gdrive_bin, logger=logger)
    rendered_folder_id = ""
    rendered_items: list[dict[str, Any]] = []
    for item in source_items:
        if (
            isinstance(item, dict)
            and item.get("mimeType") == "application/vnd.google-apps.folder"
            and str(item.get("name", "")).strip() == subfolder_name
            and item.get("id")
        ):
            rendered_folder_id = str(item["id"])
            break

    if rendered_folder_id:
        rendered_items = list_drive_folder(rendered_folder_id, gdrive_bin=gdrive_bin, logger=logger)

    state = find_ready_drive_pairs(source_items, rendered_items, video_extensions=video_exts)
    return rendered_folder_id, state


def process_drive_once(
    config_path: Path,
    dry_run: bool = False,
    skip_upload: bool = False,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Run one scan-and-render pass against the configured Google Drive folder."""
    config = load_config(config_path)
    drive_cfg = config.get("google_drive") or {}
    log = logger or setup_logger("drive_watcher", config["resolved_paths"].get("log_dir"))

    gdrive_bin = shutil.which("gdrive")
    if not gdrive_bin:
        raise RuntimeError(
            "`gdrive` CLI not found on PATH. Run via Antigravity (Google Drive plugin) "
            "or install/expose `gdrive` in PATH."
        )

    parent_id = str(drive_cfg.get("folder_id", "")).strip()
    subfolder_name = str(drive_cfg.get("output_subfolder", "Rendered")).strip() or "Rendered"
    inbox_dir = config["resolved_paths"]["workspace_dir"] / "drive_inbox"
    inbox_dir.mkdir(parents=True, exist_ok=True)

    rendered_folder_id, state = _scan_drive_state(config, gdrive_bin=gdrive_bin, logger=log)
    ready = state["ready"]
    skipped = state["skipped_rendered"]
    waiting = state["waiting_lyrics"]

    log.info(
        "Drive scan: %d ready (mov+txt), %d already in '%s/', %d waiting for .txt",
        len(ready),
        len(skipped),
        subfolder_name,
        len(waiting),
    )

    processed: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    if dry_run:
        return {
            "dry_run": True,
            "ready": [x["stem"] for x in ready],
            "skipped_rendered": [x["stem"] for x in skipped],
            "waiting_lyrics": [x["stem"] for x in waiting],
            "processed": [],
            "errors": [],
        }

    if ready and not skip_upload and not rendered_folder_id:
        rendered_folder_id = find_or_create_subfolder(
            parent_folder_id=parent_id,
            subfolder_name=subfolder_name,
            gdrive_bin=gdrive_bin,
            logger=log,
        )

    for pair in ready:
        stem = pair["stem"]
        vid_item = pair["video"]
        txt_item = pair["lyrics"]
        safe_stem = sanitize_slug(stem, max_len=64)
        vid_ext = Path(str(vid_item.get("name", ".mov"))).suffix.lower() or ".mov"
        local_vid = inbox_dir / f"{safe_stem}{vid_ext}"
        local_txt = inbox_dir / f"{safe_stem}.txt"

        try:
            log.info("=== Auto-processing Drive song: %s ===", stem)
            download_drive_file(str(txt_item["id"]), local_txt, gdrive_bin=gdrive_bin, logger=log)
            download_drive_file(str(vid_item["id"]), local_vid, gdrive_bin=gdrive_bin, logger=log)

            raw_text = local_txt.read_text(encoding="utf-8")
            meta = parse_telegram_cover_message(raw_text)
            title = meta["title"] or stem
            artist = meta["artist"] or ""
            grade = meta["grade"]
            aspect = meta["aspect"]
            lut = meta["lut"]
            lyrics_body = meta["lyrics"]
            if not lyrics_body.strip():
                raise ValueError(f"Lyric file '{txt_item.get('name')}' contains no lyric text.")

            # Render locally WITHOUT auto-uploading inside run_cover_pipeline so we control MP4-only upload cleanly
            res = run_cover_pipeline(
                video_path=local_vid,
                lyrics_text=lyrics_body,
                title=title,
                artist=artist,
                grade=grade,
                aspect=aspect,
                lut_path=lut,
                config_path=config_path,
                upload_drive=False,
                output_stem_override=safe_stem,
                logger=log,
            )

            # Force disable inner auto-upload if config had it enabled? Note: we handle explicit upload here
            upload_info: dict[str, Any] = {}
            if not skip_upload and res.get("mp4_path") and rendered_folder_id:
                mp4_file = Path(str(res["mp4_path"]))
                upload_info = upload_file_to_folder(
                    file_path=mp4_file,
                    folder_id=rendered_folder_id,
                    gdrive_bin=gdrive_bin,
                    logger=log,
                )

            processed.append(
                {
                    "stem": stem,
                    "mp4_path": res.get("mp4_path", ""),
                    "uploaded": bool(upload_info),
                    "drive_file": upload_info,
                }
            )
        except Exception as exc:
            log.exception("Failed processing Drive song '%s': %s", stem, exc)
            errors.append({"stem": stem, "error": str(exc)})

    return {
        "dry_run": False,
        "ready": [x["stem"] for x in ready],
        "skipped_rendered": [x["stem"] for x in skipped],
        "waiting_lyrics": [x["stem"] for x in waiting],
        "processed": processed,
        "errors": errors,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Auto-process ready mov+txt cover pairs from Google Drive")
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parent / "config.yaml"),
        help="Path to config.yaml",
    )
    parser.add_argument("--once", action="store_true", help="Scan once and exit (default)")
    parser.add_argument("--watch", action="store_true", help="Poll Drive continuously until Ctrl+C")
    parser.add_argument("--interval", type=int, default=None, help="Override poll interval in seconds")
    parser.add_argument("--dry-run", action="store_true", help="List ready/skipped/waiting pairs without rendering")
    parser.add_argument("--skip-upload", action="store_true", help="Render locally without uploading to Rendered/")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)
    log = setup_logger("drive_watcher", cfg["resolved_paths"].get("log_dir"))
    interval = int(args.interval or (cfg.get("google_drive") or {}).get("poll_interval_seconds", 120))

    if not args.watch:
        summary = process_drive_once(cfg_path, dry_run=args.dry_run, skip_upload=args.skip_upload, logger=log)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if not summary.get("errors") else 1

    log.info("Starting Google Drive cover watcher (interval=%ds, press Ctrl+C to stop).", interval)
    while True:
        try:
            process_drive_once(cfg_path, dry_run=args.dry_run, skip_upload=args.skip_upload, logger=log)
        except KeyboardInterrupt:
            log.info("Drive watcher stopped by user.")
            break
        except Exception as exc:
            log.warning("Drive watcher scan error (%s); retrying in %ds.", exc, interval)
        time.sleep(interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
