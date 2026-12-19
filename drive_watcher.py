"""Automatic Google Drive Watcher for Acoustic & Vocal Cover Pipeline (`@koforwarit`).

Supports TWO modes (0 Antigravity tokens!):
  1. **Local Google Drive for Desktop sync mode** (recommended for Windows Task Scheduler —
     runs silently even when Antigravity IDE is closed!):
       Set `google_drive.local_sync_dir` in `config.yaml` (e.g. `"G:\\My Drive\\KoforWarit-Cover"`)
       or pass `--local-dir "G:\\My Drive\\KoforWarit-Cover"`.
  2. **`gdrive` CLI mode** (when run inside Antigravity with the Google Drive plugin):
       Used automatically when `local_sync_dir` is empty.

For every `<song>.<mov|mp4|mkv|webm>` + `<song>.txt` pair NOT yet present inside `Rendered/`,
runs the full acoustic cover pipeline and saves **ONLY `<song>.mp4`** into `Rendered/`.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import os
import shutil
import time
from pathlib import Path
from typing import Any

from cover_utils import load_config, sanitize_slug, setup_logger
from drive_uploader import (
    download_drive_file,
    find_or_create_subfolder,
    find_ready_drive_pairs,
    find_ready_local_pairs,
    list_drive_folder,
    upload_file_to_folder,
)
from run_cover import run_cover_pipeline
from telegram_bot import parse_telegram_cover_message


def _is_file_stable(file_path: Path, min_idle_seconds: float = 15.0) -> bool:
    """Return True when file exists, is non-empty, and hasn't been modified for `min_idle_seconds`."""
    try:
        stat = file_path.stat()
    except OSError:
        return False
    if stat.st_size <= 0:
        return False
    if min_idle_seconds <= 0:
        return True
    age = time.time() - stat.st_mtime
    return age >= min_idle_seconds


@contextlib.contextmanager
def _single_instance_lock(lock_path: Path):
    """Prevent overlapping Task Scheduler ticks from rendering the same song twice."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    acquired = False
    try:
        if lock_path.exists():
            # Clean up stale locks older than 2 hours (e.g. after unexpected crash/reboot)
            if (time.time() - lock_path.stat().st_mtime) > 7200:
                try:
                    lock_path.unlink()
                except OSError:
                    pass
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, str(os.getpid()).encode("utf-8"))
        os.close(fd)
        acquired = True
        yield True
    except FileExistsError:
        yield False
    finally:
        if acquired:
            try:
                lock_path.unlink()
            except OSError:
                pass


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


def process_local_once(
    local_dir: Path,
    config_path: Path,
    config: dict[str, Any],
    dry_run: bool = False,
    skip_upload: bool = False,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Scan a locally synced Google Drive folder and render ONLY missing `.mp4`s into `Rendered/`."""
    log = logger or setup_logger("drive_watcher", config["resolved_paths"].get("log_dir"))
    drive_cfg = config.get("google_drive") or {}
    subfolder_name = str(drive_cfg.get("output_subfolder", "Rendered")).strip() or "Rendered"
    video_exts = set(drive_cfg.get("video_extensions") or [".mov", ".mp4", ".mkv", ".webm"])
    stable_s = float(drive_cfg.get("stable_seconds", 15.0))

    if not local_dir.is_dir():
        raise FileNotFoundError(
            f"Local Drive sync folder not found: {local_dir}. "
            "Install/sign in to Google Drive for Desktop and set google_drive.local_sync_dir in config.yaml."
        )

    rendered_dir = local_dir / subfolder_name
    state = find_ready_local_pairs(local_dir, rendered_dir, video_extensions=video_exts)

    ready_stable: list[dict[str, Any]] = []
    still_syncing: list[str] = []
    for pair in state["ready"]:
        v_path = Path(str(pair["video"]["path"]))
        t_path = Path(str(pair["lyrics"]["path"]))
        if _is_file_stable(v_path, stable_s) and _is_file_stable(t_path, stable_s):
            ready_stable.append(pair)
        else:
            still_syncing.append(pair["stem"])

    skipped = state["skipped_rendered"]
    waiting = state["waiting_lyrics"]
    log.info(
        "Local Drive scan (%s): %d ready, %d syncing, %d already in '%s/', %d waiting for .txt",
        local_dir,
        len(ready_stable),
        len(still_syncing),
        len(skipped),
        subfolder_name,
        len(waiting),
    )

    if dry_run:
        return {
            "mode": "local_sync",
            "dry_run": True,
            "local_dir": str(local_dir),
            "rendered_dir": str(rendered_dir),
            "ready": [x["stem"] for x in ready_stable],
            "still_syncing": still_syncing,
            "skipped_rendered": [x["stem"] for x in skipped],
            "waiting_lyrics": [x["stem"] for x in waiting],
            "processed": [],
            "errors": [],
        }

    if ready_stable and not skip_upload:
        rendered_dir.mkdir(parents=True, exist_ok=True)

    processed: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for pair in ready_stable:
        stem = pair["stem"]
        safe_stem = sanitize_slug(stem, max_len=64)
        local_vid = Path(str(pair["video"]["path"]))
        local_txt = Path(str(pair["lyrics"]["path"]))
        try:
            log.info("=== Auto-processing local Drive song: %s ===", stem)
            raw_text = local_txt.read_text(encoding="utf-8")
            meta = parse_telegram_cover_message(raw_text)
            lyrics_body = meta["lyrics"]
            if not lyrics_body.strip():
                raise ValueError(f"Lyric file '{local_txt.name}' contains no lyric text.")

            res = run_cover_pipeline(
                video_path=local_vid,
                lyrics_text=lyrics_body,
                title=meta["title"] or stem,
                artist=meta["artist"] or "",
                grade=meta["grade"],
                aspect=meta["aspect"],
                lut_path=meta["lut"],
                config_path=config_path,
                upload_drive=False,
                output_stem_override=safe_stem,
                logger=log,
            )

            final_drive_mp4 = ""
            if not skip_upload and res.get("mp4_path"):
                src_mp4 = Path(str(res["mp4_path"]))
                dst_mp4 = rendered_dir / f"{safe_stem}.mp4"
                tmp_mp4 = rendered_dir / f".{safe_stem}.mp4.tmp"
                shutil.copy2(src_mp4, tmp_mp4)
                os.replace(tmp_mp4, dst_mp4)
                final_drive_mp4 = str(dst_mp4)
                log.info("Saved MP4-only to synced Drive Rendered/ -> %s", dst_mp4)

            processed.append(
                {
                    "stem": stem,
                    "mp4_path": res.get("mp4_path", ""),
                    "uploaded": bool(final_drive_mp4),
                    "drive_mp4_path": final_drive_mp4,
                }
            )
        except Exception as exc:
            log.exception("Failed processing local Drive song '%s': %s", stem, exc)
            errors.append({"stem": stem, "error": str(exc)})

    return {
        "mode": "local_sync",
        "dry_run": False,
        "local_dir": str(local_dir),
        "rendered_dir": str(rendered_dir),
        "ready": [x["stem"] for x in ready_stable],
        "still_syncing": still_syncing,
        "skipped_rendered": [x["stem"] for x in skipped],
        "waiting_lyrics": [x["stem"] for x in waiting],
        "processed": processed,
        "errors": errors,
    }


def process_drive_once(
    config_path: Path,
    dry_run: bool = False,
    skip_upload: bool = False,
    local_dir_override: Path | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Run one scan-and-render pass (prefers local Google Drive sync dir, else `gdrive` CLI)."""
    config = load_config(config_path)
    drive_cfg = config.get("google_drive") or {}
    log = logger or setup_logger("drive_watcher", config["resolved_paths"].get("log_dir"))

    lock_path = config["resolved_paths"]["workspace_dir"] / "drive_watcher.lock"
    with _single_instance_lock(lock_path) as acquired:
        if not acquired:
            log.info("Another drive_watcher instance is already running; skipping overlapping tick.")
            return {"skipped_locked": True, "ready": [], "processed": [], "errors": []}

        raw_local = str(local_dir_override or drive_cfg.get("local_sync_dir") or "").strip()
        if raw_local:
            return process_local_once(
                local_dir=Path(raw_local).expanduser(),
                config_path=config_path,
                config=config,
                dry_run=dry_run,
                skip_upload=skip_upload,
                logger=log,
            )

        gdrive_bin = shutil.which("gdrive")
        if not gdrive_bin:
            raise RuntimeError(
                "Neither google_drive.local_sync_dir is configured nor `gdrive` CLI is on PATH. "
                "For Option B (Windows Task Scheduler, 0 tokens), install Google Drive for Desktop "
                "and set google_drive.local_sync_dir in config.yaml."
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

        if dry_run:
            return {
                "mode": "gdrive_cli",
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

        processed: list[dict[str, Any]] = []
        errors: list[dict[str, str]] = []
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
                lyrics_body = meta["lyrics"]
                if not lyrics_body.strip():
                    raise ValueError(f"Lyric file '{txt_item.get('name')}' contains no lyric text.")

                res = run_cover_pipeline(
                    video_path=local_vid,
                    lyrics_text=lyrics_body,
                    title=meta["title"] or stem,
                    artist=meta["artist"] or "",
                    grade=meta["grade"],
                    aspect=meta["aspect"],
                    lut_path=meta["lut"],
                    config_path=config_path,
                    upload_drive=False,
                    output_stem_override=safe_stem,
                    logger=log,
                )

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
            "mode": "gdrive_cli",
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
    parser.add_argument(
        "--local-dir",
        default=None,
        help="Path to locally synced Google Drive folder (overrides google_drive.local_sync_dir)",
    )
    parser.add_argument("--once", action="store_true", help="Scan once and exit (default)")
    parser.add_argument("--watch", action="store_true", help="Poll continuously until Ctrl+C")
    parser.add_argument("--interval", type=int, default=None, help="Override poll interval in seconds")
    parser.add_argument("--dry-run", action="store_true", help="List ready/skipped/waiting pairs without rendering")
    parser.add_argument("--skip-upload", action="store_true", help="Render locally without writing to Rendered/")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)
    log = setup_logger("drive_watcher", cfg["resolved_paths"].get("log_dir"))
    interval = int(args.interval or (cfg.get("google_drive") or {}).get("poll_interval_seconds", 120))
    local_override = Path(args.local_dir) if args.local_dir else None

    if not args.watch:
        summary = process_drive_once(
            cfg_path,
            dry_run=args.dry_run,
            skip_upload=args.skip_upload,
            local_dir_override=local_override,
            logger=log,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if not summary.get("errors") else 1

    log.info("Starting Google Drive cover watcher (interval=%ds, press Ctrl+C to stop).", interval)
    while True:
        try:
            process_drive_once(
                cfg_path,
                dry_run=args.dry_run,
                skip_upload=args.skip_upload,
                local_dir_override=local_override,
                logger=log,
            )
        except KeyboardInterrupt:
            log.info("Drive watcher stopped by user.")
            break
        except Exception as exc:
            log.warning("Drive watcher scan error (%s); retrying in %ds.", exc, interval)
        time.sleep(interval)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
