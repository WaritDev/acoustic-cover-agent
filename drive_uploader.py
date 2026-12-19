"""Google Drive sync & upload helpers using the `gdrive` CLI (plugin integration).

Supports:
  - Discovering ready `<stem>.<video_ext>` + `<stem>.txt` pairs inside the source Drive folder
  - Skipping songs that already have a matching `.mp4` inside the `Rendered/` subfolder
  - Uploading **ONLY `.mp4`** by default (configurable via `google_drive.upload_only_mp4`)
  - Automatic retry with exponential backoff on transient Drive 403 `rateLimitExceeded` errors
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import time
import unicodedata
from pathlib import Path
from typing import Any

from cover_utils import SubprocessError, run_command

_FOLDER_MIME = "application/vnd.google-apps.folder"
_TEXT_EXTENSIONS = {".txt"}
_DEFAULT_VIDEO_EXTS = {".mov", ".mp4", ".mkv", ".webm"}
_DATE_PREFIX_RE = re.compile(r"^\d{4}-\d{2}-\d{2}_")


def _norm_stem(name: str) -> str:
    """Normalize a filename stem (NFC + trimmed + lowercase) for reliable Thai/English matching."""
    stem = Path(unicodedata.normalize("NFC", name or "")).stem
    return stem.strip().lower()


def _is_already_rendered(stem_norm: str, rendered_items: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Return matching rendered MP4 item if `stem_norm` already exists inside `Rendered/`."""
    for item in rendered_items:
        if not isinstance(item, dict):
            continue
        r_name = unicodedata.normalize("NFC", str(item.get("name", ""))).strip()
        if not r_name.lower().endswith(".mp4"):
            continue
        r_stem = Path(r_name).stem.strip().lower()
        # Exact match (e.g. เด๋อ.mp4) OR timestamped match (e.g. 2026-12-19_เด๋อ_smooth.mp4)
        stripped = _DATE_PREFIX_RE.sub("", r_stem)
        if r_stem == stem_norm or stripped == stem_norm or stripped.startswith(stem_norm + "_"):
            return item
    return None


def find_ready_drive_pairs(
    source_items: list[dict[str, Any]],
    rendered_items: list[dict[str, Any]],
    video_extensions: set[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Match ready video + `.txt` pairs, separating already-rendered and waiting items."""
    v_exts = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in (video_extensions or _DEFAULT_VIDEO_EXTS)}

    videos_by_stem: dict[str, dict[str, Any]] = {}
    texts_by_stem: dict[str, dict[str, Any]] = {}

    for item in source_items:
        if not isinstance(item, dict) or item.get("mimeType") == _FOLDER_MIME:
            continue
        name = unicodedata.normalize("NFC", str(item.get("name", ""))).strip()
        if not name:
            continue
        ext = Path(name).suffix.lower()
        stem_norm = _norm_stem(name)
        if ext in v_exts:
            prev = videos_by_stem.get(stem_norm)
            if prev is None or str(item.get("modifiedTime", "")) > str(prev.get("modifiedTime", "")):
                videos_by_stem[stem_norm] = item
        elif ext in _TEXT_EXTENSIONS or item.get("mimeType") == "text/plain":
            prev = texts_by_stem.get(stem_norm)
            if prev is None or str(item.get("modifiedTime", "")) > str(prev.get("modifiedTime", "")):
                texts_by_stem[stem_norm] = item

    ready: list[dict[str, Any]] = []
    skipped_rendered: list[dict[str, Any]] = []
    waiting_lyrics: list[dict[str, Any]] = []

    for stem_norm in sorted(videos_by_stem.keys()):
        vid = videos_by_stem[stem_norm]
        display_stem = Path(unicodedata.normalize("NFC", str(vid.get("name", "")))).stem.strip()
        matched_rendered = _is_already_rendered(stem_norm, rendered_items)
        if matched_rendered is not None:
            skipped_rendered.append({"stem": display_stem, "video": vid, "rendered": matched_rendered})
            continue
        txt = texts_by_stem.get(stem_norm)
        if txt is None:
            waiting_lyrics.append({"stem": display_stem, "video": vid})
            continue
        ready.append({"stem": display_stem, "video": vid, "lyrics": txt})

    return {
        "ready": ready,
        "skipped_rendered": skipped_rendered,
        "waiting_lyrics": waiting_lyrics,
    }


def find_ready_local_pairs(
    local_dir: Path,
    rendered_dir: Path,
    video_extensions: set[str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Scan a locally synced Google Drive folder for ready `<stem>.mov` + `<stem>.txt` pairs."""
    source_items: list[dict[str, Any]] = []
    if local_dir.is_dir():
        for entry in sorted(local_dir.iterdir()):
            if not entry.is_file():
                continue
            try:
                stat = entry.stat()
            except OSError:
                continue
            source_items.append(
                {
                    "id": str(entry.resolve()),
                    "name": entry.name,
                    "path": str(entry.resolve()),
                    "size": stat.st_size,
                    "mtime": stat.st_mtime,
                    "modifiedTime": str(stat.st_mtime),
                }
            )

    rendered_items: list[dict[str, Any]] = []
    if rendered_dir.is_dir():
        for entry in sorted(rendered_dir.iterdir()):
            if not entry.is_file():
                continue
            rendered_items.append(
                {
                    "id": str(entry.resolve()),
                    "name": entry.name,
                    "path": str(entry.resolve()),
                }
            )

    return find_ready_drive_pairs(source_items, rendered_items, video_extensions=video_extensions)


def _run_gdrive_with_retry(
    args: list[str],
    gdrive_bin: str = "gdrive",
    retries: int = 5,
    logger: logging.Logger | None = None,
) -> Any:
    """Invoke `gdrive` with exponential backoff on transient per-minute quota 403 errors."""
    cmd = [gdrive_bin, *args]
    delay = 6.0
    for attempt in range(retries):
        try:
            return run_command(cmd, logger=logger)
        except SubprocessError as exc:
            msg = (exc.stderr or str(exc)).lower()
            if ("ratelimitexceeded" in msg or "quota exceeded" in msg) and attempt < retries - 1:
                if logger:
                    logger.warning(
                        "Google Drive rate limit hit; retrying in %.0fs (attempt %d/%d)...",
                        delay,
                        attempt + 1,
                        retries,
                    )
                time.sleep(delay)
                delay = min(35.0, delay * 1.8)
                continue
            raise


def list_drive_folder(
    folder_id: str,
    gdrive_bin: str = "gdrive",
    max_items: int = 100,
    logger: logging.Logger | None = None,
) -> list[dict[str, Any]]:
    """List files inside a Google Drive folder."""
    res = _run_gdrive_with_retry(
        ["readonly", "ls", folder_id, "--max", str(max_items), "--json"],
        gdrive_bin=gdrive_bin,
        logger=logger,
    )
    items = json.loads(res.stdout or "[]")
    return items if isinstance(items, list) else []


def download_drive_file(
    file_id: str,
    out_path: Path,
    gdrive_bin: str = "gdrive",
    logger: logging.Logger | None = None,
) -> Path:
    """Download a file from Google Drive to `out_path`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _run_gdrive_with_retry(
        ["readonly", "download", file_id, "--out", str(out_path)],
        gdrive_bin=gdrive_bin,
        logger=logger,
    )
    return out_path


def find_or_create_subfolder(
    parent_folder_id: str,
    subfolder_name: str = "Rendered",
    gdrive_bin: str = "gdrive",
    logger: logging.Logger | None = None,
) -> str:
    """Return the ID of `subfolder_name` inside `parent_folder_id`, creating it if absent."""
    items = list_drive_folder(parent_folder_id, gdrive_bin=gdrive_bin, logger=logger)
    for item in items:
        if (
            isinstance(item, dict)
            and item.get("mimeType") == _FOLDER_MIME
            and str(item.get("name", "")).strip() == subfolder_name.strip()
            and item.get("id")
        ):
            if logger:
                logger.info("Reusing existing Drive subfolder '%s' (%s).", subfolder_name, item["id"])
            return str(item["id"])

    mk_res = _run_gdrive_with_retry(
        ["mutate", "mkdir", subfolder_name, "--parent", parent_folder_id, "--json"],
        gdrive_bin=gdrive_bin,
        logger=logger,
    )
    new_id = ""
    try:
        parsed = json.loads(mk_res.stdout or "{}")
        if isinstance(parsed, dict):
            new_id = str(parsed.get("id", "")).strip()
    except json.JSONDecodeError:
        match = re.search(r"ID:\s*([A-Za-z0-9_\-]+)", mk_res.stdout or "")
        if match:
            new_id = match.group(1)

    if not new_id:
        for item in list_drive_folder(parent_folder_id, gdrive_bin=gdrive_bin, logger=logger):
            if (
                isinstance(item, dict)
                and item.get("mimeType") == _FOLDER_MIME
                and str(item.get("name", "")).strip() == subfolder_name.strip()
                and item.get("id")
            ):
                new_id = str(item["id"])
                break
    if not new_id:
        raise RuntimeError(f"Failed to determine ID of Drive subfolder '{subfolder_name}'.")
    if logger:
        logger.info("Created Drive subfolder '%s' (%s).", subfolder_name, new_id)
    return new_id


def upload_file_to_folder(
    file_path: Path,
    folder_id: str,
    gdrive_bin: str = "gdrive",
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Upload a single local file into a Google Drive folder using `gdrive mutate upload`."""
    res = _run_gdrive_with_retry(
        ["mutate", "upload", str(file_path), "--parent", folder_id, "--json"],
        gdrive_bin=gdrive_bin,
        logger=logger,
    )
    info: dict[str, Any] = {"local_path": str(file_path), "name": file_path.name}
    try:
        parsed = json.loads(res.stdout or "{}")
        if isinstance(parsed, dict):
            info.update(parsed)
    except json.JSONDecodeError:
        match = re.search(r"ID:\s*([A-Za-z0-9_\-]+)", res.stdout or "")
        if match:
            info["id"] = match.group(1)
        info["raw_output"] = (res.stdout or "").strip()
    if logger:
        logger.info("Uploaded to Drive: %s (id=%s)", file_path.name, info.get("id", "?"))
    return info


def upload_cover_outputs(
    result: dict[str, Any],
    drive_cfg: dict[str, Any] | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Upload finished cover artifacts to Google Drive (ONLY `.mp4` by default)."""
    cfg = drive_cfg or {}
    parent_folder_id = str(cfg.get("folder_id", "")).strip()
    subfolder_name = str(cfg.get("output_subfolder", "Rendered")).strip() or "Rendered"
    only_mp4 = bool(cfg.get("upload_only_mp4", True))
    upload_fcpxml = (not only_mp4) and bool(cfg.get("upload_fcpxml", False))
    upload_subs = (not only_mp4) and bool(cfg.get("upload_subtitles", False))

    if not parent_folder_id:
        raise ValueError("google_drive.folder_id is not configured in config.yaml.")

    gdrive_bin = shutil.which("gdrive")
    if not gdrive_bin:
        if logger:
            logger.warning("`gdrive` CLI not found on PATH; skipping Google Drive upload.")
        return {"uploaded": False, "reason": "gdrive_cli_missing", "files": []}

    target_folder_id = find_or_create_subfolder(
        parent_folder_id=parent_folder_id,
        subfolder_name=subfolder_name,
        gdrive_bin=gdrive_bin,
        logger=logger,
    )

    keys_to_upload = ["mp4_path"]
    if upload_fcpxml:
        keys_to_upload.append("fcpxml_path")
    if upload_subs:
        keys_to_upload.extend(["srt_path", "ass_path"])

    uploaded_files: list[dict[str, Any]] = []
    for key in keys_to_upload:
        raw_p = str(result.get(key, "")).strip()
        if not raw_p:
            continue
        p = Path(raw_p)
        if p.is_file():
            uploaded_files.append(
                upload_file_to_folder(
                    file_path=p,
                    folder_id=target_folder_id,
                    gdrive_bin=gdrive_bin,
                    logger=logger,
                )
            )

    return {
        "uploaded": bool(uploaded_files),
        "folder_id": target_folder_id,
        "folder_url": f"https://drive.google.com/drive/folders/{target_folder_id}",
        "only_mp4": only_mp4,
        "files": uploaded_files,
    }
