"""Google Drive upload helper using the `gdrive` CLI (plugin integration).

Automatically creates/reuses a `Rendered/` subfolder inside the configured source
Drive folder and uploads the finished `.mp4`, `.fcpxml`, and optional `.srt` / `.ass`
subtitle files. Gracefully skips if the `gdrive` CLI is unavailable on PATH.
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any

from cover_utils import SubprocessError, run_command

_FOLDER_MIME = "application/vnd.google-apps.folder"


def _run_gdrive_with_retry(
    args: list[str],
    gdrive_bin: str = "gdrive",
    retries: int = 4,
    logger: logging.Logger | None = None,
) -> Any:
    """Invoke `gdrive` with exponential backoff on transient per-minute quota 403 errors."""
    cmd = [gdrive_bin, *args]
    delay = 5.0
    for attempt in range(retries):
        try:
            return run_command(cmd, logger=logger)
        except SubprocessError as exc:
            msg = (exc.stderr or str(exc)).lower()
            if ("ratelimitexceeded" in msg or "quota exceeded" in msg) and attempt < retries - 1:
                if logger:
                    logger.warning("Google Drive rate limit hit; retrying in %.0fs (attempt %d/%d)...", delay, attempt + 1, retries)
                time.sleep(delay)
                delay = min(30.0, delay * 2.0)
                continue
            raise


def find_or_create_subfolder(
    parent_folder_id: str,
    subfolder_name: str = "Rendered",
    gdrive_bin: str = "gdrive",
    logger: logging.Logger | None = None,
) -> str:
    """Return the ID of `subfolder_name` inside `parent_folder_id`, creating it if absent."""
    ls_res = _run_gdrive_with_retry(
        ["readonly", "ls", parent_folder_id, "--max", "100", "--json"],
        gdrive_bin=gdrive_bin,
        logger=logger,
    )
    items = json.loads(ls_res.stdout or "[]")
    if isinstance(items, list):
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
    created: dict[str, Any] = {}
    try:
        parsed = json.loads(mk_res.stdout or "{}")
        if isinstance(parsed, dict):
            created = parsed
    except json.JSONDecodeError:
        pass
    new_id = str(created.get("id", "")).strip()
    if not new_id:
        ls_after = _run_gdrive_with_retry(
            ["readonly", "ls", parent_folder_id, "--max", "100", "--json"],
            gdrive_bin=gdrive_bin,
            logger=logger,
        )
        for item in json.loads(ls_after.stdout or "[]"):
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
        info["raw_output"] = (res.stdout or "").strip()
    if logger:
        logger.info("Uploaded to Drive: %s (id=%s)", file_path.name, info.get("id", "?"))
    return info


def upload_cover_outputs(
    result: dict[str, Any],
    drive_cfg: dict[str, Any] | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Upload finished cover artifacts (.mp4, .fcpxml, optional .srt/.ass) to Google Drive."""
    cfg = drive_cfg or {}
    parent_folder_id = str(cfg.get("folder_id", "")).strip()
    subfolder_name = str(cfg.get("output_subfolder", "Rendered")).strip() or "Rendered"
    upload_subs = bool(cfg.get("upload_subtitles", True))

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

    keys_to_upload = ["mp4_path", "fcpxml_path"]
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
        "files": uploaded_files,
    }
