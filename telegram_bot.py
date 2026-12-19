"""Manual Telegram Bot Handler for the Acoustic & Vocal Cover Short-Form Video Pipeline.

No auto-scheduler — runs long-polling and triggers ONLY when a user sends a video file
with a caption (or replies to a video message) containing ground-truth lyrics and optional
metadata lines:
    Title: แสงจันทร์
    Artist: มาลีฮวนน่า
    Grade: golden_hour
    ---
    [solo] คืนนี้จันทร์สว่าง
    [duet] ใจเราคิดถึงกัน

Delivers back the rendered 9:16 `.mp4` + `.fcpxml` (plus optional `.srt` / `.ass`) and minimalist caption.
"""

from __future__ import annotations

import argparse
import contextlib
import html
import logging
import re
import socket
import time
from pathlib import Path
from typing import Any

from cover_utils import load_config, setup_logger

_META_LINE_RE = re.compile(r"^\s*(title|artist|grade|aspect|lut)\s*[:=]\s*(.+?)\s*$", re.IGNORECASE)
_ALLOWED_GRADES = {"soft_warm", "cozy_wood", "golden_hour", "none"}
_ALLOWED_ASPECTS = {"auto", "16:9", "9:16"}


@contextlib.contextmanager
def _force_ipv4_for_telegram():
    """Prefer IPv4 for Telegram uploads to avoid Windows IPv6 stalls (recycled from main_pipeline.py)."""
    try:
        import urllib3.util.connection as urllib3_conn  # type: ignore
    except ImportError:
        yield
        return
    orig_gai = urllib3_conn.allowed_gai_family
    urllib3_conn.allowed_gai_family = lambda: socket.AF_INET
    try:
        yield
    finally:
        urllib3_conn.allowed_gai_family = orig_gai


def parse_telegram_cover_message(text: str) -> dict[str, Any]:
    """Extract optional Title/Artist/Grade/LUT header lines and exact ground-truth lyrics."""
    raw = (text or "").replace("\r\n", "\n").strip()
    if not raw:
        return {"title": "", "artist": "", "grade": None, "lut": None, "lyrics": ""}

    # Optional explicit separator "---" splits metadata from lyrics
    if "\n---\n" in raw:
        header_part, lyrics_part = raw.split("\n---\n", 1)
        header_lines = header_part.splitlines()
        lyric_lines = lyrics_part.splitlines()
    else:
        header_lines = []
        lyric_lines = []
        in_header = True
        for line in raw.splitlines():
            if in_header and _META_LINE_RE.match(line):
                header_lines.append(line)
            else:
                if line.strip():
                    in_header = False
                lyric_lines.append(line)

    title = ""
    artist = ""
    grade: str | None = None
    aspect: str | None = None
    lut: str | None = None
    for line in header_lines:
        m = _META_LINE_RE.match(line)
        if not m:
            continue
        key = m.group(1).lower()
        val = m.group(2).strip()
        if key == "title":
            title = val
        elif key == "artist":
            artist = val
        elif key == "grade":
            g = val.lower()
            if g in _ALLOWED_GRADES:
                grade = g
        elif key == "aspect":
            a = val.lower()
            if a in _ALLOWED_ASPECTS:
                aspect = a
        elif key == "lut":
            lut = val

    lyrics = "\n".join(lyric_lines).strip()
    return {
        "title": title,
        "artist": artist,
        "grade": grade,
        "aspect": aspect,
        "lut": lut,
        "lyrics": lyrics,
    }


def _extract_video_file_info(message: dict[str, Any]) -> dict[str, Any] | None:
    """Support video uploads, video documents, or replies to a video message."""
    for field in ("video", "document"):
        obj = message.get(field)
        if isinstance(obj, dict) and obj.get("file_id"):
            if field == "document":
                mime = str(obj.get("mime_type", "")).lower()
                fname = str(obj.get("file_name", "")).lower()
                if not mime.startswith("video/") and not fname.endswith((".mp4", ".mov", ".mkv", ".webm")):
                    continue
            return {
                "file_id": str(obj["file_id"]),
                "file_name": str(obj.get("file_name") or f"telegram_{obj.get('file_unique_id', 'cover')}.mp4"),
                "file_size": int(obj.get("file_size") or 0),
            }
    return None


def _is_chat_allowed(chat_id: str, telegram_cfg: dict[str, Any]) -> bool:
    allowed = [str(x).strip() for x in (telegram_cfg.get("allowed_chat_ids") or []) if str(x).strip()]
    return (not allowed) or (chat_id in allowed)


def _download_telegram_file(bot_token: str, file_id: str, dst_path: Path, timeout: int = 180) -> Path:
    import requests  # type: ignore

    api_base = f"https://api.telegram.org/bot{bot_token}"
    info_resp = requests.get(f"{api_base}/getFile", params={"file_id": file_id}, timeout=30)
    info_resp.raise_for_status()
    file_path_remote = str(((info_resp.json().get("result")) or {}).get("file_path", ""))
    if not file_path_remote:
        raise RuntimeError(f"Telegram getFile returned no file_path for {file_id}")

    download_url = f"https://api.telegram.org/file/bot{bot_token}/{file_path_remote}"
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(download_url, stream=True, timeout=timeout) as r:
        r.raise_for_status()
        with dst_path.open("wb") as fh:
            for chunk in r.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    fh.write(chunk)
    return dst_path


def _send_message(bot_token: str, chat_id: str, text: str, parse_mode: str | None = "HTML") -> None:
    import requests  # type: ignore

    payload: dict[str, Any] = {"chat_id": chat_id, "text": text, "disable_web_page_preview": True}
    if parse_mode:
        payload["parse_mode"] = parse_mode
    requests.post(f"https://api.telegram.org/bot{bot_token}/sendMessage", json=payload, timeout=30).raise_for_status()


def _send_document(bot_token: str, chat_id: str, file_path: Path, caption: str = "") -> None:
    import requests  # type: ignore

    with file_path.open("rb") as fh:
        requests.post(
            f"https://api.telegram.org/bot{bot_token}/sendDocument",
            data={"chat_id": chat_id, "caption": caption[:1000]},
            files={"document": (file_path.name, fh)},
            headers={"Connection": "close"},
            timeout=120,
        ).raise_for_status()


def deliver_result_to_chat(
    bot_token: str,
    chat_id: str,
    result: dict[str, Any],
    config: dict[str, Any],
    logger: logging.Logger | None = None,
) -> None:
    """Deliver rendered 9:16 `.mp4`, DaVinci Resolve `.fcpxml`, optional `.srt`/`.ass`, and caption."""
    import requests  # type: ignore

    if not bot_token or bot_token == "your_telegram_bot_token_here":
        raise ValueError("TELEGRAM_BOT_TOKEN is not configured.")

    tg_cfg = config.get("telegram") or {}
    resolve_cfg = config.get("resolve_export") or {}
    max_upload_mb = float(tg_cfg.get("max_upload_mb", 48.0))
    send_subs = bool(tg_cfg.get("send_subtitles", True))

    title = html.escape(str(result.get("display_title", "Acoustic Cover")))
    grade = html.escape(str(result.get("grade_preset", "soft_warm")))
    dur = float((result.get("trim_info") or {}).get("trimmed_duration", 0.0))
    caption_text = html.escape(str(result.get("caption", "")))
    loudness = result.get("loudness") or {}
    lufs_line = (
        f"\n<b>Loudness:</b> {loudness['integrated_lufs']:.1f} LUFS (TP {loudness['true_peak_dbtp']:.1f} dBTP)"
        if loudness.get("integrated_lufs") is not None
        else ""
    )
    summary_html = (
        f"<b>Acoustic Cover Ready</b>\n"
        f"<b>Title:</b> {title}  |  <b>Grade:</b> <code>{grade}</code>  |  <b>Duration:</b> {dur:.1f}s"
        f"{lufs_line}\n\n"
        f"{caption_text}"
    )

    with _force_ipv4_for_telegram():
        _send_message(bot_token, chat_id, summary_html, parse_mode="HTML")

        mp4_str = str(result.get("mp4_path", ""))
        if mp4_str and Path(mp4_str).exists():
            mp4_path = Path(mp4_str)
            size_mb = mp4_path.stat().st_size / (1024 * 1024)
            if size_mb <= max_upload_mb:
                api_base = f"https://api.telegram.org/bot{bot_token}"
                out_spec = result.get("output_spec") or resolve_cfg
                with mp4_path.open("rb") as fh:
                    requests.post(
                        f"{api_base}/sendVideo",
                        data={
                            "chat_id": chat_id,
                            "caption": str(result.get("display_title", "Acoustic Cover"))[:1000],
                            "width": int(out_spec.get("width", 1920)),
                            "height": int(out_spec.get("height", 1080)),
                            "duration": max(1, int(round(dur))),
                            "supports_streaming": "true",
                        },
                        files={"video": (mp4_path.name, fh, "video/mp4")},
                        headers={"Connection": "close"},
                        timeout=180,
                    ).raise_for_status()
            else:
                _send_message(
                    bot_token,
                    chat_id,
                    f"Rendered MP4 is {size_mb:.1f} MB (exceeds {max_upload_mb:.0f} MB Telegram limit). Saved at:\n{mp4_path}",
                    parse_mode=None,
                )

        fcpxml_str = str(result.get("fcpxml_path", ""))
        if fcpxml_str and Path(fcpxml_str).exists():
            _send_document(bot_token, chat_id, Path(fcpxml_str), caption="DaVinci Resolve FCPXML 1.9")

        if send_subs:
            for key, label in (("srt_path", "SRT Subtitles"), ("ass_path", "ASS Minimalist Subtitles")):
                p_str = str(result.get(key, ""))
                if p_str and Path(p_str).exists():
                    _send_document(bot_token, chat_id, Path(p_str), caption=label)

    if logger:
        logger.info("Delivered acoustic cover outputs to Telegram chat %s.", chat_id)


def handle_telegram_update(
    update: dict[str, Any],
    config_path: Path,
    config: dict[str, Any],
    pending_videos: dict[str, dict[str, Any]],
    logger: logging.Logger | None = None,
) -> bool:
    """Process a single Telegram update message (video+caption OR video followed by reply lyrics)."""
    from run_cover import run_cover_pipeline

    message = update.get("message") or update.get("edited_message")
    if not isinstance(message, dict):
        return False

    chat_id = str(((message.get("chat")) or {}).get("id", "")).strip()
    if not chat_id:
        return False

    tg_cfg = config.get("telegram") or {}
    bot_token = str(tg_cfg.get("bot_token", "")).strip()
    if not _is_chat_allowed(chat_id, tg_cfg):
        if logger:
            logger.warning("Ignoring message from unauthorized Telegram chat_id=%s", chat_id)
        return False

    text = str(message.get("caption") or message.get("text") or "").strip()
    video_info = _extract_video_file_info(message)
    reply_msg = message.get("reply_to_message")
    reply_video = _extract_video_file_info(reply_msg) if isinstance(reply_msg, dict) else None

    if text.lower() in {"/start", "/help"}:
        _send_message(
            bot_token,
            chat_id,
            "Send a cover video with lyrics in the caption, or reply to your uploaded video with:\n"
            "<code>Title: Song Name\nArtist: Original Artist\nGrade: soft_warm\n---\n[solo] Lyric line 1\n[duet] Lyric line 2</code>",
            parse_mode="HTML",
        )
        return True

    # Case 1: Video arrived without lyrics caption — remember it until user replies with lyrics
    if video_info and not text:
        pending_videos[chat_id] = video_info
        _send_message(
            bot_token,
            chat_id,
            "Video received. Please reply with your ground-truth lyrics (and optional Title:/Artist:/Grade: headers).",
            parse_mode=None,
        )
        return True

    # Case 2: Determine source video (attached directly, replied-to, or pending from previous message)
    target_video = video_info or reply_video or pending_videos.pop(chat_id, None)
    if not target_video or not text:
        return False

    parsed = parse_telegram_cover_message(text)
    if not parsed["lyrics"]:
        _send_message(bot_token, chat_id, "No lyric lines found. Please include the ground-truth lyrics.", parse_mode=None)
        return False

    inbox_dir = config["resolved_paths"]["workspace_dir"] / "telegram_inbox"
    local_video = inbox_dir / f"{int(time.time())}_{Path(target_video['file_name']).name}"
    _send_message(bot_token, chat_id, "Processing your acoustic cover... I'll send the rendered MP4 + FCPXML shortly.", parse_mode=None)

    try:
        with _force_ipv4_for_telegram():
            _download_telegram_file(bot_token, target_video["file_id"], local_video)

        result = run_cover_pipeline(
            video_path=local_video,
            lyrics_text=parsed["lyrics"],
            title=parsed["title"],
            artist=parsed["artist"],
            grade=parsed["grade"],
            aspect=parsed["aspect"],
            lut_path=parsed["lut"],
            config_path=config_path,
            logger=logger,
        )
        deliver_result_to_chat(bot_token, chat_id, result, config, logger=logger)
    except Exception as exc:
        if logger:
            logger.exception("Telegram cover job failed: %s", exc)
        with _force_ipv4_for_telegram():
            _send_message(bot_token, chat_id, f"Pipeline error: {exc}", parse_mode=None)
    return True


def run_bot_polling(config_path: Path) -> None:
    """Run manual long-polling Telegram bot listener until interrupted (Ctrl+C)."""
    import requests  # type: ignore

    config = load_config(config_path)
    tg_cfg = config.get("telegram") or {}
    logger = setup_logger("telegram_bot", config["resolved_paths"].get("log_dir"))

    bot_token = str(tg_cfg.get("bot_token", "")).strip()
    if not bot_token or bot_token == "your_telegram_bot_token_here":
        raise SystemExit("Please set TELEGRAM_BOT_TOKEN in .env before running telegram_bot.py.")

    poll_timeout = int(tg_cfg.get("poll_timeout_seconds", 30))
    api_base = f"https://api.telegram.org/bot{bot_token}"
    offset = 0
    pending_videos: dict[str, dict[str, Any]] = {}

    logger.info("Telegram Cover Bot started (manual trigger only, press Ctrl+C to stop).")
    while True:
        try:
            with _force_ipv4_for_telegram():
                resp = requests.get(
                    f"{api_base}/getUpdates",
                    params={"offset": offset, "timeout": poll_timeout},
                    timeout=poll_timeout + 15,
                )
                resp.raise_for_status()
                updates = resp.json().get("result") or []

            for upd in updates:
                offset = max(offset, int(upd.get("update_id", 0)) + 1)
                handle_telegram_update(upd, config_path, config, pending_videos, logger=logger)
        except KeyboardInterrupt:
            logger.info("Telegram bot stopped by user.")
            break
        except Exception as exc:
            logger.warning("Polling error (%s); retrying in 5s.", exc)
            time.sleep(5)


def main() -> None:
    parser = argparse.ArgumentParser(description="Manual Telegram Bot Handler for Acoustic Cover Pipeline")
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parent / "config.yaml"),
        help="Path to config.yaml",
    )
    args = parser.parse_args()
    run_bot_polling(Path(args.config))


if __name__ == "__main__":
    main()
