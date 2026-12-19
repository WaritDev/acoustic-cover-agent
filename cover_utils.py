"""Shared utilities for config loading, FFmpeg/FFprobe discovery, media probing, logging, and path URI conversion.

Recycled and adapted from `short-highlight-agent/pipeline_utils.py`.
"""

from __future__ import annotations

import gc
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import unicodedata
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any
from urllib.parse import quote

_WINDOWS_DRIVE_RE = re.compile(r"^([A-Za-z]):[\\/](.*)$")
_WSL_MOUNT_RE = re.compile(r"^/mnt/([A-Za-z])/(.*)$")


class SubprocessError(RuntimeError):
    """Raised when an external binary (ffmpeg/ffprobe) fails or is unavailable."""

    def __init__(self, message: str, cmd: list[str], returncode: int | None = None, stderr: str = "") -> None:
        super().__init__(message)
        self.cmd = cmd
        self.returncode = returncode
        self.stderr = stderr


def is_wsl2() -> bool:
    """Return True when running inside Windows Subsystem for Linux."""
    if os.name != "posix":
        return False
    if os.environ.get("WSL_DISTRO_NAME"):
        return True
    proc_version = Path("/proc/version")
    if proc_version.exists():
        try:
            return "microsoft" in proc_version.read_text(encoding="utf-8", errors="ignore").lower()
        except OSError:
            return False
    return False


def windows_to_wsl_path(path_str: str) -> str:
    """Convert a Windows path to /mnt/<drive>/... when running under WSL2."""
    match = _WINDOWS_DRIVE_RE.match(path_str.strip())
    if not match:
        return path_str
    return f"/mnt/{match.group(1).lower()}/{match.group(2).replace(chr(92), '/')}"


def wsl_to_windows_path(path_str: str) -> str:
    """Convert a /mnt/<drive>/... WSL path to a forward-slash Windows path (<DRIVE>:/...)."""
    normalized = path_str.replace("\\", "/")
    match = _WSL_MOUNT_RE.match(normalized)
    if match:
        return f"{match.group(1).upper()}:/{match.group(2)}"
    win_match = _WINDOWS_DRIVE_RE.match(path_str.strip())
    if win_match:
        return f"{win_match.group(1).upper()}:/{win_match.group(2).replace(chr(92), '/')}"
    return normalized


def to_windows_file_uri(path: str | Path) -> str:
    """Format a path as a DaVinci Resolve compatible file:/// URI."""
    win_path = wsl_to_windows_path(str(path))
    win_match = _WINDOWS_DRIVE_RE.match(win_path)
    if win_match:
        drive = win_match.group(1).upper()
        rest = quote(win_match.group(2).replace("\\", "/"), safe="/-_.~")
        return f"file:///{drive}:/{rest}"
    posix_abs = str(Path(path).resolve()).replace("\\", "/")
    if not posix_abs.startswith("/"):
        posix_abs = "/" + posix_abs
    return "file://" + quote(posix_abs, safe="/-_.~")


def resolve_runtime_path(raw_path: str | Path, base_dir: Path) -> Path:
    """Resolve config paths cleanly across Windows, WSL2, and relative paths."""
    text = os.path.expandvars(str(raw_path).strip())
    if is_wsl2() and _WINDOWS_DRIVE_RE.match(text):
        text = windows_to_wsl_path(text)
    candidate = Path(text).expanduser()
    if not candidate.is_absolute():
        candidate = (base_dir / candidate).resolve()
    return candidate


def load_dotenv_if_present(env_path: Path) -> None:
    """Load key=value pairs from .env without overriding existing environment variables."""
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(dotenv_path=env_path, override=False)
        return
    except ImportError:
        pass

    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def resolve_binary_path(binary_name: str) -> str:
    """Resolve an executable name (like ffmpeg/ffprobe), checking WinGet paths on Windows."""
    text = str(binary_name).strip()
    if not text:
        return text
    found = shutil.which(text)
    if found:
        return found
    if os.name == "nt" and Path(text).name.lower() in {"ffmpeg", "ffmpeg.exe", "ffprobe", "ffprobe.exe"}:
        exe_name = text if text.lower().endswith(".exe") else f"{text}.exe"
        local_app = Path(os.environ.get("LOCALAPPDATA", ""))
        if local_app.exists():
            winget_link = local_app / "Microsoft" / "WinGet" / "Links" / exe_name
            if winget_link.exists():
                return str(winget_link)
            pkg_root = local_app / "Microsoft" / "WinGet" / "Packages"
            if pkg_root.exists():
                for match in sorted(pkg_root.glob(f"Gyan.FFmpeg*/**/bin/{exe_name}"), reverse=True):
                    if match.is_file():
                        return str(match)
    return text


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load YAML or JSON configuration, apply environment overrides, and resolve paths."""
    cfg_file = Path(config_path).resolve()
    base_dir = cfg_file.parent
    load_dotenv_if_present(base_dir / ".env")

    if not cfg_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_file}")

    raw_text = cfg_file.read_text(encoding="utf-8")
    if cfg_file.suffix.lower() == ".json":
        config: dict[str, Any] = json.loads(raw_text)
    else:
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "PyYAML is required to read config.yaml. Run `pip install -r requirements.txt`."
            ) from exc
        loaded = yaml.safe_load(raw_text)
        if not isinstance(loaded, dict):
            raise ValueError(f"Invalid configuration structure in {cfg_file}")
        config = loaded

    config["_base_dir"] = str(base_dir)
    config["_config_path"] = str(cfg_file)

    paths_cfg = config.setdefault("paths", {})
    resolved_paths: dict[str, Path] = {}
    for key in (
        "raw_videos_dir",
        "workspace_dir",
        "resolve_imports_dir",
        "output_dir",
        "log_dir",
        "fonts_dir",
        "luts_dir",
        "models_dir",
        "yunet_model",
        "lyric_prompt_file",
    ):
        val = paths_cfg.get(key)
        if val:
            resolved_paths[key] = resolve_runtime_path(val, base_dir)
    for bin_key in ("ffmpeg_bin", "ffprobe_bin"):
        if paths_cfg.get(bin_key):
            paths_cfg[bin_key] = resolve_binary_path(str(paths_cfg[bin_key]))
    config["resolved_paths"] = resolved_paths

    # Environment variable overrides for credentials & endpoints
    telegram_cfg = config.setdefault("telegram", {})
    if os.environ.get("TELEGRAM_BOT_TOKEN"):
        telegram_cfg["bot_token"] = os.environ["TELEGRAM_BOT_TOKEN"].strip()
    if os.environ.get("TELEGRAM_ALLOWED_CHAT_IDS"):
        ids = [x.strip() for x in os.environ["TELEGRAM_ALLOWED_CHAT_IDS"].split(",") if x.strip()]
        telegram_cfg["allowed_chat_ids"] = ids

    ollama_cfg = config.setdefault("ollama", {})
    if os.environ.get("OLLAMA_BASE_URL"):
        ollama_cfg["base_url"] = os.environ["OLLAMA_BASE_URL"].strip()
    if os.environ.get("OLLAMA_MODEL"):
        ollama_cfg["model"] = os.environ["OLLAMA_MODEL"].strip()
    if os.environ.get("OLLAMA_API_KEY"):
        ollama_cfg["api_key"] = os.environ["OLLAMA_API_KEY"].strip()

    gemini_cfg = config.setdefault("gemini", {})
    if os.environ.get("GEMINI_API_KEY"):
        gemini_cfg["api_key"] = os.environ["GEMINI_API_KEY"].strip()

    deepseek_cfg = config.setdefault("deepseek", {})
    if os.environ.get("DEEPSEEK_API_KEY"):
        deepseek_cfg["api_key"] = os.environ["DEEPSEEK_API_KEY"].strip()
    if os.environ.get("DEEPSEEK_BASE_URL"):
        deepseek_cfg["base_url"] = os.environ["DEEPSEEK_BASE_URL"].strip()
    if os.environ.get("DEEPSEEK_MODEL"):
        deepseek_cfg["model"] = os.environ["DEEPSEEK_MODEL"].strip()

    return config


def setup_logger(name: str, log_dir: Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Create a UTF-8 safe logger writing to stdout and an optional rotating log file."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    target_log_file = str((log_dir / "cover_pipeline.log").resolve()) if log_dir is not None else None
    if logger.handlers:
        existing_files = [
            getattr(h, "baseFilename", None)
            for h in logger.handlers
            if isinstance(h, RotatingFileHandler)
        ]
        if existing_files == ([target_log_file] if target_log_file else []):
            return logger
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except OSError:
            pass

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setLevel(level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_dir / "cover_pipeline.log",
            maxBytes=5 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def run_command(
    cmd: list[str],
    cwd: Path | None = None,
    timeout: int | None = None,
    logger: logging.Logger | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute an external command and raise SubprocessError on failure."""
    if logger:
        logger.debug("Running command: %s", " ".join(cmd))
    try:
        result = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise SubprocessError(
            f"Required executable not found: {cmd[0]}. Please install it and add it to PATH.",
            cmd=cmd,
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise SubprocessError(
            f"Command timed out after {timeout}s: {' '.join(cmd)}",
            cmd=cmd,
            stderr=str(exc.stderr or ""),
        ) from exc

    if result.returncode != 0:
        stderr_tail = (result.stderr or "").strip()[-2000:]
        raise SubprocessError(
            f"Command failed (exit {result.returncode}): {cmd[0]}\n{stderr_tail}",
            cmd=cmd,
            returncode=result.returncode,
            stderr=result.stderr or "",
        )
    return result


def ffprobe_media(
    video_path: Path,
    ffprobe_bin: str = "ffprobe",
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Inspect a source video file with ffprobe and return structured dimensions/streams/duration."""
    resolved_bin = resolve_binary_path(ffprobe_bin)
    cmd = [
        resolved_bin,
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    res = run_command(cmd, logger=logger)
    data = json.loads(res.stdout or "{}")
    streams = data.get("streams") or []
    fmt = data.get("format") or {}

    video_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]

    width = int((video_stream or {}).get("width") or 1920)
    height = int((video_stream or {}).get("height") or 1080)
    fps = 60.0
    if video_stream:
        rate_str = str(video_stream.get("avg_frame_rate") or video_stream.get("r_frame_rate") or "60/1")
        if "/" in rate_str:
            num, den = rate_str.split("/", 1)
            try:
                if float(den) > 0:
                    fps = round(float(num) / float(den), 3)
            except ValueError:
                pass
        else:
            try:
                fps = round(float(rate_str), 3)
            except ValueError:
                pass

    duration = float(fmt.get("duration") or (video_stream or {}).get("duration") or 0.0)
    audio_info = [
        {
            "index": int(s.get("index", idx)),
            "audio_order": idx,
            "sample_rate": int(s.get("sample_rate") or 48000),
            "channels": int(s.get("channels") or 2),
            "codec_name": str(s.get("codec_name") or ""),
        }
        for idx, s in enumerate(audio_streams)
    ]

    return {
        "video_path": str(video_path.resolve()),
        "filename": video_path.name,
        "width": width,
        "height": height,
        "fps": fps,
        "duration": round(duration, 4),
        "has_audio": bool(audio_info),
        "audio_streams": audio_info,
    }


def visual_char_len(text: str) -> float:
    """Measure approximate display width ignoring zero-width Thai combining vowels & tone marks."""
    width = 0.0
    for ch in text:
        cat = unicodedata.category(ch)
        if cat in {"Mn", "Mc", "Cf"}:
            continue
        if ch.isspace() or ch in ",.;:!?'-/|()[]":
            width += 0.5
        elif cat == "So" or ord(ch) >= 0x1F300:
            width += 1.4
        else:
            width += 1.0
    return width


def sanitize_slug(text: str, max_len: int = 40) -> str:
    """Create a filesystem-safe slug preserving letters, digits, Thai combining marks, and underscores."""
    normalized = unicodedata.normalize("NFC", text or "").strip()
    chars: list[str] = []
    for ch in normalized:
        cat = unicodedata.category(ch)
        if ch.isspace() or ch in {"-", "_"}:
            chars.append("_")
        elif cat[0] in {"L", "N", "M"}:
            chars.append(ch)
    cleaned = re.sub(r"_+", "_", "".join(chars)).strip("_")
    if not cleaned:
        return "cover"
    return cleaned[:max_len].strip("_") or "cover"


def release_cuda_memory(logger: logging.Logger | None = None) -> None:
    """Explicitly release PyTorch CUDA cached VRAM."""
    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
            if logger:
                logger.info("Released CUDA VRAM cache.")
            return
    except ImportError:
        pass
    if logger:
        logger.debug("Garbage collection completed (torch CUDA unavailable or not loaded).")


def resolve_output_dimensions(
    media_info: dict[str, Any] | None,
    resolve_cfg: dict[str, Any] | None,
    aspect_override: str | None = None,
) -> dict[str, Any]:
    """Resolve target output resolution/aspect (auto preserves 16:9 landscape with zero crop)."""
    rcfg = resolve_cfg or {}
    fps = int(rcfg.get("fps", 60))
    mode = str(aspect_override or rcfg.get("aspect_mode", "auto")).strip().lower()
    src_w = int((media_info or {}).get("width", 1920))
    src_h = int((media_info or {}).get("height", 1080))

    if mode in {"16:9", "landscape", "horizontal"}:
        is_landscape = True
    elif mode in {"9:16", "portrait", "vertical"}:
        is_landscape = False
    else:
        is_landscape = src_w > src_h

    if is_landscape:
        width = int(rcfg.get("landscape_width", 1920))
        height = int(rcfg.get("landscape_height", 1080))
        aspect = "16:9"
    else:
        width = int(rcfg.get("width", 1080))
        height = int(rcfg.get("height", 1920))
        aspect = "9:16"

    return {
        "width": width,
        "height": height,
        "fps": fps,
        "aspect": aspect,
        "is_landscape": is_landscape,
    }


def clamp(value: float, low: float, high: float) -> float:
    """Clamp value into [low, high]."""
    return max(low, min(high, value))


def format_hms(seconds: float) -> str:
    """Format seconds as HH:MM:SS.mmm."""
    total_ms = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"
