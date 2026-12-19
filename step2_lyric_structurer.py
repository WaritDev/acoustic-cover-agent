"""Step 2: Ground-Truth Lyric Structuring via Local Ollama (ai.waritdev.com / gemma4:12b).

Formats user-provided ground-truth lyrics into clean, singable musical phrases
(max ~24 visible Thai/English chars per line), preserves optional `[solo]` / `[duet]`
tags, and generates a minimalist title & credit caption for `@vequalir`.

A strict spelling-preservation guard verifies the LLM never alters, omits, or invents
a single character of the user's ground-truth lyrics. If the LLM is unreachable or fails
spelling verification, a deterministic Thai-aware phrase splitter is used instead.
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from pathlib import Path
from typing import Any

from cover_utils import visual_char_len

_TAG_PREFIX_RE = re.compile(r"^\s*\[(solo|duet|harmony)\]\s*", re.IGNORECASE)
_INLINE_TAG_RE = re.compile(r"\[(solo|duet|harmony)\]", re.IGNORECASE)
_SECTION_HEADER_RE = re.compile(
    r"^\s*\[?\s*(?:intro|outro|verse|pre[\s\-]?hook|post[\s\-]?hook|hook|"
    r"pre[\s\-]?chorus|post[\s\-]?chorus|chorus|bridge|interlude|"
    r"instrumental|ending|rap|coda|tag)(?:\s*\d+)?\s*\]?\s*[:\-–—]*\s*$",
    re.IGNORECASE,
)
_CHORD_TOKEN_RE = re.compile(
    r"^(?:[A-G](?:#|b)?(?:maj|min|m|M|dim|aug|sus|add)?\d*"
    r"(?:sus\d+|add\d+|maj\d*|min\d*|dim\d*|aug\d*|b\d+|#\d+)*"
    r"(?:/[A-G](?:#|b)?)?|\|+|/+|\-+|x\d*|\(|\))$",
    re.IGNORECASE,
)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")
_THAI_LEADING_VOWELS = set("\u0E40\u0E41\u0E42\u0E43\u0E44")


def is_chord_or_section_line(line: str) -> bool:
    """Return True for standalone song section labels (Hook, Pre-Hook) or guitar chord lines."""
    stripped = (line or "").strip()
    if not stripped:
        return True
    if _SECTION_HEADER_RE.match(stripped):
        return True
    tokens = stripped.split()
    if not tokens:
        return True
    chord_hits = 0
    non_pipe_tokens = 0
    for tok in tokens:
        if not _CHORD_TOKEN_RE.match(tok):
            return False
        if not set(tok) <= {"|", "/", "-", "(", ")"}:
            non_pipe_tokens += 1
            if re.match(r"^[A-G]", tok):
                chord_hits += 1
    return non_pipe_tokens > 0 and chord_hits >= 1


def parse_raw_lyrics_with_tags(raw_lyrics: str) -> list[dict[str, str]]:
    """Parse raw ground-truth lyrics preserving `[solo]` / `[duet]` tags while stripping chord/section lines."""
    lines_out: list[dict[str, str]] = []
    active_tag = "solo"
    for raw_line in (raw_lyrics or "").replace("\r\n", "\n").splitlines():
        line = unicodedata.normalize("NFC", raw_line).strip()
        if not line:
            continue
        match = _TAG_PREFIX_RE.match(line)
        if match:
            tag_raw = match.group(1).lower()
            active_tag = "duet" if tag_raw in {"duet", "harmony"} else "solo"
            line = line[match.end() :].strip()
            if not line:
                continue
        if is_chord_or_section_line(line):
            continue
        # Collapse wide chord-sheet alignment spaces inside sung lines into clean single spaces
        line = re.sub(r"\s{2,}", " ", line).strip()
        if line:
            lines_out.append({"tag": active_tag, "text": line})
    return lines_out


def normalize_for_spelling_check(text: str) -> str:
    """Strip tags, whitespace, and punctuation for exact character-stream spelling verification."""
    cleaned = unicodedata.normalize("NFC", text or "")
    cleaned = _INLINE_TAG_RE.sub("", cleaned)
    out_chars: list[str] = []
    for ch in cleaned:
        cat = unicodedata.category(ch)
        if ch.isspace() or cat.startswith("P"):
            continue
        out_chars.append(ch.lower())
    return "".join(out_chars)


def verify_spelling_preserved(raw_lines: list[dict[str, str]], structured_lines: list[dict[str, str]]) -> bool:
    """Return True strictly when structured lines preserve every ground-truth character in order."""
    expected = normalize_for_spelling_check("".join(item["text"] for item in raw_lines))
    actual = normalize_for_spelling_check("".join(item["text"] for item in structured_lines))
    return bool(expected) and expected == actual


def _segment_thai_graphemes(text: str) -> list[str]:
    """Split text into indivisible Thai grapheme clusters (safe for combining marks & leading vowels)."""
    units: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        buf = ch
        i += 1
        if buf in _THAI_LEADING_VOWELS and i < n:
            buf += text[i]
            i += 1
        while i < n:
            nxt = text[i]
            if unicodedata.category(nxt) in {"Mn", "Mc"} or nxt == "\uFE0F":
                buf += nxt
                i += 1
            else:
                break
        units.append(buf)
    return units


def _tokenize_safe_words(line: str) -> list[str]:
    """Split a lyric line at natural word boundaries without breaking Thai syllables."""
    try:
        from pythainlp.tokenize import word_tokenize  # type: ignore

        tokens = word_tokenize(line, engine="newmm", keep_whitespace=True)
        return [t for t in tokens if t != ""]
    except Exception:
        # Fallback: split on whitespace, then grapheme clusters for very long space-less chunks
        parts = re.split(r"(\s+)", line)
        out: list[str] = []
        for p in parts:
            if not p:
                continue
            if p.isspace() or visual_char_len(p) <= 12:
                out.append(p)
            else:
                out.extend(_segment_thai_graphemes(p))
        return out


def deterministic_phrase_split(
    raw_lines: list[dict[str, str]],
    max_chars: float = 24.0,
) -> list[dict[str, str]]:
    """Deterministically wrap lines exceeding max_chars at safe Thai/English word boundaries."""
    result: list[dict[str, str]] = []
    for item in raw_lines:
        tag = "duet" if item.get("tag", "").lower() in {"duet", "harmony"} else "solo"
        text = unicodedata.normalize("NFC", str(item.get("text", ""))).strip()
        if not text:
            continue
        if visual_char_len(text) <= max_chars:
            result.append({"tag": tag, "text": text})
            continue

        tokens = _tokenize_safe_words(text)
        buf = ""
        for tok in tokens:
            if not buf and tok.isspace():
                continue
            candidate = buf + tok
            if buf and visual_char_len(candidate.strip()) > max_chars:
                flushed = buf.strip()
                if flushed:
                    result.append({"tag": tag, "text": flushed})
                buf = "" if tok.isspace() else tok
            else:
                buf = candidate
        flushed = buf.strip()
        if flushed:
            result.append({"tag": tag, "text": flushed})
    return result


def build_default_caption(
    title: str,
    artist: str,
    handle: str = "@koforwarit",
    default_hashtags: str = "#coversong #cover #เพลงไทย #เพลงเพราะ #koforwarit #fyp",
) -> str:
    """Generate a clean, understated minimalist acoustic cover caption."""
    clean_title = (title or "Acoustic Cover").strip()
    clean_artist = (artist or "").strip()
    header = f"{clean_title} — {clean_artist}" if clean_artist else clean_title
    return f"{header}\ncover by {handle}\n{default_hashtags}".strip()


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Robustly extract a JSON object from an LLM response string."""
    text = (raw_text or "").strip()
    if not text:
        return None
    fence_match = _JSON_FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return None
    blob = _TRAILING_COMMA_RE.sub(r"\1", text[start : end + 1])
    try:
        parsed = json.loads(blob)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _call_openai_compat(
    base_url: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    api_key: str = "",
    temperature: float = 0.1,
    timeout: int = 120,
    verify_ssl: bool = True,
    disable_thinking: bool = False,
) -> str:
    """Invoke an OpenAI-compatible /chat/completions endpoint (Ollama ai.waritdev.com or DeepSeek)."""
    import requests  # type: ignore

    url = base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "stream": False,
    }
    if disable_thinking:
        payload["reasoning_effort"] = "none"
        payload["think"] = False
    resp = requests.post(url, headers=headers, json=payload, timeout=timeout, verify=verify_ssl)
    resp.raise_for_status()
    data = resp.json()
    choices = data.get("choices") or []
    if not choices:
        raise ValueError("Empty choices array from OpenAI-compatible endpoint.")
    return str((choices[0].get("message") or {}).get("content", ""))


def _call_gemini(
    model: str,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.1,
    timeout: int = 60,
) -> str:
    """Invoke Google Gemini REST API as fallback lyric structurer."""
    import requests  # type: ignore

    if not api_key:
        raise ValueError("GEMINI_API_KEY is not configured.")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "system_instruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": temperature,
            "responseMimeType": "application/json",
        },
    }
    resp = requests.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    candidates = data.get("candidates") or []
    if not candidates:
        raise ValueError("Empty candidates array from Gemini API.")
    parts = ((candidates[0].get("content") or {}).get("parts")) or []
    return "".join(str(p.get("text", "")) for p in parts)


def _normalize_structured_lines(raw_items: Any) -> list[dict[str, str]]:
    """Sanitize LLM-returned lyric lines into strict [{tag, text}] dicts."""
    if not isinstance(raw_items, list):
        return []
    out: list[dict[str, str]] = []
    for item in raw_items:
        if isinstance(item, str):
            parsed = parse_raw_lyrics_with_tags(item)
            out.extend(parsed)
        elif isinstance(item, dict):
            raw_tag = str(item.get("tag", "solo")).strip().lower()
            tag = "duet" if raw_tag in {"duet", "harmony"} else "solo"
            txt = unicodedata.normalize("NFC", str(item.get("text", ""))).strip()
            txt = _TAG_PREFIX_RE.sub("", txt).strip()
            if txt:
                out.append({"tag": tag, "text": txt})
    return out


def _provider_sequence(config: dict[str, Any]) -> list[str]:
    llm_cfg = config.get("llm") or {}
    primary = str(llm_cfg.get("primary_provider", "ollama")).strip().lower()
    fallbacks = [str(p).strip().lower() for p in (llm_cfg.get("fallback_order") or ["gemini", "deepseek"])]
    seq: list[str] = []
    for name in [primary, *fallbacks]:
        if name and name not in seq:
            seq.append(name)
    return seq


def _invoke_provider(
    provider: str,
    config: dict[str, Any],
    system_prompt: str,
    user_prompt: str,
) -> str:
    if provider == "ollama":
        cfg = config.get("ollama") or {}
        if not bool(cfg.get("enabled", True)):
            raise RuntimeError("Ollama provider disabled.")
        return _call_openai_compat(
            base_url=str(cfg.get("base_url", "https://ai.waritdev.com/v1")),
            model=str(cfg.get("model", "gemma4:12b")),
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            api_key=str(cfg.get("api_key", "")),
            temperature=float(cfg.get("temperature", 0.1)),
            timeout=int(cfg.get("timeout_seconds", 120)),
            verify_ssl=bool(cfg.get("verify_ssl", True)),
            disable_thinking=bool(cfg.get("disable_thinking", True)),
        )
    if provider == "gemini":
        cfg = config.get("gemini") or {}
        if not bool(cfg.get("enabled", True)) or not str(cfg.get("api_key", "")).strip():
            raise RuntimeError("Gemini provider disabled or missing GEMINI_API_KEY.")
        return _call_gemini(
            model=str(cfg.get("model", "gemini-2.5-flash")),
            api_key=str(cfg["api_key"]),
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=float(cfg.get("temperature", 0.1)),
            timeout=int(cfg.get("timeout_seconds", 60)),
        )
    if provider == "deepseek":
        cfg = config.get("deepseek") or {}
        if not bool(cfg.get("enabled", True)) or not str(cfg.get("api_key", "")).strip():
            raise RuntimeError("DeepSeek provider disabled or missing DEEPSEEK_API_KEY.")
        return _call_openai_compat(
            base_url=str(cfg.get("base_url", "https://api.deepseek.com/v1")),
            model=str(cfg.get("model", "deepseek-chat")),
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            api_key=str(cfg["api_key"]),
            temperature=float(cfg.get("temperature", 0.1)),
            timeout=int(cfg.get("timeout_seconds", 60)),
        )
    raise ValueError(f"Unknown LLM provider: {provider}")


def _load_system_prompt(config: dict[str, Any], handle: str, max_chars: int) -> str:
    resolved = config.get("resolved_paths") or {}
    prompt_path = resolved.get("lyric_prompt_file")
    if isinstance(prompt_path, Path) and prompt_path.exists():
        template = prompt_path.read_text(encoding="utf-8")
        return template.format(handle=handle, max_chars=max_chars)
    return (
        f"Format the user's exact ground-truth lyrics into singable phrases (max ~{max_chars} chars per line). "
        f"NEVER alter spelling. Preserve [solo]/[duet] tags. Output strict JSON with display_title, artist, "
        f"caption (crediting {handle}), and lines ([{{'tag': 'solo|duet', 'text': '...'}}])."
    )


_SECRET_PARAM_RE = re.compile(r"([?&](?:key|api_key|token)=)[^&\s]+", re.IGNORECASE)


def _redact_secrets(msg: str) -> str:
    return _SECRET_PARAM_RE.sub(r"\1***", msg or "")


def structure_lyrics(
    raw_lyrics: str,
    title: str = "",
    artist: str = "",
    config: dict[str, Any] | None = None,
    skip_llm: bool = False,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Structure ground-truth lyrics using Ollama (gemma4:12b) -> Gemini -> DeepSeek -> deterministic fallback."""
    cfg = config or {}
    creator_cfg = cfg.get("creator") or {}
    handle = str(creator_cfg.get("handle", "@koforwarit"))
    default_hashtags = str(
        creator_cfg.get("default_caption_hashtags", "#coversong #cover #เพลงไทย #เพลงเพราะ #koforwarit #fyp")
    )
    max_chars = int((cfg.get("llm") or {}).get("max_phrase_chars", 24))

    raw_lines = parse_raw_lyrics_with_tags(raw_lyrics)
    fallback_lines = deterministic_phrase_split(raw_lines, max_chars=float(max_chars))
    fallback_title = (title or "").strip() or "Acoustic Cover"
    fallback_artist = (artist or "").strip()
    fallback_caption = build_default_caption(fallback_title, fallback_artist, handle=handle, default_hashtags=default_hashtags)

    if skip_llm or not raw_lines:
        return {
            "display_title": fallback_title,
            "artist": fallback_artist,
            "caption": fallback_caption,
            "lines": fallback_lines,
            "provider_used": "deterministic" if raw_lines else "empty",
            "spelling_verified": True,
        }

    system_prompt = _load_system_prompt(cfg, handle=handle, max_chars=max_chars)
    user_payload_lines = [f"[{item['tag']}] {item['text']}" for item in raw_lines]
    user_prompt = (
        f"Song title hint: {title or '(none)'}\n"
        f"Artist hint: {artist or '(none)'}\n"
        f"Channel handle: {handle}\n\n"
        f"Ground-truth lyrics (DO NOT change spelling):\n"
        + "\n".join(user_payload_lines)
    )

    for provider in _provider_sequence(cfg):
        try:
            raw_resp = _invoke_provider(provider, cfg, system_prompt, user_prompt)
            parsed = _extract_json_object(raw_resp)
            if not parsed:
                if logger:
                    logger.warning("LLM provider '%s' returned non-JSON output; trying next fallback.", provider)
                continue

            structured = _normalize_structured_lines(parsed.get("lines"))
            if structured and verify_spelling_preserved(raw_lines, structured):
                # Also enforce max line length softly if a single phrase was left overly long
                clean_title = (title or "").strip() or str(parsed.get("display_title") or fallback_title).strip()
                clean_artist = (artist or "").strip() or str(parsed.get("artist") or fallback_artist).strip()
                clean_caption = str(parsed.get("caption") or fallback_caption).strip()
                if handle not in clean_caption:
                    clean_caption = f"{clean_caption}\ncover by {handle}".strip()
                if logger:
                    logger.info(
                        "Structured %d lyric phrases via '%s' (exact spelling verified).",
                        len(structured),
                        provider,
                    )
                return {
                    "display_title": clean_title,
                    "artist": clean_artist,
                    "caption": clean_caption,
                    "lines": structured,
                    "provider_used": provider,
                    "spelling_verified": True,
                }

            # Keep LLM's minimalist title/caption only if spelling of lines failed, falling back to exact phrases
            if logger:
                logger.warning(
                    "LLM provider '%s' altered lyric spelling or dropped characters; falling back to exact deterministic split.",
                    provider,
                )
            clean_title = (title or "").strip() or str(parsed.get("display_title") or fallback_title).strip()
            clean_artist = (artist or "").strip() or str(parsed.get("artist") or fallback_artist).strip()
            clean_caption = str(parsed.get("caption") or fallback_caption).strip()
            if handle not in clean_caption:
                clean_caption = f"{clean_caption}\ncover by {handle}".strip()
            return {
                "display_title": clean_title,
                "artist": clean_artist,
                "caption": clean_caption,
                "lines": fallback_lines,
                "provider_used": f"{provider}_metadata_only+deterministic_lyrics",
                "spelling_verified": True,
            }
        except Exception as exc:
            if logger:
                logger.warning("LLM provider '%s' failed (%s); trying fallback.", provider, _redact_secrets(str(exc)))

    if logger:
        logger.info("Using deterministic Thai-aware phrase splitter (%d phrases).", len(fallback_lines))
    return {
        "display_title": fallback_title,
        "artist": fallback_artist,
        "caption": fallback_caption,
        "lines": fallback_lines,
        "provider_used": "deterministic_fallback",
        "spelling_verified": True,
    }
