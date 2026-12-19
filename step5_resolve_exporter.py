"""Step 5: Aesthetic Minimalist Subtitle (.ass / .srt) & DaVinci Resolve FCPXML 1.9 Exporter.

Recycled and adapted from `short-highlight-agent/step3_resolve_exporter.py` with Thai diacritic-safe
libass configuration (`Bold=0`, `Spacing=0`, NFC normalization, `WrapStyle: 2`, `fontsdir`).

Acoustic aesthetic:
  - Font: `Anuphan` or `Prompt` (Medium/SemiBold)
  - Main vocals (`[solo]`): Warm Ivory/Cream (`#FAF6F0`)
  - Duet / harmony (`[duet]`): Soft Warm Gold (`#E6C280`)
  - Soft dark espresso outline (`#241E1A`, `2.8px`) + gentle drop shadow
  - Smooth opacity fade (`\\fad(140,120)`) — no gaming pop/shake tags
  - Positioned in lower-middle safe zone (~70% Y) with subtle song title + `@vequalir` watermark
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import unicodedata
import uuid
import xml.etree.ElementTree as ET
from fractions import Fraction
from pathlib import Path
from typing import Any

from cover_utils import clamp, to_windows_file_uri, visual_char_len

DEFAULT_ACOUSTIC_SUBTITLE_STYLE: dict[str, Any] = {
    "font_name": "Prompt Medium",
    "font_size": 68,
    "bold": 0,
    "spacing": 0,
    "safe_zone_y_pct": 0.72,
    "margin_l": 72,
    "margin_r": 72,
    "main_color": "#FAF6F0",
    "duet_color": "#E8D5B7",
    "karaoke_enabled": True,
    "karaoke_style": "kf_sweep",
    "karaoke_sung_color": "#F3C46D",
    "karaoke_duet_sung_color": "#FFE09E",
    "outline_color": "#241E1A",
    "outline_width": 3.4,
    "shadow_color": "#1A1411",
    "shadow_alpha": "88",
    "shadow_depth": 2.2,
    "fade_in_ms": 140,
    "fade_out_ms": 320,
    "tail_hold_ms": 380,
    "min_gap_before_next_ms": 60,
    "max_chars_per_line": 24.0,
    "anticipation_ms": -40,
    "show_title_card": True,
    "title_font_size": 46,
    "title_y_px": 230,
    "title_duration_seconds": 4.5,
    "show_watermark": True,
    "watermark_text": "@koforwarit",
    "watermark_font_size": 32,
    "watermark_y_px": 170,
    "watermark_alpha": "50",
}


def color_to_ass_bgr(color: str, alpha: str = "00") -> str:
    """Convert '#RRGGBB' or '&HAABBGGRR&' to canonical ASS '&HAABBGGRR' (no trailing ampersand)."""
    raw = str(color or "").strip()
    if raw.upper().startswith("&H"):
        return raw.rstrip("&")
    hex_str = raw.lstrip("#")
    if len(hex_str) == 6 and all(c in "0123456789abcdefABCDEF" for c in hex_str):
        rr, gg, bb = hex_str[0:2], hex_str[2:4], hex_str[4:6]
        return f"&H{alpha.upper()}{bb.upper()}{gg.upper()}{rr.upper()}"
    return f"&H{alpha.upper()}F0F6FA"


def resolve_acoustic_style(
    render_cfg: dict[str, Any] | None = None,
    resolve_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Merge user subtitle_style overrides onto acoustic minimalist defaults (portrait & landscape aware)."""
    style = dict(DEFAULT_ACOUSTIC_SUBTITLE_STYLE)
    sub_overrides = (render_cfg or {}).get("subtitle_style")
    if isinstance(sub_overrides, dict):
        for k, v in sub_overrides.items():
            if v is not None:
                style[k] = v

    rcfg = resolve_cfg or {}
    width = int(rcfg.get("width", 1080))
    height = int(rcfg.get("height", 1920))
    is_landscape = width > height

    if is_landscape:
        landscape_map = {
            "font_size_landscape": "font_size",
            "safe_zone_y_pct_landscape": "safe_zone_y_pct",
            "margin_l_landscape": "margin_l",
            "margin_r_landscape": "margin_r",
            "max_chars_per_line_landscape": "max_chars_per_line",
            "title_font_size_landscape": "title_font_size",
            "title_y_px_landscape": "title_y_px",
            "watermark_font_size_landscape": "watermark_font_size",
            "watermark_y_px_landscape": "watermark_y_px",
        }
        defaults_landscape = {
            "font_size": 62,
            "safe_zone_y_pct": 0.90,
            "margin_l": 96,
            "margin_r": 96,
            "max_chars_per_line": 42.0,
            "title_font_size": 40,
            "title_y_px": 98,
            "watermark_font_size": 28,
            "watermark_y_px": 48,
        }
        for target_k, default_v in defaults_landscape.items():
            style[target_k] = default_v
        if isinstance(sub_overrides, dict):
            for src_k, target_k in landscape_map.items():
                if sub_overrides.get(src_k) is not None:
                    style[target_k] = sub_overrides[src_k]

    default_y = 0.87 if is_landscape else 0.70
    y_pct = clamp(float(style.get("safe_zone_y_pct", default_y)), 0.55, 0.94)
    style["margin_v"] = int(round(height * (1.0 - y_pct)))
    return style


def format_fcpxml_time(seconds: float, fps: int = 60) -> str:
    """Format seconds as an exact frame-aligned rational time string for FCPXML."""
    frames = max(0, int(round(seconds * fps)))
    if frames == 0:
        return "0s"
    frac = Fraction(frames, fps)
    return f"{frac.numerator}s" if frac.denominator == 1 else f"{frac.numerator}/{frac.denominator}s"


def _format_srt_ts(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000)))
    h, rem = divmod(ms_total, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _format_ass_ts(seconds: float) -> str:
    cs_total = max(0, int(round(seconds * 100)))
    h, rem = divmod(cs_total, 360_000)
    m, rem = divmod(rem, 6000)
    s, cs = divmod(rem, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _escape_ass_text(text: str) -> str:
    normalized = unicodedata.normalize("NFC", text or "").strip()
    return normalized.replace("\\", "\\\\").replace("{", r"\{").replace("}", r"\}")


def _balanced_wrap_ass(text: str, max_chars: float = 24.0) -> str:
    """Wrap overly long lyric lines into at most 2 balanced lines without breaking Thai clusters."""
    cleaned = unicodedata.normalize("NFC", text or "").strip()
    if visual_char_len(cleaned) <= max_chars or " " not in cleaned:
        return _escape_ass_text(cleaned)

    tokens = cleaned.split()
    if len(tokens) < 2:
        return _escape_ass_text(cleaned)

    total_w = sum(visual_char_len(t) for t in tokens) + 0.5 * (len(tokens) - 1)
    best_idx = 1
    best_diff = float("inf")
    prefix = 0.0
    for i in range(len(tokens) - 1):
        prefix += visual_char_len(tokens[i]) + (0.5 if i > 0 else 0.0)
        suffix = total_w - prefix - 0.5
        diff = abs(prefix - suffix)
        if diff < best_diff:
            best_diff = diff
            best_idx = i + 1

    left = " ".join(_escape_ass_text(t) for t in tokens[:best_idx])
    right = " ".join(_escape_ass_text(t) for t in tokens[best_idx:])
    return f"{left}\\N{right}"


def generate_srt_content(subtitles: list[dict[str, Any]]) -> str:
    """Generate standard UTF-8 SubRip (.srt) preserving exact ground-truth lyrics."""
    blocks: list[str] = []
    for idx, cue in enumerate(subtitles, start=1):
        s_t = float(cue["start"])
        e_t = max(s_t + 0.15, float(cue["end"]))
        text = unicodedata.normalize("NFC", str(cue["text"])).strip()
        blocks.append(f"{idx}\n{_format_srt_ts(s_t)} --> {_format_srt_ts(e_t)}\n{text}\n")
    return "\n".join(blocks)


def _format_karaoke_kf_line(
    words: list[dict[str, Any]],
    cue_start: float,
    cue_end: float,
    max_chars: float = 42.0,
) -> str:
    """Format a smooth lip-synced ASS `\\kf` progressive karaoke line (Thai grapheme-safe)."""
    if not words:
        return ""
    total_cs = max(15, int(round((cue_end - cue_start) * 100)))
    # Distribute centiseconds monotonically matching word start/end Whisper anchors
    raw_durs: list[int] = []
    for idx, w in enumerate(words):
        ws = float(w.get("start", cue_start))
        we = float(w.get("end", ws + 0.15))
        nxt_s = float(words[idx + 1]["start"]) if idx + 1 < len(words) else cue_end
        dur_s = max(0.04, max(we, nxt_s) - ws) if idx < len(words) - 1 else max(0.05, cue_end - ws)
        raw_durs.append(max(4, int(round(dur_s * 100))))

    # Scale gently so sum(\kf) matches exact cue duration
    sum_cs = sum(raw_durs)
    if sum_cs > 0 and abs(sum_cs - total_cs) > 2:
        scaled = [max(4, int(round(d * total_cs / float(sum_cs)))) for d in raw_durs]
        diff = total_cs - sum(scaled)
        scaled[-1] = max(4, scaled[-1] + diff)
        raw_durs = scaled

    # Optional balanced 2-line wrap at explicit space if line exceeds max_chars
    total_vis = sum(visual_char_len(str(w.get("text", ""))) for w in words) + sum(
        0.5 if w.get("join_before") == " " else 0.0 for w in words[1:]
    )
    break_idx: int | None = None
    if total_vis > max_chars and any(w.get("join_before") == " " for w in words[1:]):
        best_diff = float("inf")
        prefix = 0.0
        for i in range(len(words) - 1):
            prefix += visual_char_len(str(words[i].get("text", ""))) + (0.5 if i > 0 and words[i].get("join_before") == " " else 0.0)
            if words[i + 1].get("join_before") != " ":
                continue
            diff = abs(prefix - (total_vis - prefix - 0.5))
            if diff < best_diff:
                best_diff = diff
                break_idx = i + 1

    parts: list[str] = []
    for idx, (w, dur_cs) in enumerate(zip(words, raw_durs)):
        if idx > 0:
            if break_idx is not None and idx == break_idx:
                parts.append(r"\N")
            else:
                parts.append(str(w.get("join_before", "")))
        parts.append(rf"{{\kf{dur_cs}}}{_escape_ass_text(str(w.get('text', '')))}")
    return "".join(parts)


def generate_ass_content(
    subtitles: list[dict[str, Any]],
    render_cfg: dict[str, Any] | None = None,
    resolve_cfg: dict[str, Any] | None = None,
    display_title: str = "",
    artist: str = "",
    total_duration: float = 0.0,
    include_overlays: bool = True,
    handle: str = "@koforwarit",
) -> str:
    """Generate warm minimalist acoustic ASS subtitles with lip-synced karaoke animation (Thai-safe)."""
    rcfg = resolve_cfg or {}
    width = int(rcfg.get("width", 1080))
    height = int(rcfg.get("height", 1920))
    style = resolve_acoustic_style(render_cfg, rcfg)

    font_name = str(style["font_name"])
    font_size = int(style["font_size"])
    bold = int(style.get("bold", 0))
    spacing = float(style.get("spacing", 0))
    margin_l = int(style["margin_l"])
    margin_r = int(style["margin_r"])
    margin_v = int(style["margin_v"])
    outline_w = float(style["outline_width"])
    shadow_d = float(style["shadow_depth"])
    fade_in = int(style.get("fade_in_ms", 140))
    fade_out = int(style.get("fade_out_ms", 320))
    tail_hold_s = max(0.0, float(style.get("tail_hold_ms", 380)) / 1000.0)
    min_gap_s = max(0.0, float(style.get("min_gap_before_next_ms", 60)) / 1000.0)
    max_chars = float(style.get("max_chars_per_line", 24.0))
    karaoke_enabled = bool(style.get("karaoke_enabled", True))
    karaoke_style = str(style.get("karaoke_style", "kf_sweep")).strip().lower()

    unsung_main = color_to_ass_bgr(str(style["main_color"]), "00")
    unsung_duet = color_to_ass_bgr(str(style["duet_color"]), "00")
    sung_main = color_to_ass_bgr(str(style.get("karaoke_sung_color", "#F3C46D")), "00")
    sung_duet = color_to_ass_bgr(str(style.get("karaoke_duet_sung_color", "#FFE09E")), "00")
    outline_ass = color_to_ass_bgr(str(style["outline_color"]), "00")
    shadow_alpha = str(style.get("shadow_alpha", "88")).strip().upper() or "88"
    shadow_ass = color_to_ass_bgr(str(style["shadow_color"]), shadow_alpha)

    # In ASS \kf, text starts at SecondaryColour and smoothly sweeps to PrimaryColour
    main_primary = sung_main if karaoke_enabled else unsung_main
    main_secondary = unsung_main
    duet_primary = sung_duet if karaoke_enabled else unsung_duet
    duet_secondary = unsung_duet

    wm_text = str(style.get("watermark_text") or handle or "@koforwarit").strip()
    wm_size = int(style.get("watermark_font_size", 28))
    wm_y = int(style.get("watermark_y_px", 170))
    wm_alpha = str(style.get("watermark_alpha", "50")).strip().upper() or "50"
    wm_ass = color_to_ass_bgr(str(style["main_color"]), wm_alpha)

    title_size = int(style.get("title_font_size", 40))
    title_y = int(style.get("title_y_px", 230))
    title_dur = float(style.get("title_duration_seconds", 4.5))
    title_alpha = "18"
    title_ass = color_to_ass_bgr(str(style["main_color"]), title_alpha)

    # Bold=0, Spacing=0, WrapStyle=2 preserve Thai combining vowels & tone marks cleanly
    header = (
        "[Script Info]\n"
        "ScriptType: v4.00+\n"
        f"PlayResX: {width}\n"
        f"PlayResY: {height}\n"
        "WrapStyle: 2\n"
        "ScaledBorderAndShadow: yes\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
        "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
        "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: AcousticMain,{font_name},{font_size},{main_primary},{main_secondary},{outline_ass},{shadow_ass},"
        f"{bold},0,0,0,100,100,{spacing:.1f},0,1,{outline_w:.1f},{shadow_d:.1f},2,{margin_l},{margin_r},{margin_v},1\n"
        f"Style: AcousticDuet,{font_name},{font_size},{duet_primary},{duet_secondary},{outline_ass},{shadow_ass},"
        f"{bold},0,0,0,100,100,{spacing:.1f},0,1,{outline_w:.1f},{shadow_d:.1f},2,{margin_l},{margin_r},{margin_v},1\n"
        f"Style: SongTitle,{font_name},{title_size},{title_ass},{title_ass},{outline_ass},{shadow_ass},"
        f"0,0,0,0,100,100,0.0,0,1,1.8,1.2,8,60,60,0,1\n"
        f"Style: Watermark,{font_name},{wm_size},{wm_ass},{wm_ass},{outline_ass},{shadow_ass},"
        f"0,0,0,0,100,100,0.0,0,1,1.4,0.9,8,60,60,0,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )

    events: list[str] = []
    if include_overlays and total_duration > 0.3:
        end_full = _format_ass_ts(total_duration)
        if bool(style.get("show_watermark", True)) and wm_text:
            events.append(
                f"Dialogue: 1,0:00:00.00,{end_full},Watermark,,0,0,0,,"
                rf"{{\an8\pos({width // 2},{wm_y})\fad(400,1200)}}"
                f"{_escape_ass_text(wm_text)}"
            )
        if bool(style.get("show_title_card", True)) and display_title.strip():
            show_t = min(total_duration, max(2.0, title_dur))
            title_label = display_title.strip()
            if artist.strip():
                title_label = f"{title_label}  ·  {artist.strip()}"
            events.append(
                f"Dialogue: 2,0:00:00.00,{_format_ass_ts(show_t)},SongTitle,,0,0,0,,"
                rf"{{\an8\pos({width // 2},{title_y})\fad(450,700)}}"
                f"{_escape_ass_text(title_label)}"
            )

    for idx_cue, cue in enumerate(subtitles):
        s_t = max(0.0, float(cue["start"]))
        sung_end = max(s_t + 0.15, float(cue["end"]))
        if total_duration > 0.0:
            sung_end = min(sung_end, total_duration)
            if sung_end <= s_t + 0.08:
                continue

        # Extend visual display past sung_end so fast lines softly linger & fade out smoothly
        # while karaoke \kf fill stays locked strictly to the singer's real sung_end!
        next_start = (
            float(subtitles[idx_cue + 1]["start"])
            if idx_cue + 1 < len(subtitles)
            else (total_duration if total_duration > 0.0 else sung_end + tail_hold_s)
        )
        max_display_end = max(sung_end, next_start - min_gap_s)
        if total_duration > 0.0:
            max_display_end = min(max_display_end, total_duration)
        display_end = min(sung_end + tail_hold_s, max_display_end) if next_start > sung_end else sung_end

        # Adapt fade-out smoothly to line duration so rapid back-to-back phrases never snap or flicker
        disp_dur_ms = max(150, int(round((display_end - s_t) * 1000)))
        eff_fade_in = min(fade_in, max(80, int(disp_dur_ms * 0.18)))
        has_tight_next = (next_start - sung_end) < 0.12
        eff_fade_out = min(
            int(fade_out * (0.65 if has_tight_next else 1.0)),
            max(120, int(disp_dur_ms * 0.35)),
        )

        tag = str(cue.get("tag", "solo")).lower()
        is_duet = tag in {"duet", "harmony"}
        style_name = "AcousticDuet" if is_duet else "AcousticMain"
        words = cue.get("words") or []

        if karaoke_enabled and words and karaoke_style == "word_highlight":
            active_c = sung_duet if is_duet else sung_main
            base_c = unsung_duet if is_duet else unsung_main
            for w_idx, w in enumerate(words):
                ws = clamp(float(w.get("start", s_t)), s_t, display_end)
                we = float(words[w_idx + 1]["start"]) if w_idx + 1 < len(words) else display_end
                we = clamp(max(ws + 0.04, we), ws + 0.04, display_end)
                fade_tag = ""
                if w_idx == 0 and w_idx == len(words) - 1:
                    fade_tag = rf"{{\fad({eff_fade_in},{eff_fade_out})}}"
                elif w_idx == 0:
                    fade_tag = rf"{{\fad({eff_fade_in},0)}}"
                elif w_idx == len(words) - 1:
                    fade_tag = rf"{{\fad(0,{eff_fade_out})}}"
                toks: list[str] = []
                for j, tok in enumerate(words):
                    if j > 0:
                        toks.append(str(tok.get("join_before", "")))
                    t_esc = _escape_ass_text(str(tok.get("text", "")))
                    if j == w_idx:
                        toks.append(rf"{{\c{active_c}&}}{t_esc}{{\c{base_c}&}}")
                    else:
                        toks.append(rf"{{\c{base_c}&}}{t_esc}")
                events.append(
                    f"Dialogue: 3,{_format_ass_ts(ws)},{_format_ass_ts(we)},{style_name},,0,0,0,,"
                    f"{fade_tag}{''.join(toks)}"
                )
        elif karaoke_enabled and words:
            # Lock \kf sweep strictly to [s_t .. sung_end] so the line finishes glowing gold on the beat,
            # then smoothly lingers & fades out until display_end!
            kf_body = _format_karaoke_kf_line(words, s_t, sung_end, max_chars=max_chars)
            events.append(
                f"Dialogue: 3,{_format_ass_ts(s_t)},{_format_ass_ts(display_end)},{style_name},,0,0,0,,"
                rf"{{\fad({eff_fade_in},{eff_fade_out})}}{kf_body}"
            )
        else:
            wrapped = _balanced_wrap_ass(str(cue["text"]), max_chars=max_chars)
            events.append(
                f"Dialogue: 3,{_format_ass_ts(s_t)},{_format_ass_ts(display_end)},{style_name},,0,0,0,,"
                rf"{{\fad({eff_fade_in},{eff_fade_out})}}{wrapped}"
            )

    return header + "\n".join(events) + "\n"


def _compute_trim_percentages(crop: dict[str, Any], src_w: int, src_h: int) -> tuple[float, float, float, float]:
    x = float(crop.get("x", 0))
    y = float(crop.get("y", 0))
    w = float(crop.get("w", src_w))
    h = float(crop.get("h", src_h))
    left = round(clamp((x / max(1.0, src_w)) * 100.0, 0.0, 99.0), 2)
    right = round(clamp(((src_w - (x + w)) / max(1.0, src_w)) * 100.0, 0.0, 99.0), 2)
    top = round(clamp((y / max(1.0, src_h)) * 100.0, 0.0, 99.0), 2)
    bottom = round(clamp(((src_h - (y + h)) / max(1.0, src_h)) * 100.0, 0.0, 99.0), 2)
    return left, right, top, bottom


def generate_fcpxml(
    project_name: str,
    media_info: dict[str, Any],
    trim_info: dict[str, Any],
    framing: dict[str, Any],
    resolve_cfg: dict[str, Any],
    display_title: str = "",
    grade_preset: str = "soft_warm",
    subtitles: list[dict[str, Any]] | None = None,
) -> str:
    """Generate a DaVinci Resolve compatible FCPXML 1.9 timeline (1080x1920 @ 60fps)."""
    fps = int(resolve_cfg.get("fps", 60))
    seq_w = int(resolve_cfg.get("width", 1080))
    seq_h = int(resolve_cfg.get("height", 1920))
    src_w = int(media_info.get("width", 1920))
    src_h = int(media_info.get("height", 1080))
    src_dur = float(media_info.get("duration") or 60.0)

    trim_start = float(trim_info.get("trim_start", 0.0))
    trim_end = float(trim_info.get("trim_end", src_dur))
    trim_dur = max(1.0 / fps, trim_end - trim_start)

    audio_streams = media_info.get("audio_streams") or []
    audio_rate = int(audio_streams[0].get("sample_rate", 48000)) if audio_streams else 48000
    audio_channels = int(audio_streams[0].get("channels", 2)) if audio_streams else 2
    audio_rate_label = "48k" if audio_rate >= 48000 else "44.1k"

    video_uri = to_windows_file_uri(media_info["video_path"])
    asset_uid = str(uuid.uuid5(uuid.NAMESPACE_URL, video_uri)).upper()

    fcpxml = ET.Element("fcpxml", {"version": "1.9"})
    resources = ET.SubElement(fcpxml, "resources")

    ET.SubElement(
        resources,
        "format",
        {
            "id": "r1",
            "name": f"FFVideoFormat{seq_w}x{seq_h}p{fps}",
            "frameDuration": f"1/{fps}s",
            "width": str(seq_w),
            "height": str(seq_h),
            "colorSpace": "1-1-1 (Rec. 709)",
        },
    )
    ET.SubElement(
        resources,
        "format",
        {
            "id": "r2",
            "name": f"FFVideoFormat{src_w}x{src_h}p{fps}",
            "frameDuration": f"1/{fps}s",
            "width": str(src_w),
            "height": str(src_h),
            "colorSpace": "1-1-1 (Rec. 709)",
        },
    )

    asset_elem = ET.SubElement(
        resources,
        "asset",
        {
            "id": "r3",
            "name": media_info.get("filename", "cover_raw"),
            "uid": asset_uid,
            "start": "0s",
            "duration": format_fcpxml_time(src_dur, fps),
            "hasVideo": "1",
            "format": "r2",
            "hasAudio": "1" if media_info.get("has_audio", True) else "0",
            "audioSources": str(max(1, len(audio_streams))),
            "audioChannels": str(audio_channels),
            "audioRate": str(audio_rate),
        },
    )
    ET.SubElement(asset_elem, "media-rep", {"kind": "original-media", "src": video_uri})

    library = ET.SubElement(fcpxml, "library")
    event = ET.SubElement(library, "event", {"name": "Acoustic Covers"})
    project = ET.SubElement(event, "project", {"name": project_name})
    sequence = ET.SubElement(
        project,
        "sequence",
        {
            "format": "r1",
            "duration": format_fcpxml_time(trim_dur, fps),
            "tcStart": "0s",
            "tcFormat": "NDF",
            "audioLayout": "stereo",
            "audioRate": audio_rate_label,
        },
    )
    spine = ET.SubElement(sequence, "spine")

    clip_elem = ET.SubElement(
        spine,
        "asset-clip",
        {
            "ref": "r3",
            "name": display_title or project_name,
            "offset": "0s",
            "start": format_fcpxml_time(trim_start, fps),
            "duration": format_fcpxml_time(trim_dur, fps),
            "format": "r2",
            "tcFormat": "NDF",
            "audioRole": "dialogue",
        },
    )

    crop = framing.get("crop") or {"x": 0, "y": 0, "w": src_w, "h": src_h}
    scale_cover = round(max(seq_w / max(1.0, float(crop["w"])), seq_h / max(1.0, float(crop["h"]))), 4)
    # Relative to Fit-in-1080x1920 baseline
    fit_scale = min(seq_w / max(1.0, float(src_w)), seq_h / max(1.0, float(src_h)))
    fcpxml_scale = round(scale_cover / max(0.01, fit_scale), 4)
    ET.SubElement(
        clip_elem,
        "adjust-transform",
        {
            "position": "0 0",
            "scale": f"{fcpxml_scale:.4f} {fcpxml_scale:.4f}",
            "anchor": "0 0",
        },
    )
    left, right, top, bottom = _compute_trim_percentages(crop, src_w, src_h)
    crop_elem = ET.SubElement(clip_elem, "adjust-crop", {"mode": "trim"})
    ET.SubElement(
        crop_elem,
        "trim-rect",
        {"left": f"{left}", "right": f"{right}", "top": f"{top}", "bottom": f"{bottom}"},
    )

    # Helpful Resolve timeline markers for onset, push-in end, grade preset, and lyric phrases
    first_onset = float(trim_info.get("first_onset", trim_start))
    ET.SubElement(
        clip_elem,
        "marker",
        {
            "start": format_fcpxml_time(clamp(first_onset, trim_start, trim_end), fps),
            "duration": f"1/{fps}s",
            "value": f"[ONSET] Grade={grade_preset}",
        },
    )
    ET.SubElement(
        clip_elem,
        "marker",
        {
            "start": format_fcpxml_time(min(trim_end, trim_start + 3.0), fps),
            "duration": f"1/{fps}s",
            "value": "[PUSH_IN_END] 1.09x -> drift",
        },
    )
    for cue in subtitles or []:
        tag_label = "DUET" if str(cue.get("tag", "")).lower() == "duet" else "LYRIC"
        mk_src = clamp(trim_start + float(cue["start"]), trim_start, trim_end)
        ET.SubElement(
            clip_elem,
            "marker",
            {
                "start": format_fcpxml_time(mk_src, fps),
                "duration": f"1/{fps}s",
                "value": f"[{tag_label}] {str(cue['text'])[:40]}",
            },
        )

    ET.indent(fcpxml, space="  ")
    xml_body = ET.tostring(fcpxml, encoding="unicode")
    full_xml = '<?xml version="1.0" encoding="UTF-8"?>\n<!DOCTYPE fcpxml>\n' + xml_body + "\n"
    ET.fromstring(xml_body)
    return full_xml


def export_cover_package(
    package_name: str,
    media_info: dict[str, Any],
    trim_info: dict[str, Any],
    framing: dict[str, Any],
    lyric_meta: dict[str, Any],
    subtitles: list[dict[str, Any]],
    grade_preset: str,
    config: dict[str, Any],
    resolve_root: Path,
    output_spec: dict[str, Any] | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Export .fcpxml, .srt, .ass (clean & burned-in with overlays), and cover_package.json."""
    render_cfg = config.get("render") or {}
    resolve_cfg = output_spec or config.get("resolve_export") or {}
    handle = str((config.get("creator") or {}).get("handle", "@koforwarit"))

    package_dir = resolve_root / package_name
    package_dir.mkdir(parents=True, exist_ok=True)
    total_dur = float(trim_info.get("trimmed_duration", media_info.get("duration", 0.0)))
    display_title = str(lyric_meta.get("display_title", "")).strip()
    artist = str(lyric_meta.get("artist", "")).strip()

    fcpxml_path = package_dir / f"{package_name}.fcpxml"
    fcpxml_path.write_text(
        generate_fcpxml(
            project_name=package_name,
            media_info=media_info,
            trim_info=trim_info,
            framing=framing,
            resolve_cfg=resolve_cfg,
            display_title=display_title,
            grade_preset=grade_preset,
            subtitles=subtitles,
        ),
        encoding="utf-8",
    )

    srt_path = package_dir / f"{package_name}.srt"
    srt_path.write_text(generate_srt_content(subtitles), encoding="utf-8")

    # Standalone clean ASS without watermark/title for Resolve flexibility
    ass_path = package_dir / f"{package_name}.ass"
    ass_path.write_text(
        generate_ass_content(
            subtitles=subtitles,
            render_cfg=render_cfg,
            resolve_cfg=resolve_cfg,
            display_title="",
            artist="",
            total_duration=total_dur,
            include_overlays=False,
            handle=handle,
        ),
        encoding="utf-8",
    )

    # Burn-in ASS including song title + @vequalir watermark
    burn_ass_path = package_dir / "cover_burn.ass"
    burn_ass_path.write_text(
        generate_ass_content(
            subtitles=subtitles,
            render_cfg=render_cfg,
            resolve_cfg=resolve_cfg,
            display_title=display_title,
            artist=artist,
            total_duration=total_dur,
            include_overlays=True,
            handle=handle,
        ),
        encoding="utf-8",
    )

    pkg = {
        "package_name": package_name,
        "package_dir": str(package_dir.resolve()),
        "date_tag": dt.datetime.now().strftime("%Y-%m-%d"),
        "fcpxml_path": str(fcpxml_path.resolve()),
        "srt_path": str(srt_path.resolve()),
        "ass_path": str(ass_path.resolve()),
        "burn_ass_path": str(burn_ass_path.resolve()),
        "media_info": media_info,
        "trim_info": trim_info,
        "framing": framing,
        "lyric_meta": lyric_meta,
        "subtitles": subtitles,
        "grade_preset": grade_preset,
        "output_spec": {
            "width": int(resolve_cfg.get("width", 1080)),
            "height": int(resolve_cfg.get("height", 1920)),
            "fps": int(resolve_cfg.get("fps", 60)),
            "aspect": str(resolve_cfg.get("aspect", "16:9" if int(resolve_cfg.get("width", 1080)) > int(resolve_cfg.get("height", 1920)) else "9:16")),
            "is_landscape": int(resolve_cfg.get("width", 1080)) > int(resolve_cfg.get("height", 1920)),
        },
    }
    (package_dir / "cover_package.json").write_text(
        json.dumps(pkg, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if logger:
        logger.info(
            "Exported Resolve package -> %s (dur=%.2fs, %d lyric cues, font=%s)",
            fcpxml_path,
            total_dur,
            len(subtitles),
            resolve_acoustic_style(render_cfg, resolve_cfg)["font_name"],
        )
    return pkg
