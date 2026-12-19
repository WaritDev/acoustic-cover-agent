"""Step 3: Exact Ground-Truth Lyric Forced Alignment (Zero Hallucinated Lyrics).

Aligns the exact user-provided lyric phrases onto the trimmed vocal/guitar audio timeline:
  1. `whisperx` (optional, wav2vec2 phoneme-level forced alignment when installed)
  2. `faster-whisper` (word-timestamp extraction mapped strictly onto ground-truth lines via
     monotonic sequence alignment — zero transcribed hallucinations ever leak into subtitles!)
  3. `energy_dp` (deterministic fallback distributing phrases across active vocal energy segments)

Applies a configurable visual anticipation offset (`-40ms` default) so lyrics appear right as
the singer anticipates each phrase.
"""

from __future__ import annotations

import logging
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

from cover_utils import clamp, release_cuda_memory, visual_char_len
from step1_onset_trim import _read_wav_mono_float, compute_energy_envelope


_THAI_LEADING_VOWELS = set("\u0E40\u0E41\u0E42\u0E43\u0E44")


def _norm_token(text: str) -> str:
    return "".join(
        ch.lower()
        for ch in unicodedata.normalize("NFC", text or "")
        if not ch.isspace() and not unicodedata.category(ch).startswith("P")
    )


def _tokenize_lyric_words(text: str) -> list[dict[str, str]]:
    """Split a ground-truth lyric line into Thai/English karaoke word tokens (zero combining-mark splits)."""
    cleaned = unicodedata.normalize("NFC", text or "").strip()
    if not cleaned:
        return []
    raw_parts = cleaned.split()
    out: list[dict[str, str]] = []
    try:
        from pythainlp.tokenize import word_tokenize  # type: ignore

        def _split_thai(seg: str) -> list[str]:
            return [t for t in word_tokenize(seg, engine="newmm", keep_whitespace=False) if t]
    except Exception:
        def _split_thai(seg: str) -> list[str]:
            return [seg]

    for p_idx, part in enumerate(raw_parts):
        base_join = " " if p_idx > 0 else ""
        has_thai = any("\u0E01" <= ch <= "\u0E5B" for ch in part)
        tokens = _split_thai(part) if has_thai else [part]
        for t_idx, tok in enumerate(tokens):
            if not tok:
                continue
            first_ch = tok[0]
            # Never split combining marks, Mai Yamok, or orphan 1-char consonant onto a separate karaoke tag
            is_orphan = (
                len(tok) == 1
                and "\u0E01" <= tok <= "\u0E4E"
                and tok not in {"ก็", "ณ"}
            )
            if out and (
                unicodedata.category(first_ch) in {"Mn", "Mc"}
                or tok in {"ๆ", "!", "?", ".", ","}
                or (is_orphan and t_idx > 0)
            ):
                sep = " " if tok == "ๆ" else ""
                out[-1]["text"] += f"{sep}{tok}"
            else:
                out.append({"text": tok, "join_before": base_join if t_idx == 0 else ""})
    return out


def _build_word_timings_for_line(
    line_text: str,
    line_cs: int,
    line_ce: int,
    cue_start: float,
    cue_end: float,
    gt_to_asr_start: dict[int, float] | None = None,
    gt_to_asr_end: dict[int, float] | None = None,
    anticipation_ms: float = -40.0,
) -> list[dict[str, Any]]:
    """Produce monotonic lip-synced karaoke word timestamps inside [cue_start, cue_end]."""
    tokens = _tokenize_lyric_words(line_text)
    if not tokens:
        return []
    ant_s = anticipation_ms / 1000.0
    span = max(0.15, cue_end - cue_start)

    # First estimate each token's anchor span from matched Whisper character anchors
    est_bounds: list[tuple[float | None, float | None]] = []
    cursor_c = line_cs
    for tok in tokens:
        norm = _norm_token(tok["text"])
        t_start_idx = cursor_c
        t_end_idx = min(line_ce, cursor_c + len(norm))
        cursor_c = t_end_idx
        if gt_to_asr_start and gt_to_asr_end and t_end_idx > t_start_idx:
            ms = [gt_to_asr_start[k] + ant_s for k in range(t_start_idx, t_end_idx) if k in gt_to_asr_start]
            me = [gt_to_asr_end[k] + ant_s for k in range(t_start_idx, t_end_idx) if k in gt_to_asr_end]
            if ms and me:
                est_bounds.append((clamp(min(ms), cue_start, cue_end), clamp(max(me), cue_start, cue_end)))
                continue
        est_bounds.append((None, None))

    # Interpolate any unmatched tokens cleanly across neighboring anchors weighted by visual width
    weights = [max(0.8, visual_char_len(t["text"])) for t in tokens]
    n = len(tokens)
    filled: list[tuple[float, float]] = []
    i = 0
    while i < n:
        if est_bounds[i][0] is not None and est_bounds[i][1] is not None:
            filled.append((float(est_bounds[i][0]), float(est_bounds[i][1])))  # type: ignore[arg-type]
            i += 1
            continue
        j = i
        while j < n and (est_bounds[j][0] is None or est_bounds[j][1] is None):
            j += 1
        left_t = filled[-1][1] if filled else cue_start
        right_t = float(est_bounds[j][0]) if (j < n and est_bounds[j][0] is not None) else cue_end
        if right_t <= left_t + 0.04:
            right_t = min(cue_end, left_t + 0.08 * (j - i))
        block_w = max(0.8, sum(weights[i:j]))
        cur = left_t
        for k in range(i, j):
            seg_d = (right_t - left_t) * (weights[k] / block_w)
            filled.append((cur, cur + seg_d))
            cur += seg_d
        i = j

    # Ensure strictly monotonic contiguous boundaries inside [cue_start, cue_end]
    min_w_dur = min(0.06, span / max(1, n))
    words_out: list[dict[str, Any]] = []
    prev_end = cue_start
    for idx, (tok, (ws, we)) in enumerate(zip(tokens, filled)):
        s_t = cue_start if idx == 0 else clamp(max(prev_end, ws), cue_start, cue_end)
        remaining = n - 1 - idx
        max_end = max(s_t + min_w_dur, cue_end - remaining * min_w_dur)
        e_t = cue_end if idx == n - 1 else clamp(max(s_t + min_w_dur, we), s_t + min_w_dur, max_end)
        words_out.append(
            {
                "text": tok["text"],
                "join_before": tok["join_before"],
                "start": round(s_t, 3),
                "end": round(max(s_t + 0.02, e_t), 3),
            }
        )
        prev_end = e_t
    return words_out


def _align_lines_to_whisper_words(
    lyric_lines: list[dict[str, str]],
    whisper_words: list[dict[str, Any]],
    duration: float,
    anticipation_ms: float = -40.0,
    min_line_ms: float = 450.0,
    max_line_ms: float = 9000.0,
) -> list[dict[str, Any]]:
    """Map exact ground-truth lyric lines onto monotonic Whisper word timestamps (zero hallucination)."""
    if not lyric_lines:
        return []
    dur = max(0.5, float(duration))
    if not whisper_words:
        return align_lyrics_proportional(
            lyric_lines=lyric_lines,
            start_time=0.0,
            end_time=dur,
            anticipation_ms=anticipation_ms,
            min_line_ms=min_line_ms,
            max_line_ms=max_line_ms,
        )

    # Concatenate normalized characters of ground-truth lines and Whisper words for LCS matching
    gt_chars: list[str] = []
    line_char_spans: list[tuple[int, int]] = []
    for line in lyric_lines:
        norm = _norm_token(line["text"])
        s_idx = len(gt_chars)
        gt_chars.extend(norm)
        line_char_spans.append((s_idx, len(gt_chars)))
    gt_str = "".join(gt_chars)

    asr_chars: list[str] = []
    asr_char_times: list[tuple[float, float]] = []
    for w in whisper_words:
        w_norm = _norm_token(str(w.get("word") or w.get("text") or ""))
        if not w_norm:
            continue
        ws = clamp(float(w["start"]), 0.0, dur)
        we = clamp(max(ws + 0.02, float(w["end"])), 0.0, dur)
        n_c = len(w_norm)
        step = (we - ws) / float(n_c)
        for ci, ch in enumerate(w_norm):
            asr_chars.append(ch)
            asr_char_times.append((ws + ci * step, ws + (ci + 1) * step))
    asr_str = "".join(asr_chars)

    # Build character-level anchor mapping via SequenceMatcher
    gt_to_asr_start: dict[int, float] = {}
    gt_to_asr_end: dict[int, float] = {}
    if gt_str and asr_str:
        matcher = SequenceMatcher(None, gt_str, asr_str, autojunk=False)
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal" and i2 > i1 and j2 > j1:
                for offset in range(i2 - i1):
                    j = min(j1 + offset, len(asr_char_times) - 1)
                    gt_to_asr_start[i1 + offset] = asr_char_times[j][0]
                    gt_to_asr_end[i1 + offset] = asr_char_times[j][1]

    # Collect per-line start/end estimates from matched anchors
    raw_bounds: list[tuple[float | None, float | None]] = []
    for cs, ce in line_char_spans:
        matched_s = [gt_to_asr_start[k] for k in range(cs, ce) if k in gt_to_asr_start]
        matched_e = [gt_to_asr_end[k] for k in range(cs, ce) if k in gt_to_asr_end]
        if matched_s and matched_e:
            raw_bounds.append((min(matched_s), max(matched_e)))
        else:
            raw_bounds.append((None, None))

    # Interpolate any unmatched lines monotonically across neighboring anchors or overall vocal span
    global_start = float(whisper_words[0]["start"])
    global_end = float(whisper_words[-1]["end"])
    if global_end <= global_start + 0.2:
        global_start, global_end = 0.0, dur

    n = len(lyric_lines)
    weights = [max(1.0, visual_char_len(line["text"])) for line in lyric_lines]
    filled_bounds: list[tuple[float, float]] = []
    i = 0
    while i < n:
        if raw_bounds[i][0] is not None and raw_bounds[i][1] is not None:
            filled_bounds.append((float(raw_bounds[i][0]), float(raw_bounds[i][1])))  # type: ignore[arg-type]
            i += 1
            continue
        # Find maximal contiguous unmatched block [i .. j-1]
        j = i
        while j < n and (raw_bounds[j][0] is None or raw_bounds[j][1] is None):
            j += 1
        left_t = filled_bounds[-1][1] if filled_bounds else global_start
        right_t = float(raw_bounds[j][0]) if (j < n and raw_bounds[j][0] is not None) else global_end
        if right_t <= left_t + 0.1:
            right_t = min(dur, left_t + 0.4 * (j - i))
        block_w = sum(weights[i:j])
        cur = left_t
        for k in range(i, j):
            span = (right_t - left_t) * (weights[k] / max(1.0, block_w))
            filled_bounds.append((cur, cur + span))
            cur += span
        i = j

    cues = _finalize_cue_timings(
        lyric_lines=lyric_lines,
        raw_intervals=filled_bounds,
        duration=dur,
        anticipation_ms=anticipation_ms,
        min_line_ms=min_line_ms,
        max_line_ms=max_line_ms,
        engine_label="whisper_forced_align",
    )
    for cue, (cs, ce) in zip(cues, line_char_spans):
        cue["words"] = _build_word_timings_for_line(
            line_text=cue["text"],
            line_cs=cs,
            line_ce=ce,
            cue_start=float(cue["start"]),
            cue_end=float(cue["end"]),
            gt_to_asr_start=gt_to_asr_start,
            gt_to_asr_end=gt_to_asr_end,
            anticipation_ms=anticipation_ms,
        )
    return cues


def _finalize_cue_timings(
    lyric_lines: list[dict[str, str]],
    raw_intervals: list[tuple[float, float]],
    duration: float,
    anticipation_ms: float = -40.0,
    min_line_ms: float = 450.0,
    max_line_ms: float = 9000.0,
    engine_label: str = "energy_dp",
) -> list[dict[str, Any]]:
    """Apply -40ms visual anticipation, enforce monotonic non-overlap, and clamp cue durations."""
    ant_s = anticipation_ms / 1000.0
    min_s = max(0.15, min_line_ms / 1000.0)
    max_s = max(min_s + 0.5, max_line_ms / 1000.0)
    dur = max(0.5, float(duration))

    cues: list[dict[str, Any]] = []
    for idx, (line, (rs, re_t)) in enumerate(zip(lyric_lines, raw_intervals)):
        start_t = clamp(float(rs) + ant_s, 0.0, max(0.0, dur - 0.15))
        end_t = clamp(float(re_t) + ant_s, start_t + 0.15, dur)
        if end_t - start_t < min_s:
            end_t = min(dur, start_t + min_s)
        if end_t - start_t > max_s:
            end_t = start_t + max_s
        if cues and start_t < cues[-1]["end"]:
            # Preserve strictly non-overlapping sequential subtitles
            prev_mid = cues[-1]["end"]
            if prev_mid - cues[-1]["start"] > min_s * 0.7:
                cues[-1]["end"] = round(start_t, 3)
            else:
                start_t = prev_mid
                end_t = max(start_t + 0.15, min(dur, end_t))
        cues.append(
            {
                "index": idx + 1,
                "start": round(start_t, 3),
                "end": round(max(start_t + 0.15, end_t), 3),
                "tag": "duet" if line.get("tag", "").lower() in {"duet", "harmony"} else "solo",
                "text": line["text"],
                "align_engine": engine_label,
                "words": _build_word_timings_for_line(
                    line_text=line["text"],
                    line_cs=0,
                    line_ce=0,
                    cue_start=round(start_t, 3),
                    cue_end=round(max(start_t + 0.15, end_t), 3),
                ),
            }
        )
    return cues


def align_lyrics_proportional(
    lyric_lines: list[dict[str, str]],
    start_time: float,
    end_time: float,
    anticipation_ms: float = -40.0,
    min_line_ms: float = 450.0,
    max_line_ms: float = 9000.0,
) -> list[dict[str, Any]]:
    """Distribute exact ground-truth lyric lines proportionally by visual char length."""
    if not lyric_lines:
        return []
    span = max(0.5, end_time - start_time)
    weights = [max(1.0, visual_char_len(line["text"])) for line in lyric_lines]
    total_w = sum(weights)
    intervals: list[tuple[float, float]] = []
    cur = start_time
    for w in weights:
        dur = span * (w / total_w)
        intervals.append((cur, cur + dur))
        cur += dur
    return _finalize_cue_timings(
        lyric_lines=lyric_lines,
        raw_intervals=intervals,
        duration=max(end_time, start_time + span),
        anticipation_ms=anticipation_ms,
        min_line_ms=min_line_ms,
        max_line_ms=max_line_ms,
        engine_label="energy_dp",
    )


def _align_with_energy_envelope(
    wav_path: Path,
    lyric_lines: list[dict[str, str]],
    trim_start: float,
    trim_end: float,
    anticipation_ms: float,
    min_line_ms: float,
    max_line_ms: float,
) -> list[dict[str, Any]]:
    """Align exact ground-truth lyrics onto active acoustic energy regions (offline fallback)."""
    import numpy as np  # type: ignore

    samples, sr = _read_wav_mono_float(wav_path)
    s_idx = max(0, int(round(trim_start * sr)))
    e_idx = min(len(samples), int(round(trim_end * sr)))
    clipped = samples[s_idx:e_idx] if e_idx > s_idx else samples
    dur = max(0.5, trim_end - trim_start)
    if len(clipped) < sr // 10:
        return align_lyrics_proportional(lyric_lines, 0.0, dur, anticipation_ms, min_line_ms, max_line_ms)

    env = compute_energy_envelope(clipped, sr, hop_ms=25)
    times = env["times"]
    rms_db = env["rms_db"]
    floor_db = float(np.percentile(rms_db, 15))
    peak_db = float(np.percentile(rms_db, 95))
    thresh_db = floor_db + max(6.0, (peak_db - floor_db) * 0.25)
    active = np.nonzero(rms_db >= thresh_db)[0]
    if active.size == 0:
        return align_lyrics_proportional(lyric_lines, 0.0, dur, anticipation_ms, min_line_ms, max_line_ms)

    # Stay slightly inside natural active envelope (skip end fade-out tail)
    active_start = clamp(float(times[int(active[0])]), 0.0, dur * 0.5)
    active_end = clamp(float(times[int(active[-1])]) + float(env["hop_s"]), active_start + 0.5, dur)
    return align_lyrics_proportional(
        lyric_lines=lyric_lines,
        start_time=active_start,
        end_time=active_end,
        anticipation_ms=anticipation_ms,
        min_line_ms=min_line_ms,
        max_line_ms=max_line_ms,
    )


def _try_whisperx_align(
    wav_path: Path,
    lyric_lines: list[dict[str, str]],
    trim_start: float,
    trim_end: float,
    align_cfg: dict[str, Any],
    logger: logging.Logger | None = None,
) -> list[dict[str, Any]] | None:
    """Attempt phoneme-level forced alignment via whisperX when installed."""
    try:
        import whisperx  # type: ignore
    except ImportError:
        return None

    dur = max(0.5, trim_end - trim_start)
    device = str(align_cfg.get("device", "cuda"))
    lang = str(align_cfg.get("language", "th")).strip().lower()
    if lang == "auto":
        has_thai = any("\u0E01" <= ch <= "\u0E5B" for line in lyric_lines for ch in line["text"])
        lang = "th" if has_thai else "en"

    try:
        audio = whisperx.load_audio(str(wav_path))
        sr = 16000
        seg_audio = audio[int(trim_start * sr) : int(trim_end * sr)]
        if len(seg_audio) < sr // 2:
            return None
        model_a, metadata = whisperx.load_align_model(language_code=lang, device=device)
        init_segs = []
        weights = [max(1.0, visual_char_len(ln["text"])) for ln in lyric_lines]
        tot_w = sum(weights)
        cur = 0.0
        for ln, w in zip(lyric_lines, weights):
            span = dur * (w / tot_w)
            init_segs.append({"start": cur, "end": cur + span, "text": ln["text"]})
            cur += span
        aligned = whisperx.align(init_segs, model_a, metadata, seg_audio, device, return_char_alignments=False)
        out_segs = aligned.get("segments") or []
        if len(out_segs) == len(lyric_lines):
            intervals = [(float(s.get("start", 0.0)), float(s.get("end", 0.0))) for s in out_segs]
            release_cuda_memory(logger)
            return _finalize_cue_timings(
                lyric_lines=lyric_lines,
                raw_intervals=intervals,
                duration=dur,
                anticipation_ms=float(align_cfg.get("anticipation_ms", -40.0)),
                min_line_ms=float(align_cfg.get("min_line_duration_ms", 450.0)),
                max_line_ms=float(align_cfg.get("max_line_duration_ms", 9000.0)),
                engine_label="whisperx_forced_align",
            )
    except Exception as exc:
        if logger:
            logger.warning("whisperX forced alignment failed (%s); trying faster-whisper.", exc)
    finally:
        release_cuda_memory(logger)
    return None


def _register_windows_cuda_dll_dirs() -> None:
    """Expose pip-installed nvidia-cublas/cudnn DLL bin folders on Windows before loading ctranslate2."""
    import os
    import site

    if os.name != "nt" or not hasattr(os, "add_dll_directory"):
        return
    roots = list(site.getsitepackages()) if hasattr(site, "getsitepackages") else []
    for root in roots:
        nvidia_dir = Path(root) / "nvidia"
        if not nvidia_dir.is_dir():
            continue
        for bin_dir in nvidia_dir.glob("*/bin"):
            if bin_dir.is_dir():
                try:
                    os.add_dll_directory(str(bin_dir))
                    bin_str = str(bin_dir)
                    if bin_str not in os.environ.get("PATH", ""):
                        os.environ["PATH"] = bin_str + os.pathsep + os.environ.get("PATH", "")
                except OSError:
                    pass


def _try_faster_whisper_align(
    wav_path: Path,
    lyric_lines: list[dict[str, str]],
    trim_start: float,
    trim_end: float,
    align_cfg: dict[str, Any],
    logger: logging.Logger | None = None,
) -> list[dict[str, Any]] | None:
    """Use faster-whisper word timestamps to force-align exact ground-truth lines (zero hallucinations)."""
    _register_windows_cuda_dll_dirs()
    try:
        from faster_whisper import WhisperModel  # type: ignore
    except ImportError:
        return None

    import numpy as np  # type: ignore

    dur = max(0.5, trim_end - trim_start)
    samples, sr = _read_wav_mono_float(wav_path)
    s_idx = max(0, int(round(trim_start * sr)))
    e_idx = min(len(samples), int(round(trim_end * sr)))
    clipped = samples[s_idx:e_idx].astype(np.float32)
    if len(clipped) < sr // 2:
        return None

    model_size = str(align_cfg.get("model_size", "large-v3"))
    device = str(align_cfg.get("device", "cuda"))
    compute_type = str(align_cfg.get("compute_type", "float16"))
    beam_size = int(align_cfg.get("beam_size", 5))
    lang = str(align_cfg.get("language", "th")).strip().lower()
    if lang == "auto":
        has_thai = any("\u0E01" <= ch <= "\u0E5B" for line in lyric_lines for ch in line["text"])
        lang = "th" if has_thai else "en"

    # Prompt Whisper lightly with exact ground-truth lyrics to stabilize acoustic word timing
    lyric_hint = " ".join(ln["text"] for ln in lyric_lines)[:400]
    def _run_transcribe(dev: str, ctype: str) -> list[dict[str, Any]]:
        model = WhisperModel(model_size, device=dev, compute_type=ctype)
        segments, _ = model.transcribe(
            clipped,
            language=lang,
            beam_size=beam_size,
            word_timestamps=True,
            initial_prompt=lyric_hint,
            condition_on_previous_text=False,
            vad_filter=False,
        )
        extracted: list[dict[str, Any]] = []
        for seg in segments:
            for w in getattr(seg, "words", None) or []:
                extracted.append({"start": float(w.start), "end": float(w.end), "word": str(w.word)})
        return extracted

    try:
        try:
            words = _run_transcribe(device, compute_type)
        except Exception as cuda_exc:
            if device != "cpu":
                if logger:
                    logger.warning("faster-whisper GPU failed (%s); retrying on CPU int8.", cuda_exc)
                words = _run_transcribe("cpu", "int8")
            else:
                raise
        if logger:
            logger.info("faster-whisper extracted %d acoustic word anchors for forced alignment.", len(words))
        if not words:
            return None
        return _align_lines_to_whisper_words(
            lyric_lines=lyric_lines,
            whisper_words=words,
            duration=dur,
            anticipation_ms=float(align_cfg.get("anticipation_ms", -40.0)),
            min_line_ms=float(align_cfg.get("min_line_duration_ms", 450.0)),
            max_line_ms=float(align_cfg.get("max_line_duration_ms", 9000.0)),
        )
    except Exception as exc:
        if logger:
            logger.warning("faster-whisper alignment failed (%s); falling back to energy envelope.", exc)
        return None
    finally:
        release_cuda_memory(logger)


def align_lyrics_to_audio(
    wav_path: Path,
    lyric_lines: list[dict[str, str]],
    trim_start: float,
    trim_end: float,
    align_cfg: dict[str, Any] | None = None,
    logger: logging.Logger | None = None,
) -> list[dict[str, Any]]:
    """Force-align exact ground-truth lyrics onto the trimmed cover timeline (zero hallucinations)."""
    if not lyric_lines:
        return []
    cfg = align_cfg or {}
    engine = str(cfg.get("engine", "auto")).strip().lower()
    ant_ms = float(cfg.get("anticipation_ms", -40.0))
    min_ms = float(cfg.get("min_line_duration_ms", 450.0))
    max_ms = float(cfg.get("max_line_duration_ms", 9000.0))

    if engine in {"auto", "whisperx"}:
        res = _try_whisperx_align(wav_path, lyric_lines, trim_start, trim_end, cfg, logger=logger)
        if res is not None:
            return res
    if engine in {"auto", "faster-whisper"}:
        res = _try_faster_whisper_align(wav_path, lyric_lines, trim_start, trim_end, cfg, logger=logger)
        if res is not None:
            return res

    if logger:
        logger.info("Using energy-envelope forced alignment fallback for %d exact lyric lines.", len(lyric_lines))
    return _align_with_energy_envelope(
        wav_path=wav_path,
        lyric_lines=lyric_lines,
        trim_start=trim_start,
        trim_end=trim_end,
        anticipation_ms=ant_ms,
        min_line_ms=min_ms,
        max_line_ms=max_ms,
    )
