"""Step 1: Smart Musical Onset Trimming & Studio Acoustic/Vocal Audio Mastering Chain.

Detects the first acoustic guitar strum or vocal onset via a combined RMS + spectral-flux
energy envelope so pre-song setup is cleanly trimmed while retaining a natural 0.6s lead-in
breath/pick-up and adding a smooth 1.2s audio/video fade-out at the end.

The mastering chain intentionally omits ALL aggressive noise gates (agate, afftdn, anlmdn)
so acoustic guitar sustain and delicate vocal breaths are preserved intact.
"""

from __future__ import annotations

import json
import logging
import re
import wave
from pathlib import Path
from typing import Any

from cover_utils import clamp, resolve_binary_path, run_command

_FORBIDDEN_GATE_FILTERS = ("agate", "afftdn", "anlmdn", "speechnorm")


def extract_analysis_wav(
    video_path: Path,
    wav_path: Path,
    ffmpeg_bin: str = "ffmpeg",
    sample_rate: int = 16000,
    logger: logging.Logger | None = None,
) -> Path:
    """Extract a mono 16kHz PCM WAV strictly for onset detection and lyric forced alignment."""
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        resolve_binary_path(ffmpeg_bin),
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(wav_path),
    ]
    run_command(cmd, logger=logger)
    return wav_path


def _read_wav_mono_float(wav_path: Path) -> tuple[Any, int]:
    """Read a PCM WAV file into a normalized mono float32 numpy array in [-1, 1]."""
    import numpy as np  # type: ignore

    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    elif sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

    if n_channels > 1:
        data = data.reshape(-1, n_channels).mean(axis=1)
    return data, sr


def compute_energy_envelope(
    samples: Any,
    sample_rate: int,
    hop_ms: int = 20,
) -> dict[str, Any]:
    """Compute per-frame RMS dB and positive spectral-flux energy envelope."""
    import numpy as np  # type: ignore

    hop = max(64, int(round(sample_rate * hop_ms / 1000.0)))
    win = hop * 2
    n_samples = len(samples)
    if n_samples < hop:
        return {
            "times": np.array([0.0], dtype=np.float32),
            "rms_db": np.array([-90.0], dtype=np.float32),
            "flux_norm": np.array([0.0], dtype=np.float32),
            "combined_db": np.array([-90.0], dtype=np.float32),
            "hop_s": hop / float(sample_rate),
        }

    # Pad trailing frame cleanly
    pad_len = max(0, win - ((n_samples - win) % hop)) if n_samples > win else (win - n_samples)
    padded = np.pad(samples, (0, pad_len), mode="constant")
    n_frames = max(1, 1 + (len(padded) - win) // hop)
    hann = np.hanning(win).astype(np.float32)

    rms_vals = np.empty(n_frames, dtype=np.float32)
    spec_mag = np.empty((n_frames, win // 2 + 1), dtype=np.float32)
    for idx in range(n_frames):
        seg = padded[idx * hop : idx * hop + win]
        rms_vals[idx] = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        spec_mag[idx] = np.abs(np.fft.rfft(seg * hann))

    rms_db = 20.0 * np.log10(np.maximum(rms_vals, 1e-6))

    # Spectral flux emphasizes plucked acoustic guitar transients & crisp vocal consonants
    diff = np.diff(spec_mag, axis=0, prepend=spec_mag[:1])
    flux = np.sum(np.maximum(diff, 0.0), axis=1)
    flux_scale = float(np.percentile(flux, 98)) if flux.size else 1.0
    flux_norm = np.clip(flux / max(flux_scale, 1e-6), 0.0, 2.0)

    # Combine RMS dB with a modest transient boost (up to +9dB on crisp strums)
    combined_db = rms_db + (flux_norm * 4.5)
    times = np.arange(n_frames, dtype=np.float32) * (hop / float(sample_rate))
    return {
        "times": times,
        "rms_db": rms_db,
        "flux_norm": flux_norm,
        "combined_db": combined_db,
        "hop_s": hop / float(sample_rate),
    }


def detect_musical_trim_bounds(
    samples: Any,
    sample_rate: int,
    duration: float,
    trim_cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Detect optimal (trim_start, trim_end) around the first strum/vocal onset & natural ending."""
    import numpy as np  # type: ignore

    cfg = trim_cfg or {}
    if not bool(cfg.get("enabled", True)) or duration <= 0.0:
        return {
            "trim_start": 0.0,
            "trim_end": round(max(0.0, duration), 4),
            "first_onset": 0.0,
            "last_musical_time": round(max(0.0, duration), 4),
            "lead_in_applied": 0.0,
            "fade_out_seconds": float(cfg.get("fade_out_seconds", 1.2)),
            "fade_in_seconds": float(cfg.get("fade_in_seconds", 0.15)),
            "trimmed_duration": round(max(0.0, duration), 4),
            "noise_floor_db": -60.0,
            "onset_threshold_db": -48.0,
        }

    hop_ms = int(cfg.get("hop_ms", 20))
    lead_in_s = max(0.0, float(cfg.get("lead_in_seconds", 0.60)))
    tail_pad_s = max(0.0, float(cfg.get("tail_pad_seconds", 0.80)))
    fade_out_s = max(0.0, float(cfg.get("fade_out_seconds", 1.20)))
    fade_in_s = max(0.0, float(cfg.get("fade_in_seconds", 0.15)))
    onset_above_db = float(cfg.get("onset_db_above_floor", 12.0))
    end_above_db = float(cfg.get("end_db_above_floor", 6.0))
    min_sustained_ms = float(cfg.get("min_sustained_ms", 60.0))
    max_trim_head = float(cfg.get("max_trim_head_seconds", 30.0))
    min_out_s = float(cfg.get("min_output_seconds", 3.0))

    env = compute_energy_envelope(samples, sample_rate, hop_ms=hop_ms)
    times = env["times"]
    rms_db = env["rms_db"]
    combined_db = env["combined_db"]
    hop_s = float(env["hop_s"])

    # Estimate quiet ambient room floor from 15th percentile (clamped to avoid pure digital -120dB skew)
    raw_floor = float(np.percentile(rms_db, 15))
    peak_db = float(np.percentile(rms_db, 98))
    if peak_db - raw_floor < 6.0:
        # Almost flat/continuous audio (or pure silence) — avoid aggressive trimming
        return {
            "trim_start": 0.0,
            "trim_end": round(duration, 4),
            "first_onset": 0.0,
            "last_musical_time": round(duration, 4),
            "lead_in_applied": 0.0,
            "fade_out_seconds": round(min(fade_out_s, duration * 0.25), 4),
            "fade_in_seconds": round(min(fade_in_s, duration * 0.10), 4),
            "trimmed_duration": round(duration, 4),
            "noise_floor_db": round(raw_floor, 2),
            "onset_threshold_db": round(raw_floor + onset_above_db, 2),
        }

    effective_floor = max(raw_floor, peak_db - 55.0)
    onset_thresh = min(peak_db - 4.0, effective_floor + onset_above_db)
    end_thresh = min(peak_db - 8.0, effective_floor + end_above_db)
    min_frames = max(2, int(round((min_sustained_ms / 1000.0) / max(hop_s, 1e-4))))

    # Find first sustained onset (guitar strum or vocal entrance)
    above_onset = combined_db >= onset_thresh
    first_onset = 0.0
    run = 0
    for i, flag in enumerate(above_onset):
        if flag:
            run += 1
            if run >= min_frames:
                onset_idx = i - min_frames + 1
                first_onset = float(times[onset_idx])
                break
        else:
            run = 0

    # Find last musical energy frame above gentle sustain floor (preserving soft guitar decay!)
    above_end = rms_db >= end_thresh
    last_musical = duration
    end_indices = np.nonzero(above_end)[0]
    if end_indices.size > 0:
        last_musical = min(duration, float(times[int(end_indices[-1])]) + hop_s)

    # Apply natural 0.6s lead-in breath/pick-up and safety bounds
    raw_trim_start = max(0.0, first_onset - lead_in_s)
    trim_start = min(raw_trim_start, max_trim_head, max(0.0, duration - min_out_s))
    trim_end = clamp(last_musical + tail_pad_s + (fade_out_s * 0.35), min(duration, trim_start + min_out_s), duration)

    # Avoid trimming microscopic slivers (< 0.12s) at start or end
    if trim_start < 0.12:
        trim_start = 0.0
    if duration - trim_end < 0.12:
        trim_end = duration

    trimmed_dur = max(0.5, trim_end - trim_start)
    applied_fade_out = min(fade_out_s, trimmed_dur * 0.35)
    applied_fade_in = min(fade_in_s, trimmed_dur * 0.10)

    return {
        "trim_start": round(trim_start, 4),
        "trim_end": round(trim_end, 4),
        "first_onset": round(first_onset, 4),
        "last_musical_time": round(last_musical, 4),
        "lead_in_applied": round(max(0.0, first_onset - trim_start), 4),
        "fade_out_seconds": round(applied_fade_out, 4),
        "fade_in_seconds": round(applied_fade_in, 4),
        "trimmed_duration": round(trimmed_dur, 4),
        "noise_floor_db": round(effective_floor, 2),
        "onset_threshold_db": round(onset_thresh, 2),
    }


def analyze_trim_from_wav(
    wav_path: Path,
    duration: float,
    trim_cfg: dict[str, Any] | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Run musical onset trim detection directly on an extracted analysis WAV."""
    samples, sr = _read_wav_mono_float(wav_path)
    actual_dur = duration if duration > 0 else (len(samples) / float(max(1, sr)))
    info = detect_musical_trim_bounds(samples, sr, actual_dur, trim_cfg=trim_cfg)
    if logger:
        logger.info(
            "Smart musical trim: onset=%.2fs -> window [%.2fs .. %.2fs] (dur=%.2fs, lead_in=%.2fs, fade_out=%.2fs)",
            info["first_onset"],
            info["trim_start"],
            info["trim_end"],
            info["trimmed_duration"],
            info["lead_in_applied"],
            info["fade_out_seconds"],
        )
    return info


def build_acoustic_pre_loudnorm_chain(
    mastering_cfg: dict[str, Any] | None = None,
    reverb_ir_input_idx: int | None = None,
) -> str:
    """Build the core studio vocal/acoustic guitar processing chain BEFORE loudness normalization.

    Strictly NO noise gates: preserves guitar sustain, soft harmonics, and natural vocal breaths.
    """
    cfg = mastering_cfg or {}
    hpf = float(cfg.get("highpass_hz", 80.0))

    w_hz = float(cfg.get("eq_warmth_hz", 180.0))
    w_g = float(cfg.get("eq_warmth_gain_db", 1.5))
    w_q = float(cfg.get("eq_warmth_q", 1.1))

    m_hz = float(cfg.get("eq_mud_hz", 380.0))
    m_g = float(cfg.get("eq_mud_gain_db", -1.5))
    m_q = float(cfg.get("eq_mud_q", 1.4))

    p_hz = float(cfg.get("eq_presence_hz", 3500.0))
    p_g = float(cfg.get("eq_presence_gain_db", 1.8))
    p_q = float(cfg.get("eq_presence_q", 1.2))

    a_hz = float(cfg.get("eq_air_hz", 10000.0))
    a_g = float(cfg.get("eq_air_gain_db", 1.8))
    a_q = float(cfg.get("eq_air_q", 0.8))

    comp = cfg.get("compressor") or {}
    c_thresh = float(comp.get("threshold_db", -20.0))
    c_ratio = float(comp.get("ratio", 2.8))
    c_attack = float(comp.get("attack_ms", 20.0))
    c_release = float(comp.get("release_ms", 150.0))
    c_knee = float(comp.get("knee_db", 6.0))
    c_makeup = float(comp.get("makeup_db", 1.5))

    chain = (
        f"highpass=f={hpf:.1f},"
        f"equalizer=f={w_hz:.1f}:t=q:w={w_q:.2f}:g={w_g:.2f},"
        f"equalizer=f={m_hz:.1f}:t=q:w={m_q:.2f}:g={m_g:.2f},"
        f"equalizer=f={p_hz:.1f}:t=q:w={p_q:.2f}:g={p_g:.2f},"
        f"equalizer=f={a_hz:.1f}:t=q:w={a_q:.2f}:g={a_g:.2f},"
        f"acompressor=threshold={c_thresh:.1f}dB:ratio={c_ratio:.2f}"
        f":attack={c_attack:.1f}:release={c_release:.1f}:knee={c_knee:.1f}:makeup={c_makeup:.1f}dB"
    )

    reverb = cfg.get("reverb") or {}
    if bool(reverb.get("enabled", True)):
        wet_mix = clamp(float(reverb.get("wet_mix", 0.10)), 0.0, 0.35)
        if wet_mix > 0.005:
            dry_mix = 1.0 - wet_mix
            rv_hp = float(reverb.get("wet_highpass_hz", 220.0))
            rv_lp = float(reverb.get("wet_lowpass_hz", 5200.0))
            mode = str(reverb.get("mode", "aecho")).strip().lower()
            if mode == "afir" and reverb_ir_input_idx is not None:
                wet_proc = (
                    f"[rv_wet][{reverb_ir_input_idx}:a]afir=dry=10:wet=10,"
                    f"highpass=f={rv_hp:.1f},lowpass=f={rv_lp:.1f},volume={wet_mix:.3f}[rv_wet_f];"
                )
            else:
                in_g = float(reverb.get("aecho_in_gain", 0.85))
                out_g = float(reverb.get("aecho_out_gain", 0.78))
                delays = str(reverb.get("aecho_delays_ms", "42|88|148"))
                decays = str(reverb.get("aecho_decays", "0.26|0.17|0.10"))
                wet_proc = (
                    f"[rv_wet]aecho={in_g:.2f}:{out_g:.2f}:{delays}:{decays},"
                    f"highpass=f={rv_hp:.1f},lowpass=f={rv_lp:.1f},volume={wet_mix:.3f}[rv_wet_f];"
                )
            # Parallel dry/wet blend so dry vocal/guitar remains intimate and clear
            chain += (
                f",asplit=2[rv_dry][rv_wet];"
                f"[rv_dry]volume={dry_mix:.3f}[rv_dry_f];"
                f"{wet_proc}"
                f"[rv_dry_f][rv_wet_f]amix=inputs=2:duration=first:normalize=0"
            )

    # Hard safety invariant: never allow accidental noise gates into acoustic chain
    lowered = chain.lower()
    for banned in _FORBIDDEN_GATE_FILTERS:
        if banned in lowered:
            raise ValueError(f"Forbidden noise-gate filter '{banned}' detected in acoustic chain.")

    return chain


def build_acoustic_mastering_filtergraph(
    in_label: str,
    out_label: str,
    trim_start: float,
    trim_end: float,
    mastering_cfg: dict[str, Any] | None = None,
    fade_in_seconds: float = 0.15,
    fade_out_seconds: float = 1.20,
    loudnorm_stats: dict[str, float] | None = None,
    reverb_ir_input_idx: int | None = None,
) -> str:
    """Build complete FFmpeg filtergraph segment for trimmed, mastered acoustic audio."""
    cfg = mastering_cfg or {}
    sr = int(cfg.get("sample_rate", 48000))
    ln_cfg = cfg.get("loudnorm") or {}
    target_i = float(ln_cfg.get("target_i", -14.0))
    target_tp = float(ln_cfg.get("target_tp", -1.0))
    target_lra = float(ln_cfg.get("target_lra", 11.0))
    dur = max(0.2, trim_end - trim_start)

    fade_in_d = min(max(0.0, fade_in_seconds), dur * 0.12)
    fade_out_d = min(max(0.0, fade_out_seconds), dur * 0.35)
    fade_out_st = max(0.0, dur - fade_out_d)

    pre_chain = build_acoustic_pre_loudnorm_chain(cfg, reverb_ir_input_idx=reverb_ir_input_idx)

    # Build loudness normalization stage (exact 2-pass linear if measured stats provided)
    ln_filter = ""
    if bool(ln_cfg.get("enabled", True)):
        if loudnorm_stats and all(
            k in loudnorm_stats for k in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")
        ):
            ln_filter = (
                f",loudnorm=I={target_i:.1f}:TP={target_tp:.1f}:LRA={target_lra:.1f}"
                f":measured_I={loudnorm_stats['input_i']:.2f}"
                f":measured_TP={loudnorm_stats['input_tp']:.2f}"
                f":measured_LRA={loudnorm_stats['input_lra']:.2f}"
                f":measured_thresh={loudnorm_stats['input_thresh']:.2f}"
                f":offset={loudnorm_stats['target_offset']:.2f}:linear=true"
            )
        else:
            ln_filter = f",loudnorm=I={target_i:.1f}:TP={target_tp:.1f}:LRA={target_lra:.1f}"

    fade_parts: list[str] = []
    if fade_in_d > 0.005:
        fade_parts.append(f"afade=t=in:st=0:d={fade_in_d:.3f}:curve=qsin")
    if fade_out_d > 0.005:
        fade_parts.append(f"afade=t=out:st={fade_out_st:.3f}:d={fade_out_d:.3f}:curve=qsin")
    fade_str = ("," + ",".join(fade_parts)) if fade_parts else ""

    return (
        f"{in_label}atrim=start={trim_start:.6f}:end={trim_end:.6f},asetpts=PTS-STARTPTS,"
        f"aresample={sr},aformat=channel_layouts=stereo,"
        f"{pre_chain}"
        f"{ln_filter}"
        f"{fade_str},"
        f"alimiter=limit={target_tp:.1f}dB:attack=5:release=60:level=disabled,"
        f"aresample={sr},aformat=channel_layouts=stereo{out_label}"
    )


_LOUDNORM_JSON_RE = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)


def measure_loudnorm_stats(
    video_path: Path,
    trim_start: float,
    trim_end: float,
    mastering_cfg: dict[str, Any] | None = None,
    ffmpeg_bin: str = "ffmpeg",
    reverb_ir_path: Path | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, float] | None:
    """Measure Pass-1 EBU R128 loudness stats so Pass-2 loudnorm hits exactly -14.0 LUFS / -1.0 dBTP."""
    cfg = mastering_cfg or {}
    ln_cfg = cfg.get("loudnorm") or {}
    if not bool(ln_cfg.get("enabled", True)) or not bool(ln_cfg.get("two_pass", True)):
        return None

    target_i = float(ln_cfg.get("target_i", -14.0))
    target_tp = float(ln_cfg.get("target_tp", -1.0))
    target_lra = float(ln_cfg.get("target_lra", 11.0))
    sr = int(cfg.get("sample_rate", 48000))

    extra_inputs: list[str] = []
    ir_idx: int | None = None
    if reverb_ir_path and reverb_ir_path.is_file():
        extra_inputs.extend(["-i", str(reverb_ir_path)])
        ir_idx = 1

    pre_chain = build_acoustic_pre_loudnorm_chain(cfg, reverb_ir_input_idx=ir_idx)
    fc = (
        f"[0:a:0]atrim=start={trim_start:.6f}:end={trim_end:.6f},asetpts=PTS-STARTPTS,"
        f"aresample={sr},aformat=channel_layouts=stereo,{pre_chain},"
        f"loudnorm=I={target_i:.1f}:TP={target_tp:.1f}:LRA={target_lra:.1f}:print_format=json[m]"
    )
    cmd = [
        resolve_binary_path(ffmpeg_bin),
        "-hide_banner",
        "-i",
        str(video_path),
        *extra_inputs,
        "-filter_complex",
        fc,
        "-map",
        "[m]",
        "-f",
        "null",
        "-",
    ]
    try:
        res = run_command(cmd, logger=logger)
    except Exception as exc:
        if logger:
            logger.warning("Loudnorm Pass-1 measurement failed (%s); using single-pass loudnorm.", exc)
        return None

    match = _LOUDNORM_JSON_RE.search(res.stderr or "")
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
        stats = {
            "input_i": float(parsed["input_i"]),
            "input_tp": float(parsed["input_tp"]),
            "input_lra": float(parsed["input_lra"]),
            "input_thresh": float(parsed["input_thresh"]),
            "target_offset": float(parsed["target_offset"]),
        }
        if not all(abs(v) < 120.0 for v in stats.values()):
            return None
        if logger:
            logger.info(
                "Loudnorm Pass-1 stats: I=%.2f LUFS, TP=%.2f dBTP, LRA=%.2f LU",
                stats["input_i"],
                stats["input_tp"],
                stats["input_lra"],
            )
        return stats
    except (ValueError, KeyError, json.JSONDecodeError):
        return None


def measure_integrated_lufs(
    media_path: Path,
    ffmpeg_bin: str = "ffmpeg",
    logger: logging.Logger | None = None,
) -> dict[str, float] | None:
    """Measure final rendered audio integrated loudness (LUFS) and true peak (dBTP)."""
    cmd = [
        resolve_binary_path(ffmpeg_bin),
        "-hide_banner",
        "-i",
        str(media_path),
        "-vn",
        "-af",
        "loudnorm=I=-14:TP=-1.0:LRA=11:print_format=json",
        "-f",
        "null",
        "-",
    ]
    try:
        res = run_command(cmd, logger=logger)
    except Exception:
        return None
    match = _LOUDNORM_JSON_RE.search(res.stderr or "")
    if not match:
        return None
    try:
        parsed = json.loads(match.group(0))
        return {
            "integrated_lufs": float(parsed["input_i"]),
            "true_peak_dbtp": float(parsed["input_tp"]),
            "lra": float(parsed["input_lra"]),
        }
    except (ValueError, KeyError, json.JSONDecodeError):
        return None
