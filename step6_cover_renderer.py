"""Step 6: Vertical 9:16 Acoustic Cover Renderer (FFmpeg + h264_nvenc).

Recycled and adapted from `short-highlight-agent/step4_preview_render.py`:
  - 2x supersampled `zoompan` isolated cleanly to the push-in/drift window (low RAM, crisp subpixel motion)
  - Slow gentle Cinematic Push-In: `1.00x -> 1.09x` over first `3.0s` (cubic/sinusoidal ease-out),
    followed by a subtle `1.09x -> 1.05x` drift anchored on performers' center, zero black borders
  - Earth-Tone color grading presets (`soft_warm`, `cozy_wood`, `golden_hour`, plus optional `.cube` LUT)
  - Smooth `1.2s` audio & video fade-out at the end
  - Studio acoustic mastering chain (NO noise gates, -14 LUFS / -1.0 dBTP)
  - Thai glyph-safe `libass` subtitle burn-in (`Anuphan`/`Prompt`, `fontsdir`)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from cover_utils import SubprocessError, clamp, resolve_binary_path, run_command
from step1_onset_trim import build_acoustic_mastering_filtergraph, measure_loudnorm_stats


def _escape_filter_path(path_str: str) -> str:
    return path_str.replace("\\", "/").replace(":", r"\:").replace("'", r"\'")


def _cover_dimensions(src_w: int, src_h: int, dst_w: int, dst_h: int) -> tuple[int, int]:
    """Compute aspect-preserving even cover dimensions >= (dst_w, dst_h)."""
    if src_w <= 0 or src_h <= 0:
        return dst_w, dst_h
    scale_factor = max(dst_w / float(src_w), dst_h / float(src_h))
    w = max(dst_w, int(round((src_w * scale_factor) / 2.0)) * 2)
    h = max(dst_h, int(round((src_h * scale_factor) / 2.0)) * 2)
    return w, h


def build_earth_tone_grade_filter(
    preset_name: str,
    grading_cfg: dict[str, Any] | None = None,
    lut_path_override: str | Path | None = None,
) -> str:
    """Build FFmpeg Earth-Tone color grading chain (`curves`, `colorbalance`, `eq`, optional `.cube` `lut3d`)."""
    gcfg = grading_cfg or {}
    presets = gcfg.get("presets") or {}
    chosen = (preset_name or gcfg.get("default_preset") or "soft_warm").strip().lower()
    parts: list[str] = []

    if chosen != "none":
        p = presets.get(chosen)
        if not isinstance(p, dict):
            available = ", ".join(sorted(presets.keys())) or "soft_warm, cozy_wood, golden_hour, none"
            raise ValueError(f"Unknown color grade preset '{chosen}'. Available: {available}")

        curve_args: list[str] = []
        for ch_key, ch_name in (("curves_r", "r"), ("curves_g", "g"), ("curves_b", "b")):
            val = str(p.get(ch_key, "")).strip()
            if val:
                curve_args.append(f"{ch_name}='{val}'")
        if curve_args:
            parts.append("curves=" + ":".join(curve_args))

        cb = str(p.get("colorbalance", "")).strip()
        if cb:
            parts.append(f"colorbalance={cb}")

        eq_str = str(p.get("eq", "")).strip()
        if eq_str:
            parts.append(f"eq={eq_str}")

    raw_lut = str(lut_path_override or gcfg.get("lut_path") or "").strip()
    if raw_lut:
        lut_file = Path(raw_lut).expanduser()
        if not lut_file.exists():
            raise FileNotFoundError(f"LUT file not found: {lut_file}")
        interp = str(gcfg.get("lut_interp", "tetrahedral")).strip().lower() or "tetrahedral"
        parts.append(f"lut3d=file='{_escape_filter_path(str(lut_file.resolve()))}':interp={interp}")

    return ",".join(parts)


def resolve_cinematic_motion_config(render_cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Normalize cinematic push-in & gentle drift motion parameters."""
    cm = (render_cfg or {}).get("cinematic_motion") or {}
    max_scale = float(clamp(float(cm.get("max_scale", 1.15)), 1.02, 1.30))
    push_start = float(clamp(float(cm.get("push_in_start", 1.00)), 1.00, 1.05))
    push_peak = float(clamp(float(cm.get("push_in_peak", 1.09)), push_start, max_scale))
    push_dur = float(clamp(float(cm.get("push_in_duration", 3.00)), 0.80, 10.00))
    drift_end = float(clamp(float(cm.get("drift_end_zoom", 1.05)), 1.00, push_peak))
    drift_dur = float(clamp(float(cm.get("drift_duration", 18.00)), 1.00, 120.00))
    easing = str(cm.get("easing_curve", "cubic_ease_out")).strip().lower()
    if easing not in {"cubic_ease_out", "sine_ease_out"}:
        easing = "cubic_ease_out"
    return {
        "enabled": bool(cm.get("enabled", True)),
        "push_in_start": round(push_start, 4),
        "push_in_peak": round(push_peak, 4),
        "push_in_duration": round(push_dur, 3),
        "easing_curve": easing,
        "drift_enabled": bool(cm.get("drift_enabled", True)),
        "drift_end_zoom": round(drift_end, 4),
        "drift_duration": round(drift_dur, 3),
        "max_scale": round(max_scale, 4),
    }


def build_cinematic_zoom_expr(
    motion_cfg: dict[str, Any],
    total_duration: float,
    time_var: str = "it",
) -> str:
    """Build C1-smooth push-in (1.00x -> 1.09x over 3.0s) + gentle drift (1.09x -> 1.05x) expression."""
    z0 = float(motion_cfg["push_in_start"])
    zp = float(motion_cfg["push_in_peak"])
    ze = float(motion_cfg["drift_end_zoom"]) if motion_cfg.get("drift_enabled", True) else zp
    max_s = float(motion_cfg["max_scale"])
    push_d = min(float(motion_cfg["push_in_duration"]), max(0.5, total_duration))
    drift_d = min(float(motion_cfg["drift_duration"]), max(0.0, total_duration - push_d))
    drift_end_t = push_d + drift_d
    easing = str(motion_cfg.get("easing_curve", "cubic_ease_out"))

    p1 = f"clip({time_var}/{push_d:.3f},0,1)"
    if easing == "sine_ease_out":
        ease_curve = f"sin(PI*0.5*{p1})"
    else:
        ease_curve = f"(1-pow(1-{p1},3))"

    push_term = f"lt({time_var},{push_d:.3f})*({z0:.4f}+{zp - z0:.4f}*{ease_curve})"
    if drift_d > 0.25 and abs(ze - zp) > 0.001:
        p2 = f"clip(({time_var}-{push_d:.3f})/{drift_d:.3f},0,1)"
        drift_term = f"gte({time_var},{push_d:.3f})*lt({time_var},{drift_end_t:.3f})*({zp:.4f}+{ze - zp:.4f}*0.5*(1-cos(PI*{p2})))"
        tail_term = f"gte({time_var},{drift_end_t:.3f})*{ze:.4f}"
        expr = f"({push_term}+{drift_term}+{tail_term})"
    else:
        tail_term = f"gte({time_var},{push_d:.3f})*{zp:.4f}"
        expr = f"({push_term}+{tail_term})"

    return f"min({max_s:.4f},max(1.0,{expr}))"


def _build_motion_filter_chain(
    in_label: str,
    out_label: str,
    crop: dict[str, Any],
    anchor_xy: tuple[float, float],
    out_w: int,
    out_h: int,
    fps: int,
    total_duration: float,
    motion_cfg: dict[str, Any],
) -> str:
    """Build low-RAM segmented 2x supersampled zoompan push-in + drift with zero black borders."""
    cx = int(crop["x"])
    cy = int(crop["y"])
    cw = int(crop["w"])
    ch = int(crop["h"])
    base_w, base_h = _cover_dimensions(cw, ch, out_w, out_h)
    ax = clamp(float(anchor_xy[0]), 0.20, 0.80)
    ay = clamp(float(anchor_xy[1]), 0.20, 0.72)

    if not motion_cfg.get("enabled", True) or total_duration < 0.8:
        return (
            f"{in_label}crop=w={cw}:h={ch}:x={cx}:y={cy},"
            f"scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
            f"setsar=1,crop={out_w}:{out_h}{out_label};"
        )

    up_base_w = base_w * 2
    up_base_h = base_h * 2
    up_out_w = out_w * 2
    up_out_h = out_h * 2
    zoom_expr = build_cinematic_zoom_expr(motion_cfg, total_duration=total_duration, time_var="it")

    push_d = float(motion_cfg["push_in_duration"])
    drift_d = float(motion_cfg["drift_duration"]) if motion_cfg.get("drift_enabled", True) else 0.0
    raw_split = push_d + drift_d
    split_t = round(round(raw_split * fps) / float(fps), 6)

    def _zoompan_seg(src_lbl: str, dst_lbl: str) -> str:
        return (
            f"{src_lbl}crop=w={cw}:h={ch}:x={cx}:y={cy},setpts=PTS-STARTPTS,"
            f"scale=w={up_base_w}:h={up_base_h}:eval=frame:flags=bicubic,"
            f"crop=w={up_out_w}:h={up_out_h}:x='(iw-{up_out_w})/2':y='(ih-{up_out_h})/2',"
            f"zoompan=z='{zoom_expr}':x='clip({ax:.4f}*iw-iw/zoom/2,0,iw-iw/zoom)':"
            f"y='clip({ay:.4f}*ih-ih/zoom/2,0,ih-ih/zoom)':d=1:s={out_w}x{out_h}:fps={fps},"
            f"setpts=PTS-STARTPTS,setsar=1{dst_lbl};"
        )

    # Isolate 2x supersampled zoompan strictly to [0..split_t] when clip has a longer steady tail
    if total_duration <= split_t + 0.5:
        return _zoompan_seg(in_label, out_label)

    end_zoom = float(motion_cfg["drift_end_zoom"]) if motion_cfg.get("drift_enabled", True) else float(motion_cfg["push_in_peak"])
    zw = int(round((out_w * end_zoom) / 2.0)) * 2
    zh = int(round((out_h * end_zoom) / 2.0)) * 2
    crop_off_x = int(round(clamp(ax * zw - out_w * 0.5, 0.0, float(max(0, zw - out_w)))))
    crop_off_y = int(round(clamp(ay * zh - out_h * 0.5, 0.0, float(max(0, zh - out_h)))))

    return "\n".join(
        [
            f"{in_label}split=2[zm_hin][zm_rin];",
            f"[zm_hin]trim=start=0:end={split_t:.6f},setpts=PTS-STARTPTS[zm_hseg];",
            f"[zm_rin]trim=start={split_t:.6f},setpts=PTS-STARTPTS[zm_rseg];",
            _zoompan_seg("[zm_hseg]", "[zm_hout]"),
            (
                f"[zm_rseg]crop=w={cw}:h={ch}:x={cx}:y={cy},"
                f"scale=w={base_w}:h={base_h}:flags=bicubic,"
                f"crop=w={out_w}:h={out_h}:x='(iw-{out_w})/2':y='(ih-{out_h})/2',"
                f"scale=w={zw}:h={zh}:flags=bicubic,"
                f"crop=w={out_w}:h={out_h}:x={crop_off_x}:y={crop_off_y},"
                f"setsar=1[zm_rout];"
            ),
            f"[zm_hout][zm_rout]concat=n=2:v=1:a=0,setpts=PTS-STARTPTS{out_label};",
        ]
    )


def build_cover_filtergraph(
    trim_info: dict[str, Any],
    framing: dict[str, Any],
    grade_preset: str,
    config: dict[str, Any],
    ass_filename: str = "cover_burn.ass",
    fonts_dir: str | None = None,
    has_audio: bool = True,
    loudnorm_stats: dict[str, float] | None = None,
    lut_path_override: str | Path | None = None,
    reverb_ir_input_idx: int | None = None,
    output_spec: dict[str, Any] | None = None,
) -> str:
    """Build complete FFmpeg filter_complex graph for acoustic cover video + audio."""
    resolve_cfg = output_spec or config.get("resolve_export") or {}
    render_cfg = config.get("render") or {}
    grading_cfg = config.get("grading") or {}
    mastering_cfg = (config.get("audio") or {}).get("mastering") or {}

    out_w = int(resolve_cfg.get("width", 1080))
    out_h = int(resolve_cfg.get("height", 1920))
    fps = int(resolve_cfg.get("fps", 60))

    trim_start = float(trim_info["trim_start"])
    trim_end = float(trim_info["trim_end"])
    total_dur = max(0.5, trim_end - trim_start)
    fade_in_s = float(trim_info.get("fade_in_seconds", 0.15))
    fade_out_s = min(float(trim_info.get("fade_out_seconds", 1.20)), total_dur * 0.35)
    fade_out_st = max(0.0, total_dur - fade_out_s)
    fade_color = str(render_cfg.get("fade_out_color", "#14100E")).strip() or "#14100E"
    if fade_color.startswith("#"):
        fade_color = "0x" + fade_color[1:]

    crop = framing.get("crop") or {
        "x": 0,
        "y": 0,
        "w": int(framing.get("source_width", 1920)),
        "h": int(framing.get("source_height", 1080)),
    }
    raw_anchor = framing.get("anchor_xy") or [0.50, 0.44]
    anchor_xy = (float(raw_anchor[0]), float(raw_anchor[1]))
    motion_cfg = resolve_cinematic_motion_config(render_cfg)

    lines: list[str] = [
        f"[0:v:0]trim=start={trim_start:.6f}:end={trim_end:.6f},setpts=PTS-STARTPTS,fps={fps},setsar=1[vtrim];",
        _build_motion_filter_chain(
            in_label="[vtrim]",
            out_label="[vmotion]",
            crop=crop,
            anchor_xy=anchor_xy,
            out_w=out_w,
            out_h=out_h,
            fps=fps,
            total_duration=total_dur,
            motion_cfg=motion_cfg,
        ),
    ]

    # Earth-Tone color grade + smooth video fade-out + Thai glyph-safe libass burn-in
    grade_chain = build_earth_tone_grade_filter(grade_preset, grading_cfg, lut_path_override=lut_path_override)
    ass_filter = f"ass={ass_filename}"
    if fonts_dir:
        ass_filter += f":fontsdir={_escape_filter_path(fonts_dir)}"

    post_parts: list[str] = ["setsar=1", f"fps={fps}"]
    if grade_chain:
        post_parts.append(grade_chain)
    post_parts.append(ass_filter)
    if fade_out_s > 0.05:
        post_parts.append(f"fade=t=out:st={fade_out_st:.3f}:d={fade_out_s:.3f}:color={fade_color}")
    post_parts.append("format=yuv420p")
    lines.append(f"[vmotion]{','.join(post_parts)}[vout];" if has_audio else f"[vmotion]{','.join(post_parts)}[vout]")

    if has_audio:
        lines.append(
            build_acoustic_mastering_filtergraph(
                in_label="[0:a:0]",
                out_label="[aout]",
                trim_start=trim_start,
                trim_end=trim_end,
                mastering_cfg=mastering_cfg,
                fade_in_seconds=fade_in_s,
                fade_out_seconds=fade_out_s,
                loudnorm_stats=loudnorm_stats,
                reverb_ir_input_idx=reverb_ir_input_idx,
            )
        )

    return "\n".join(lines)


def build_render_command(
    ffmpeg_bin: str,
    video_path: Path,
    filter_script_name: str,
    output_mp4: Path,
    render_cfg: dict[str, Any],
    has_audio: bool = True,
    use_cpu_fallback: bool = False,
    filter_text: str | None = None,
    reverb_ir_path: Path | None = None,
) -> list[str]:
    """Build FFmpeg render command targeting `h264_nvenc` (with optional `libx264` fallback)."""
    audio_codec = str(render_cfg.get("audio_codec", "aac"))
    audio_bitrate = str(render_cfg.get("audio_bitrate", "192k"))
    audio_sr = str(render_cfg.get("audio_sample_rate", 48000))

    if use_cpu_fallback:
        video_args = ["-c:v", "libx264", "-preset", "medium", "-crf", "19"]
    else:
        vcodec = str(render_cfg.get("video_codec", "h264_nvenc"))
        preset = str(render_cfg.get("nvenc_preset", "p5"))
        cq = str(render_cfg.get("nvenc_cq", 22))
        video_args = ["-c:v", vcodec, "-preset", preset, "-cq", cq, "-b:v", "0"]
        max_bitrate = str(render_cfg.get("max_bitrate", "")).strip()
        if max_bitrate:
            video_args.extend(["-maxrate", max_bitrate, "-bufsize", "16M"])

    extra_inputs: list[str] = []
    if reverb_ir_path and reverb_ir_path.is_file():
        extra_inputs.extend(["-i", str(reverb_ir_path)])

    filter_args = (
        ["-filter_complex", filter_text]
        if (filter_text is not None and len(filter_text) < 12000)
        else ["-/filter_complex", filter_script_name]
    )

    audio_map_args = (
        ["-map", "[aout]", "-c:a", audio_codec, "-b:a", audio_bitrate, "-ar", audio_sr]
        if has_audio
        else ["-an"]
    )

    return [
        resolve_binary_path(ffmpeg_bin),
        "-y",
        "-i",
        str(video_path),
        *extra_inputs,
        *filter_args,
        "-map",
        "[vout]",
        *audio_map_args,
        *video_args,
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_mp4),
    ]


def render_cover_video(
    package: dict[str, Any],
    config: dict[str, Any],
    output_dir: Path,
    lut_path_override: str | Path | None = None,
    logger: logging.Logger | None = None,
) -> Path:
    """Render the finished 9:16 1080x1920 @ 60fps acoustic cover MP4."""
    paths_cfg = config.get("paths") or {}
    resolved_paths = config.get("resolved_paths") or {}
    render_cfg = config.get("render") or {}
    mastering_cfg = (config.get("audio") or {}).get("mastering") or {}

    ffmpeg_bin = resolve_binary_path(str(paths_cfg.get("ffmpeg_bin", "ffmpeg")))
    allow_cpu_fallback = bool(render_cfg.get("allow_cpu_fallback", True))

    package_dir = Path(package["package_dir"])
    package_name = str(package["package_name"])
    media_info = package["media_info"]
    trim_info = package["trim_info"]
    framing = package["framing"]
    grade_preset = str(package.get("grade_preset", "soft_warm"))
    video_path = Path(media_info["video_path"])
    has_audio = bool(media_info.get("has_audio", True))

    output_dir.mkdir(parents=True, exist_ok=True)
    output_mp4 = output_dir / f"{package_name}.mp4"

    # Optional afir impulse response WAV
    reverb_cfg = mastering_cfg.get("reverb") or {}
    reverb_ir_path: Path | None = None
    if str(reverb_cfg.get("mode", "aecho")).lower() == "afir":
        raw_ir = str(reverb_cfg.get("ir_wav_path", "")).strip()
        if raw_ir:
            cand = Path(raw_ir).expanduser()
            if cand.is_file():
                reverb_ir_path = cand
    ir_idx = 1 if reverb_ir_path is not None else None

    loudnorm_stats = None
    if has_audio:
        loudnorm_stats = measure_loudnorm_stats(
            video_path=video_path,
            trim_start=float(trim_info["trim_start"]),
            trim_end=float(trim_info["trim_end"]),
            mastering_cfg=mastering_cfg,
            ffmpeg_bin=ffmpeg_bin,
            reverb_ir_path=reverb_ir_path,
            logger=logger,
        )

    burn_ass = Path(package["burn_ass_path"])
    fonts_path = resolved_paths.get("fonts_dir")
    fonts_dir_arg: str | None = None
    if fonts_path and Path(fonts_path).is_dir():
        try:
            fonts_dir_arg = os.path.relpath(Path(fonts_path), package_dir).replace("\\", "/")
        except ValueError:
            fonts_dir_arg = str(Path(fonts_path).resolve())

    output_spec = package.get("output_spec") or config.get("resolve_export") or {}
    filter_text = build_cover_filtergraph(
        trim_info=trim_info,
        framing=framing,
        grade_preset=grade_preset,
        config=config,
        ass_filename=burn_ass.name,
        fonts_dir=fonts_dir_arg,
        has_audio=has_audio,
        loudnorm_stats=loudnorm_stats,
        lut_path_override=lut_path_override,
        reverb_ir_input_idx=ir_idx,
        output_spec=output_spec,
    )
    filter_script_path = package_dir / "render_filter.txt"
    filter_script_path.write_text(filter_text, encoding="utf-8")

    cmd = build_render_command(
        ffmpeg_bin=ffmpeg_bin,
        video_path=video_path,
        filter_script_name=filter_script_path.name,
        output_mp4=output_mp4,
        render_cfg=render_cfg,
        has_audio=has_audio,
        use_cpu_fallback=False,
        filter_text=filter_text,
        reverb_ir_path=reverb_ir_path,
    )
    if logger:
        logger.info(
            "Rendering %s (%dx%d) acoustic cover -> %s (grade=%s)",
            output_spec.get("aspect", "auto"),
            int(output_spec.get("width", 1080)),
            int(output_spec.get("height", 1920)),
            output_mp4,
            grade_preset,
        )

    try:
        run_command(cmd, cwd=package_dir, logger=logger)
    except SubprocessError as exc:
        if allow_cpu_fallback:
            if logger:
                logger.warning("NVENC render failed (%s); falling back to libx264.", exc)
            cpu_cmd = build_render_command(
                ffmpeg_bin=ffmpeg_bin,
                video_path=video_path,
                filter_script_name=filter_script_path.name,
                output_mp4=output_mp4,
                render_cfg=render_cfg,
                has_audio=has_audio,
                use_cpu_fallback=True,
                filter_text=filter_text,
                reverb_ir_path=reverb_ir_path,
            )
            run_command(cpu_cmd, cwd=package_dir, logger=logger)
        else:
            raise

    if logger and output_mp4.exists():
        size_mb = output_mp4.stat().st_size / (1024 * 1024)
        logger.info("Rendered %s (%.2f MB)", output_mp4.name, size_mb)
    return output_mp4
