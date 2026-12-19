"""Step 4: YuNet 1-2 Performer Subject Framing for 9:16 Acoustic Cover Crops.

Recycled and adapted from `short-highlight-agent/layout_detector.py`.
Detects 1 or 2 performers across sampled frames via OpenCV YuNet ONNX face detection,
clusters persistent performer positions, and computes a balanced 9:16 vertical crop that
keeps faces AND acoustic guitar body comfortably framed with zero edge clipping.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

from cover_utils import clamp, resolve_binary_path, run_command


def _even_int(value: float, minimum: int = 2) -> int:
    rounded = int(round(value / 2.0)) * 2
    return max(minimum, rounded)


def _cluster_performer_faces(
    detections: list[dict[str, float]],
    total_frames: int,
    radius: float = 0.10,
    max_performers: int = 2,
) -> list[dict[str, float]]:
    """Cluster persistent face detections to locate 1 or 2 real performers (ignoring brief outliers)."""
    if not detections:
        return []

    min_required = 1 if total_frames <= 2 else max(2, math.ceil(total_frames * 0.30))
    remaining = list(detections)
    clusters: list[dict[str, float]] = []

    while remaining and len(clusters) < max_performers:
        best_members: list[dict[str, float]] = []
        best_rank: tuple[int, float] = (0, 0.0)
        for pt in remaining:
            members = [
                other
                for other in remaining
                if abs(other["cx"] - pt["cx"]) <= radius and abs(other["cy"] - pt["cy"]) <= radius
            ]
            # Keep strongest detection per frame
            by_frame: dict[int, dict[str, float]] = {}
            for m in members:
                fidx = int(m["frame_idx"])
                if fidx not in by_frame or m["score"] > by_frame[fidx]["score"]:
                    by_frame[fidx] = m
            unique = list(by_frame.values())
            avg_score = sum(m["score"] for m in unique) / max(1, len(unique))
            rank = (len(unique), avg_score)
            if rank > best_rank:
                best_rank = rank
                best_members = unique

        if len(best_members) < min_required:
            break

        # Compute median center/size of this performer cluster
        xs = sorted(m["cx"] for m in best_members)
        ys = sorted(m["cy"] for m in best_members)
        ws = sorted(m["w"] for m in best_members)
        hs = sorted(m["h"] for m in best_members)
        mid = len(best_members) // 2
        cx = xs[mid]
        cy = ys[mid]
        clusters.append(
            {
                "cx": cx,
                "cy": cy,
                "w": ws[mid],
                "h": hs[mid],
                "score": sum(m["score"] for m in best_members) / len(best_members),
                "hits": float(len(best_members)),
            }
        )
        remaining = [
            pt
            for pt in remaining
            if abs(pt["cx"] - cx) > radius or abs(pt["cy"] - cy) > radius
        ]

    # Sort left-to-right for deterministic duet framing
    clusters.sort(key=lambda c: c["cx"])
    return clusters


def compute_balanced_vertical_crop(
    performers: list[dict[str, float]],
    src_w: int,
    src_h: int,
    out_w: int = 1080,
    out_h: int = 1920,
    guitar_headroom_bias_y: float = 0.16,
    top_head_margin_ratio: float = 0.16,
    fallback_anchor_xy: tuple[float, float] = (0.50, 0.44),
) -> dict[str, Any]:
    """Compute a zero-clipping 9:16 crop box and normalized push-in anchor centered on 1-2 performers."""
    target_ar = float(out_w) / max(1.0, float(out_h))  # 9 / 16 = 0.5625
    src_ar = float(src_w) / max(1.0, float(src_h))

    if src_ar >= target_ar:
        # Landscape / square source: use full height and slide crop horizontally
        crop_h = _even_int(src_h)
        crop_w = _even_int(min(src_w, crop_h * target_ar))
    else:
        # Ultra-tall source: use full width and slide crop vertically
        crop_w = _even_int(src_w)
        crop_h = _even_int(min(src_h, crop_w / target_ar))

    if not performers:
        crop_x = _even_int(max(0.0, (src_w - crop_w) * 0.5), minimum=0)
        crop_y = _even_int(max(0.0, (src_h - crop_h) * 0.5), minimum=0)
        return {
            "source_width": src_w,
            "source_height": src_h,
            "performer_count": 0,
            "crop": {"x": crop_x, "y": crop_y, "w": crop_w, "h": crop_h},
            "anchor_xy": [round(float(fallback_anchor_xy[0]), 4), round(float(fallback_anchor_xy[1]), 4)],
            "performers": [],
            "detector_source": "fallback_center",
        }

    # Bounding union of 1 or 2 performers in source pixels
    min_fx = min((p["cx"] - p["w"] * 0.65) * src_w for p in performers)
    max_fx = max((p["cx"] + p["w"] * 0.65) * src_w for p in performers)
    min_fy = min((p["cy"] - p["h"] * 0.70) * src_h for p in performers)
    max_fy = max((p["cy"] + p["h"] * 0.65) * src_h for p in performers)

    group_cx = (min_fx + max_fx) * 0.5
    group_cy = (min_fy + max_fy) * 0.5
    span_w = max_fx - min_fx

    # If 2 performers sit wider than the default 9:16 slice, widen crop gently?
    # Note: keep exact 9:16 aspect ratio so there is zero stretching or black borders.
    if span_w > crop_w * 0.88 and src_ar >= target_ar:
        # Center on midpoint between both performers while keeping edges within source frame
        desired_x = group_cx - crop_w * 0.5
    else:
        desired_x = group_cx - crop_w * 0.5

    # Vertical placement: leave headroom above heads & bias downward for acoustic guitar visibility
    target_head_top = crop_h * clamp(top_head_margin_ratio, 0.08, 0.30)
    desired_y = (min_fy - target_head_top) if (crop_h < src_h) else 0.0

    crop_x = _even_int(clamp(desired_x, 0.0, float(max(0, src_w - crop_w))), minimum=0)
    crop_y = _even_int(clamp(desired_y, 0.0, float(max(0, src_h - crop_h))), minimum=0)

    # Normalized anchor inside the cropped 9:16 pane for gentle cinematic push-in zoom
    # Bias slightly downward below faces so torso & acoustic guitar stay centered during 1.09x push-in
    avg_face_h = sum(p["h"] * src_h for p in performers) / len(performers)
    anchor_px_x = group_cx - crop_x
    anchor_px_y = group_cy - crop_y + max(crop_h * guitar_headroom_bias_y * 0.55, avg_face_h * 0.45)

    anchor_x = clamp(anchor_px_x / max(1.0, float(crop_w)), 0.25, 0.75)
    anchor_y = clamp(anchor_px_y / max(1.0, float(crop_h)), 0.28, 0.65)

    return {
        "source_width": src_w,
        "source_height": src_h,
        "performer_count": len(performers),
        "crop": {"x": crop_x, "y": crop_y, "w": crop_w, "h": crop_h},
        "anchor_xy": [round(anchor_x, 4), round(anchor_y, 4)],
        "performers": [
            {
                "cx": round(p["cx"], 4),
                "cy": round(p["cy"], 4),
                "w": round(p["w"], 4),
                "h": round(p["h"], 4),
                "score": round(p["score"], 3),
            }
            for p in performers
        ],
        "detector_source": "yunet_1_2_performers",
    }


def detect_framing_from_frames(
    frame_paths: list[Path],
    src_w: int,
    src_h: int,
    framing_cfg: dict[str, Any] | None = None,
    resolve_cfg: dict[str, Any] | None = None,
    model_path: Path | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Detect 1 or 2 performers from sampled frame images using OpenCV YuNet."""
    fcfg = framing_cfg or {}
    rcfg = resolve_cfg or {}
    out_w = int(rcfg.get("width", 1080))
    out_h = int(rcfg.get("height", 1920))
    raw_fb = fcfg.get("fallback_anchor_xy") or [0.50, 0.44]
    fb_anchor = (float(raw_fb[0]), float(raw_fb[1]))
    bias_y = float(fcfg.get("guitar_headroom_bias_y", 0.16))
    top_margin = float(fcfg.get("top_head_margin_ratio", 0.16))

    if not bool(fcfg.get("enabled", True)):
        res = compute_balanced_vertical_crop([], src_w, src_h, out_w, out_h, bias_y, top_margin, fb_anchor)
        res["detector_source"] = "disabled_center"
        return res

    valid_paths = [Path(p) for p in frame_paths if Path(p).exists()]
    if not valid_paths or model_path is None or not Path(model_path).exists():
        if logger:
            logger.info("YuNet model or frames unavailable (%s); using balanced center framing.", model_path)
        res = compute_balanced_vertical_crop([], src_w, src_h, out_w, out_h, bias_y, top_margin, fb_anchor)
        res["detector_source"] = "fallback_missing_model_or_frames"
        return res

    try:
        import cv2  # type: ignore
        import numpy as np  # type: ignore
    except ImportError:
        res = compute_balanced_vertical_crop([], src_w, src_h, out_w, out_h, bias_y, top_margin, fb_anchor)
        res["detector_source"] = "fallback_no_cv2"
        return res

    loaded_frames: list[Any] = []
    for fp in valid_paths:
        # cv2.imread fails on Windows paths containing Thai/Unicode characters; use np.fromfile + imdecode
        try:
            raw_bytes = np.fromfile(str(fp), dtype=np.uint8)
            img = cv2.imdecode(raw_bytes, cv2.IMREAD_COLOR) if raw_bytes.size > 0 else None
        except Exception:
            img = None
        if img is not None and img.size > 0:
            loaded_frames.append(img)
    if not loaded_frames:
        res = compute_balanced_vertical_crop([], src_w, src_h, out_w, out_h, bias_y, top_margin, fb_anchor)
        res["detector_source"] = "fallback_unreadable_frames"
        return res

    min_score = float(fcfg.get("min_face_score", 0.55))
    radius = float(fcfg.get("face_cluster_radius", 0.10))
    max_perf = int(fcfg.get("max_performers", 2))

    h, w = loaded_frames[0].shape[:2]
    det = cv2.FaceDetectorYN.create(str(model_path), "", (w, h), min_score, 0.3, 500)
    detections: list[dict[str, float]] = []
    for f_idx, im in enumerate(loaded_frames):
        ih, iw = im.shape[:2]
        if (iw, ih) != (w, h):
            im = cv2.resize(im, (w, h))
        det.setInputSize((w, h))
        _, raw = det.detect(im)
        if raw is None:
            continue
        for row in raw:
            fx, fy, fw_px, fh_px, score = float(row[0]), float(row[1]), float(row[2]), float(row[3]), float(row[14])
            # Filter tiny background artifacts while welcoming close-up and wide acoustic shots
            if fh_px / float(h) < 0.04 or fh_px / float(h) > 0.65:
                continue
            detections.append(
                {
                    "frame_idx": float(f_idx),
                    "cx": (fx + fw_px * 0.5) / float(w),
                    "cy": (fy + fh_px * 0.5) / float(h),
                    "w": fw_px / float(w),
                    "h": fh_px / float(h),
                    "score": score,
                }
            )

    performers = _cluster_performer_faces(
        detections=detections,
        total_frames=len(loaded_frames),
        radius=radius,
        max_performers=max_perf,
    )
    framing = compute_balanced_vertical_crop(
        performers=performers,
        src_w=src_w,
        src_h=src_h,
        out_w=out_w,
        out_h=out_h,
        guitar_headroom_bias_y=bias_y,
        top_head_margin_ratio=top_margin,
        fallback_anchor_xy=fb_anchor,
    )
    if logger:
        logger.info(
            "Subject framing: performers=%d crop=%s anchor=%s source=%s",
            framing["performer_count"],
            framing["crop"],
            framing["anchor_xy"],
            framing["detector_source"],
        )
    return framing


def detect_cover_framing(
    video_path: Path,
    media_info: dict[str, Any],
    trim_start: float,
    trim_end: float,
    config: dict[str, Any],
    sample_dir: Path,
    output_spec: dict[str, Any] | None = None,
    logger: logging.Logger | None = None,
) -> dict[str, Any]:
    """Sample frames inside [trim_start, trim_end] and compute optimal 1-2 performer framing (16:9 or 9:16)."""
    framing_cfg = config.get("framing") or {}
    resolve_cfg = output_spec or config.get("resolve_export") or {}
    resolved_paths = config.get("resolved_paths") or {}
    ffmpeg_bin = resolve_binary_path(str((config.get("paths") or {}).get("ffmpeg_bin", "ffmpeg")))
    src_w = int(media_info.get("width", 1920))
    src_h = int(media_info.get("height", 1080))
    yunet_model = resolved_paths.get("yunet_model")

    frame_paths: list[Path] = []
    if bool(framing_cfg.get("enabled", True)) and yunet_model and Path(yunet_model).exists() and video_path.exists():
        sample_dir.mkdir(parents=True, exist_ok=True)
        n_frames = max(2, int(framing_cfg.get("sample_frames", 6)))
        dur = max(0.5, trim_end - trim_start)
        for idx in range(n_frames):
            pct = (idx + 0.5) / float(n_frames)
            ts = clamp(trim_start + dur * pct, trim_start, max(trim_start, trim_end - 0.05))
            out_jpg = sample_dir / f"frame_{idx:02d}.jpg"
            cmd = [
                ffmpeg_bin,
                "-y",
                "-ss",
                f"{ts:.3f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-vf",
                "scale=960:-2",
                "-q:v",
                "3",
                str(out_jpg),
            ]
            try:
                run_command(cmd, logger=logger)
                if out_jpg.exists():
                    frame_paths.append(out_jpg)
            except Exception:
                pass

    return detect_framing_from_frames(
        frame_paths=frame_paths,
        src_w=src_w,
        src_h=src_h,
        framing_cfg=framing_cfg,
        resolve_cfg=resolve_cfg,
        model_path=Path(yunet_model) if yunet_model else None,
        logger=logger,
    )
