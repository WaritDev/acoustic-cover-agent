"""Unit and integration tests for the Acoustic & Vocal Cover Short-Form Video Pipeline."""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from cover_utils import load_config, resolve_output_dimensions, visual_char_len
from step1_onset_trim import (
    build_acoustic_mastering_filtergraph,
    build_acoustic_pre_loudnorm_chain,
    detect_musical_trim_bounds,
)
from step2_lyric_structurer import (
    deterministic_phrase_split,
    parse_raw_lyrics_with_tags,
    structure_lyrics,
    verify_spelling_preserved,
)
from step3_forced_aligner import _align_lines_to_whisper_words, align_lyrics_proportional
from step4_subject_framing import _cluster_performer_faces, compute_balanced_vertical_crop
from step5_resolve_exporter import (
    color_to_ass_bgr,
    generate_ass_content,
    generate_fcpxml,
    generate_srt_content,
    resolve_acoustic_style,
)
from step6_cover_renderer import (
    build_cinematic_zoom_expr,
    build_cover_filtergraph,
    build_earth_tone_grade_filter,
    build_render_command,
    resolve_cinematic_motion_config,
)
from telegram_bot import parse_telegram_cover_message

CONFIG_PATH = Path(__file__).resolve().parent.parent / "config.yaml"


@pytest.fixture()
def cfg() -> dict:
    return load_config(CONFIG_PATH)


def test_config_loads_ai_waritdev_ollama_and_defaults(cfg: dict) -> None:
    assert cfg["ollama"]["base_url"] == "https://ai.waritdev.com/v1"
    assert cfg["ollama"]["model"] == "gemma4:12b"
    assert cfg["creator"]["handle"] == "@koforwarit"
    assert cfg["audio"]["onset_trim"]["lead_in_seconds"] == pytest.approx(0.60)
    assert cfg["audio"]["onset_trim"]["fade_out_seconds"] == pytest.approx(1.20)
    assert cfg["audio"]["mastering"]["loudnorm"]["target_i"] == pytest.approx(-14.0)
    assert cfg["audio"]["mastering"]["loudnorm"]["target_tp"] == pytest.approx(-1.0)
    assert cfg["render"]["subtitle_style"]["font_name"] in {"Prompt Medium", "Prompt SemiBold", "Prompt", "Anuphan"}
    assert cfg["render"]["subtitle_style"]["main_color"] == "#FAF6F0"
    assert cfg["render"]["subtitle_style"]["karaoke_enabled"] is True
    assert cfg["render"]["subtitle_style"]["font_size"] >= 64
    assert cfg["render"]["subtitle_style"]["font_size_landscape"] >= 60
    assert cfg["render"]["subtitle_style"]["outline_color"] == "#241E1A"


def test_acoustic_mastering_chain_has_no_noise_gate_and_exact_params(cfg: dict) -> None:
    master_cfg = cfg["audio"]["mastering"]
    pre = build_acoustic_pre_loudnorm_chain(master_cfg)
    for forbidden in ("agate", "afftdn", "anlmdn", "speechnorm"):
        assert forbidden not in pre.lower()
    assert "highpass=f=80.0" in pre
    assert "equalizer=f=180.0:t=q:w=1.10:g=1.50" in pre
    assert "equalizer=f=380.0:t=q:w=1.40:g=-1.50" in pre
    assert "equalizer=f=3500.0:t=q:w=1.20:g=1.80" in pre
    assert "equalizer=f=10000.0:t=q:w=0.80:g=1.80" in pre
    assert "ratio=2.80" in pre
    assert "attack=20.0" in pre
    assert "release=150.0" in pre
    assert "aecho=" in pre
    assert "volume=0.100" in pre

    full = build_acoustic_mastering_filtergraph(
        in_label="[0:a:0]",
        out_label="[aout]",
        trim_start=1.5,
        trim_end=10.5,
        mastering_cfg=master_cfg,
        fade_in_seconds=0.15,
        fade_out_seconds=1.2,
    )
    assert "loudnorm=I=-14.0:TP=-1.0:LRA=11.0" in full
    assert "afade=t=out:st=7.800:d=1.200" in full


def test_musical_onset_trim_retains_lead_in_and_guitar_tail() -> None:
    sr = 16000
    dur = 10.0
    t = np.linspace(0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(42)
    # Soft ambient room noise floor
    audio = rng.normal(0.0, 0.002, size=t.shape).astype(np.float32)
    # First strum at t=2.5s with warm exponential guitar decay lasting past t=7.0s
    mask = t >= 2.5
    dt_s = t[mask] - 2.5
    guitar = (
        0.35 * np.sin(2 * math.pi * 196.0 * dt_s)
        + 0.18 * np.sin(2 * math.pi * 293.66 * dt_s)
        + 0.10 * np.sin(2 * math.pi * 392.0 * dt_s)
    ) * np.exp(-dt_s / 1.8)
    audio[mask] += guitar.astype(np.float32)

    bounds = detect_musical_trim_bounds(audio, sr, dur)
    assert bounds["first_onset"] == pytest.approx(2.5, abs=0.12)
    # 0.6s natural lead-in retained -> trim_start ~ 1.9s
    assert bounds["trim_start"] == pytest.approx(1.9, abs=0.15)
    assert bounds["lead_in_applied"] == pytest.approx(0.6, abs=0.12)
    assert bounds["trim_end"] > 6.5


def test_chord_sheet_stripping_keeps_exact_lyrics() -> None:
    raw = (
        "Pre-Hook\n"
        "          |  Am7                    Bm7           |\n"
        "อยากให้เราสนิทกัน เหมือนจรัญสนิทวงศ์\n"
        "Hook\n"
        "                 | G        D          | Em7     Cmaj7 |\n"
        "[duet] Oh baby       Oh no       Don't make me cry      ขวัญใจอ้ายบักสิเด๋อ\n"
    )
    parsed = parse_raw_lyrics_with_tags(raw)
    assert len(parsed) == 2
    assert parsed[0] == {"tag": "solo", "text": "อยากให้เราสนิทกัน เหมือนจรัญสนิทวงศ์"}
    assert parsed[1] == {"tag": "duet", "text": "Oh baby Oh no Don't make me cry ขวัญใจอ้ายบักสิเด๋อ"}


def test_lyric_parsing_and_spelling_guard(cfg: dict) -> None:
    raw = "[solo] แสงจันทร์กระจ่างส่องทาง\n[duet] ใจเราคิดถึงกันทุกคืน\nStill thinking of you tonight"
    parsed = parse_raw_lyrics_with_tags(raw)
    assert [p["tag"] for p in parsed] == ["solo", "duet", "duet"]

    assert verify_spelling_preserved(parsed, parsed)
    mutated = [dict(parsed[0], text="แสงจันกระจ่างส่องทาง"), parsed[1], parsed[2]]
    assert not verify_spelling_preserved(parsed, mutated)

    # Mock LLM that returns exact spelling -> accepted
    good_resp = json.dumps(
        {
            "display_title": "แสงจันทร์",
            "artist": "Acoustic Demo",
            "caption": "แสงจันทร์\ncover by @vequalir #acoustic",
            "lines": [
                {"tag": "solo", "text": "แสงจันทร์กระจ่าง"},
                {"tag": "solo", "text": "ส่องทาง"},
                {"tag": "duet", "text": "ใจเราคิดถึงกันทุกคืน"},
                {"tag": "duet", "text": "Still thinking of you tonight"},
            ],
        },
        ensure_ascii=False,
    )
    with patch("step2_lyric_structurer._invoke_provider", return_value=good_resp):
        res = structure_lyrics(raw, title="แสงจันทร์", artist="Acoustic Demo", config=cfg)
    assert res["provider_used"] == "ollama"
    assert res["spelling_verified"] is True
    assert len(res["lines"]) == 4

    # Mock LLM that alters spelling -> rejected and replaced by exact deterministic phrases
    bad_resp = json.dumps(
        {
            "display_title": "แสงจันทร์",
            "artist": "Acoustic Demo",
            "caption": "minimalist",
            "lines": [{"tag": "solo", "text": "แสงจันทร์ส่องผิดคำ"}],
        },
        ensure_ascii=False,
    )
    with patch("step2_lyric_structurer._invoke_provider", return_value=bad_resp):
        res_bad = structure_lyrics(raw, title="แสงจันทร์", config=cfg)
    assert "deterministic_lyrics" in res_bad["provider_used"]
    assert verify_spelling_preserved(parsed, res_bad["lines"])
    assert "@koforwarit" in res_bad["caption"]


def test_deterministic_split_respects_thai_marks_and_max_chars() -> None:
    lines = [{"tag": "solo", "text": "คืนนี้มีดวงดาวนับพันส่องสว่างอยู่ในใจเราเสมอ"}]
    chunks = deterministic_phrase_split(lines, max_chars=24.0)
    assert len(chunks) >= 2
    assert verify_spelling_preserved(lines, chunks)
    for ch in chunks:
        assert visual_char_len(ch["text"]) <= 24.5


def test_forced_alignment_zero_hallucination_and_anticipation() -> None:
    gt_lines = [
        {"tag": "solo", "text": "คืนนี้จันทร์สว่าง"},
        {"tag": "duet", "text": "คิดถึงเธอเสมอ"},
    ]
    # Deliberately inject hallucinated filler word in simulated Whisper output
    whisper_words = [
        {"start": 0.80, "end": 1.30, "word": "ฮึม"},
        {"start": 1.50, "end": 2.40, "word": "คืนนี้จันทร์สว่าง"},
        {"start": 3.00, "end": 4.20, "word": "คิดถึงเธอเสมอ"},
        {"start": 4.60, "end": 5.00, "word": "ขอบคุณครับ"},
    ]
    cues = _align_lines_to_whisper_words(gt_lines, whisper_words, duration=6.0, anticipation_ms=-40.0)
    assert len(cues) == 2
    assert cues[0]["text"] == "คืนนี้จันทร์สว่าง"
    assert cues[1]["text"] == "คิดถึงเธอเสมอ"
    assert cues[0]["tag"] == "solo"
    assert cues[1]["tag"] == "duet"
    # -40ms visual anticipation offset applied
    assert cues[0]["start"] == pytest.approx(1.46, abs=0.02)
    assert cues[1]["start"] == pytest.approx(2.96, abs=0.02)
    # Word-level karaoke timestamps attached inside each cue
    assert cues[0]["words"]
    assert cues[0]["words"][0]["start"] == pytest.approx(cues[0]["start"], abs=0.01)
    assert cues[0]["words"][-1]["end"] == pytest.approx(cues[0]["end"], abs=0.01)

    prop = align_lyrics_proportional(gt_lines, 1.0, 5.0, anticipation_ms=-40.0)
    assert len(prop) == 2
    assert prop[0]["start"] == pytest.approx(0.96, abs=0.01)


def test_yunet_1_and_2_performer_framing() -> None:
    # Two performers standing slightly off-center (x=0.38 and x=0.58)
    dets = [
        {"frame_idx": float(i), "cx": 0.38, "cy": 0.34, "w": 0.08, "h": 0.16, "score": 0.92}
        for i in range(5)
    ] + [
        {"frame_idx": float(i), "cx": 0.58, "cy": 0.35, "w": 0.08, "h": 0.16, "score": 0.89}
        for i in range(5)
    ]
    clusters = _cluster_performer_faces(dets, total_frames=5, max_performers=2)
    assert len(clusters) == 2
    framing = compute_balanced_vertical_crop(clusters, src_w=1920, src_h=1080, out_w=1080, out_h=1920)
    crop = framing["crop"]
    assert crop["h"] == 1080
    assert crop["w"] == 608  # Exact even 9:16 width for 1080 height
    assert 0 <= crop["x"] <= 1920 - crop["w"]
    # Anchor sits between both faces horizontally and biased slightly downward for guitar
    assert 0.30 <= framing["anchor_xy"][0] <= 0.70
    assert framing["anchor_xy"][1] > 0.36


def test_earth_tone_presets_and_optional_lut(cfg: dict, tmp_path: Path) -> None:
    for preset in ("soft_warm", "cozy_wood", "golden_hour"):
        g = build_earth_tone_grade_filter(preset, cfg["grading"])
        assert "curves=" in g
        assert "colorbalance=" in g
        assert "eq=" in g
    assert build_earth_tone_grade_filter("none", cfg["grading"]) == ""

    fake_lut = tmp_path / "warm.cube"
    fake_lut.write_text("LUT_3D_SIZE 2\n", encoding="utf-8")
    g_lut = build_earth_tone_grade_filter("soft_warm", cfg["grading"], lut_path_override=fake_lut)
    assert "lut3d=file=" in g_lut


def test_cinematic_push_in_expression_and_render_command(cfg: dict, tmp_path: Path) -> None:
    mcfg = resolve_cinematic_motion_config(cfg["render"])
    assert mcfg["push_in_start"] == pytest.approx(1.00)
    assert mcfg["push_in_peak"] == pytest.approx(1.09)
    assert mcfg["push_in_duration"] == pytest.approx(3.00)
    assert mcfg["drift_end_zoom"] == pytest.approx(1.05)

    expr = build_cinematic_zoom_expr(mcfg, total_duration=12.0, time_var="it")
    assert "1.0900" in expr
    assert "clip(it/3.000,0,1)" in expr

    trim_info = {"trim_start": 1.0, "trim_end": 11.0, "fade_in_seconds": 0.15, "fade_out_seconds": 1.2}
    framing = {"source_width": 1920, "source_height": 1080, "crop": {"x": 656, "y": 0, "w": 608, "h": 1080}, "anchor_xy": [0.5, 0.45]}
    fg = build_cover_filtergraph(trim_info, framing, "golden_hour", cfg, ass_filename="cover_burn.ass", fonts_dir="../../fonts")
    assert "zoompan=" in fg
    assert "scale=w=2160:h=3840" in fg  # 2x supersampled!
    assert "curves=" in fg
    assert "fade=t=out:st=8.800:d=1.200" in fg
    assert "ass=cover_burn.ass:fontsdir=../../fonts" in fg

    cmd = build_render_command("ffmpeg", tmp_path / "in.mp4", "render_filter.txt", tmp_path / "out.mp4", cfg["render"], filter_text=fg)
    assert "h264_nvenc" in cmd


def test_ass_minimalist_style_thai_safe_and_fcpxml(cfg: dict, tmp_path: Path) -> None:
    subtitles = [
        {
            "index": 1,
            "start": 0.5,
            "end": 2.8,
            "tag": "solo",
            "text": "แสงจันทร์คืนนี้งดงาม",
            "words": [
                {"text": "แสงจันทร์", "join_before": "", "start": 0.5, "end": 1.4},
                {"text": "คืนนี้", "join_before": "", "start": 1.4, "end": 2.1},
                {"text": "งดงาม", "join_before": "", "start": 2.1, "end": 2.8},
            ],
        },
        {
            "index": 2,
            "start": 2.9,
            "end": 5.2,
            "tag": "duet",
            "text": "มีเธออยู่ข้างกายก็พอ",
            "words": [
                {"text": "มีเธอ", "join_before": "", "start": 2.9, "end": 3.8},
                {"text": "อยู่ข้างกาย", "join_before": "", "start": 3.8, "end": 4.7},
                {"text": "ก็พอ", "join_before": "", "start": 4.7, "end": 5.2},
            ],
        },
    ]
    style = resolve_acoustic_style(cfg["render"], cfg["resolve_export"])
    assert style["margin_v"] == int(round(1920 * (1.0 - 0.72)))

    ass = generate_ass_content(
        subtitles=subtitles,
        render_cfg=cfg["render"],
        resolve_cfg=cfg["resolve_export"],
        display_title="แสงจันทร์",
        artist="Acoustic",
        total_duration=6.0,
        include_overlays=True,
        handle="@koforwarit",
    )
    assert color_to_ass_bgr("#FAF6F0", "00") in ass
    assert color_to_ass_bgr("#F3C46D", "00") in ass
    assert color_to_ass_bgr("#241E1A", "00") in ass
    assert r"\fad(140,320)" in ass
    assert r"\kf" in ass
    assert "0:00:05.58" in ass  # 5.20s sung end + 0.38s smooth tail hold!
    assert "@koforwarit" in ass
    assert "แสงจันทร์" in ass
    assert "อยู่ข้างกาย" in ass
    assert ",3.4,2.2,2," in ass  # Outline=3.4, Shadow=2.2, Alignment=2
    assert r"\fscx" not in ass  # No gaming pop/shake tags
    # Every style MUST use Spacing=0.0 so libass HarfBuzz never collapses Thai tone marks onto vowels
    for style_line in (ln for ln in ass.splitlines() if ln.startswith("Style: ")):
        fields = style_line.split(",")
        assert float(fields[13]) == 0.0, f"Non-zero Spacing breaks Thai marks in {style_line}"

    srt = generate_srt_content(subtitles)
    assert "00:00:00,500 --> 00:00:02,800" in srt

    media_info = {
        "video_path": str(tmp_path / "cover.mp4"),
        "filename": "cover.mp4",
        "width": 1920,
        "height": 1080,
        "fps": 60.0,
        "duration": 10.0,
        "has_audio": True,
        "audio_streams": [{"sample_rate": 48000, "channels": 2}],
    }
    trim_info = {"trim_start": 1.2, "trim_end": 7.2, "first_onset": 1.8, "trimmed_duration": 6.0}
    framing = {"crop": {"x": 656, "y": 0, "w": 608, "h": 1080}}
    fcpxml = generate_fcpxml("test_cover", media_info, trim_info, framing, cfg["resolve_export"], display_title="แสงจันทร์", grade_preset="soft_warm", subtitles=subtitles)
    root = ET.fromstring(fcpxml.split("<!DOCTYPE fcpxml>\n", 1)[1])
    assert root.tag == "fcpxml"
    assert root.attrib["version"] == "1.9"


def test_telegram_message_parser() -> None:
    msg = (
        "Title: แสงจันทร์\n"
        "Artist: มาลีฮวนน่า\n"
        "Grade: cozy_wood\n"
        "Aspect: 16:9\n"
        "---\n"
        "[solo] คืนนี้จันทร์สว่าง\n"
        "[duet] ใจเราคิดถึงกัน"
    )
    parsed = parse_telegram_cover_message(msg)
    assert parsed["title"] == "แสงจันทร์"
    assert parsed["artist"] == "มาลีฮวนน่า"
    assert parsed["grade"] == "cozy_wood"
    assert parsed["aspect"] == "16:9"
    assert "[solo] คืนนี้จันทร์สว่าง" in parsed["lyrics"]
    assert "[duet] ใจเราคิดถึงกัน" in parsed["lyrics"]


def test_drive_uploader_creates_subfolder_and_uploads(tmp_path: Path) -> None:
    from types import SimpleNamespace
    from drive_uploader import find_ready_drive_pairs, upload_cover_outputs

    mp4 = tmp_path / "song.mp4"
    fcpxml = tmp_path / "song.fcpxml"
    srt = tmp_path / "song.srt"
    ass = tmp_path / "song.ass"
    for p in (mp4, fcpxml, srt, ass):
        p.write_text("x", encoding="utf-8")

    calls: list[list[str]] = []

    def fake_run(cmd: list[str], logger=None):
        calls.append(cmd)
        if "ls" in cmd:
            return SimpleNamespace(stdout="[]")
        if "mkdir" in cmd:
            return SimpleNamespace(stdout='{"id": "sub_123"}')
        return SimpleNamespace(stdout='{"id": "file_ok"}')

    # Default MP4-only mode uploads ONLY .mp4 (never .fcpxml, .srt, .ass)
    with (
        patch("drive_uploader.shutil.which", return_value="gdrive"),
        patch("drive_uploader.run_command", side_effect=fake_run),
    ):
        report = upload_cover_outputs(
            {
                "mp4_path": str(mp4),
                "fcpxml_path": str(fcpxml),
                "srt_path": str(srt),
                "ass_path": str(ass),
            },
            drive_cfg={"folder_id": "parent_999", "output_subfolder": "Rendered", "upload_only_mp4": True},
        )
    assert report["uploaded"] is True
    assert report["only_mp4"] is True
    assert report["folder_id"] == "sub_123"
    assert len(report["files"]) == 1
    assert report["files"][0]["name"] == "song.mp4"
    assert any("mkdir" in c for c in calls)
    assert sum(1 for c in calls if "upload" in c) == 1

    # Ready pair detection: skips already-rendered (exact & timestamped) and videos missing .txt
    source_items = [
        {"id": "v1", "name": "เด๋อ.mov", "mimeType": "video/quicktime"},
        {"id": "t1", "name": "เด๋อ.txt", "mimeType": "text/plain"},
        {"id": "v2", "name": "มารักทำไมตอนนี้.mov", "mimeType": "video/quicktime"},
        {"id": "t2", "name": "มารักทำไมตอนนี้.txt", "mimeType": "text/plain"},
        {"id": "v3", "name": "รักใครไม่ไหว.mov", "mimeType": "video/quicktime"},
        {"id": "f1", "name": "Rendered", "mimeType": "application/vnd.google-apps.folder"},
    ]
    rendered_items = [
        {"id": "r1", "name": "2026-12-19_เด๋อ_smooth.mp4", "mimeType": "video/mp4"},
    ]
    state = find_ready_drive_pairs(source_items, rendered_items)
    assert [x["stem"] for x in state["ready"]] == ["มารักทำไมตอนนี้"]
    assert [x["stem"] for x in state["skipped_rendered"]] == ["เด๋อ"]
    assert [x["stem"] for x in state["waiting_lyrics"]] == ["รักใครไม่ไหว"]


def test_local_drive_sync_watcher_dry_run_and_stability(cfg: dict, tmp_path: Path) -> None:
    import os
    import time
    from drive_watcher import process_local_once

    sync_dir = tmp_path / "GDriveCover"
    rendered_dir = sync_dir / "Rendered"
    sync_dir.mkdir()
    rendered_dir.mkdir()

    # Already rendered song -> skipped
    (sync_dir / "เด๋อ.mov").write_bytes(b"video")
    (sync_dir / "เด๋อ.txt").write_text("เนื้อเพลง", encoding="utf-8")
    (rendered_dir / "2026-12-19_เด๋อ_smooth.mp4").write_bytes(b"mp4")

    # Ready stable pair -> detected as ready
    old_t = time.time() - 60.0
    v2 = sync_dir / "สายลม.mov"
    t2 = sync_dir / "สายลม.txt"
    v2.write_bytes(b"video2")
    t2.write_text("Title: สายลม\n---\nเนื้อเพลงสายลม", encoding="utf-8")
    os.utime(v2, (old_t, old_t))
    os.utime(t2, (old_t, old_t))

    # Newly modified pair -> held back as still_syncing
    (sync_dir / "เพลงใหม่.mov").write_bytes(b"video3")
    (sync_dir / "เพลงใหม่.txt").write_text("เนื้อเพลงใหม่", encoding="utf-8")

    # Missing txt -> waiting_lyrics
    (sync_dir / "รอเนื้อ.mov").write_bytes(b"video4")

    res = process_local_once(sync_dir, CONFIG_PATH, cfg, dry_run=True)
    assert res["mode"] == "local_sync"
    assert res["ready"] == ["สายลม"]
    assert res["still_syncing"] == ["เพลงใหม่"]
    assert res["skipped_rendered"] == ["เด๋อ"]
    assert res["waiting_lyrics"] == ["รอเนื้อ"]


def test_auto_16_9_preserves_full_frame_and_landscape_layout(cfg: dict, tmp_path: Path) -> None:
    src_16x9 = {"width": 1920, "height": 1080}
    spec_16 = resolve_output_dimensions(src_16x9, cfg["resolve_export"])
    assert spec_16["aspect"] == "16:9"
    assert (spec_16["width"], spec_16["height"]) == (1920, 1080)
    assert spec_16["is_landscape"] is True

    # Vertical 9:16 source stays 1080x1920
    spec_9 = resolve_output_dimensions({"width": 1080, "height": 1920}, cfg["resolve_export"])
    assert spec_9["aspect"] == "9:16"
    assert (spec_9["width"], spec_9["height"]) == (1080, 1920)

    # Full-frame 16:9 framing loses zero pixels while centering push-in anchor on performers
    duet = [
        {"cx": 0.35, "cy": 0.35, "w": 0.08, "h": 0.16, "score": 0.92},
        {"cx": 0.65, "cy": 0.35, "w": 0.08, "h": 0.16, "score": 0.90},
    ]
    framing = compute_balanced_vertical_crop(duet, src_w=1920, src_h=1080, out_w=1920, out_h=1080)
    assert framing["crop"] == {"x": 0, "y": 0, "w": 1920, "h": 1080}
    assert framing["anchor_xy"][0] == pytest.approx(0.50, abs=0.05)

    # Landscape ASS uses 1920x1080 PlayRes & bigger lower bottom safe zone clear of guitar
    l_style = resolve_acoustic_style(cfg["render"], spec_16)
    assert l_style["font_size"] == 62
    assert l_style["margin_v"] == int(round(1080 * (1.0 - 0.90)))
    ass = generate_ass_content(
        [{"index": 1, "start": 0.5, "end": 3.0, "tag": "solo", "text": "แสงจันทร์คืนนี้งดงาม"}],
        render_cfg=cfg["render"],
        resolve_cfg=spec_16,
        display_title="แสงจันทร์",
        total_duration=8.0,
    )
    assert "PlayResX: 1920" in ass
    assert "PlayResY: 1080" in ass

    # 2x supersampled zoompan scales to 3840x2160 -> 1920x1080
    trim_info = {"trim_start": 1.0, "trim_end": 9.0, "fade_in_seconds": 0.15, "fade_out_seconds": 1.2}
    fg = build_cover_filtergraph(trim_info, framing, "soft_warm", cfg, output_spec=spec_16)
    assert "scale=w=3840:h=2160" in fg
    assert "s=1920x1080" in fg

    # FCPXML sequence format matches 1920x1080p60
    media_info = {
        "video_path": str(tmp_path / "cover16.mp4"),
        "filename": "cover16.mp4",
        "width": 1920,
        "height": 1080,
        "fps": 60.0,
        "duration": 10.0,
        "has_audio": True,
        "audio_streams": [{"sample_rate": 48000, "channels": 2}],
    }
    fcpxml = generate_fcpxml("test16", media_info, trim_info, framing, spec_16)
    assert "FFVideoFormat1920x1080p60" in fcpxml
