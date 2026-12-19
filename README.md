# Acoustic & Vocal Cover Short-Form Video Pipeline (`9:16`, `1080x1920 @ 60fps`)

Standalone, **manually triggered** short-form video pipeline tailored for acoustic guitar & vocal covers (`@koforwarit`). Built by recycling and adapting the proven `h264_nvenc`, 2x-supersampled `zoompan`, Thai glyph-safe `libass`, `.fcpxml` DaVinci Resolve export, YuNet detection, and Telegram delivery patterns from `short-highlight-agent`.

---

## Key Features

- **Manual Triggers Only (No Auto-Scheduler):**
  - CLI runner (`run_cover.py`) accepting `--video`, `--lyrics`, `--title`, `--artist`, `--grade`, and optional `--lut`.
  - Telegram Bot listener (`telegram_bot.py`) triggered when you send a video + caption or reply with ground-truth lyrics.
- **LLM Lyric Structuring (`https://ai.waritdev.com/v1` / `gemma4:12b`):**
  - Formats ground-truth lyrics into singable phrases (max ~24 visible Thai/English chars per line).
  - Strict character-stream spelling guard guarantees the LLM **never alters, drops, or hallucinates** a single character.
  - Preserves `[solo]` / `[duet]` tags and generates a minimalist title + `@koforwarit` credit caption.
  - Built-in fallback chain: `Ollama (ai.waritdev.com)` → `Gemini` → `DeepSeek` → deterministic Thai word-boundary splitter.
- **Smart Musical Onset Trim & Studio Acoustic Mastering (Zero Noise Gates):**
  - RMS + spectral-flux envelope detects the first guitar strum or vocal onset, retaining `0.6s` natural lead-in breath/pick-up and adding a `1.2s` smooth audio/video fade-out.
  - **No `agate` / `afftdn` / `anlmdn`** anywhere in the chain — guitar sustain and soft vocal breaths remain untouched.
  - FFmpeg mastering: `highpass=f=80`, `180Hz +1.5dB` warmth, `380Hz -1.5dB` mud cut, `3.5kHz +1.8dB` presence, `10kHz +1.8dB` air, optical-style compression (`ratio=2.8`, `attack=20ms`, `release=150ms`), subtle parallel warm room/plate reverb (`~10%` wet via `aecho` or optional `afir` IR WAV), and 2-pass `loudnorm` targeting **`-14.0 LUFS` / `-1.0 dBTP`**.
- **Exact Forced Alignment & Minimalist Thai Subtitles:**
  - `whisperX` → `faster-whisper` monotonic anchor alignment → energy-envelope fallback (strictly zero hallucinated lyrics), with `-40ms` visual anticipation.
  - Exports DaVinci Resolve `.fcpxml` (1.9, 1080×1920 @ 60fps), `.srt`, clean `.ass`, and burned-in `cover_burn.ass`.
  - Font: `Anuphan` / `Prompt` (`Bold=0`, `Spacing=0`, NFC normalized for unclipped Thai diacritics).
  - Warm Ivory (`#FAF6F0`) main vocals, Soft Warm Gold (`#E6C280`) `[duet]`/harmony, Espresso outline (`#241E1A`, `2.8px`), smooth `\fad(140,120)` opacity fade, `~70%` Y safe zone, subtle title & `@koforwarit` watermark.
- **YuNet 1–2 Performer Framing, Earth-Tone Grading & Cinematic Push-In:**
  - Adapts YuNet ONNX face detection to center 1 or 2 performers while biasing downward for acoustic guitar framing.
  - Earth-Tone presets (`soft_warm`, `cozy_wood`, `golden_hour`, `none`) via `curves`, `colorbalance`, `eq`, plus optional `.cube` 3D LUT (`lut3d`).
  - Segmented 2x supersampled `zoompan` slow push-in (`1.00x → 1.09x` over `3.0s`, cubic/sine ease-out) followed by a gentle `1.09x → 1.05x` drift anchored on performers, zero black borders, rendered via `h264_nvenc`.

---

## Quick Start

### 1. Install Dependencies
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Optional: download YuNet model & Anuphan/Prompt TTF fonts
python scripts/fetch_assets.py
```

Copy `.env.example` to `.env` and fill in `TELEGRAM_BOT_TOKEN` (plus optional `GEMINI_API_KEY` / `DEEPSEEK_API_KEY` / `OLLAMA_API_KEY`).

### 2. Run via CLI
```powershell
python run_cover.py `
  --video "path\to\cover.mp4" `
  --lyrics "path\to\lyrics.txt" `
  --title "แสงจันทร์" `
  --artist "มาลีฮวนน่า" `
  --grade soft_warm
```

Optional flags:
- `--lyrics "[solo] บรรทัดแรก\n[duet] บรรทัดที่สอง"` (inline text)
- `--grade soft_warm | cozy_wood | golden_hour | none`
- `--lut "assets\luts\my_film.cube"`
- `--align-engine auto | whisperx | faster-whisper | energy_dp`
- `--skip-llm`, `--skip-render`, `--send-telegram`, `--dry-run`

### 3. Run via Manual Telegram Bot
```powershell
python telegram_bot.py --config config.yaml
```
Send a cover video with a caption (or reply to the uploaded video):
```text
Title: แสงจันทร์
Artist: มาลีฮวนน่า
Grade: golden_hour
---
[solo] แสงจันทร์กระจ่าง ส่องนำทางให้ใจ
[duet] รักเรายังคงอยู่ เหมือนวันวาน
```
The bot replies with the rendered 9:16 `.mp4`, DaVinci Resolve `.fcpxml`, `.srt`, `.ass`, and minimalist caption.

---

## Project Layout

```text
acoustic-cover-agent/
├── config.yaml                  # Unified config (Ollama, audio, alignment, grades, render, Telegram)
├── .env.example                 # Secret keys template
├── requirements.txt             # Python dependencies
├── cover_utils.py               # Config, WinGet FFmpeg discovery, ffprobe, URIs, logging
├── step1_onset_trim.py          # Musical onset detection & studio acoustic mastering chain
├── step2_lyric_structurer.py    # Ollama gemma4:12b (+ fallbacks) + spelling-preservation guard
├── step3_forced_aligner.py      # whisperX / faster-whisper / energy-DP exact forced alignment
├── step4_subject_framing.py     # YuNet 1-2 performer 9:16 framing with guitar headroom
├── step5_resolve_exporter.py    # DaVinci Resolve FCPXML 1.9 + SRT + minimalist Thai ASS
├── step6_cover_renderer.py      # Earth-Tone grade + 2x zoompan push-in + h264_nvenc render
├── run_cover.py                 # Manual CLI runner & orchestrator
├── telegram_bot.py              # Manual Telegram bot handler (long-polling)
├── prompts/
│   └── lyric_structurer_system.txt
├── scripts/
│   └── fetch_assets.py          # Downloads YuNet ONNX + Anuphan/Prompt TTF fonts
└── tests/
    └── test_pipeline.py         # pytest unit & integration tests
```

## Running Tests

```powershell
pytest -v
```
