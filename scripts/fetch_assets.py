"""Optional helper to download YuNet face-detection ONNX model & Anuphan/Prompt Thai TTF fonts."""

from __future__ import annotations

import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

ASSETS = {
    ROOT / "assets" / "models" / "face_detection_yunet_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
    ),
    ROOT / "fonts" / "Anuphan-Medium.ttf": (
        "https://github.com/google/fonts/raw/main/ofl/anuphan/Anuphan%5Bwght%5D.ttf"
    ),
    ROOT / "fonts" / "Prompt-Medium.ttf": (
        "https://github.com/google/fonts/raw/main/ofl/prompt/Prompt-Medium.ttf"
    ),
    ROOT / "fonts" / "Prompt-SemiBold.ttf": (
        "https://github.com/google/fonts/raw/main/ofl/prompt/Prompt-SemiBold.ttf"
    ),
}


def main() -> None:
    for dest, url in ASSETS.items():
        if dest.exists() and dest.stat().st_size > 10_000:
            print(f"[SKIP] {dest.relative_to(ROOT)} already exists.")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"[DOWNLOAD] {dest.relative_to(ROOT)} ...")
        try:
            urllib.request.urlretrieve(url, dest)
            print(f"[OK] {dest.stat().st_size // 1024} KB")
        except Exception as exc:
            print(f"[WARN] Failed to download {url}: {exc}")


if __name__ == "__main__":
    main()
