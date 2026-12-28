"""On-demand downloader for optional MediaPipe camera gesture assets (Apache-2.0).

Manual play (buttons, mouse, touch, keyboard 1/2/3) works completely WITHOUT running
this script. Run this script only if you want to enable optional webcam gesture
recognition in the local Python RPS Arena (`arena/server.py`).

Third-party attribution:
  - MediaPipe Tasks Vision (@mediapipe/tasks-vision, Apache-2.0 License)
  - MediaPipe Hand Landmarker float16 model (Google, Apache-2.0 License)
See THIRD_PARTY_NOTICES.md for full license details.
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MEDIAPIPE_VERSION = "0.10.14"
ASSETS = [
    (
        f"https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@{MEDIAPIPE_VERSION}/vision_bundle.mjs",
        ROOT / "arena/static/vendor/mediapipe/vision_bundle.mjs",
    ),
    (
        f"https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@{MEDIAPIPE_VERSION}/wasm/vision_wasm_internal.js",
        ROOT / "arena/static/vendor/mediapipe/wasm/vision_wasm_internal.js",
    ),
    (
        f"https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@{MEDIAPIPE_VERSION}/wasm/vision_wasm_internal.wasm",
        ROOT / "arena/static/vendor/mediapipe/wasm/vision_wasm_internal.wasm",
    ),
    (
        f"https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@{MEDIAPIPE_VERSION}/wasm/vision_wasm_nosimd_internal.js",
        ROOT / "arena/static/vendor/mediapipe/wasm/vision_wasm_nosimd_internal.js",
    ),
    (
        f"https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@{MEDIAPIPE_VERSION}/wasm/vision_wasm_nosimd_internal.wasm",
        ROOT / "arena/static/vendor/mediapipe/wasm/vision_wasm_nosimd_internal.wasm",
    ),
    (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        ROOT / "models/arena/hand_landmarker.task",
    ),
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch optional MediaPipe camera assets (Apache-2.0).")
    parser.add_argument("--force", action="store_true", help="Re-download existing files.")
    args = parser.parse_args()

    print(f"[Vision Assets] Fetching optional MediaPipe @{MEDIAPIPE_VERSION} assets (Apache-2.0)...")
    for url, dst in ASSETS:
        if dst.exists() and not args.force:
            print(f"  [SKIP] Already exists: {dst.relative_to(ROOT)}")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        print(f"  [GET]  {url} -> {dst.relative_to(ROOT)}")
        try:
            urllib.request.urlretrieve(url, str(dst))
        except Exception as exc:
            print(f"  [ERR]  Failed to download {url}: {exc}", file=sys.stderr)
            return 1
    print("[Vision Assets] All optional webcam gesture assets are ready.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
