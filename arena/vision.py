"""GPU-accelerated 21-landmark Rock-Paper-Scissors gesture recognizer.

Features:
- MediaPipe LiteRT HandLandmarker with automatic GPU delegate (~10ms/frame on discrete GPUs)
  and clean fallback to XNNPACK CPU if no GPU is available.
- VIDEO-mode temporal tracking for ultra-low latency + periodic 18% border-padding pass for hands clipped at edges/corners.
- Accepts raw binary JPEG bytes (zero Base64 overhead) or legacy data URLs.
- Rotation-invariant geometric finger extension classification.
"""

from __future__ import annotations

import base64
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import cv2  # optional: only needed if local Python server-side vision fallback is explicitly enabled
except ImportError:
    cv2 = None
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAND_MODEL_PATH = ROOT / "models" / "arena" / "hand_landmarker.task"

FINGER_CHAINS = {
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}


def _dist2d(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _cos_angle(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> float:
    v1x, v1y = b[0] - a[0], b[1] - a[1]
    v2x, v2y = c[0] - b[0], c[1] - b[1]
    n1 = math.hypot(v1x, v1y)
    n2 = math.hypot(v2x, v2y)
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    return (v1x * v2x + v1y * v2y) / (n1 * n2)


def classify_rps_from_landmarks(landmarks: List[Dict[str, float]]) -> Dict[str, Any]:
    """Classify Rock (0), Paper (1), Scissors (2), or None from 21 normalized hand landmarks."""
    if not landmarks or len(landmarks) < 21:
        return {"move": None, "label": "none", "confidence": 0.0, "fingers": {}}

    pts = [(float(p["x"]), float(p["y"])) for p in landmarks]
    wrist = pts[0]
    palm_scale = max(1e-4, _dist2d(wrist, pts[9]))

    extended: Dict[str, bool] = {}
    ext_scores: Dict[str, float] = {}

    for name, (mcp_i, pip_i, dip_i, tip_i) in FINGER_CHAINS.items():
        d_tip = _dist2d(pts[tip_i], wrist)
        d_dip = _dist2d(pts[dip_i], wrist)
        d_pip = max(1e-5, _dist2d(pts[pip_i], wrist))
        ratio = d_tip / d_pip
        straight = _cos_angle(pts[mcp_i], pts[pip_i], pts[tip_i])

        is_ext = (ratio > 1.12 and d_tip > d_dip * 0.97 and straight > 0.28) or (
            ratio > 1.26 and straight > 0.12
        )
        extended[name] = bool(is_ext)
        ext_scores[name] = round(float(ratio), 3)

    d_thumb_tip_p = _dist2d(pts[4], pts[17])
    d_thumb_mcp_p = max(1e-5, _dist2d(pts[2], pts[17]))
    d_thumb_index = _dist2d(pts[4], pts[5]) / palm_scale
    thumb_ext = (d_thumb_tip_p / d_thumb_mcp_p > 1.15) and (d_thumb_index > 0.40)
    extended["thumb"] = bool(thumb_ext)

    idx_e = extended["index"]
    mid_e = extended["middle"]
    rng_e = extended["ring"]
    pnk_e = extended["pinky"]
    main_count = int(idx_e) + int(mid_e) + int(rng_e) + int(pnk_e)

    move: Optional[int] = None
    label = "uncertain"
    conf = 0.0

    if main_count == 0:
        move = 0
        label = "rock"
        avg_r = float(np.mean(list(ext_scores.values())))
        conf = float(np.clip(1.05 - max(0.0, avg_r - 0.85) * 0.60, 0.75, 0.99))
    elif idx_e and mid_e and (not rng_e) and (not pnk_e):
        move = 2
        label = "scissors"
        v_spread = _dist2d(pts[8], pts[12]) / palm_scale
        conf = float(np.clip(0.85 + min(0.14, v_spread * 0.25), 0.80, 0.99))
    elif idx_e and mid_e and (not pnk_e) and (ext_scores["ring"] < min(ext_scores["index"], ext_scores["middle"]) - 0.22):
        move = 2
        label = "scissors"
        conf = 0.82
    elif main_count == 4 or (main_count == 3 and thumb_ext):
        move = 1
        label = "paper"
        conf = 0.96 if (main_count == 4 and thumb_ext) else (0.91 if main_count == 4 else 0.80)

    return {
        "move": move,
        "label": label,
        "confidence": round(conf, 3),
        "fingers": extended,
        "ratios": ext_scores,
    }


def _pick_primary_hand(hand_landmarks_list) -> List[Any]:
    if len(hand_landmarks_list) == 1:
        return hand_landmarks_list[0]
    best = hand_landmarks_list[0]
    best_area = -1.0
    for h_lms in hand_landmarks_list:
        xs = [lm.x for lm in h_lms]
        ys = [lm.y for lm in h_lms]
        area = (max(xs) - min(xs)) * (max(ys) - min(ys))
        if area > best_area:
            best_area = area
            best = h_lms
    return best


class ServerHandDetector:
    """Optional GPU-accelerated LiteRT MediaPipe HandLandmarker with CPU fallback."""

    def __init__(self, model_path: Path = HAND_MODEL_PATH):
        self.model_path = model_path
        self._vid_lm = None
        self._img_lm = None
        self._mp = None
        self.using_gpu: bool = False
        self.device_name: str = "CPU"
        self._last_ts_ms: int = 0
        self._empty_counter: int = 0

    def ensure_loaded(self) -> None:
        if self._vid_lm is not None:
            return
        if not self.model_path.exists():
            raise FileNotFoundError(f"Hand landmarker model not found at {self.model_path}")
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        self._mp = mp
        gpu_label = "GPU"
        try:
            import torch
            if torch.cuda.is_available():
                gpu_label = torch.cuda.get_device_name(0)
        except Exception:
            pass

        # Try GPU delegate first with automatic CPU fallback
        try:
            vid_opts = mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(
                    model_asset_path=str(self.model_path),
                    delegate=mp_python.BaseOptions.Delegate.GPU,
                ),
                running_mode=mp_vision.RunningMode.VIDEO,
                num_hands=1,
                min_hand_detection_confidence=0.25,
                min_hand_presence_confidence=0.25,
                min_tracking_confidence=0.25,
            )
            img_opts = mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(
                    model_asset_path=str(self.model_path),
                    delegate=mp_python.BaseOptions.Delegate.GPU,
                ),
                running_mode=mp_vision.RunningMode.IMAGE,
                num_hands=1,
                min_hand_detection_confidence=0.25,
                min_hand_presence_confidence=0.25,
                min_tracking_confidence=0.25,
            )
            self._vid_lm = mp_vision.HandLandmarker.create_from_options(vid_opts)
            self._img_lm = mp_vision.HandLandmarker.create_from_options(img_opts)
            self.using_gpu = True
            self.device_name = gpu_label
            # Warmup 1 dummy frame so shaders compile before the user turns on the camera
            dummy = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.zeros((192, 256, 3), dtype=np.uint8))
            self._last_ts_ms = 1
            self._vid_lm.detect_for_video(dummy, self._last_ts_ms)
            self._img_lm.detect(dummy)
            return
        except Exception as exc:
            print(f"[Vision] GPU delegate unavailable ({exc}), falling back to XNNPACK CPU.")

        vid_opts = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.25,
            min_hand_presence_confidence=0.25,
            min_tracking_confidence=0.25,
        )
        img_opts = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.25,
            min_hand_presence_confidence=0.25,
            min_tracking_confidence=0.25,
        )
        self._vid_lm = mp_vision.HandLandmarker.create_from_options(vid_opts)
        self._img_lm = mp_vision.HandLandmarker.create_from_options(img_opts)
        self.using_gpu = False
        self.device_name = "CPU XNNPACK"

    def _detect_rgb(self, rgb: np.ndarray) -> Optional[List[Dict[str, float]]]:
        now_ms = int(time.perf_counter() * 1000)
        ts = max(self._last_ts_ms + 1, now_ms)
        self._last_ts_ms = ts

        mp_img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        res = self._vid_lm.detect_for_video(mp_img, ts)
        if res.hand_landmarks:
            self._empty_counter = 0
            chosen = _pick_primary_hand(res.hand_landmarks)
            return [
                {"x": round(float(lm.x), 4), "y": round(float(lm.y), 4), "z": round(float(lm.z), 4)}
                for lm in chosen
            ]

        # Only run 18% border-padding edge fallback every 3rd empty frame to keep empty-frame latency tiny!
        self._empty_counter += 1
        if self._empty_counter % 3 != 1:
            return None

        h, w = rgb.shape[:2]
        py, px = int(h * 0.18), int(w * 0.18)
        padded = cv2.copyMakeBorder(rgb, py, py, px, px, cv2.BORDER_REPLICATE)
        mp_pad = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=padded)
        res_pad = self._img_lm.detect(mp_pad)
        if not res_pad.hand_landmarks:
            return None

        chosen = _pick_primary_hand(res_pad.hand_landmarks)
        ph, pw = padded.shape[:2]
        out = []
        for lm in chosen:
            ox = (float(lm.x) * pw - px) / float(w)
            oy = (float(lm.y) * ph - py) / float(h)
            out.append({"x": round(ox, 4), "y": round(oy, 4), "z": round(float(lm.z), 4)})
        return out

    def detect_from_jpeg_bytes(self, raw_bytes: bytes) -> Dict[str, Any]:
        if cv2 is None:
            return {"ok": False, "hand_found": False, "error": "Optional opencv-python is not installed; use browser WASM or manual keys 1/2/3.", "move": None, "label": "none", "confidence": 0.0, "landmarks": []}
        self.ensure_loaded()
        t0 = time.perf_counter()
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return {"ok": False, "hand_found": False, "move": None, "label": "none", "confidence": 0.0, "landmarks": []}

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        lms = self._detect_rgb(rgb)
        infer_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if not lms:
            return {
                "ok": True,
                "hand_found": False,
                "move": None,
                "label": "none",
                "confidence": 0.0,
                "landmarks": [],
                "infer_ms": infer_ms,
                "gpu": self.using_gpu,
                "device": self.device_name,
            }

        cls = classify_rps_from_landmarks(lms)
        return {
            "ok": True,
            "hand_found": True,
            **cls,
            "landmarks": lms,
            "infer_ms": infer_ms,
            "gpu": self.using_gpu,
            "device": self.device_name,
        }

    def detect_from_data_url(self, image_b64: str) -> Dict[str, Any]:
        if "," in image_b64:
            image_b64 = image_b64.split(",", 1)[1]
        return self.detect_from_jpeg_bytes(base64.b64decode(image_b64))
