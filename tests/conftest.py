"""Shared synthetic-image helpers for the test suite (no external data)."""

from __future__ import annotations

import numpy as np
import cv2


def make_face_cue(size: int = 400, bg: int = 150) -> np.ndarray:
    """Mid-gray canvas with two dark eyes + a dark mouth, symmetric."""
    img = np.full((size, size, 3), bg, dtype=np.uint8)
    cx = size // 2
    eye_y = int(size * 0.40)
    eye_dx = int(size * 0.16)
    eye_r = max(8, int(size * 0.05))

    cv2.circle(img, (cx - eye_dx, eye_y), eye_r, (20, 20, 20), -1)
    cv2.circle(img, (cx + eye_dx, eye_y), eye_r, (20, 20, 20), -1)

    mouth_y = int(size * 0.74)
    mouth_w = int(size * 0.20)
    mouth_h = max(4, int(size * 0.03))
    cv2.ellipse(img, (cx, mouth_y), (mouth_w, mouth_h), 0, 0, 360, (30, 30, 30), -1)
    return img


def make_blank(size: int = 400, bg: int = 150, gradient: bool = False) -> np.ndarray:
    """Uniform gray, or a smooth horizontal gradient."""
    if gradient:
        ramp = np.linspace(bg - 30, bg + 30, size, dtype=np.float32)
        img = np.clip(np.tile(ramp, (size, 1)), 0, 255).astype(np.uint8)
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return np.full((size, size, 3), bg, dtype=np.uint8)
