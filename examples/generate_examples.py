"""Generate synthetic demo images for the README (committed, no external data).

Run: python examples/generate_examples.py
"""

from __future__ import annotations

import os

import numpy as np
import cv2


HERE = os.path.dirname(os.path.abspath(__file__))


def make_face_cue(size: int = 400, bg: int = 150) -> np.ndarray:
    img = np.full((size, size, 3), bg, dtype=np.uint8)
    cx = size // 2
    eye_y = int(size * 0.40)
    eye_dx = int(size * 0.16)
    eye_r = max(8, int(size * 0.05))
    cv2.circle(img, (cx - eye_dx, eye_y), eye_r, (20, 20, 20), -1)
    cv2.circle(img, (cx + eye_dx, eye_y), eye_r, (20, 20, 20), -1)
    mouth_y = int(size * 0.74)
    cv2.ellipse(img, (cx, mouth_y), (int(size * 0.20), max(4, int(size * 0.03))),
                0, 0, 360, (30, 30, 30), -1)
    return img


def make_blank(size: int = 400, bg: int = 150) -> np.ndarray:
    return np.full((size, size, 3), bg, dtype=np.uint8)


def make_outlet(size: int = 400, bg: int = 200) -> np.ndarray:
    """A power-outlet-like image (two slots + a hole) - classic pareidolia."""
    img = np.full((size, size, 3), bg, dtype=np.uint8)
    cv2.rectangle(img, (60, 60), (size - 60, size - 60), (170, 170, 170), -1)
    cx = size // 2
    eye_y = int(size * 0.42)
    cv2.rectangle(img, (cx - 90, eye_y - 12), (cx - 50, eye_y + 12), (15, 15, 15), -1)
    cv2.rectangle(img, (cx + 50, eye_y - 12), (cx + 90, eye_y + 12), (15, 15, 15), -1)
    cv2.circle(img, (cx, int(size * 0.66)), 16, (15, 15, 15), -1)
    return img


def main() -> None:
    targets = {
        "face_cue.png": make_face_cue(),
        "blank.png": make_blank(),
        "outlet.png": make_outlet(),
    }
    written = []
    for name, img in targets.items():
        path = os.path.join(HERE, name)
        cv2.imwrite(path, img)
        written.append(path)

    # Also produce overlays + a sanitized example so the README can show output.
    from pareido_guard.scanner import scan_array
    from pareido_guard.explain import write_overlay
    from pareido_guard.sanitizer import sanitize_array

    face = targets["face_cue.png"]
    res = scan_array(face, name="face_cue.png")
    overlay_path = os.path.join(HERE, "face_cue.overlay.png")
    write_overlay(face, res, overlay_path)
    written.append(overlay_path)

    cleaned, _ = sanitize_array(face, strength=0.6)
    cleaned_path = os.path.join(HERE, "face_cue.sanitized.png")
    cv2.imwrite(cleaned_path, cleaned)
    written.append(cleaned_path)

    for p in written:
        print("wrote", p)


if __name__ == "__main__":
    main()
