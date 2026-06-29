"""Render explanatory overlays: region boxes, labels, optional heatmap."""

from __future__ import annotations

import cv2
import numpy as np

from pareido_guard.scanner import ScanResult


def _ensure_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image.copy()


def render_overlay(
    image: np.ndarray,
    result: ScanResult,
    heatmap: bool = True,
) -> np.ndarray:
    """Draw region boxes + reason labels (and optional confidence heatmap)."""
    canvas = _ensure_bgr(image)
    h, w = canvas.shape[:2]

    if heatmap and result.regions:
        heat = np.zeros((h, w), dtype=np.float32)
        for r in result.regions:
            x, y, bw, bh = r.box
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(w, x + bw), min(h, y + bh)
            if x1 > x0 and y1 > y0:
                heat[y0:y1, x0:x1] = np.maximum(heat[y0:y1, x0:x1], r.confidence)
        heat = cv2.GaussianBlur(heat, (0, 0), sigmaX=max(2.0, min(h, w) / 60.0))
        if heat.max() > 0:
            heat_u8 = np.clip(heat / heat.max() * 255.0, 0, 255).astype(np.uint8)
            colored = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
            mask = (heat > 0.01)[..., None]
            canvas = np.where(mask, cv2.addWeighted(canvas, 0.6, colored, 0.4, 0), canvas)

    for r in result.regions:
        x, y, bw, bh = r.box
        color = (0, 0, 255)  # BGR red
        cv2.rectangle(canvas, (x, y), (x + bw, y + bh), color, 2)
        label = f"{r.confidence:.2f} " + (r.reasons[0] if r.reasons else "")
        label = label[:42]
        (tw, th), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(th + 4, y)
        cv2.rectangle(canvas, (x, ty - th - 4), (x + tw + 4, ty + base - 2), color, -1)
        cv2.putText(canvas, label, (x + 2, ty - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    banner = f"pareidolia_score: {result.pareidolia_score:.2f}  regions: {len(result.regions)}"
    cv2.putText(canvas, banner, (8, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    return canvas


def write_overlay(
    image: np.ndarray,
    result: ScanResult,
    output_path: str,
    heatmap: bool = True,
) -> None:
    overlay = render_overlay(image, result, heatmap=heatmap)
    if not cv2.imwrite(output_path, overlay):
        raise IOError(f"Could not write overlay: {output_path}")
