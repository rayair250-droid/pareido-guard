"""Soften detected pareidolia cues in an image (deterministic)."""

from __future__ import annotations

import cv2
import numpy as np

from pareido_guard.scanner import scan_array, ScanResult, Region


def _soften_region(image: np.ndarray, region: Region, strength: float) -> None:
    """Reduce cues inside a single region, in place."""
    h_img, w_img = image.shape[:2]
    x, y, w, h = region.box
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(w_img, x + w)
    y1 = min(h_img, y + h)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return

    roi = image[y0:y1, x0:x1].astype(np.float32)

    # 1) Cut local contrast: blend toward the region's local mean.
    local_mean = roi.mean(axis=(0, 1), keepdims=True)
    contrast_blend = 0.6 * strength
    roi = (1.0 - contrast_blend) * roi + contrast_blend * local_mean

    # 2) Light Gaussian blur, stronger in the upper third (eye band).
    sigma = max(0.5, 2.5 * strength)
    blurred = cv2.GaussianBlur(roi, (0, 0), sigmaX=sigma)
    eye_band = (h := y1 - y0) // 2
    band_blend = min(1.0, 0.5 + 0.5 * strength)
    roi[:eye_band] = (1.0 - band_blend) * roi[:eye_band] + band_blend * blurred[:eye_band]
    roi[eye_band:] = 0.7 * roi[eye_band:] + 0.3 * blurred[eye_band:]

    # 3) Break symmetry with a subtle, deterministic horizontal gradient ramp.
    rh, rw = roi.shape[:2]
    ramp = np.linspace(-1.0, 1.0, rw, dtype=np.float32)
    amp = 8.0 * strength  # max grey-level perturbation
    perturb = (ramp * amp).reshape(1, rw, 1) if roi.ndim == 3 else (ramp * amp).reshape(1, rw)
    roi = roi + perturb

    image[y0:y1, x0:x1] = np.clip(roi, 0, 255).astype(image.dtype)


def sanitize_array(
    image: np.ndarray,
    strength: float = 0.35,
    result: ScanResult | None = None,
) -> tuple[np.ndarray, ScanResult]:
    """Return a sanitized copy of ``image`` plus the scan it was based on."""
    strength = float(np.clip(strength, 0.0, 1.0))
    out = image.copy()
    if result is None:
        result = scan_array(image)
    for region in result.regions:
        _soften_region(out, region, strength)
    return out, result


def sanitize(
    input_path: str,
    output_path: str,
    strength: float = 0.35,
) -> ScanResult:
    """Read ``input_path``, sanitize, write to ``output_path``; return the scan."""
    image = cv2.imread(input_path, cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {input_path}")
    out, result = sanitize_array(image, strength=strength)
    if not cv2.imwrite(output_path, out):
        raise IOError(f"Could not write image: {output_path}")
    return result
