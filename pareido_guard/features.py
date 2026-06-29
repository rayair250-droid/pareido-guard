"""Deterministic feature extraction for pareidolia-cue detection.

All operations use classic computer vision only (numpy + OpenCV). No machine
learning, no pretrained models, no network access.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Working resolution: the longest image side is scaled to this many pixels so
# that the area/spacing thresholds below behave consistently across inputs.
TARGET_MAX_DIM = 800


@dataclass
class Blob:
    """A small dark blob that could read as an 'eye'."""

    cx: float           # centroid x (working-scale pixels)
    cy: float           # centroid y (working-scale pixels)
    area: float         # area in working-scale pixels
    diameter: float     # equivalent circle diameter
    darkness: float     # 0..1, higher = darker than the local image
    circularity: float  # 0..1, 1 = perfect circle


def to_gray(image: np.ndarray) -> np.ndarray:
    """Return a single-channel uint8 grayscale view of an image."""
    if image.ndim == 2:
        return image.astype(np.uint8)
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def preprocess(image: np.ndarray) -> tuple[np.ndarray, float]:
    """Grayscale + resize so max dim ~= TARGET_MAX_DIM.

    Returns the working grayscale image and the scale factor such that
    ``original_coord = working_coord / scale``.
    """
    gray = to_gray(image)
    h, w = gray.shape[:2]
    longest = max(h, w)
    if longest > TARGET_MAX_DIM:
        scale = TARGET_MAX_DIM / float(longest)
        new_size = (max(1, int(round(w * scale))), max(1, int(round(h * scale))))
        gray = cv2.resize(gray, new_size, interpolation=cv2.INTER_AREA)
    else:
        scale = 1.0
    return gray, scale


def find_eye_blobs(gray: np.ndarray) -> list[Blob]:
    """Detect small, compact, dark blobs that may read as eyes."""
    h, w = gray.shape[:2]
    area_total = float(h * w)

    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.5)

    mean = float(blurred.mean())
    std = float(blurred.std())
    # Dark-region threshold; clamp so near-flat images do not explode.
    k = 0.8
    thresh_val = max(0.0, mean - k * max(std, 1.0))
    _, dark = cv2.threshold(blurred, thresh_val, 255, cv2.THRESH_BINARY_INV)

    # Also fold in an adaptive threshold to catch locally-dark spots in images
    # that are globally bright; combine the two masks.
    adaptive = cv2.adaptiveThreshold(
        blurred, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV, blockSize=31, C=10,
    )
    mask = cv2.bitwise_and(dark, adaptive)

    # Clean small speckle.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

    min_area = max(4.0, area_total * 0.0002)   # 0.02% of the image
    max_area = area_total * 0.03               # 3% of the image

    num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

    blobs: list[Blob] = []
    for i in range(1, num):  # skip background label 0
        area = float(stats[i, cv2.CC_STAT_AREA])
        if area < min_area or area > max_area:
            continue
        bw = float(stats[i, cv2.CC_STAT_WIDTH])
        bh = float(stats[i, cv2.CC_STAT_HEIGHT])
        if bw <= 0 or bh <= 0:
            continue
        aspect = bw / bh if bh > 0 else 0.0
        # Reject elongated streaks; keep roughly compact shapes.
        if aspect < 0.45 or aspect > 2.2:
            continue

        cx, cy = float(centroids[i][0]), float(centroids[i][1])
        diameter = 2.0 * float(np.sqrt(area / np.pi))

        # Circularity: blob area / bounding-box-ellipse area.
        bbox_ellipse = (np.pi / 4.0) * bw * bh
        circularity = float(np.clip(area / bbox_ellipse, 0.0, 1.0)) if bbox_ellipse > 0 else 0.0

        # Darkness relative to the image: how far below the mean is this blob.
        comp_mask = (labels == i)
        blob_mean = float(blurred[comp_mask].mean())
        darkness = float(np.clip((mean - blob_mean) / (max(std, 1.0) * 3.0), 0.0, 1.0))

        blobs.append(Blob(cx, cy, area, diameter, darkness, circularity))

    # Keep the strongest candidates to bound pair combinatorics.
    blobs.sort(key=lambda b: (b.darkness * 0.6 + b.circularity * 0.4), reverse=True)
    return blobs[:40]


def pair_blobs(blobs: list[Blob]) -> list[tuple[Blob, Blob]]:
    """Form plausible eye pairs from blob candidates."""
    pairs: list[tuple[Blob, Blob]] = []
    n = len(blobs)
    for i in range(n):
        for j in range(i + 1, n):
            a, b = blobs[i], blobs[j]
            # (a) similar area
            area_ratio = max(a.area, b.area) / max(min(a.area, b.area), 1e-6)
            if area_ratio > 2.2:
                continue
            dx = abs(a.cx - b.cx)
            dy = abs(a.cy - b.cy)
            if dx < 1e-6:
                continue
            # (b) near-horizontal alignment
            if dy > 0.35 * dx:
                continue
            mean_diam = 0.5 * (a.diameter + b.diameter)
            if mean_diam <= 0:
                continue
            # (c) plausible spacing relative to eye size
            if dx < 1.2 * mean_diam or dx > 6.0 * mean_diam:
                continue
            pairs.append((a, b))
    return pairs


def face_box_from_pair(pair: tuple[Blob, Blob], shape: tuple[int, int]) -> tuple[int, int, int, int]:
    """Build a face box from an eye pair. Returns (x, y, w, h) clipped to image."""
    h_img, w_img = shape[:2]
    a, b = pair
    eye_dist = float(np.hypot(a.cx - b.cx, a.cy - b.cy))
    mid_x = 0.5 * (a.cx + b.cx)
    eye_y = 0.5 * (a.cy + b.cy)

    box_w = 1.7 * eye_dist
    box_h = 2.2 * eye_dist
    # Eyes sit in the upper portion: leave ~0.45*eye_dist above, rest below.
    top = eye_y - 0.45 * eye_dist
    left = mid_x - 0.5 * box_w

    x0 = int(round(max(0.0, left)))
    y0 = int(round(max(0.0, top)))
    x1 = int(round(min(float(w_img), left + box_w)))
    y1 = int(round(min(float(h_img), top + box_h)))
    return x0, y0, max(0, x1 - x0), max(0, y1 - y0)


def symmetry_score(gray: np.ndarray, box: tuple[int, int, int, int], axis_x: float) -> float:
    """Local left/right mirror similarity about the eye midline (0..1)."""
    x, y, w, h = box
    if w < 6 or h < 6:
        return 0.0
    roi = gray[y:y + h, x:x + w].astype(np.float32)
    # Mirror line within the ROI.
    mid = int(round(axis_x - x))
    half = min(mid, w - mid)
    if half < 3:
        # Fall back to centre split.
        mid = w // 2
        half = min(mid, w - mid)
        if half < 3:
            return 0.0
    left = roi[:, mid - half:mid]
    right = roi[:, mid:mid + half]
    right_flipped = right[:, ::-1]
    if left.shape != right_flipped.shape or left.size == 0:
        return 0.0
    # Normalised cross-correlation between the two halves.
    a = left - left.mean()
    b = right_flipped - right_flipped.mean()
    denom = float(np.sqrt((a * a).sum() * (b * b).sum()))
    if denom < 1e-6:
        # Both halves flat and equal -> highly symmetric.
        return 1.0
    ncc = float((a * b).sum() / denom)
    return float(np.clip((ncc + 1.0) / 2.0, 0.0, 1.0))


def mouth_score(gray: np.ndarray, box: tuple[int, int, int, int]) -> float:
    """Detect a horizontal, centred, dark/edged 'mouth' band in the lower third."""
    x, y, w, h = box
    if w < 6 or h < 9:
        return 0.0
    lower = gray[y + (2 * h) // 3: y + h, x:x + w].astype(np.float32)
    if lower.size == 0:
        return 0.0

    # 1) Horizontal-edge strength (a mouth is a strong horizontal transition).
    sobel_y = cv2.Sobel(lower, cv2.CV_32F, 0, 1, ksize=3)
    row_edge = np.abs(sobel_y).mean(axis=1)
    edge_strength = float(row_edge.max()) / 255.0 if row_edge.size else 0.0
    edge_strength = float(np.clip(edge_strength * 2.0, 0.0, 1.0))

    # 2) Presence of a dark horizontal run somewhere in the band.
    row_means = lower.mean(axis=1)
    region_mean = float(lower.mean())
    region_std = float(lower.std())
    darkest_row = float(row_means.min())
    darkness = (region_mean - darkest_row) / (max(region_std, 1.0) * 2.0)
    darkness = float(np.clip(darkness, 0.0, 1.0))

    # 3) Centred-ness: the dark/edged content should be near the horizontal centre.
    darkest_idx = int(np.argmin(row_means))
    band = lower[max(0, darkest_idx - 1): darkest_idx + 2, :]
    col_profile = band.mean(axis=0)
    if col_profile.size >= 3:
        center = col_profile.size / 2.0
        weights = (col_profile.max() - col_profile)
        wsum = float(weights.sum())
        if wsum > 1e-6:
            centroid = float((weights * np.arange(col_profile.size)).sum() / wsum)
            centered = 1.0 - min(1.0, abs(centroid - center) / (col_profile.size / 2.0))
        else:
            centered = 0.0
    else:
        centered = 0.0
    centered = float(np.clip(centered, 0.0, 1.0))

    return float(np.clip(0.5 * edge_strength + 0.3 * darkness + 0.2 * centered, 0.0, 1.0))


def contrast_score(gray: np.ndarray, box: tuple[int, int, int, int]) -> float:
    """Local contrast of the region (0..1). Flat regions score low."""
    x, y, w, h = box
    if w < 4 or h < 4:
        return 0.0
    roi = gray[y:y + h, x:x + w].astype(np.float32)
    if roi.size == 0:
        return 0.0
    std = float(roi.std())
    # ~64 grey-levels of std maps to a strong score.
    return float(np.clip(std / 64.0, 0.0, 1.0))


def eyes_score(pair: tuple[Blob, Blob]) -> float:
    """Quality of the eye-pair: darkness + roundness + mutual similarity."""
    a, b = pair
    darkness = 0.5 * (a.darkness + b.darkness)
    roundness = 0.5 * (a.circularity + b.circularity)
    area_ratio = max(a.area, b.area) / max(min(a.area, b.area), 1e-6)
    similarity = float(np.clip(1.0 - (area_ratio - 1.0) / 1.2, 0.0, 1.0))
    return float(np.clip(0.4 * darkness + 0.3 * roundness + 0.3 * similarity, 0.0, 1.0))
