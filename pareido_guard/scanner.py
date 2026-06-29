"""Combine cue features into scored face-pareidolia regions and a global score."""

from __future__ import annotations

from dataclasses import dataclass, field, asdict

import cv2
import numpy as np

from pareido_guard import features
from pareido_guard.features import Blob

# Cue weights for the per-region confidence (documented in the README).
CUE_WEIGHTS = {
    "eyes": 0.35,
    "symmetry": 0.25,
    "mouth": 0.25,
    "contrast": 0.15,
}

DEFAULT_THRESHOLD = 0.5
NMS_IOU = 0.4


@dataclass
class Region:
    box: list[int]                      # [x, y, w, h] in ORIGINAL image coords
    confidence: float
    cues: dict[str, float]
    reasons: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "box": [int(v) for v in self.box],
            "confidence": round(float(self.confidence), 4),
            "reasons": list(self.reasons),
            "cues": {k: round(float(v), 4) for k, v in self.cues.items()},
        }


@dataclass
class ScanResult:
    image: str
    pareidolia_score: float
    regions: list[Region] = field(default_factory=list)
    suggestions: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "image": self.image,
            "pareidolia_score": round(float(self.pareidolia_score), 4),
            "regions": [r.as_dict() for r in self.regions],
            "suggestions": list(self.suggestions),
        }


def _reasons_for(cues: dict[str, float]) -> list[str]:
    reasons: list[str] = []
    if cues["eyes"] >= 0.4:
        reasons.append("two eye-like dark blobs")
    if cues["symmetry"] >= 0.6:
        reasons.append("local vertical symmetry")
    if cues["mouth"] >= 0.45:
        reasons.append("horizontal mouth-like edge")
    if cues["contrast"] >= 0.5:
        reasons.append("high local contrast")
    if not reasons:
        reasons.append("weak combination of face-like cues")
    return reasons


def _suggestions_for(regions: list[Region]) -> list[str]:
    suggestions: list[str] = []
    if not regions:
        return suggestions
    agg = {k: max(r.cues.get(k, 0.0) for r in regions) for k in CUE_WEIGHTS}
    if agg["contrast"] >= 0.5:
        suggestions.append("reduce local contrast")
    if agg["symmetry"] >= 0.6:
        suggestions.append("break symmetry")
    if agg["eyes"] >= 0.4:
        suggestions.append("soften eye-like blobs")
    if agg["mouth"] >= 0.45:
        suggestions.append("disrupt the horizontal mouth-like edge")
    suggestions.append("crop or recompose the flagged region")
    # De-duplicate while preserving order.
    seen: set[str] = set()
    ordered: list[str] = []
    for s in suggestions:
        if s not in seen:
            seen.add(s)
            ordered.append(s)
    return ordered


def _iou(a: list[int], b: list[int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    ix = max(0, min(ax2, bx2) - max(ax, bx))
    iy = max(0, min(ay2, by2) - max(ay, by))
    inter = ix * iy
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _nms(regions: list[Region], iou_thresh: float = NMS_IOU) -> list[Region]:
    ordered = sorted(regions, key=lambda r: r.confidence, reverse=True)
    kept: list[Region] = []
    for r in ordered:
        if all(_iou(r.box, k.box) <= iou_thresh for k in kept):
            kept.append(r)
    return kept


def scan_array(
    image: np.ndarray,
    name: str = "<array>",
    threshold: float = DEFAULT_THRESHOLD,
) -> ScanResult:
    """Scan an in-memory image array (BGR, grayscale, or BGRA)."""
    gray, scale = features.preprocess(image)
    inv_scale = 1.0 / scale if scale > 0 else 1.0

    blobs = features.find_eye_blobs(gray)
    pairs = features.pair_blobs(blobs)

    candidates: list[Region] = []
    for pair in pairs:
        box = features.face_box_from_pair(pair, gray.shape)
        if box[2] < 8 or box[3] < 8:
            continue
        axis_x = 0.5 * (pair[0].cx + pair[1].cx)
        cues = {
            "symmetry": features.symmetry_score(gray, box, axis_x),
            "mouth": features.mouth_score(gray, box),
            "contrast": features.contrast_score(gray, box),
            "eyes": features.eyes_score(pair),
        }
        confidence = float(np.clip(
            sum(CUE_WEIGHTS[k] * cues[k] for k in CUE_WEIGHTS), 0.0, 1.0
        ))
        # Map box back to original coords.
        ox = int(round(box[0] * inv_scale))
        oy = int(round(box[1] * inv_scale))
        ow = int(round(box[2] * inv_scale))
        oh = int(round(box[3] * inv_scale))
        candidates.append(Region(
            box=[ox, oy, ow, oh],
            confidence=confidence,
            cues=cues,
            reasons=_reasons_for(cues),
        ))

    kept = [r for r in candidates if r.confidence >= threshold]
    kept = _nms(kept)
    kept.sort(key=lambda r: r.confidence, reverse=True)

    if kept:
        top = max(r.confidence for r in kept)
        strong = sum(1 for r in kept if r.confidence >= 0.6)
        # Nudge up slightly when several strong regions agree.
        boost = min(0.1, 0.03 * max(0, strong - 1))
        global_score = float(np.clip(top + boost, 0.0, 1.0))
    else:
        global_score = 0.0

    return ScanResult(
        image=name,
        pareidolia_score=global_score,
        regions=kept,
        suggestions=_suggestions_for(kept),
    )


def scan(path: str, threshold: float = DEFAULT_THRESHOLD) -> ScanResult:
    """Scan an image file from disk."""
    image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return scan_array(image, name=path, threshold=threshold)
