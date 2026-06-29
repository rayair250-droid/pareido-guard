"""Command-line interface for PareidoGuard."""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2

from pareido_guard import __version__
from pareido_guard.scanner import scan, scan_array, DEFAULT_THRESHOLD
from pareido_guard.sanitizer import sanitize_array
from pareido_guard.explain import write_overlay
from pareido_guard.report import to_json, to_markdown

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def _iter_images(path: str) -> list[str]:
    if os.path.isdir(path):
        out = []
        for name in sorted(os.listdir(path)):
            ext = os.path.splitext(name)[1].lower()
            if ext in IMAGE_EXTS:
                out.append(os.path.join(path, name))
        return out
    return [path]


def _cmd_scan(args: argparse.Namespace) -> int:
    paths = _iter_images(args.path)
    if not paths:
        print(f"No images found at: {args.path}", file=sys.stderr)
        return 1

    results = []
    for p in paths:
        try:
            result = scan(p, threshold=args.threshold)
        except FileNotFoundError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        results.append(result)
        # Per-image console line.
        print(f"{p}\tscore={result.pareidolia_score:.3f}\tregions={len(result.regions)}")

        if args.out_dir:
            os.makedirs(args.out_dir, exist_ok=True)
            base = os.path.splitext(os.path.basename(p))[0]
            with open(os.path.join(args.out_dir, base + ".json"), "w") as fh:
                fh.write(to_json(result))
            with open(os.path.join(args.out_dir, base + ".md"), "w") as fh:
                fh.write(to_markdown(result))
            img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
            if img is not None:
                write_overlay(img, result, os.path.join(args.out_dir, base + ".overlay.png"))

    if args.overlay and len(results) == 1:
        img = cv2.imread(paths[0], cv2.IMREAD_UNCHANGED)
        if img is not None:
            write_overlay(img, results[0], args.overlay)

    if args.json:
        payload = results[0].as_dict() if len(results) == 1 else [r.as_dict() for r in results]
        with open(args.json, "w") as fh:
            json.dump(payload, fh, indent=2)
        print(f"wrote {args.json}")
    elif not args.out_dir:
        # When no output target was given, echo JSON for the (first) result.
        print(to_json(results[0]))

    return 0


def _cmd_sanitize(args: argparse.Namespace) -> int:
    img = cv2.imread(args.image, cv2.IMREAD_COLOR)
    if img is None:
        print(f"Could not read image: {args.image}", file=sys.stderr)
        return 1
    out, result = sanitize_array(img, strength=args.strength)
    if not cv2.imwrite(args.output, out):
        print(f"Could not write image: {args.output}", file=sys.stderr)
        return 1
    print(f"sanitized {args.image} -> {args.output} "
          f"(strength={args.strength}, regions={len(result.regions)})")
    if args.overlay:
        write_overlay(img, result, args.overlay)
        print(f"wrote overlay {args.overlay}")
    return 0


def _cmd_explain(args: argparse.Namespace) -> int:
    img = cv2.imread(args.image, cv2.IMREAD_UNCHANGED)
    if img is None:
        print(f"Could not read image: {args.image}", file=sys.stderr)
        return 1
    result = scan_array(img, name=args.image, threshold=args.threshold)
    write_overlay(img, result, args.overlay)
    print(f"score={result.pareidolia_score:.3f} regions={len(result.regions)} "
          f"-> {args.overlay}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="pareido",
        description="Deterministic pareidolia-cue scanner for images (no AI, no API).",
    )
    p.add_argument("--version", action="version", version=f"PareidoGuard {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("scan", help="scan an image or folder for face-like cues")
    s.add_argument("path", help="image file or folder")
    s.add_argument("--json", metavar="OUT.json", help="write JSON to this path")
    s.add_argument("--overlay", metavar="OUT.png", help="write an overlay PNG (single image)")
    s.add_argument("--out-dir", metavar="DIR", help="write per-image json/md/overlay here")
    s.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                   help=f"region confidence threshold (default {DEFAULT_THRESHOLD})")
    s.set_defaults(func=_cmd_scan)

    sz = sub.add_parser("sanitize", help="soften detected cues and write a new image")
    sz.add_argument("image", help="input image")
    sz.add_argument("--output", required=True, metavar="OUT.png", help="output image path")
    sz.add_argument("--strength", type=float, default=0.35, help="0..1 (default 0.35)")
    sz.add_argument("--overlay", metavar="OUT.png", help="also write an overlay PNG")
    sz.set_defaults(func=_cmd_sanitize)

    e = sub.add_parser("explain", help="render an overlay explaining the cues")
    e.add_argument("image", help="input image")
    e.add_argument("--overlay", required=True, metavar="OUT.png", help="output overlay path")
    e.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                   help=f"region confidence threshold (default {DEFAULT_THRESHOLD})")
    e.set_defaults(func=_cmd_explain)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
