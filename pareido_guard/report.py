"""Serialize scan results to JSON or Markdown."""

from __future__ import annotations

import json

from pareido_guard.scanner import ScanResult


def to_json(result: ScanResult, indent: int = 2) -> str:
    return json.dumps(result.as_dict(), indent=indent)


def to_markdown(result: ScanResult) -> str:
    d = result.as_dict()
    lines: list[str] = []
    lines.append(f"# PareidoGuard report: `{d['image']}`")
    lines.append("")
    lines.append(f"**pareidolia_score:** {d['pareidolia_score']:.2f}")
    lines.append("")
    if not d["regions"]:
        lines.append("No face-like regions above threshold.")
        return "\n".join(lines) + "\n"

    lines.append(f"## Regions ({len(d['regions'])})")
    lines.append("")
    lines.append("| # | box [x,y,w,h] | confidence | symmetry | mouth | contrast | eyes |")
    lines.append("|---|---------------|-----------|----------|-------|----------|------|")
    for i, r in enumerate(d["regions"], 1):
        c = r["cues"]
        lines.append(
            f"| {i} | {r['box']} | {r['confidence']:.2f} | "
            f"{c['symmetry']:.2f} | {c['mouth']:.2f} | {c['contrast']:.2f} | {c['eyes']:.2f} |"
        )
    lines.append("")
    for i, r in enumerate(d["regions"], 1):
        lines.append(f"- Region {i}: " + "; ".join(r["reasons"]))
    lines.append("")
    if d["suggestions"]:
        lines.append("## Suggestions")
        lines.append("")
        for s in d["suggestions"]:
            lines.append(f"- {s}")
        lines.append("")
    return "\n".join(lines) + "\n"
