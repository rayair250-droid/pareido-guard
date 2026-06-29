import json
import subprocess
import sys

import cv2

from conftest import make_face_cue, make_blank


def _run(args, cwd):
    return subprocess.run(
        [sys.executable, "-m", "pareido_guard", *args],
        cwd=cwd, capture_output=True, text=True,
    )


def test_cli_scan_json(tmp_path):
    img_path = tmp_path / "face.png"
    cv2.imwrite(str(img_path), make_face_cue())
    out_json = tmp_path / "out.json"

    proc = _run(["scan", str(img_path), "--json", str(out_json)], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr

    data = json.loads(out_json.read_text())
    assert set(data.keys()) == {"image", "pareidolia_score", "regions", "suggestions"}
    assert data["pareidolia_score"] > 0.5
    assert len(data["regions"]) >= 1


def test_cli_scan_blank(tmp_path):
    img_path = tmp_path / "blank.png"
    cv2.imwrite(str(img_path), make_blank())
    proc = _run(["scan", str(img_path)], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    # stdout begins with a per-image line then a JSON block; parse the JSON.
    json_start = proc.stdout.index("{")
    data = json.loads(proc.stdout[json_start:])
    assert data["pareidolia_score"] < 0.3


def test_cli_sanitize(tmp_path):
    img_path = tmp_path / "face.png"
    out_path = tmp_path / "clean.png"
    cv2.imwrite(str(img_path), make_face_cue())
    proc = _run(["sanitize", str(img_path), "--output", str(out_path),
                 "--strength", "0.6"], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert out_path.exists()


def test_cli_explain(tmp_path):
    img_path = tmp_path / "face.png"
    overlay = tmp_path / "overlay.png"
    cv2.imwrite(str(img_path), make_face_cue())
    proc = _run(["explain", str(img_path), "--overlay", str(overlay)], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert overlay.exists()
