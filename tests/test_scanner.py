from conftest import make_face_cue, make_blank

from pareido_guard.scanner import scan_array


def test_face_cue_detected():
    res = scan_array(make_face_cue(), name="face")
    assert len(res.regions) >= 1
    assert res.pareidolia_score > 0.5


def test_blank_low_score():
    res = scan_array(make_blank(), name="blank")
    assert res.pareidolia_score < 0.2
    assert len(res.regions) == 0


def test_gradient_low_score():
    res = scan_array(make_blank(gradient=True), name="gradient")
    assert res.pareidolia_score < 0.3


def test_face_clearly_above_blank():
    face = scan_array(make_face_cue(), name="face").pareidolia_score
    blank = scan_array(make_blank(), name="blank").pareidolia_score
    assert face > blank + 0.3


def test_result_serialization_shape():
    res = scan_array(make_face_cue(), name="face")
    d = res.as_dict()
    assert set(d.keys()) == {"image", "pareidolia_score", "regions", "suggestions"}
    region = d["regions"][0]
    assert set(region.keys()) == {"box", "confidence", "reasons", "cues"}
    assert set(region["cues"].keys()) == {"symmetry", "mouth", "contrast", "eyes"}
    assert len(region["box"]) == 4
