from conftest import make_face_cue

from pareido_guard.scanner import scan_array
from pareido_guard.sanitizer import sanitize_array


def test_sanitize_lowers_score():
    face = make_face_cue()
    before = scan_array(face, name="face").pareidolia_score
    cleaned, _ = sanitize_array(face, strength=0.6)
    after = scan_array(cleaned, name="cleaned").pareidolia_score
    assert after < before


def test_sanitize_does_not_change_shape():
    face = make_face_cue()
    cleaned, _ = sanitize_array(face, strength=0.5)
    assert cleaned.shape == face.shape
    assert cleaned.dtype == face.dtype


def test_stronger_sanitize_not_higher():
    face = make_face_cue()
    light, _ = sanitize_array(face, strength=0.3)
    heavy, _ = sanitize_array(face, strength=0.9)
    light_score = scan_array(light, name="l").pareidolia_score
    heavy_score = scan_array(heavy, name="h").pareidolia_score
    assert heavy_score <= light_score + 0.05
