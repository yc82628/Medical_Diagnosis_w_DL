"""
Camera dust: found by staying put while patients change, never by chance or by a
repeated photo, and never hidden from the grader. Torch-free.
"""
from pathlib import Path

import cv2
import numpy as np

import audit
import camera_dust as cd
import lesion_model as lm
from test_lesion_model import _app, _Finder
from test_predictor import _fake_fundus
from test_service import _png, client_for, upload

W, H = 1072, 800                    # one map pixel per photo pixel
DUST = (400, 300)


def _eye(seed, dust=True, lesions=6):
    """An eye with its own small dark lesions, and a speck that belongs to the camera."""
    rng = np.random.default_rng(seed)
    img = np.zeros((H, W, 3), np.uint8)
    cv2.circle(img, (W // 2, H // 2), 380, (40, 100, 180), -1)
    for x, y in rng.integers((300, 150), (770, 650), (lesions, 2)):
        cv2.circle(img, (int(x), int(y)), 4, (20, 60, 120), -1)
    if dust:
        cv2.circle(img, DUST, 4, (30, 80, 150), -1)
    return cv2.add(img, (rng.integers(0, 3, img.shape)).astype(np.uint8))


def _spots(photos):
    return cd.find_spots([cd.contrast_map(p) for p in photos], (H, W))


# -- finding dust -----------------------------------------------------------------

def test_a_spot_that_stays_put_while_patients_change_is_dust():
    s = _spots([_eye(i) for i in range(12)])
    assert s.checked and len(s.boxes) == 1
    assert s.speck_at(*DUST, 9) == 1 and s.speck_at(500, 500, 9) == 0


def test_clean_camera_and_too_few_photos_find_nothing():
    clean = _spots([_eye(i, dust=False) for i in range(12)])
    assert clean.checked and clean.boxes == ()
    few = _spots([_eye(i) for i in range(cd.MIN_PHOTOS - 1)])
    assert not few.checked and few.speck_at(*DUST, 9) == 0


def test_a_cleaned_camera_stops_being_dusty():
    # Dust in 7 of the last 10 photos is below the 80% rule.
    assert _spots([_eye(i, dust=i < 7) for i in range(10)]).boxes == ()


def test_a_bleed_much_larger_than_the_speck_under_it_is_not_dust():
    s = _spots([_eye(i) for i in range(12)])
    assert s.speck_at(*DUST, 80) == 0


def test_the_edge_of_the_retina_is_not_dust():
    # The camera's own rim is dark at the same pixels in every photo.
    img = [_eye(i, dust=False)[60:740, 200:] for i in range(10)]       # cut off, too
    assert cd.find_spots([cd.contrast_map(p) for p in img], img[0].shape[:2]).boxes == ()


def test_map_cache_reads_each_photo_once_and_stays_small():
    calls, cache = [], cd.MapCache(size=2)
    for c in ("a", "a", "b", "c", "a"):
        cache.get(c, lambda c=c: calls.append(c) or _eye(1))
    assert calls == ["a", "b", "c", "a"] and len(cache.maps) == 2
    assert cache.get("gone", lambda: None) is None


# -- on the marks -----------------------------------------------------------------

def _marks(points, size=W):
    out = {}
    for les in lm.LESIONS:
        p = np.zeros((size, size), np.float32)
        for x, y in points.get(les.key, ()):
            cv2.circle(p, (x, y), 5, 1.0, -1)
        out[les.key] = lm.components(p, 0.5, les.min_area)
    return out


def test_dust_leaves_the_counts_but_stays_on_the_photo():
    spots, f = _spots([_eye(i) for i in range(12)]), lm.Frame(0, 0, W)
    m = _marks({"MA": [DUST, (600, 500)], "HE": [DUST], "EX": [DUST]})
    left, dust = lm.split_dust(m, spots, f, W)
    assert [len(left[k][1]) for k in ("MA", "HE", "EX")] == [1, 0, 1]   # dust is never bright
    assert len(dust) == 1                                              # one speck, marked twice
    assert lm.split_dust(m, None, f, W)[1] == []

    img = _eye(3)
    drawn = lm.draw(img, f, W, left, dust=dust)
    near = drawn[DUST[1] - 25:DUST[1] + 25, DUST[0] - 25:DUST[0] + 25].astype(int)
    assert (np.abs(near - lm.DUST_COLOUR).max(axis=2) < 25).any()       # the grey ring
    assert (drawn[DUST[1], DUST[0]] == img[DUST[1], DUST[0]]).all()     # not drawn over


# -- service ----------------------------------------------------------------------

def _fundus(i):
    img = _fake_fundus().copy()
    rng = np.random.default_rng(i)
    return np.clip(img.astype(int) + rng.integers(0, 3, img.shape), 0, 255).astype(np.uint8)


def test_marks_are_checked_once_there_are_enough_patients(tmp_path):
    finder = _Finder()
    app = _app(tmp_path, finder)
    c = client_for(app, "gus")
    url = f"/api/cases/{upload(c, 'P0', data=_png(_fundus(0))).json()['case_id']}/lesions"
    first = c.get(url).json()["dust"]
    assert first == {"checked": False, "marks": 0, "photos": 0, "candidates": 0}
    assert c.get("/api/cameras/dust").json()["cameras"][0]["checked"] is False

    for i in range(1, cd.MIN_PHOTOS + 1):
        assert upload(c, f"P{i}", encounter=f"V{i}", data=_png(_fundus(i))).status_code == 200
    d = c.get(url).json()["dust"]                       # enough now: run again
    assert d["checked"] and d["photos"] == cd.MIN_PHOTOS and finder.calls == 2
    assert finder.spots.checked
    c.get(url)
    assert finder.calls == 2                            # and then kept
    cam = c.get("/api/cameras/dust").json()["cameras"]
    assert len(cam) == 1 and cam[0]["checked"] and cam[0]["device"] is None
    assert client_for(app, "pia").get("/api/cameras/dust").status_code == 403


def test_the_same_photo_or_patient_twice_is_no_evidence(tmp_path):
    """Otherwise a photo uploaded ten times would turn its own lesions into dust."""
    app = _app(tmp_path, _Finder())
    c, con = client_for(app, "gus"), app.state.con
    for i in range(3):
        upload(c, f"P{i}", encounter=f"V{i}", data=_png(_fundus(1)))        # one file, 3 patients
    assert len(audit.camera_photos(con, None)) == 1
    upload(c, "P0", eye="right", encounter="V0", data=_png(_fundus(2)))     # P0 again
    a = upload(c, "P9", encounter="V9", data=_png(_fundus(3))).json()
    d = audit.case_detail(con, a["case_id"])
    others = audit.camera_photos(con, None, d["created_utc"], "P9", d["image_sha256"])
    assert a["case_id"] not in others and len(others) == 2
    assert audit.camera_photos(con, "Topcon") == []                         # another camera


def test_page_shows_dust_and_says_when_it_was_not_checked():
    page = (Path(__file__).parent / "webapp" / "index.html").read_text(encoding="utf-8")
    legend = page[page.index("function legend(mk)"):page.index("function eyeCard(")]
    assert "Likely camera dust" in legend and "Not checked for camera dust" in legend
    assert "dashed #BEBEBE" in page and lm.DUST_COLOUR == (0xBE,) * 3
