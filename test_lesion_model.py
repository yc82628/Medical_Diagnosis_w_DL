"""
Lesion finder: geometry, the threshold rule, drawing, and the promise that it
never touches a referral decision. Torch-free: a stub stands in for the model.
"""
import re
from pathlib import Path

import cv2
import numpy as np
import pytest
from cryptography.fernet import Fernet

import auth
import lesion_model as lm
from config import PreprocessConfig
from predictor import BasePredictor
from service import create_app
from test_predictor import _fake_fundus
from test_service import PW, client_for, upload


# -- geometry -------------------------------------------------------------------

def _photo(h=300, w=500, cx=260, cy=150, r=140):
    img = np.zeros((h, w, 3), np.uint8)
    cv2.circle(img, (cx, cy), r, (40, 90, 180), -1)
    return img


def test_photo_and_outline_are_cropped_identically():
    img, mask = _photo(), np.zeros((300, 500), np.uint8)
    cv2.circle(img, (200, 100), 10, (255, 255, 255), -1)
    cv2.circle(mask, (200, 100), 10, 255, -1)
    f = lm.find_frame(img)
    a = lm.to_square(img, f, 256)[..., 0] > 200
    b = lm.to_square(mask, f, 256) > 128
    assert b.sum() > 50 and (a & b).sum() / (a | b).sum() > 0.85


def test_frame_pads_a_cut_off_retina_instead_of_squashing_it():
    img = _photo(h=200, cy=100)                           # top and bottom cut off
    f = lm.find_frame(img)
    assert f.side > 200 and f.y0 < 0
    sq = lm.to_square(img, f, 128)
    assert sq.shape == (128, 128, 3) and sq[0].max() == 0 and sq[-1].max() == 0


def test_a_black_photo_does_not_crash():
    assert lm.find_frame(np.zeros((50, 80, 3), np.uint8)).side == 80


# -- lesion matching and thresholds ----------------------------------------------

def _blob(*centres, r=5, size=100):
    m = np.zeros((size, size), np.uint8)
    for c in centres:
        cv2.circle(m, c, r, 1, -1)
    return m.astype(bool)


def test_match_counts_marks_and_lesions_separately():
    truth = _blob((20, 20), (70, 70))
    prob = _blob((21, 21), (50, 10)) * 0.9                # one right, one wrong, one missed
    m = lm.match(prob, truth, 0.5, min_area=5)
    assert m == {"marks": 2, "right": 1, "true": 2, "found": 1}
    assert lm.match(prob, None, 0.5, 5) == {"marks": 2, "right": 0, "true": 0, "found": 0}


def test_marks_smaller_than_the_minimum_are_dropped():
    assert lm.match(_blob((20, 20), r=1) * 0.9, None, 0.5, min_area=20)["marks"] == 0


def _rows(marks_right_found_true):
    return [{t: dict(zip(("marks", "right", "found", "true"), marks_right_found_true(t)))
             for t in lm.THRESHOLDS}]


def test_threshold_rule_puts_healthy_eyes_first():
    # Low thresholds find more, but mark every healthy eye.
    sick = _rows(lambda t: (10, 9, 9, 10) if t < 0.5 else (5, 5, 5, 10))
    well = _rows(lambda t: (3 if t < 0.5 else 0, 0, 0, 0))
    t, rep = lm.choose_threshold(sick, well)
    assert t == 0.5 and rep["healthy_marked"] == 0
    # With no healthy marks at stake, the better balance wins.
    assert lm.choose_threshold(sick, _rows(lambda t: (0, 0, 0, 0)))[0] < 0.5


def test_average_precision_of_perfect_and_useless_maps():
    truth = _blob((50, 50), r=15)
    assert lm.average_precision(lm.pixel_hist(truth * 0.99, truth)) == pytest.approx(1.0)
    flat = lm.average_precision(lm.pixel_hist(np.full(truth.shape, 0.3), truth))
    assert flat == pytest.approx(truth.mean(), abs=1e-6)


# -- drawing ----------------------------------------------------------------------

def test_marks_are_drawn_around_the_lesion_in_the_photos_own_proportions():
    img = _photo()
    f = lm.find_frame(img)
    prob = np.zeros((256, 256))
    cv2.circle(prob, (128, 128), 12, 0.9, -1)
    out = lm.draw(img, f, 256, {"HE": lm.components(prob, 0.5, 5)})
    assert out.shape == img.shape
    changed = np.argwhere((out != img).any(axis=2))
    # Centred on the retina's centre (y 150, x 260), and the lesion itself uncovered.
    assert np.abs(changed.mean(axis=0) - [150, 260]).max() < 3
    assert (out[150, 260] == img[150, 260]).all()


def test_every_sign_has_its_own_symbol_or_colour_and_the_page_agrees():
    assert len({(x.shape, x.colour) for x in lm.LESIONS}) == len(lm.LESIONS)
    css = (Path(__file__).parent / "webapp" / "index.html").read_text(encoding="utf-8")
    for x in lm.LESIONS:
        b, g, r = x.colour
        assert re.search(rf"\.legend \.{x.key} i::before\{{border-color:#{r:02X}{g:02X}{b:02X}", css), x.key


# -- service ----------------------------------------------------------------------

class _Finder:
    status, version = "experimental", "stub-lesions@1"

    def __init__(self):
        self.calls = 0

    def assess(self, img, spots=None):
        self.calls += 1
        self.spots = spots
        return {"lesions": [{"key": "MA", "name": "Microaneurysms", "looks_like": "tiny red dots",
                             "count": 7}], "dust": [], "status": self.status,
                "model": self.version, "overlay": img}


class _Model(BasePredictor):
    def __init__(self):
        super().__init__(PreprocessConfig(), 0.5, None, None, "stub")
        self.validated = True

    def _score(self, img):
        return 0.1, np.array([0.1, 0.05, 0.02, 0.01])


def _app(tmp_path, finder):
    ev = tmp_path / "evaluation.json"
    ev.write_text("{}")
    app = create_app(db_path=tmp_path / "audit.db", image_root=tmp_path / "images",
                     evaluation_path=ev, data_key=Fernet.generate_key(), predictor=_Model(),
                     load_note="test", lesions=finder)
    for name, role in (("gus", "grader"), ("pia", "photographer")):
        auth.create_user(app.state.con, name, PW, role, iterations=1000)
    return app


def test_marks_run_on_request_once_and_never_change_the_result(tmp_path):
    finder = _Finder()
    app = _app(tmp_path, finder)
    c = client_for(app, "gus")
    case = upload(c).json()
    assert finder.calls == 0 and case["decision"] == "ROUTINE"      # not run on upload
    before = c.get("/api/encounters/V1").json()

    url = f"/api/cases/{case['case_id']}/lesions"
    assert c.get(url + "/image").status_code == 404
    r = c.get(url)
    assert r.status_code == 200 and r.json()["lesions"][0]["count"] == 7
    assert r.json()["status"] == "experimental"
    assert c.get(url + "/image").headers["content-type"] == "image/jpeg"
    assert c.get(url).json() == r.json() and finder.calls == 1      # kept with the case

    # Seven marks on a ROUTINE eye: the decision is still ROUTINE.
    assert c.get("/api/encounters/V1").json() == before
    assert app.state.con.execute(
        "SELECT COUNT(*) n FROM audit_log WHERE action='lesions'").fetchone()["n"] == 1

    finder.version = "stub-lesions@2"                               # a new model: run again
    assert c.get(url).json()["model"] == "stub-lesions@2" and finder.calls == 2


def test_marks_are_for_graders_only(tmp_path):
    app = _app(tmp_path, _Finder())
    case = upload(client_for(app, "gus")).json()["case_id"]
    pia = client_for(app, "pia")
    assert pia.get(f"/api/cases/{case}/lesions").status_code == 403
    assert pia.get(f"/api/cases/{case}/lesions/image").status_code == 403


def test_no_marks_on_an_ungradable_photo_or_without_a_finder(tmp_path):
    finder = _Finder()
    c = client_for(_app(tmp_path, finder), "gus")
    dark = cv2.imencode(".png", (_fake_fundus() * 0.03).astype(np.uint8))[1].tobytes()
    bad = upload(c, data=dark).json()
    assert bad["quality"]["gradable"] is False
    assert c.get(f"/api/cases/{bad['case_id']}/lesions").status_code == 409 and finder.calls == 0

    (tmp_path / "b").mkdir()
    c = client_for(_app(tmp_path / "b", None), "gus")
    ok = upload(c).json()["case_id"]
    assert c.get(f"/api/cases/{ok}/lesions").status_code == 409
    assert c.get("/api/system").json()["lesions"] is None


def test_the_decision_code_does_not_know_about_lesions():
    here = Path(__file__).parent
    for f in ("encounters.py", "predictor.py", "fhir.py"):
        assert "lesion_model" not in (here / f).read_text(encoding="utf-8"), f


def test_dust_on_the_camera_is_recognised_by_recurring_in_one_place():
    dust = np.array([300.0, 400.0])
    photos = [np.array([dust + d, [100.0 * i, 50.0]]) for i, d in enumerate((-3, 0, 4))]
    photos += [np.empty((0, 2)), np.array([[900.0, 900.0]])]
    spots = lm.recurring_spots(photos)
    assert len(spots) == 1 and np.hypot(*(spots[0] - dust)) < 5
    assert lm.away_from(photos[0], spots) == 1 and lm.away_from(photos[4], spots) == 1
    assert len(lm.recurring_spots(photos[:2])) == 0                 # two eyes are not enough


def test_held_out_report_counts_marks_at_specks_as_false():
    size, f = 100, lm.Frame(0, 0, 100)
    prob = np.stack([_blob((30, 30)) * 0.95] + [np.zeros((size, size))] * 3)
    s = {"healthy": True, "source": "idrid", **lm.score_photo(prob, None, f)}
    sick = {"healthy": False, **lm.score_photo(prob, np.asarray(_blob((30, 30)), np.uint8), f)}
    rep = lm.report([s, sick], {x.key: 0.5 for x in lm.LESIONS}, {"MA": [[30.0, 30.0]]})
    assert rep["healthy_with_any_mark"] == 1 and rep["healthy_with_any_mark_beyond_specks"] == 0
    assert rep["lesions"]["MA"]["found"] == 1


def test_threshold_must_hold_for_every_camera_source():
    # Pooled, 1 of 40 is under the 5% limit; on the second camera it is 1 of 2.
    sick = _rows(lambda t: (10, 9, 9, 10) if t < 0.5 else (5, 5, 5, 10))
    clean = _rows(lambda t: (0, 0, 0, 0)) * 39
    glare = _rows(lambda t: (1 if t < 0.5 else 0, 0, 0, 0))
    assert lm.choose_threshold(sick, clean + glare)[0] < 0.5
    src = ["idrid"] * 38 + ["deepdrid"] * 2
    assert lm.choose_threshold(sick, clean + glare, sources=src)[0] == 0.5


def test_page_always_says_the_marks_are_experimental():
    page = (Path(__file__).parent / "webapp" / "index.html").read_text(encoding="utf-8")
    legend = page[page.index("function legend(mk)"):page.index("function eyeCard(")]
    assert legend.count("Experimental") >= 2                # with marks, and with none
    assert "does not mean a healthy eye" in legend
