"""
Lesion finder: marks the signs of diabetic retinopathy on the photograph.

The DR model gives one answer per photo and cannot say why. This model outlines
four signs, so a grader can check them against the photo:

    MA  microaneurysms     HE  haemorrhages
    EX  hard exudates      SE  cotton-wool spots (soft exudates)

It is an AID TO LOOKING, never a decision. It runs only when a grader asks for
it, it is always labelled experimental, and nothing it finds or misses changes
the referral result: it is not an input to encounters.combine.

    python lesion_model.py --pilot     # one fold, to compare colour pipelines
    python lesion_model.py             # cross-validate, train the final model, test once
    python lesion_model.py --evaluate  # re-measure the saved model
    python lesion_model.py --dust      # what the camera-dust check (camera_dust.py) changes

Data: IDRiD "A. Segmentation" (CC BY 4.0, Porwal et al., 2018): 81 photos with
expert outlines, in the publishers' own split of 54 train / 27 test. EVERY one
of those photos has disease, so a model trained on them alone never learns that
most eyes have nothing to mark. IDRiD's grade-0 photos ("no apparent
retinopathy") are therefore added with empty outlines: the grading training
set's for training, the grading test set's to measure false marks.

Healthy eyes from DeepDRiD (another country, other cameras) are added too. A
first version without them marked 63 of 80 healthy DeepDRiD eyes: lens glare as
cotton-wool spots, the dark macula as a haemorrhage. The patients it was tried
on are now training patients, and the test uses patients it never saw.

Thresholds are chosen on out-of-fold predictions of the training photos and
then frozen; the test photos are used once, for the numbers reported.

Writes:
  checkpoints/lesion_model.pt      weights, thresholds, input fingerprint
  artifacts/lesion_eval.json       cross-validation, held-out test, false marks

Everything above the training section is torch-free except LesionFinder, so the
geometry, the threshold rule and the drawing are unit-tested without torch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from camera_dust import MAX_PHOTOS, contrast_map, find_spots
from preprocessing import _fov_mask, apply_circular_mask, ben_graham

LESION_CHECKPOINT = Path("checkpoints/lesion_model.pt")
LESION_EVAL = Path("artifacts/lesion_eval.json")
SEG_ROOT = Path("idrid/A. Segmentation")
GRADING_ROOT = Path("idrid/B. Disease Grading")
DEEPDRID_ROOT = Path("deepdrid/repo/regular_fundus_images")
CACHE = Path("idrid/lesion_cache")
DEFAULT_ITERS = 2500


@dataclass(frozen=True)
class Lesion:
    key: str
    name: str            # plural, as shown to graders
    looks_like: str
    folder: str          # IDRiD ground-truth folder
    min_area: int        # pixels at 1536 px; smaller marks are noise
    colour: tuple        # BGR; distinguishable with red-green colour blindness
    shape: str           # "ring" | "outline" | "box": never colour alone


LESIONS = (
    Lesion("MA", "Microaneurysms", "tiny red dots", "1. Microaneurysms",
           8, (255, 255, 255), "ring"),
    Lesion("HE", "Haemorrhages", "dark red blots", "2. Haemorrhages",
           20, (255, 200, 0), "outline"),
    Lesion("EX", "Hard exudates", "bright yellow deposits", "3. Hard Exudates",
           12, (60, 255, 120), "outline"),
    Lesion("SE", "Cotton-wool spots", "pale fluffy patches", "4. Soft Exudates",
           60, (255, 80, 255), "box"),
)
N = len(LESIONS)
# Dust on the camera is dark, so only the dark signs can be confused with it.
DARK_SIGNS = ("MA", "HE")
DUST_COLOUR = (190, 190, 190)       # grey; drawn as a broken ring


# ---------------------------------------------------------------------------
# Geometry and input pipeline
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LesionInputConfig:
    """Hashed into the checkpoint: training and serving must agree exactly."""
    image_size: int = 1536          # microaneurysms are 5-10 px here; at 512 they vanish
    colour: str = "rgb"             # "rgb" | "graham" (local contrast; slightly worse in pilots)
    border_frac: float = 0.97
    mean: tuple = (0.485, 0.456, 0.406)
    std: tuple = (0.229, 0.224, 0.225)

    def fingerprint(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True,
                                         default=list).encode()).hexdigest()[:16]


@dataclass(frozen=True)
class Frame:
    """Where the square model input sits in the original photo."""
    x0: int                          # top-left of the square; may be negative (padding)
    y0: int
    side: int


def find_frame(img_bgr: np.ndarray) -> Frame:
    """The smallest centred square holding the whole retina."""
    mask = _fov_mask(img_bgr)
    h, w = mask.shape
    if not mask.any():
        r0, r1, c0, c1 = 0, h, 0, w
    else:
        rows, cols = np.where(mask.any(axis=1))[0], np.where(mask.any(axis=0))[0]
        r0, r1, c0, c1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
    side = int(max(r1 - r0, c1 - c0))
    return Frame(int(c0 - (side - (c1 - c0)) // 2), int(r0 - (side - (r1 - r0)) // 2), side)


def to_square(img: np.ndarray, f: Frame, size: int, interpolation=cv2.INTER_AREA) -> np.ndarray:
    """Original photo (or outline) -> size x size, padded with black, never squashed."""
    h, w = img.shape[:2]
    out = np.zeros((f.side, f.side) + img.shape[2:], img.dtype)
    x1, y1 = max(0, f.x0), max(0, f.y0)
    x2, y2 = min(w, f.x0 + f.side), min(h, f.y0 + f.side)
    out[y1 - f.y0:y2 - f.y0, x1 - f.x0:x2 - f.x0] = img[y1:y2, x1:x2]
    return cv2.resize(out, (size, size), interpolation=interpolation)


def prepare(img_bgr: np.ndarray, cfg: LesionInputConfig, frame: Frame) -> np.ndarray:
    """BGR photo -> RGB uint8 model input."""
    x = to_square(img_bgr, frame, cfg.image_size)
    if cfg.colour == "graham":
        x = ben_graham(x, cfg.image_size / 30)
    x = apply_circular_mask(x, cfg.border_frac)
    return cv2.cvtColor(x, cv2.COLOR_BGR2RGB)


# ---------------------------------------------------------------------------
# Marks: probability map -> separate lesions
# ---------------------------------------------------------------------------

def components(prob: np.ndarray, threshold: float, min_area: int):
    """
    (label image, kept labels, stats, centroids) of the marks at a threshold.
    Marks smaller than min_area are dropped.
    """
    _, lab, stats, cent = cv2.connectedComponentsWithStats(
        (prob >= threshold).astype(np.uint8), connectivity=8)
    keep = [i for i in range(1, len(stats)) if stats[i, cv2.CC_STAT_AREA] >= min_area]
    return lab, keep, stats, cent


def match(prob, truth, threshold: float, min_area: int, tolerance: int = 3) -> dict:
    """
    Lesion-level agreement. A mark is right when it touches a true lesion
    (within `tolerance` px, the uncertainty of a hand-drawn outline); a true
    lesion is found when a mark touches it.
    """
    lab, keep, _, _ = components(prob, threshold, min_area)
    kept = np.isin(lab, keep) if keep else np.zeros(lab.shape, bool)
    if truth is None or not truth.any():
        return {"marks": len(keep), "right": 0, "true": 0, "found": 0}
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tolerance + 1,) * 2)
    near = cv2.dilate(truth.astype(np.uint8), k) > 0
    right = np.intersect1d(np.unique(lab[near & kept]), keep).size
    n_true, tl = cv2.connectedComponents(near.astype(np.uint8), connectivity=8)
    found = np.setdiff1d(np.unique(tl[kept]), [0]).size
    return {"marks": len(keep), "right": int(right), "true": int(n_true - 1), "found": int(found)}


THRESHOLDS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97, 0.98, 0.99,
              0.995, 0.998, 0.999)
MAX_HEALTHY_MARKED = 0.05


def choose_threshold(lesion_rows, healthy_rows, max_healthy=MAX_HEALTHY_MARKED,
                     sources=None) -> tuple[float, dict]:
    """
    One lesion type. rows: per photo, {threshold: match()}. `sources` names the
    camera source of each healthy row; the limit must hold for EACH of them.

    Best balance of lesions found and marks that are right (F1), among the
    thresholds that leave at least 95% of HEALTHY eyes without a mark of this
    type. A finder that marks healthy eyes teaches graders to ignore it.
    """
    best = None
    for t in THRESHOLDS:
        s = summarise([r[t] for r in lesion_rows])
        by = {}
        for r, src in zip(healthy_rows, sources or ["all"] * len(healthy_rows)):
            by.setdefault(src, []).append(r[t]["marks"] > 0)
        marked = max((float(np.mean(v)) for v in by.values()), default=0.0)
        s.update(threshold=t, healthy_marked=marked)
        ok = marked <= max_healthy
        # Eligible thresholds first, then F1; if none is eligible, fewest healthy marks.
        rank = (ok, s["f1"] if ok else -marked)
        if best is None or rank > best[0]:
            best = (rank, s)
    return best[1]["threshold"], best[1]


def summarise(rows) -> dict:
    marks, right = sum(r["marks"] for r in rows), sum(r["right"] for r in rows)
    true, found = sum(r["true"] for r in rows), sum(r["found"] for r in rows)
    p = right / marks if marks else 0.0
    s = found / true if true else 0.0
    return {"true_lesions": true, "found": found, "marks": marks, "right": right,
            "sensitivity": s, "precision": p, "f1": 2 * p * s / (p + s) if p + s else 0.0}


BINS = 512


def pixel_hist(prob: np.ndarray, truth) -> np.ndarray:
    """(2, BINS) counts of lesion / other pixels by probability, for average precision."""
    b = np.minimum((prob * BINS).astype(np.int32), BINS - 1)
    if truth is None:
        return np.stack([np.zeros(BINS, np.int64), np.bincount(b.ravel(), minlength=BINS)])
    return np.stack([np.bincount(b[truth], minlength=BINS),
                     np.bincount(b[~truth], minlength=BINS)])


def average_precision(hist: np.ndarray) -> float:
    """Area under the pixel precision-recall curve (IDRiD challenge metric)."""
    tp, fp = np.cumsum(hist[0][::-1]), np.cumsum(hist[1][::-1])
    if tp[-1] == 0:
        return float("nan")
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / tp[-1]
    return float(np.sum(np.diff(np.concatenate([[0.0], recall])) * precision))


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def split_dust(marks: dict, spots, frame: Frame, size: int) -> tuple[dict, list]:
    """
    (marks without those explained by camera dust, [(x, y, extent)] of the dust).
    `spots`: camera_dust.Spots, or None. A speck marked as two signs counts once.
    """
    out, dust, scale = dict(marks), {}, frame.side / size
    for key in DARK_SIGNS if spots is not None else ():
        lab, keep, stats, cent = marks[key]
        left = []
        for i in keep:
            x, y = cent[i] * scale + [frame.x0, frame.y0]
            extent = float(max(stats[i, 2:4]) * scale)
            speck = spots.speck_at(x, y, extent)
            if speck:
                dust.setdefault(speck, (float(x), float(y), extent))
            else:
                left.append(i)
        out[key] = (lab, left, stats, cent)
    return out, list(dust.values())


def draw(img_bgr: np.ndarray, frame: Frame, size: int, marks: dict, max_side=1400,
         dust=()) -> np.ndarray:
    """
    The photo with every mark outlined, in the photo's own proportions, so the
    web page can switch between the two without anything moving. Outlines are
    drawn AROUND lesions, never over them. `marks`: key -> components();
    `dust`: from split_dust(), shown as broken grey rings, never hidden.
    """
    h, w = img_bgr.shape[:2]
    s = min(1.0, max_side / max(h, w))
    out = cv2.resize(img_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 \
        else img_bgr.copy()
    scale = frame.side / size * s
    thick = max(1, round(max(out.shape[:2]) / 900))

    def pt(x, y):
        return (np.array([x, y], float) * scale + np.array([frame.x0, frame.y0]) * s)

    for les in LESIONS:
        if les.key not in marks:
            continue
        lab, keep, stats, cent = marks[les.key]
        for i in keep:
            x, y, bw, bh = stats[i, :4]
            if les.shape == "ring":
                c = pt(*cent[i])
                r = max(5 * thick, int(max(bw, bh) * scale / 2) + 3 * thick)
                cv2.circle(out, (int(c[0]), int(c[1])), r, les.colour, thick, cv2.LINE_AA)
                continue
            if les.shape == "box":
                a, b = pt(x, y) - 3 * thick, pt(x + bw, y + bh) + 3 * thick
                cv2.rectangle(out, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                              les.colour, thick, cv2.LINE_AA)
                continue
            pad = 4
            sub = (lab[max(0, y - pad):y + bh + pad, max(0, x - pad):x + bw + pad] == i)
            sub = cv2.dilate(sub.astype(np.uint8), np.ones((5, 5), np.uint8))
            for c in cv2.findContours(sub, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
                p = (c[:, 0, :] + [max(0, x - pad), max(0, y - pad)]) * scale \
                    + np.array([frame.x0, frame.y0]) * s
                cv2.polylines(out, [np.round(p).astype(np.int32)], True, les.colour, thick,
                              cv2.LINE_AA)
    for x, y, extent in dust:
        r = max(6 * thick, int(extent * s / 2) + 4 * thick)
        for a in range(0, 360, 60):
            cv2.ellipse(out, (int(x * s), int(y * s)), (r, r), 0, a, a + 35, DUST_COLOUR, thick,
                        cv2.LINE_AA)
    return out


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Serving
# ---------------------------------------------------------------------------

class LesionFinder:
    """Loads checkpoints/lesion_model.pt and marks one BGR photo."""

    # Outlines were tested on photos from one clinic only, and there is no
    # second open set with the same outlines and a licence that fits here.
    status = "experimental"

    def __init__(self, path=LESION_CHECKPOINT, device=None):
        import torch
        self.torch = torch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ck = torch.load(path, map_location=self.device, weights_only=False)
        if ck.get("task") != "lesions":
            raise RuntimeError(f"{path} is not a lesion checkpoint.")
        self.cfg = LesionInputConfig(**{k: tuple(v) if isinstance(v, list) else v
                                        for k, v in ck["input"].items()})
        if self.cfg.fingerprint() != ck.get("input_fingerprint"):
            raise RuntimeError(f"Lesion checkpoint {path}: input fingerprint does not match "
                               f"its own stored config.")
        self.thresholds = {k: float(v) for k, v in ck["thresholds"].items()}
        self.net = build_net(pretrained=False)
        self.net.load_state_dict(ck["state_dict"])
        self.net.to(self.device).eval()
        self.version = f"{ck.get('backbone', '?')}-lesions@{file_sha256(path)[:8]}"
        self.lock = threading.Lock()

    def probabilities(self, img_bgr: np.ndarray, frame: Frame) -> np.ndarray:
        """(4, size, size) probabilities, in LESIONS order."""
        x = prepare(img_bgr, self.cfg, frame)
        with self.lock:
            return predict_map(self.net, x, self.cfg, self.device)

    def assess(self, img_bgr: np.ndarray, spots=None) -> dict:
        """
        {"lesions": [{key, name, looks_like, count}], "dust": [(x, y, extent)], "overlay": BGR, ...}
        `spots`: dust known on this camera (camera_dust.find_spots), if any.
        """
        frame = find_frame(img_bgr)
        prob = self.probabilities(img_bgr, frame)
        marks = {les.key: components(prob[i], self.thresholds[les.key], les.min_area)
                 for i, les in enumerate(LESIONS)}
        marks, dust = split_dust(marks, spots, frame, self.cfg.image_size)
        return {"lesions": [{"key": les.key, "name": les.name, "looks_like": les.looks_like,
                             "count": len(marks[les.key][1])} for les in LESIONS],
                "dust": dust, "status": self.status, "model": self.version,
                "overlay": draw(img_bgr, frame, self.cfg.image_size, marks, dust=dust)}


_default = {"loaded": False, "finder": None, "note": ""}
_default_lock = threading.Lock()


def default_lesions():
    """The service's lesion finder (DR_LESION_CHECKPOINT or checkpoints/lesion_model.pt), or None."""
    with _default_lock:
        if not _default["loaded"]:
            path = Path(os.environ.get("DR_LESION_CHECKPOINT") or LESION_CHECKPOINT)
            finder, note = None, ""
            if not path.exists():
                note = f"No lesion finder at {path}."
            else:
                try:
                    finder = LesionFinder(path)
                    note = (f"Lesion finder {finder.version} (experimental): runs on request "
                            f"and never changes a decision.")
                except ImportError:
                    note = "PyTorch is not installed: no lesion finder."
            _default.update(loaded=True, finder=finder, note=note)
        return _default["finder"]


def default_lesions_note() -> str:
    default_lesions()
    return _default["note"]


def reset_default_lesions() -> None:
    with _default_lock:
        _default.update(loaded=False, finder=None, note="")


# ---------------------------------------------------------------------------
# Network (needs torch)
# ---------------------------------------------------------------------------

def build_net(pretrained: bool = True):
    """U-Net on an ImageNet efficientnet_b0; one output per lesion type."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

    def block(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o),
                             nn.ReLU(inplace=True),
                             nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o),
                             nn.ReLU(inplace=True))

    class LesionNet(nn.Module):
        def __init__(self):
            super().__init__()
            f = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT if pretrained else None).features
            # Encoder stages ending at strides 2, 4, 8, 16, 32.
            self.enc = nn.ModuleList([f[0:2], f[2:3], f[3:4], f[4:6], f[6:8]])
            ch = [16, 24, 40, 112, 320]
            dec = [160, 80, 48, 32]
            up_in = [ch[4], *dec[:-1]]
            self.dec = nn.ModuleList(block(u + s, d) for u, s, d in zip(up_in, ch[3::-1], dec))
            # Full resolution, with the input itself: microaneurysms are a few pixels.
            self.last = nn.Sequential(nn.Conv2d(dec[-1] + 3, 16, 3, padding=1, bias=False),
                                      nn.BatchNorm2d(16), nn.ReLU(inplace=True),
                                      nn.Conv2d(16, N, 1))
            nn.init.constant_(self.last[-1].bias, -4.0)      # lesions are rare

        def forward(self, x):
            skips, h = [], x
            for e in self.enc:
                h = e(h)
                skips.append(h)
            h = skips.pop()
            for d in self.dec:
                s = skips.pop()
                h = d(torch.cat([F.interpolate(h, size=s.shape[-2:], mode="nearest"), s], 1))
            h = F.interpolate(h, size=x.shape[-2:], mode="bilinear", align_corners=False)
            return self.last(torch.cat([h, x], 1))

    return LesionNet()


def _normalise(x_uint8, cfg, device):
    """(B, H, W, 3) uint8 tensor -> normalised (B, 3, H, W) float."""
    import torch
    # contiguous(): permute alone leaves a channels-last layout, 4x slower to train on here.
    x = x_uint8.to(device).permute(0, 3, 1, 2).contiguous().float().div_(255)
    mean = torch.tensor(cfg.mean, device=device).view(1, 3, 1, 1)
    std = torch.tensor(cfg.std, device=device).view(1, 3, 1, 1)
    return (x - mean) / std


def predict_map(net, rgb: np.ndarray, cfg, device) -> np.ndarray:
    import torch
    with torch.no_grad(), torch.autocast(device.type, enabled=device.type == "cuda"):
        out = net(_normalise(torch.from_numpy(rgb).unsqueeze(0), cfg, device))
    p = torch.sigmoid(out.float())[0].cpu().numpy()
    # Nothing outside the retina, whatever the network says there.
    return p * (rgb.max(axis=2) > 0)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def _truth_path(root: Path, split: str, stem: str, les: Lesion) -> Path:
    return root / "2. All Segmentation Groundtruths" / split / les.folder / f"{stem}_{les.key}.tif"


def list_photos(split: str) -> list[dict]:
    """Outlined photos and healthy (grade-0) photos of "a. Training Set" / "b. Testing Set"."""
    import pandas as pd
    out = [{"id": f"seg_{p.stem}", "path": p, "split": split, "stem": p.stem, "healthy": False,
            "source": "idrid", "patient": f"seg_{p.stem}"}
           for p in sorted((SEG_ROOT / "1. Original Images" / split).glob("*.jpg"))]
    df = pd.read_csv("idrid/labels.csv")
    df = df[(df["diagnosis"] == 0) & df["filename"].str.contains(split, regex=False)]
    return out + [{"id": f"healthy_{split[0]}_{Path(f).stem}", "path": GRADING_ROOT / f,
                   "split": split, "stem": Path(f).stem, "healthy": True, "source": "idrid",
                   "patient": f"healthy_{f}"} for f in df["filename"]]


def deepdrid_patients(n_seen=80) -> dict:
    """
    {"train": healthy patients for training, "healthy"/"referable": test photos}.

    One human-rated-gradable photo per patient. The first `n_seen` of each group
    are the ones the first version was tried on: those healthy patients train
    this version, those referable ones are dropped, and only the rest test it.
    """
    import pandas as pd
    df = pd.read_csv("deepdrid/labels.csv")
    good = df[df["human_quality"] == 1]
    one = good.groupby("patient_id").sample(1, random_state=0)
    well, sick = one[one["diagnosis"] == 0], one[one["diagnosis"] >= 2]
    seen_w, seen_s = well.sample(n_seen, random_state=0), sick.sample(n_seen, random_state=0)
    train = good[(good["diagnosis"] == 0) & good["patient_id"].isin(seen_w["patient_id"])]
    return {"train": train.groupby(["patient_id", "eye"]).sample(1, random_state=0),
            "healthy": well.drop(seen_w.index), "referable": sick.drop(seen_s.index)}


def list_deepdrid_healthy() -> list[dict]:
    return [{"id": f"deepdrid_{Path(r.filename).stem}", "path": DEEPDRID_ROOT / r.filename,
             "split": "a. Training Set", "stem": Path(r.filename).stem, "healthy": True,
             "source": "deepdrid", "patient": r.patient_id}
            for r in deepdrid_patients()["train"].itertuples()]


def load_photo(rec: dict, cfg: LesionInputConfig) -> dict:
    """
    Adds "x" ((S, S, 3) RGB uint8) and "y" ((S, S) uint8, one bit per lesion
    type; None when healthy). Both are memory-mapped from a disk cache, so
    training needs little RAM: this shares a workstation with other work.
    """
    d = CACHE / cfg.fingerprint()
    d.mkdir(parents=True, exist_ok=True)
    fx, fy, ff = (d / f"{rec['id']}{s}.npy" for s in ("", "_y", "_frame"))
    if not (fx.exists() and ff.exists()) or not (rec["healthy"] or fy.exists()):
        img = cv2.imread(str(rec["path"]), cv2.IMREAD_COLOR)
        frame = find_frame(img)
        if not rec["healthy"]:
            y = np.zeros((cfg.image_size, cfg.image_size), np.uint8)
            for i, les in enumerate(LESIONS):
                p = _truth_path(SEG_ROOT, rec["split"], rec["stem"], les)
                if not p.exists():
                    continue                         # this type is absent from this photo
                m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
                if m is None or m.shape != img.shape[:2]:
                    raise RuntimeError(f"Unreadable or mismatched outline: {p}")
                # Area-averaged, then any quarter-covered pixel: a 10 px
                # microaneurysm must survive the resize.
                m = to_square((m > 0).astype(np.uint8) * 255, frame, cfg.image_size) >= 64
                y |= m.astype(np.uint8) << i
            np.save(fy, y)
        np.save(fx, prepare(img, cfg, frame))
        np.save(ff, np.array([frame.x0, frame.y0, frame.side]))
    return {**rec, "frame": Frame(*np.load(ff).tolist()), "x": np.load(fx, mmap_mode="r"),
            "y": None if rec["healthy"] else np.load(fy, mmap_mode="r")}


def bits(y) -> np.ndarray:
    """(..., ) uint8 -> (N, ...) bool, one plane per lesion type."""
    return np.stack([(y >> i) & 1 for i in range(N)]).astype(bool)


def load_all(recs, cfg) -> list[dict]:
    with ThreadPoolExecutor(3) as ex:
        return list(ex.map(lambda r: load_photo(r, cfg), recs))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def _sampler(photos, crop: int, rng):
    """
    Endless (x, y) crops: half around lesions, a third from healthy eyes. A
    pilot with a fifth from healthy eyes marked 27 of 33 of them.
    """
    sick = [p for p in photos if not p["healthy"]]
    healthy = [[p for p in photos if p["healthy"] and p["source"] == s]
               for s in sorted({p["source"] for p in photos})]
    healthy = [h for h in healthy if h]               # each camera source equally often
    # Lesion pixels per type, so rare types (cotton-wool spots) are not starved.
    where = [[] for _ in range(N)]
    for p in sick:
        for k, plane in enumerate(bits(np.asarray(p["y"]))):
            if plane.any():
                where[k].append((p, np.argwhere(plane).astype(np.int16)))
    size = photos[0]["x"].shape[0]

    def one(c):
        u = rng.random()
        if u < 0.5:
            pool = where[rng.integers(N)]
            p, pix = pool[rng.integers(len(pool))]
            cy, cx = pix[rng.integers(len(pix))].astype(int) + rng.integers(-c // 3, c // 3, 2)
        else:
            pool = sick if u < 0.65 or not healthy else healthy[rng.integers(len(healthy))]
            p = pool[rng.integers(len(pool))]
            cy, cx = rng.integers(c // 2, size - c // 2, 2)
        y0, x0 = int(np.clip(cy - c // 2, 0, size - c)), int(np.clip(cx - c // 2, 0, size - c))
        x = np.asarray(p["x"][y0:y0 + c, x0:x0 + c])
        y = np.zeros((N, c, c), bool) if p["y"] is None else bits(p["y"][y0:y0 + c, x0:x0 + c])
        k = int(rng.integers(4))
        x, y = np.rot90(x, k), np.rot90(y, k, (1, 2))
        if rng.random() < 0.5:
            x, y = x[:, ::-1], y[:, :, ::-1]
        return x, y

    def batch(n):
        # One random zoom per batch: lesions differ in size between cameras.
        c = int(crop * rng.uniform(0.75, 1.3)) // 32 * 32
        xs, ys = zip(*(one(c) for _ in range(n)))
        return np.stack(xs).copy(), np.stack(ys).copy()
    return batch


def train_net(photos, cfg, device, iters, seed, crop=512, batch=8, lr=1e-3, tag=""):
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = build_net().to(device)
    enc = list(net.enc.parameters())
    ids = {id(p) for p in enc}
    rest = [p for p in net.parameters() if id(p) not in ids]
    opt = torch.optim.AdamW([{"params": enc, "lr": lr * 0.3}, {"params": rest, "lr": lr}],
                            weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, [lr * 0.3, lr], total_steps=iters,
                                                pct_start=0.1)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")
    make = _sampler(photos, crop, rng)
    net.train()
    t0, run = time.time(), 0.0
    # The next batch is cut while the GPU works on this one.
    with ThreadPoolExecutor(1) as ex:
        nxt = ex.submit(make, batch)
        for it in range(1, iters + 1):
            xb, yb = nxt.result()
            nxt = ex.submit(make, batch)
            x = _normalise(torch.from_numpy(xb), cfg, device)
            y = torch.from_numpy(yb).to(device).float()
            if x.shape[-1] != crop:
                x = F.interpolate(x, size=crop, mode="bilinear", align_corners=False)
                y = (F.interpolate(y, size=crop, mode="bilinear", align_corners=False)
                     > 0.35).float()
            # Per-photo colour and exposure shifts: other cameras.
            x = x * (1 + 0.25 * (torch.rand(len(x), 3, 1, 1, device=device) - 0.5)) \
                + 0.4 * (torch.rand(len(x), 3, 1, 1, device=device) - 0.5)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                z = net(x)
            z = z.float()
            # Plain cross-entropy: adding a Dice term made every mark ">0.99",
            # leaving no usable cut-off between lesions and look-alikes.
            loss = F.binary_cross_entropy_with_logits(z, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run += float(loss.detach())
            if it % 500 == 0:
                print(f"    {tag} {it}/{iters}  loss {run / 500:.5f}  {time.time() - t0:.0f}s",
                      flush=True)
                run = 0.0
    return net.eval()


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def centres(prob, frame: Frame, threshold: float, min_area: int) -> np.ndarray:
    """(n, 2) mark centres in the ORIGINAL photo's pixels, i.e. on the camera's sensor."""
    _, keep, _, cent = components(prob, threshold, min_area)
    return cent[keep].reshape(-1, 2) * frame.side / prob.shape[0] + [frame.x0, frame.y0]


def recurring_spots(per_photo, radius=15.0, min_photos=3) -> np.ndarray:
    """
    Places on the sensor marked in several DIFFERENT healthy eyes. No two eyes
    share anatomy at a fixed pixel; dust on the camera is there in all of them
    and looks exactly like a microaneurysm. per_photo: centres() of each photo.
    """
    out = []
    for pts in per_photo:
        for c in pts:
            hits = [q[np.hypot(*(q - c).T) <= radius] for q in per_photo if len(q)]
            hits = [h for h in hits if len(h)]
            if len(hits) >= min_photos and not any(np.hypot(*(c - o)) <= radius for o in out):
                out.append(np.concatenate(hits).mean(axis=0))
    return np.array(out).reshape(-1, 2)


def away_from(pts, spots, radius=15.0) -> int:
    """How many marks are NOT at a known camera speck."""
    if not len(spots):
        return len(pts)
    return int(sum(np.hypot(*(spots - p).T).min() > radius for p in pts))


SPOT_THRESHOLD = 0.3


def score_photo(prob, y, frame) -> dict:
    """Everything the threshold rule and the reports need from one photo."""
    out = {"hist": [], "match": []}
    if y is None:
        out["centres"] = [{t: centres(prob[i], frame, t, les.min_area)
                           for t in {*THRESHOLDS, SPOT_THRESHOLD}} for i, les in enumerate(LESIONS)]
    y = None if y is None else bits(np.asarray(y))
    for i, les in enumerate(LESIONS):
        t = None if y is None else y[i]
        out["hist"].append(pixel_hist(prob[i], t))
        out["match"].append({th: match(prob[i], t, th, les.min_area) for th in THRESHOLDS})
    return out


def score_photos(net, photos, cfg, device) -> list[dict]:
    out = []
    with ThreadPoolExecutor(4) as ex:
        for i in range(0, len(photos), 8):           # few maps in memory at once
            jobs = [(p, ex.submit(score_photo, predict_map(net, np.array(p["x"]), cfg, device),
                                  p["y"], p["frame"])) for p in photos[i:i + 8]]
            out += [{"id": p["id"], "healthy": p["healthy"], "source": p["source"], **j.result()} for p, j in jobs]
    return out


def fit_thresholds(scored) -> tuple[dict, dict, dict]:
    """(thresholds, report, camera specks): specks do not count against a threshold."""
    thr, rep, specks = {}, {}, {}
    for i, les in enumerate(LESIONS):
        sick = [s["match"][i] for s in scored if not s["healthy"]]
        src = [s["source"] for s in scored if s["healthy"]]
        healthy = [s["centres"][i] for s in scored if s["healthy"]]
        # Specks only where one fixed camera took every photo (IDRiD).
        spots = specks[les.key] = recurring_spots(
            [c[SPOT_THRESHOLD] for c, o in zip(healthy, src) if o == "idrid"])
        well = [{t: {"marks": away_from(c[t], spots if o == "idrid" else [])} for t in THRESHOLDS}
                for c, o in zip(healthy, src)]
        thr[les.key], rep[les.key] = choose_threshold(sick, well, sources=src)
        rep[les.key]["average_precision"] = average_precision(
            sum(s["hist"][i] for s in scored if not s["healthy"]))
        t = thr[les.key]
        rep[les.key].update(healthy_marked=sum(r[t]["marks"] > 0 for r in well),
                            healthy_marked_with_specks=sum(len(c[t]) > 0 for c in healthy),
                            camera_specks=len(spots),
                            healthy_marked_by_source={o: [
                                int(sum(r[t]["marks"] > 0 for r, q in zip(well, src) if q == o)),
                                src.count(o)] for o in sorted(set(src))})
    return thr, rep, {k: v.round(1).tolist() for k, v in specks.items()}


def _ci(values_fn, n, n_boot=1000, seed=0) -> dict:
    """Percentile interval, resampling PHOTOS (lesions in one photo are not independent)."""
    rng = np.random.default_rng(seed)
    v = [values_fn(rng.integers(0, n, n)) for _ in range(n_boot)]
    v = [x for x in v if np.isfinite(x)]
    if not v:
        return {"lo": None, "hi": None}
    return {"lo": float(np.percentile(v, 2.5)), "hi": float(np.percentile(v, 97.5))}


def report(scored, thr, specks=None) -> dict:
    """
    Held-out numbers at the frozen thresholds. EVERY mark on a healthy eye
    counts as false, camera specks included: a grader sees them all. How many
    eyes were marked only at a speck known from training is reported beside it.
    """
    sick, well = [s for s in scored if not s["healthy"]], [s for s in scored if s["healthy"]]
    out = {"n_outlined": len(sick), "n_healthy": len(well), "lesions": {}}
    for i, les in enumerate(LESIONS):
        t = thr[les.key]
        rows = [s["match"][i][t] for s in sick]
        hists = [s["hist"][i] for s in sick]
        r = summarise(rows)
        r["threshold"] = t
        r["average_precision"] = average_precision(sum(hists))
        r["average_precision_ci"] = _ci(
            lambda ix: average_precision(sum(hists[j] for j in ix)), len(sick))
        r["sensitivity_ci"] = _ci(lambda ix: summarise([rows[j] for j in ix])["sensitivity"], len(sick))
        r["precision_ci"] = _ci(lambda ix: summarise([rows[j] for j in ix])["precision"], len(sick))
        r["healthy_marked"] = sum(s["match"][i][t]["marks"] > 0 for s in well)
        spots = np.array((specks or {}).get(les.key) or []).reshape(-1, 2)
        r["healthy_marked_beyond_specks"] = sum(
            away_from(s["centres"][i][t], spots) > 0 for s in well)
        # The question a grader asks first: is this sign here at all?
        r["photos_with"] = sum(x["true"] > 0 for x in rows)
        r["photos_with_found"] = sum(x["true"] > 0 and x["right"] > 0 for x in rows)
        r["photos_without"] = sum(x["true"] == 0 for x in rows)
        r["photos_without_marked"] = sum(x["true"] == 0 and x["marks"] > 0 for x in rows)
        out["lesions"][les.key] = r
    anymark = [any(s["match"][i][thr[les.key]]["marks"] for i, les in enumerate(LESIONS))
               for s in well]
    out["healthy_with_any_mark"] = int(sum(anymark))
    out["healthy_with_any_mark_beyond_specks"] = sum(any(away_from(
        s["centres"][i][thr[les.key]], np.array((specks or {}).get(les.key) or []).reshape(-1, 2))
        for i, les in enumerate(LESIONS)) for s in well)
    return out


def other_camera_check(finder: LesionFinder) -> dict:
    """
    No outlines exist for DeepDRiD. What can be checked there: eyes graded
    healthy should get no marks, and eyes graded referable should. Patients the
    finder never saw, one photo each.
    """
    pats, out = deepdrid_patients(), {}
    for name in ("healthy", "referable"):
        with ThreadPoolExecutor(4) as ex:
            imgs = ex.map(lambda f: cv2.imread(str(DEEPDRID_ROOT / f)), pats[name]["filename"])
            res = [{x["key"]: x["count"] for x in finder.assess(im)["lesions"]} for im in imgs]
        out[name] = {"n": len(res), "any_mark": sum(any(r.values()) for r in res),
                     "by_type": {les.key: sum(r[les.key] > 0 for r in res) for les in LESIONS}}
    return out


def dust_check(finder: LesionFinder) -> dict:
    """
    The finder with and without camera_dust.py, on the held-out photos. Each
    photo is compared with the 20 nearest others in its set, as in a clinic.
    The dust limits were set on TRAINING photos only.
    """
    def spots_for(maps, shapes, i):
        near = sorted((j for j in range(len(maps)) if j != i and shapes[j] == shapes[i]),
                      key=lambda j: abs(j - i))[:MAX_PHOTOS]
        return find_spots([maps[j] for j in near], shapes[i])

    def mapped(paths):
        with ThreadPoolExecutor(6) as ex:
            out = list(ex.map(lambda p: (lambda im: (contrast_map(im), im.shape[:2]))(
                cv2.imread(str(p))), paths))
        return [m for m, _ in out], [s for _, s in out]

    def marked(paths, spots):
        """Per photo: (marks without the check, marks with it, dust specks)."""
        with ThreadPoolExecutor(4) as ex:
            for im, sp in zip(ex.map(lambda p: cv2.imread(str(p)), paths), spots):
                a = finder.assess(im, sp)
                n = sum(x["count"] for x in a["lesions"])
                yield (sum(x["count"] for x in finder.assess(im)["lesions"]) if a["dust"] else n,
                       n, len(a["dust"]))

    def tally(rows):
        rows = list(rows)
        return {"n": len(rows), "marked_before": sum(b > 0 for b, _, _ in rows),
                "marked_after": sum(a > 0 for _, a, _ in rows),
                "with_dust": sum(d > 0 for *_, d in rows)}

    out, split = {}, "b. Testing Set"
    # IDRiD healthy eyes, among all of the test set's photos in their own order.
    every = sorted((GRADING_ROOT / "1. Original Images" / split).glob("*.jpg"))
    maps, shapes = mapped(every)
    recs = list_photos(split)
    at = {p.name: i for i, p in enumerate(every)}
    well = [r["path"] for r in recs if r["healthy"]]
    spots = [spots_for(maps, shapes, at[Path(p).name]) for p in well]
    out["idrid_healthy"] = tally(marked(well, spots)) | {
        "photos_from_dusty_camera": sum(bool(s.boxes) for s in spots)}

    # Outlined photos: is a mark on a true lesion ever called dust?
    sick = [r["path"] for r in recs if not r["healthy"]]
    m2, s2 = mapped(sick)
    sp2 = [spots_for(m2, s2, i) for i in range(len(sick))]
    on_true = []                    # each speck called dust: is it on a red lesion's outline?
    for r, sp in zip([r for r in recs if not r["healthy"]], sp2):
        red = [cv2.imread(str(f), cv2.IMREAD_UNCHANGED) for les in LESIONS if les.key in DARK_SIGNS
               and (f := _truth_path(SEG_ROOT, split, r["stem"], les)).exists()]
        red = np.any([(t if t.ndim == 2 else t.max(axis=2)) > 0 for t in red], axis=0)
        for x, y, e in finder.assess(cv2.imread(str(r["path"])), sp)["dust"]:
            q = int(e / 2) + 8
            on_true.append(bool(red[max(0, int(y) - q):int(y) + q, max(0, int(x) - q):int(x) + q].any()))
    out["idrid_outlined"] = tally(marked(sick, sp2)) | {
        "specks": len(on_true), "specks_on_true_lesion": sum(on_true)}

    # Those photos came from a clean camera, so also ask it of every true lesion
    # outlined for training, on the dusty camera of the healthy eyes above.
    dusty = [s for s in spots if s.boxes][:10]
    n = hit = 0
    for r in list_photos("a. Training Set"):
        for les in LESIONS:
            f = _truth_path(SEG_ROOT, "a. Training Set", r["stem"], les)
            if r["healthy"] or les.key not in DARK_SIGNS or not f.exists():
                continue
            t = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
            t = (t if t.ndim == 2 else t.max(axis=2)) > 0
            _, _, st, c = cv2.connectedComponentsWithStats(t.astype(np.uint8))
            for sp in dusty:
                n += len(st) - 1
                hit += sum(bool(sp.speck_at(*c[i], max(st[i, 2:4]))) for i in range(1, len(st)))
    out["true_lesions_on_dusty_camera"] = {"n": n, "called_dust": hit, "cameras": len(dusty)}

    # Other cameras: nothing should change where there is no dust.
    pats = deepdrid_patients()
    for name in ("healthy", "referable"):
        paths = [DEEPDRID_ROOT / f for f in pats[name]["filename"]]
        m3, s3 = mapped(paths)
        sp = [spots_for(m3, s3, i) for i in range(len(paths))]
        out[f"deepdrid_{name}"] = tally(marked(paths, sp)) | {
            "checked": sum(s.checked for s in sp), "photos_from_dusty_camera": sum(bool(s.boxes) for s in sp)}
    return out


def _print(rep):
    print(f"    {'':<20}{'AP':>6}{'found':>16}{'marks right':>16}{'healthy marked':>17}")
    for les in LESIONS:
        r = rep["lesions"][les.key]
        print(f"    {les.name:<20}{r['average_precision']:>6.3f}"
              f"{r['found']:>7}/{r['true_lesions']:<5}{r['sensitivity']:>4.0%}"
              f"{r['right']:>6}/{r['marks']:<5}{r['precision']:>4.0%}"
              f"{r['healthy_marked']:>10}/{rep['n_healthy']}")
    print(f"    Healthy eyes with any mark: {rep['healthy_with_any_mark']}/{rep['n_healthy']}")


def folds_of(photos, k, seed):
    """
    Fold per photo: a patient's photos stay together, and healthy photos of each
    source and cotton-wool spots (rare) are spread evenly.
    """
    from sklearn.model_selection import StratifiedGroupKFold
    strat = [{"idrid": 2, "deepdrid": 3}[p["source"]] if p["healthy"]
             else int((np.asarray(p["y"]) & 8).any()) for p in photos]
    f = np.zeros(len(photos), int)
    for i, (_, te) in enumerate(StratifiedGroupKFold(k, shuffle=True, random_state=seed)
                                .split(photos, strat, [p["patient"] for p in photos])):
        f[te] = i
    return f


def save_checkpoint(path: Path, net, cfg, thresholds, iters, seed) -> None:
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"task": "lesions", "backbone": "efficientnet_b0-unet",
                "state_dict": net.state_dict(), "input": asdict(cfg),
                "input_fingerprint": cfg.fingerprint(), "thresholds": thresholds,
                "iters": iters, "seed": seed}, path)


def cross_validate(photos, cfg, device, iters, k, seed, only=None) -> tuple[list[dict], object]:
    """(scores of every photo by a model that did not train on it, last fold's model)."""
    fold, scored = folds_of(photos, k, seed), []
    for i in range(k) if only is None else [only]:
        net = train_net([p for p, f in zip(photos, fold) if f != i], cfg, device, iters,
                        seed + i, tag=f"fold {i + 1}/{k}")
        scored += score_photos(net, [p for p, f in zip(photos, fold) if f == i], cfg, device)
    return scored, net


def main(argv=None):
    from model import get_device

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--image-size", type=int, default=1536)
    ap.add_argument("--colour", choices=["graham", "rgb"], default="rgb")
    ap.add_argument("--iters", type=int, default=DEFAULT_ITERS)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pilot", action="store_true",
                    help="fold 1 only; saves its model next to --out as *_pilot.pt")
    ap.add_argument("--evaluate", action="store_true", help="re-measure the saved model")
    ap.add_argument("--dust", action="store_true", help="measure the camera-dust check only")
    ap.add_argument("--out", default=str(LESION_CHECKPOINT))
    ap.add_argument("--eval-out", default=str(LESION_EVAL))
    args = ap.parse_args(argv)
    device = get_device()
    out, eval_out = Path(args.out), Path(args.eval_out)

    if args.dust:
        finder = LesionFinder(out)
        rep = json.loads(eval_out.read_text())
        if rep.get("checkpoint_sha256") != file_sha256(out):
            raise SystemExit(f"{eval_out} is for a different checkpoint. Run --evaluate first.")
        rep["dust_check"] = dust_check(finder)
        print(json.dumps(rep["dust_check"], indent=2, default=int))
        eval_out.write_text(json.dumps(rep, indent=2, default=int))
        return rep

    if args.evaluate:
        cfg = LesionFinder(out).cfg
        rep = json.loads(eval_out.read_text()) if eval_out.exists() else {}
    else:
        cfg = LesionInputConfig(image_size=args.image_size, colour=args.colour)
        t0 = time.time()
        photos = load_all(list_photos("a. Training Set") + list_deepdrid_healthy(), cfg)
        sick = [p for p in photos if not p["healthy"]]
        print(f"  Training photos: {len(sick)} outlined, {len(photos) - len(sick)} healthy "
              f"({time.time() - t0:.0f}s)", flush=True)
        scored, fold_net = cross_validate(photos, cfg, device, args.iters, args.folds, args.seed,
                                          only=0 if args.pilot else None)
        thr, cv, specks = fit_thresholds(scored)
        print("\n  Out-of-fold, training photos")
        n_well = sum(s["healthy"] for s in scored)
        _print({"n_healthy": n_well, "lesions": cv, "healthy_with_any_mark": sum(
            any(s["match"][i][thr[les.key]]["marks"] for i, les in enumerate(LESIONS))
            for s in scored if s["healthy"])})
        for les in LESIONS:
            r = cv[les.key]
            print(f"    {les.key} cut-off {r['threshold']}, {r['camera_specks']} camera specks; "
                  f"healthy eyes marked {r['healthy_marked_with_specks']} counting specks; "
                  f"by source {r['healthy_marked_by_source']}")
        if args.pilot:
            save_checkpoint(out.with_name(out.stem + "_pilot.pt"), fold_net, cfg, thr,
                            args.iters, args.seed)
            return cv
        net = train_net(photos, cfg, device, args.iters, args.seed, tag="final")
        save_checkpoint(out, net, cfg, thr, args.iters, args.seed)
        rep = {"input": asdict(cfg), "iters": args.iters, "seed": args.seed,
               "n_train_outlined": len(sick), "n_train_healthy": {
                   s: sum(p["healthy"] and p["source"] == s for p in photos)
                   for s in ("idrid", "deepdrid")},
               "cross_validation": {"folds": args.folds, "n_healthy": n_well,
                                    "lesions": cv}, "camera_specks": specks}

    finder = LesionFinder(out)
    test = load_all(list_photos("b. Testing Set"), cfg)
    rep["test"] = report(score_photos(finder.net, test, cfg, finder.device),
                         finder.thresholds, rep.get("camera_specks"))
    rep["dust_check"] = dust_check(finder)
    rep["checkpoint_sha256"], rep["status"] = file_sha256(out), finder.status
    print("\n  Held-out test photos (publishers' split)")
    _print(rep["test"])
    if Path("deepdrid/labels.csv").exists():
        rep["other_camera"] = oc = other_camera_check(finder)
        print("\n  DeepDRiD (another country and camera; no outlines there)")
        for k, r in oc.items():
            print(f"    {k:<10} any mark {r['any_mark']}/{r['n']}   by type {r['by_type']}")
    eval_out.parent.mkdir(parents=True, exist_ok=True)
    eval_out.write_text(json.dumps(rep, indent=2, default=int))
    print(f"\n  Wrote {out} and {eval_out}")
    return rep


if __name__ == "__main__":
    main()
