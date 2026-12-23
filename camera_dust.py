"""
camera_dust.py -- find dust on a fundus camera from its own recent photos.

WHY: a speck of dust on the lens or sensor is a small, dark, round dot. That is
also what a microaneurysm or a dot bleed looks like, and in ONE photo nobody can
tell them apart. Across photos it is easy: dust stays at the same pixel in every
patient, and no two eyes have a lesion at the same pixel.

HOW: line up recent photos of DIFFERENT patients from the same camera. A place
that is darker than its surroundings in at least 80% of them is dust. This uses
the photos themselves, not the lesion finder's marks, so it needs few photos and
does not depend on which cases a grader chose to look at.

It fails safe. With too few photos, a camera that was just cleaned, photos that
were cropped by hand, or two cameras mixed under one name, nothing lines up and
nothing is called dust. A mark that IS called dust is still shown to the grader,
in grey: a real lesion can sit on top of a speck.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import threading

import cv2
import numpy as np

MAP_SIDE = 1072          # long side of the maps; a speck is 3-10 px wide here
MIN_PHOTOS = 10          # fewer patients than this: no opinion
MAX_PHOTOS = 20          # only the most recent: dust moves, and cameras get cleaned
MIN_SHARE = 0.8          # dark in at least this share of the photos...
MIN_CONTRAST = 0.03      # ...by at least this fraction of the local brightness
REACH = 3                # map px around a speck that still count as the speck


@dataclass(frozen=True)
class Spots:
    """Dust found on one camera."""
    n_photos: int                    # patients compared
    labels: np.ndarray | None        # map-sized; 0 = clean, i = speck i (with REACH)
    boxes: tuple = ()                # (x, y, w, h) per speck, original pixels
    scale: float = 1.0               # original px per map px

    @property
    def checked(self) -> bool:
        return self.n_photos >= MIN_PHOTOS

    def speck_at(self, x: float, y: float, extent: float) -> int:
        """
        The speck (1, 2, ...) that explains a mark centred at (x, y), `extent` px
        across (original pixels); 0 if none. A mark much larger than the speck
        is not explained by it.
        """
        if self.labels is None or not self.boxes:
            return 0
        h, w = self.labels.shape
        c, r = int(x / self.scale), int(y / self.scale)
        i = int(self.labels[r, c]) if 0 <= r < h and 0 <= c < w else 0
        return i if i and extent <= 2 * max(self.boxes[i - 1][2:]) + 2 * REACH * self.scale else 0


def contrast_map(img_bgr: np.ndarray) -> np.ndarray:
    """
    How much darker (negative) each place is than its surroundings, as a share of
    the local brightness, in 1/1000. Zero outside the retina and at its rim,
    where the camera's own edge would look like a fixed dark mark.
    """
    h, w = img_bgr.shape[:2]
    s = MAP_SIDE / max(h, w)
    g = cv2.resize(img_bgr[..., 1], (max(1, round(w * s)), max(1, round(h * s))),
                   interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR).astype(np.float32)
    inside = cv2.erode((g > 12).astype(np.uint8), np.ones((25, 25), np.uint8),
                       borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    around = cv2.GaussianBlur(g, (0, 0), 7)
    c = (cv2.GaussianBlur(g, (0, 0), 1) - around) / (around + 5)
    return np.where(inside, np.clip(c * 1000, -999, 999), 0).astype(np.int16)


def find_spots(maps, shape) -> Spots:
    """
    Dust shared by contrast_map()s of photos of different patients, one each.
    `shape`: (height, width) of the original photos, the same for all of them.
    """
    n = len(maps)
    if n < MIN_PHOTOS:
        return Spots(n, None)
    dark = np.zeros(maps[0].shape, np.uint8)
    for m in maps:
        dark += m <= -1000 * MIN_CONTRAST
    core = (dark >= np.ceil(MIN_SHARE * n)).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * REACH + 1,) * 2)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.dilate(core, k), connectivity=8)
    scale = max(shape) / MAP_SIDE
    boxes = tuple(tuple(float(v * scale) for v in (x + REACH, y + REACH, w - 2 * REACH, h - 2 * REACH))
                  for x, y, w, h in stats[1:count, :4])
    return Spots(n, labels, boxes, scale)


class MapCache:
    """Maps of recent photos, so each stored photo is decoded once, not per case."""

    def __init__(self, size: int = 80):              # 80 maps of 1.5 MB
        self.size, self.maps, self.lock = size, OrderedDict(), threading.Lock()

    def get(self, case_id: str, load):
        """(map, original shape) of a case; `load()` gives its photo, or None."""
        with self.lock:
            if case_id in self.maps:
                self.maps.move_to_end(case_id)
                return self.maps[case_id]
        img = load()
        out = None if img is None else (contrast_map(img), img.shape[:2])
        if out is not None:
            with self.lock:
                self.maps[case_id] = out
                while len(self.maps) > self.size:
                    self.maps.popitem(last=False)
        return out
