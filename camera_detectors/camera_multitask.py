# -*- coding: utf-8 -*-
"""
Camera multitask: locate cameras on the frame AND classify each one.

Combines two independent rule-based algorithms (no NN, CPU only):
  1. v6_clean.camera_roi_detector  - where the camera feed(s) are on the frame;
  2. media_type_classifier         - DAY vs NIGHT_THERMAL colour/brightness rules.

Pipeline: detect ROIs -> classify every ROI crop on its own -> per-camera label.
The "dual camera" case is therefore expressed as two ROIs with their own labels
(e.g. DAY + NIGHT_THERMAL). If the detector returns ONE region that actually
contains two cameras (centre seam), it is split in half at the frame centre.

Both parts live in this project (camera_detectors/): no external project is required.

Public API
----------
CameraMultitask.process(img)          -> List[CameraInfo]   (stateless unless video mode)
CameraMultitask.set_video_mode(bool)  -> enables detector fast-path + label smoothing
annotate(img, cams)                   -> image with boxes and a type label in each camera corner (cam1 = the detector's priority camera)
"""
from __future__ import annotations

import collections
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import media_type_classifier  # noqa: E402
from v6_clean import CameraRegion, VideoCameraDetector, detect_camera_rois  # noqa: E402
from v6_clean.camera_roi_detector import _get_cell_activity  # noqa: E402

DAY, NIGHT, DUAL = "DAY", "NIGHT_THERMAL", "DUAL"
MIN_PANEL = 40          # px; smaller crops are not classified (label "?")


@dataclass
class CameraInfo:
    region: CameraRegion
    cls: str            # DAY | NIGHT_THERMAL | ?
    why: str = ""


class CameraMultitask:
    def __init__(self, classify_every: int = 3, vote_window: int = 7):
        self._clf = media_type_classifier
        self._det = VideoCameraDetector()
        self.is_video_mode = False
        self.classify_every = classify_every
        self.vote_window = vote_window
        self._frame_no = 0
        self._hist: List[collections.deque] = []
        self._last: List[CameraInfo] = []

    # ---- state -------------------------------------------------------------
    def reset(self):
        self._det.reset()
        self._frame_no = 0
        self._hist = []
        self._last = []

    def set_video_mode(self, is_video: bool):
        self.is_video_mode = is_video
        self.reset()

    # ---- classification of one camera panel --------------------------------
    def _classify_panel(self, crop: np.ndarray):
        """Same rules as media_type_classifier.classify, minus the DUAL seam test."""
        c = self._clf
        if crop.shape[0] < MIN_PANEL or crop.shape[1] < MIN_PANEL:
            return "?", "crop too small"
        crop, _ = c.crop_black(crop)
        y0, y1 = c.video_band(crop)
        crop = crop[y0:y1]
        if crop.shape[0] < MIN_PANEL or crop.shape[1] < MIN_PANEL:
            return "?", "crop too small"
        s = c.panel_stats(crop)
        if s["luma_mean"] < c.DARK_PANEL_MEAN:
            return NIGHT, "very dark"
        if s["teal_frac"] >= c.TEAL_FRAC_MIN:
            return NIGHT, f"teal palette {s['teal_frac']:.2f}"
        if c.is_gray(s):
            return NIGHT, f"gray chroma_p90={s['chroma_p90']:.0f}"
        return DAY, f"colour chroma_p90={s['chroma_p90']:.0f}"

    def _classify_regions(self, img: np.ndarray, regions: List[CameraRegion]) -> List[CameraInfo]:
        H, W = img.shape[:2]

        def crop_of(r):
            return img[max(0, r.y):min(H, r.y + r.h), max(0, r.x):min(W, r.x + r.w)]

        # One region that really holds two cameras -> split it at the frame centre.
        if len(regions) == 1:
            r = regions[0]
            crop = crop_of(r)
            if crop.shape[0] >= MIN_PANEL and crop.shape[1] >= 2 * MIN_PANEL:
                try:
                    if self._clf.classify(crop).get("cls") == DUAL:
                        mid = r.x + r.w // 2
                        regions = self._split_ranked(img, r, mid)
                except Exception:
                    pass

        out = []
        for r in sorted(regions, key=lambda q: q.x):
            cls, why = self._classify_panel(crop_of(r))
            out.append(CameraInfo(r, cls, why))
        return out

    def _split_ranked(self, img: np.ndarray, r: CameraRegion, mid: int) -> List[CameraRegion]:
        """Split one region in two; rank 1 goes to the more active half (detector's own rule)."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        la = _get_cell_activity(gray[r.y:r.y + r.h, r.x:mid])
        ra = _get_cell_activity(gray[r.y:r.y + r.h, mid:r.x + r.w])
        right_first = (la < 15.0 and ra > 30.0) or ra > la + 50.0
        left = self._sub_region(r, r.x, mid, 2 if right_first else 1)
        right = self._sub_region(r, mid, r.x + r.w, 1 if right_first else 2)
        left.activity, right.activity = la, ra
        return [left, right]

    @staticmethod
    def _sub_region(r: CameraRegion, x0: int, x1: int, rank: int) -> CameraRegion:
        w = max(1, x1 - x0)
        return CameraRegion(x=x0, y=r.y, w=w, h=r.h, area=w * r.h, activity=r.activity,
                            center_x=x0 + w / 2.0, center_y=r.center_y, rank=rank)

    # ---- main entry --------------------------------------------------------
    def process(self, img: np.ndarray) -> List[CameraInfo]:
        if self.is_video_mode:
            regions = self._det.process_frame(img)
        else:
            regions = detect_camera_rois(img)
        if not regions:
            return []

        if not self.is_video_mode:
            return sorted(self._classify_regions(img, regions), key=lambda c: c.region.rank)

        # Video: classify every N frames, smooth labels with a vote per camera slot.
        self._frame_no += 1
        if self._last and len(self._last) == len(regions) and self._frame_no % self.classify_every:
            ordered = sorted(regions, key=lambda q: q.x)
            res = [CameraInfo(r, p.cls, p.why) for r, p in zip(ordered, self._last)]
            return sorted(res, key=lambda c: c.region.rank)

        infos = self._classify_regions(img, regions)
        if len(self._hist) != len(infos):
            self._hist = [collections.deque(maxlen=self.vote_window) for _ in infos]
        smoothed = []
        for info, h in zip(infos, self._hist):
            h.append(info.cls)
            winner = collections.Counter(h).most_common(1)[0][0]
            smoothed.append(CameraInfo(info.region, winner, info.why))
        self._last = smoothed          # kept in left-to-right order: stable slots for the vote
        return sorted(smoothed, key=lambda c: c.region.rank)


# ─────────────────────────────────────────────────────────────────────────────
# Drawing
# ─────────────────────────────────────────────────────────────────────────────

# BGR
COLORS = {DAY: (0, 200, 255), NIGHT: (255, 80, 200), "?": (160, 160, 160)}
LABELS = {DAY: "DAY", NIGHT: "NIGHT / THERMAL", "?": "?"}


def annotate(img: np.ndarray, cams: List[CameraInfo]) -> np.ndarray:
    vis = img.copy()
    scale = max(0.5, min(img.shape[0], img.shape[1]) / 900.0)
    th = max(2, int(round(3 * scale)))
    for cam in cams:
        r = cam.region
        color = COLORS.get(cam.cls, COLORS["?"])
        x1, y1, x2, y2 = r.x, r.y, r.x + r.w, r.y + r.h
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, th)
        text = f"cam{r.rank}: {LABELS.get(cam.cls, cam.cls)}"
        fs, ft = 0.7 * scale, max(1, int(round(2 * scale)))
        (tw, tht), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, ft)
        # label plate in the top-left corner, inside the box
        px1, py1 = x1 + th, y1 + th
        px2, py2 = px1 + tw + 12, py1 + tht + base + 10
        cv2.rectangle(vis, (px1, py1), (px2, py2), color, -1)
        cv2.putText(vis, text, (px1 + 6, py1 + tht + 4), cv2.FONT_HERSHEY_SIMPLEX, fs,
                    (0, 0, 0), ft, cv2.LINE_AA)
    return vis
