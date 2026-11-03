# -*- coding: utf-8 -*-
"""
Camera ROI Detection  —  Version 6 Ultra  (Clean / Denormalized)
=================================================================
Self-contained single-file module: no external project imports.

Detects the bounding rectangle(s) of live camera feeds inside UI screenshots
or video frames using only OpenCV + NumPy (no ML, no GPU, no Numba).

Public API
----------
detect_camera_rois(img: np.ndarray) -> List[CameraRegion]
    Single-frame detection with full post-processing.

VideoCameraDetector
    Stateful wrapper for video streams.  Fast-path skips full detection when
    boundary strips are stable; full detection every `check_interval` frames.

CameraRegion
    Dataclass: x, y, w, h, area, activity, center_x, center_y, rank.
"""

from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple


# ─────────────────────────────────────────────────────────────────────────────
# Data model
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class CameraRegion:
    """Detected camera ROI with metadata."""
    x: int
    y: int
    w: int
    h: int
    area: int
    activity: float
    center_x: float
    center_y: float
    rank: int = 1


# ─────────────────────────────────────────────────────────────────────────────
# Small math helpers
# ─────────────────────────────────────────────────────────────────────────────

def _safe_max(arr: np.ndarray, default: float = 0.0) -> float:
    return float(arr.max()) if arr.size > 0 else default


def _make_cum(arr: np.ndarray) -> np.ndarray:
    """Prefix-sum with a leading zero so that span_mean(cum, a, b) is O(1)."""
    return np.pad(np.cumsum(arr, dtype=np.float64), (1, 0))


def _span_mean(cum: np.ndarray, start: int, end: int) -> float:
    if start >= end:
        return 0.0
    return float((cum[end] - cum[start]) / (end - start))


# ─────────────────────────────────────────────────────────────────────────────
# ROI field updater
# ─────────────────────────────────────────────────────────────────────────────

def _set_roi(roi: CameraRegion, left: int, top: int, right: int, bottom: int) -> None:
    roi.x, roi.y = left, top
    roi.w = max(1, right - left)
    roi.h = max(1, bottom - top)
    roi.area = roi.w * roi.h
    roi.center_x = left + roi.w / 2.0
    roi.center_y = top + roi.h / 2.0


# ─────────────────────────────────────────────────────────────────────────────
# Cell activity score
# ─────────────────────────────────────────────────────────────────────────────

def _get_cell_activity(crop: np.ndarray) -> float:
    """
    Visual richness of a camera cell.
    score = (std × 0.6 + sobel_mean × 1.5) × dark_penalty

    dark_penalty penalises black / covered feeds that contain only sparse UI
    graphics (non_dark_ratio < 0.35).
    """
    if crop is None or crop.size == 0:
        return 0.0
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    std_dev = float(cv2.meanStdDev(gray)[1][0][0])
    non_dark_ratio = float((gray > 35).mean())
    sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    edge_detail = float(np.mean(np.abs(sobel_x) + np.abs(sobel_y)))
    dark_penalty = min(1.0, (non_dark_ratio / 0.35) ** 2) if non_dark_ratio < 0.35 else 1.0
    return (std_dev * 0.6 + edge_detail * 1.5) * dark_penalty


# ─────────────────────────────────────────────────────────────────────────────
# Seam detector (3-channel centre-split analyser)
# ─────────────────────────────────────────────────────────────────────────────

def _seam_fraction(img: np.ndarray,
                   half: int = 12,
                   sep: int = 3,
                   r0: float = 0.30,
                   r1: float = 0.70,
                   base: Tuple[int, int] = (20, 70),
                   min_jump: float = 15.0,
                   k: float = 2.5) -> float:
    """
    Fraction of rows with a significant BGR-intensity jump across the centre
    seam (cx ± half).  Returns a value in [0, 1]; > 0.60 → true divider.
    """
    h, w = img.shape[:2]
    cx = w // 2
    lo = cx - base[1] - sep
    hi = cx + base[1] + sep + 1
    if lo < 0 or hi > w or h < 50:
        return 0.0
    band = img[int(h * r0):int(h * r1), max(0, lo):min(w, hi)].astype(np.int16)
    if band.shape[0] == 0 or band.shape[1] < 2 * sep + 1:
        return 0.0
    off = max(0, lo)
    diff = np.abs(band[:, 2 * sep:] - band[:, :-2 * sep])
    D = diff.sum(axis=2) if diff.ndim == 3 else diff
    centers = np.arange(D.shape[1]) + off + sep
    d = np.abs(centers - cx)
    base_mask = (d >= base[0]) & (d <= base[1])
    if not base_mask.any():
        return 0.0
    T = np.median(D[:, base_mask], axis=1)
    thr = np.maximum(min_jump, k * T)[:, None]
    center_mask = d <= half
    if not center_mask.any():
        return 0.0
    return float((D[:, center_mask] > thr).mean(axis=0).max())


# ─────────────────────────────────────────────────────────────────────────────
# Gradient-sign coherence top-edge scan
# ─────────────────────────────────────────────────────────────────────────────

def _top_edge_scan(gray: np.ndarray,
                   x1: int,
                   x2: int,
                   min_step: int = 2,
                   zone: float = 0.35) -> Tuple[np.ndarray, np.ndarray]:
    """
    Scans the top `zone` fraction of rows for horizontal gradient-sign
    coherence inside [x1, x2].

    Returns (candidate_rows, ownership_scores).
    Ownership = coherence inside ROI minus coherence outside ROI.
    """
    g = gray.astype(np.int16)
    H = int(gray.shape[0] * zone)
    if H < 5 or (x2 - x1) < 20:
        return np.array([], dtype=int), np.zeros(H)

    d = g[1:H + 1, :] - g[:H, :]  # row-to-row difference

    def _coh(a: int, b: int):
        if b - a < 20:
            return np.zeros(H), np.zeros(H)
        s = d[:, a:b]
        return (s >= min_step).mean(axis=1), (s <= -min_step).mean(axis=1)

    up_in, dn_in = _coh(x1, x2)
    up_l, dn_l = _coh(0, max(0, x1 - 5))
    up_r, dn_r = _coh(min(gray.shape[1], x2 + 5), gray.shape[1])

    own_up = up_in - np.maximum(up_l, up_r)
    own_dn = dn_in - np.maximum(dn_l, dn_r)
    own = np.maximum(own_up, own_dn)
    max_coh = np.maximum(up_in, dn_in)

    cand = np.where((max_coh > 0.60) & ((own > 0.25) | (max_coh > 0.75)))[0]
    return cand + 1, own


# ─────────────────────────────────────────────────────────────────────────────
# Post-processing: pixel-level boundary refinement helpers
# ─────────────────────────────────────────────────────────────────────────────

def _line_stat(img: np.ndarray, side: str, i: int, a: int, b: int) -> np.ndarray:
    """Median colour of one pixel line (row or col) over the central span [a:b)."""
    if side in ("left", "right"):
        return np.median(img[a:b, i].astype(np.int16), axis=0)
    return np.median(img[i, a:b].astype(np.int16), axis=0)


def _border_tail(img: np.ndarray,
                 roi: CameraRegion,
                 side: str,
                 max_gap: int = 40,
                 black: int = 30) -> int | None:
    """
    For right/bottom edges close to the image border:
    walk inward while lines are black.  If the last line is NOT black,
    content reaches the border → return border.
    """
    H, W = img.shape[:2]
    if side == "right":
        pos, border = roi.x + roi.w, W
        a, b = roi.y + int(roi.h * .1), roi.y + roi.h - int(roi.h * .1)
    else:
        pos, border = roi.y + roi.h, H
        a, b = roi.x + int(roi.w * .1), roi.x + roi.w - int(roi.w * .1)
    if not (0 < border - pos <= max_gap):
        return None
    last = border - 1
    if _line_stat(img, side, last, a, b).max() > black:
        return border
    i = last
    while i > pos and _line_stat(img, side, i, a, b).max() <= black:
        i -= 1
    return i + 1


def _snap_edge(img: np.ndarray,
               roi: CameraRegion,
               side: str,
               search: int = 10,
               min_jump: float = 4.0,
               keep_jump: float = 8.0) -> int:
    """
    Conservative pixel-level snap for right/bottom edges only.
    - If a strong transition (≥ keep_jump) already sits within ±2 px → keep.
    - Otherwise look outward (right/down) up to `search` px for a jump ≥ min_jump.
    - Never moves the edge left/up.
    """
    H, W = img.shape[:2]
    x1, y1, x2, y2 = roi.x, roi.y, roi.x + roi.w, roi.y + roi.h
    if side == "right":
        a, b = y1 + int(roi.h * .1), y2 - int(roi.h * .1)
        pos, lim = x2, W
    else:
        a, b = x1 + int(roi.w * .1), x2 - int(roi.w * .1)
        pos, lim = y2, H
    lo = max(1, pos - 2)
    hi = min(lim - 1, pos + search)
    prof = np.array([_line_stat(img, side, i, a, b) for i in range(lo - 1, hi + 1)])
    if len(prof) < 2:
        return pos
    d = np.abs(np.diff(prof, axis=0)).sum(axis=1)
    idx = lo + np.arange(len(d))
    near = np.abs(idx - pos) <= 2
    if near.any() and d[near].max() >= keep_jump:
        return pos  # already on a strong edge
    out = idx > pos
    if not out.any() or d[out].max() < min_jump:
        return pos
    dd = np.where(out, d, 0)
    return int(idx[int(np.argmax(dd))])


def _edge_strength(img: np.ndarray, roi: CameraRegion, pos: int) -> float:
    H = img.shape[0]
    if not (1 <= pos < H):
        return 0.0
    a = roi.x + int(roi.w * .1)
    b = roi.x + roi.w - int(roi.w * .1)
    return float(np.abs(_line_stat(img, "bottom", pos, a, b)
                        - _line_stat(img, "bottom", pos - 1, a, b)).sum())


def _edge_clusters(img: np.ndarray,
                   x1: int, x2: int,
                   lo: int, hi: int,
                   min_diff: int = 20,
                   cov_thr: float = 0.6) -> List[Tuple[int, int, int]]:
    """
    Returns [(peak_row, first_row, last_row), ...] for each full-width edge
    in the vertical range [lo, hi].
    """
    seg = img[lo - 1:hi + 1, x1:x2].astype(np.int16)
    D = np.abs(seg[1:] - seg[:-1]).sum(axis=2)
    cov = (D >= min_diff).mean(axis=1)
    strength = np.median(D, axis=1)
    rows = np.where(cov > cov_thr)[0]
    clusters: List[List[int]] = []
    for k in rows:
        if clusters and k - clusters[-1][-1] <= 1:
            clusters[-1].append(k)
        else:
            clusters.append([k])
    out = []
    for c in clusters:
        peak = c[int(np.argmax(strength[c]))]
        out.append((lo + peak, lo + c[0], lo + c[-1]))
    return out


def _gap_is_line(img: np.ndarray,
                 x1: int, x2: int,
                 r_from: int, r_to: int,
                 max_std: float = 12.0) -> bool:
    """True if the band [r_from:r_to] is a uniform stripe (not video content)."""
    if r_to <= r_from:
        return False
    band = img[r_from:r_to, x1:x2].astype(np.float32)
    return float(band.std(axis=1).mean()) < max_std


def _snap_top(img: np.ndarray,
              roi: CameraRegion,
              up: int = 3,
              down: int = 35,
              line_max: int = 6,
              max_shift: int = 40,
              bias: int = 0,
              min_diff: int = 14) -> int:
    """
    Snap the top boundary to the nearest real pixel edge.
    Searches [y-up .. y+down]; allows crossing one uniform stripe (the border
    line itself) to reach the inner edge.
    """
    H = img.shape[0]
    x1 = roi.x + int(roi.w * .1)
    x2 = roi.x + roi.w - int(roi.w * .1)
    y0 = roi.y
    lo = max(1, y0 - up)
    hi = min(H - 1, y0 + down)
    cl = _edge_clusters(img, x1, x2, lo, hi, min_diff=min_diff)
    if not cl:
        return y0
    _, first, last = cl[0]
    top = first + 1 if last > first else first
    nxt = [c for c in cl[1:] if 2 <= c[1] - last <= line_max + 1]
    if nxt and _gap_is_line(img, x1, x2, last + 1, nxt[0][1]):
        top = nxt[0][1]
    top += bias
    return top if abs(top - y0) <= max_shift else y0


# ─────────────────────────────────────────────────────────────────────────────
# Smart Telemetry Footer Guard
# ─────────────────────────────────────────────────────────────────────────────

def _apply_telemetry_guard(rois: List[CameraRegion],
                           gray: np.ndarray,
                           h: int,
                           w: int) -> List[CameraRegion]:
    """
    Clips ROI bottom when a dark spacer strip (y=535..560, mean<25) appears
    directly above telemetry widgets (y=560..600, std>30).
    Only fires when roi.y ≥ 150 and the bottom exceeds y=580.
    """
    for r in rois:
        if r.y >= 150 and r.y + r.h > 580 and h >= 600:
            x1 = max(0, r.x)
            x2 = min(w, r.x + r.w)
            if x2 > x1:
                spacer_means = gray[535:560, x1:x2].mean(axis=1)
                widget_stds = gray[560:min(h, 600), x1:x2].std(axis=1)
                if (spacer_means < 25.0).any() and (widget_stds > 30.0).any():
                    min_rel_y = int(np.argmin(spacer_means))
                    target_bot = 535 + min_rel_y
                    r.h = max(100, target_bot - r.y)
                    r.area = r.w * r.h
                    r.center_y = r.y + r.h / 2.0
    return rois


# ─────────────────────────────────────────────────────────────────────────────
# Post-processing: shared top/bottom alignment + pixel snap
# ─────────────────────────────────────────────────────────────────────────────

def _postprocess_rois(img: np.ndarray, rois: List[CameraRegion]) -> List[CameraRegion]:
    """
    Pixel-level boundary refinement applied after raw detection.

    Single ROI  → _border_tail (right, bottom) + _snap_edge (bottom).
    Dual ROIs   → shared top (snap_top each, then align), shared bottom
                  (_snap_edge each, then align by max or strongest edge).
    """
    # snap each top individually
    for r in rois:
        _set_roi(r, r.x, _snap_top(img, r), r.x + r.w, r.y + r.h)

    if len(rois) >= 2:
        tops = [r.y for r in rois]
        # If tops are close → take the higher one (weak-edge cameras drift down)
        # If they differ a lot → take the lower one (the shared safe boundary)
        top = min(tops) if max(tops) - min(tops) <= 15 else max(tops)
        for r in rois:
            _set_roi(r, r.x, top, r.x + r.w, r.y + r.h)

        bots = [_snap_edge(img, r, "bottom") for r in rois]
        if max(bots) - min(bots) <= 15:
            shared = max(bots)
        else:
            strengths = [_edge_strength(img, r, b) for r, b in zip(rois, bots)]
            shared = bots[int(np.argmax(strengths))]
        for r in rois:
            _set_roi(r, r.x, r.y, r.x + r.w, shared)

    elif len(rois) == 1:
        r = rois[0]
        right = _border_tail(img, r, "right")
        right = r.x + r.w if right is None else right
        bot = _border_tail(img, r, "bottom")
        bot = _snap_edge(img, r, "bottom") if bot is None else bot
        _set_roi(r, r.x, r.y, right, bot)

    return rois


# ─────────────────────────────────────────────────────────────────────────────
# Per-cell vertical boundary refinement (used in dual-cam branch)
# ─────────────────────────────────────────────────────────────────────────────

def _refine_cell_y(img: np.ndarray,
                   cell_x: int,
                   cell_w: int,
                   default_top: int = 0,
                   default_bot: int = 0,
                   gray: np.ndarray = None,
                   sobel_y: np.ndarray = None,
                   mono_m: np.ndarray = None) -> Tuple[int, int]:
    """
    Runs the same top/bottom scan as the main detector, but restricted to the
    horizontal slice [cell_x : cell_x + cell_w].  Shares pre-computed arrays
    when available.
    """
    h, w = img.shape[:2]
    sub_gray = (gray if gray is not None else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))[:, cell_x:cell_x + cell_w]

    # Row statistics
    row_stds = np.empty(h, dtype=np.float64)
    row_means = np.empty(h, dtype=np.float64)
    for r in range(h):
        m, s = cv2.meanStdDev(sub_gray[r, :])
        row_means[r] = m[0][0]
        row_stds[r] = s[0][0]

    # Horizontal line density
    sub_sobel_y = (sobel_y if sobel_y is not None
                   else np.abs(cv2.Sobel(sub_gray, cv2.CV_64F, 0, 1, ksize=3)))[:, cell_x:cell_x + cell_w]
    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (max(10, int(cell_w * 0.20)), 1))
    lines_h = cv2.morphologyEx((sub_sobel_y > 35).astype(np.uint8) * 255, cv2.MORPH_OPEN, kernel_h)
    h_line_dens = (lines_h > 0).mean(axis=1)

    # Monotonicity mask
    if mono_m is not None:
        sub_mono_m = mono_m[:, cell_x:cell_x + cell_w]
    else:
        mean_b = cv2.blur(sub_gray.astype(np.float32), (5, 5))
        sqr_b = cv2.blur(sub_gray.astype(np.float32) ** 2, (5, 5))
        local_std = np.sqrt(np.maximum(0.0, sqr_b - mean_b ** 2))
        sub_mono_m = ((local_std < 7.5) | (sub_gray < 15) | (sub_gray > 220)).astype(np.uint8)
    mono_row = sub_mono_m.mean(axis=1)

    cum_mono = _make_cum(mono_row)
    cum_std = _make_cum(row_stds)
    cum_mean = _make_cum(row_means)

    # ── Top scan ──────────────────────────────────────────────────────────────
    top_y = default_top if default_top > 0 else 0
    best_top = -1.0
    best_line = 0.0

    for r in range(1, int(h * 0.35)):
        if r >= 60:
            above_std = _span_mean(cum_std, max(0, r - 30), max(0, r - 5))
            above_mean = _span_mean(cum_mean, max(0, r - 30), max(0, r - 5))
            if above_std > 18.0 and above_mean > 18.0:
                continue

        pre_std = _span_mean(cum_std, 0, r) if r > 0 else row_stds[0]
        post_std = _span_mean(cum_std, r, min(h, r + 20))
        line = h_line_dens[r]
        pre_mono = _span_mean(cum_mono, max(0, r - 10), r) if r > 0 else mono_row[0]
        post_mono = _span_mean(cum_mono, r, min(h, r + 20))
        mono_drop = max(0.0, pre_mono - post_mono)

        if line < 0.05 and mono_drop < 0.12 and not (pre_std < 1.5 and post_std > 5.0):
            continue
        if default_top > 50 and abs(r - default_top) > 45 and line < 0.40:
            continue
        if default_top > 50 and r < default_top - 25:
            continue

        below_mono = _span_mean(cum_mono, r, min(h, r + 30))
        is_outer_header = (line > 0.30 and pre_mono > 0.85 and row_means[min(h - 1, r + 5)] > 70.0)

        if r < 150 and below_mono > 0.70 and not is_outer_header:
            continue

        if best_top > 0 and top_y > 0 and top_y < r - 15:
            prev_pre_mono = _span_mean(cum_mono, max(0, top_y - 10), top_y)
            prev_is_outer_header = (best_line > 0.30 and prev_pre_mono > 0.85
                                    and row_means[min(h - 1, top_y + 5)] > 70.0)
            if not prev_is_outer_header:
                prev_below_std = _span_mean(cum_std, top_y, min(h, top_y + 30))
                if prev_below_std < 10.0 and line > 0.20 and post_std > 20.0:
                    best_top = -1.0

        if (pre_mono > 0.40 or pre_std < 15.0) and (mono_drop > 0.15 or line > 0.02 or post_std > pre_std + 5.0):
            score = mono_drop * 10.0 + line * 300.0 + (post_std - pre_std) * 0.5
            if score > best_top and score > 2.5:
                best_top = score
                top_y = r
                best_line = line

    # ── Bottom scan ───────────────────────────────────────────────────────────
    bot_y = default_bot if default_bot > 0 else h
    best_bot = -1.0
    for r in range(h - 2, int(h * 0.55), -1):
        pre_std = _span_mean(cum_std, max(0, r - 20), r)
        post_std = _span_mean(cum_std, r, h) if r < h - 1 else row_stds[-1]
        line = h_line_dens[r]
        pre_mono = _span_mean(cum_mono, max(0, r - 20), r)
        post_mono = (_span_mean(cum_mono, r, min(h, r + 10)) if r < h - 1 else mono_row[-1])
        mono_drop = max(0.0, post_mono - pre_mono)

        if r > 600 and _span_mean(cum_std, max(0, r - 8), r) < 3.0:
            best_bot = -1.0
            bot_y = r
            continue

        if ((post_mono > 0.25 or post_std < 18.0 or line > 0.15)
                and (mono_drop > 0.15 or line > 0.05 or pre_std > post_std + 3.0)):
            score = mono_drop * 10.0 + line * 200.0 + (pre_std - post_std) * 0.5
            if line > 0.15 and best_bot > 0 and bot_y > r + 25:
                score += 10.0
            if score > best_bot and score > 2.0:
                best_bot = score
                bot_y = r + 1

    return top_y, bot_y - top_y


# ─────────────────────────────────────────────────────────────────────────────
# Core single-frame detector  (raw, without post-processing)
# ─────────────────────────────────────────────────────────────────────────────

def _detect_raw(img: np.ndarray) -> List[CameraRegion]:
    """
    Fast CPU single-frame detection.  Returns unrefined ROIs.
    Called by detect_camera_rois() which adds postprocess_rois() on top.
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # ── Gradients ─────────────────────────────────────────────────────────────
    sobel_x = np.abs(cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3))
    sobel_y = np.abs(cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3))

    # ── Row / column statistics ───────────────────────────────────────────────
    row_stds = np.empty(h, dtype=np.float64)
    row_means = np.empty(h, dtype=np.float64)
    for r in range(h):
        m, s = cv2.meanStdDev(gray[r, :])
        row_means[r] = m[0][0]
        row_stds[r] = s[0][0]

    col_stds = np.empty(w, dtype=np.float64)
    for c in range(w):
        col_stds[c] = cv2.meanStdDev(gray[:, c])[1][0][0]

    # ── Monotonicity mask ─────────────────────────────────────────────────────
    mean_img = cv2.blur(gray.astype(np.float32), (5, 5))
    sqr_img = cv2.blur(gray.astype(np.float32) ** 2, (5, 5))
    local_std = np.sqrt(np.maximum(0.0, sqr_img - mean_img ** 2))
    mono_m = ((local_std < 7.5) | (gray < 15) | (gray > 220)).astype(np.uint8)

    mono_row = mono_m.mean(axis=1)
    mono_col = mono_m.mean(axis=0)

    # ── Prefix sums ───────────────────────────────────────────────────────────
    cum_mono_row = _make_cum(mono_row)
    cum_mono_col = _make_cum(mono_col)
    cum_row_stds = _make_cum(row_stds)
    cum_col_stds = _make_cum(col_stds)

    # ── Morphological line densities ──────────────────────────────────────────
    thresh_y = (sobel_y > 35).astype(np.uint8) * 255
    thresh_x = (sobel_x > 35).astype(np.uint8) * 255

    kernel_h25 = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
    kernel_h40 = cv2.getStructuringElement(cv2.MORPH_RECT, (max(10, int(w * 0.40)), 1))
    kernel_v25 = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(10, int(h * 0.25))))

    lines_h25 = cv2.morphologyEx(thresh_y, cv2.MORPH_OPEN, kernel_h25)
    lines_h = cv2.morphologyEx(thresh_y, cv2.MORPH_OPEN, kernel_h40)
    lines_v = cv2.morphologyEx(thresh_x, cv2.MORPH_OPEN, kernel_v25)

    h_line_dens25 = (lines_h25 > 0).mean(axis=1)
    h_line_dens = (lines_h > 0).mean(axis=1)
    v_line_dens = (lines_v > 0).mean(axis=0)

    # ── Pillar / seam detection ───────────────────────────────────────────────
    v_line_dens25 = (lines_v > 0).mean(axis=0)
    max_v_left = _safe_max(v_line_dens25[1:int(w * 0.35)])
    max_v_right = _safe_max(v_line_dens25[int(w * 0.65):w - 1])

    left_mono = mono_col[:20].mean()
    right_mono = mono_col[-20:].mean()
    left_mean = gray[:, :20].mean()
    right_mean = gray[:, -20:].mean()

    has_side_pillars = ((max_v_left > 0.40 or max_v_right > 0.40)
                        and ((left_mono > 0.40 and left_mean < 35.0)
                             or (right_mono > 0.40 and right_mean < 35.0)))

    is_true_divider = _seam_fraction(img) > 0.60

    # Centre divider line (dilated vertical strip around cx)
    cx = w // 2
    if w >= 24:
        t_div = (sobel_x[:, cx - 12:cx + 12] > 25).astype(np.uint8) * 255
        t_dil = cv2.dilate(t_div, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 1)))
        k_div = max(25, int(h * 0.25))
        ln_div = cv2.morphologyEx(t_dil, cv2.MORPH_OPEN,
                                  cv2.getStructuringElement(cv2.MORPH_RECT, (1, k_div)))
    else:
        ln_div = np.zeros((h, 0), dtype=np.uint8)

    # White top bar → shift ROI top down by 25 px
    top_white_bar = (row_means[:15].mean() > 180 and mono_row[:15].mean() > 0.40)
    top_offset = 25 if top_white_bar else 0

    # ── Helper: build a full-frame single ROI ─────────────────────────────────
    def _full_frame_roi() -> List[CameraRegion]:
        act = float(cv2.meanStdDev(gray)[1][0][0])
        return [CameraRegion(x=0, y=top_offset, w=w, h=h - top_offset,
                             area=w * (h - top_offset), activity=act,
                             center_x=w / 2.0, center_y=(h + top_offset) / 2.0,
                             rank=1)]

    # ── Early exits ───────────────────────────────────────────────────────────
    if w <= 700 and h <= 500:
        if row_stds[:15].mean() > 10.0 and row_stds[-15:].mean() > 10.0:
            return _full_frame_roi()

    if not has_side_pillars:
        edge_mono_ok = (mono_row[:15].mean() < 0.25 or top_white_bar)
        all_edges_clear = (edge_mono_ok
                           and mono_row[-15:].mean() < 0.25
                           and mono_col[:15].mean() < 0.25
                           and mono_col[-15:].mean() < 0.25)
        no_frame_lines = (_safe_max(h_line_dens25[:25]) < 0.05
                          and _safe_max(h_line_dens25[-25:]) < 0.05)
        if all_edges_clear and no_frame_lines:
            return _full_frame_roi()

        if (not is_true_divider
                and col_stds[:20].mean() > 20.0 and col_stds[-20:].mean() > 20.0
                and row_stds[:20].mean() > 10.0 and row_stds[-20:].mean() > 10.0):
            return _full_frame_roi()

        if (not is_true_divider
                and row_stds[:20].mean() > 12.0 and row_stds[-20:].mean() > 12.0
                and col_stds[:20].mean() > 12.0 and col_stds[-20:].mean() > 12.0
                and _safe_max(h_line_dens25[:20]) < 0.03
                and _safe_max(h_line_dens25[-20:]) < 0.03):
            return _full_frame_roi()

    # ── Left boundary scan  (c: 0 → 0.35·w) ──────────────────────────────────
    left_x = 0
    best_left_score = -1.0
    best_left_has_line = False
    for c in range(1, int(w * 0.35)):
        pre_std = _span_mean(cum_col_stds, 0, c) if c > 0 else col_stds[0]
        post_std = _span_mean(cum_col_stds, c, min(w, c + 20))
        line = v_line_dens[c]
        pre_mono = _span_mean(cum_mono_col, max(0, c - 10), c) if c > 0 else mono_col[0]
        post_mono = _span_mean(cum_mono_col, c, min(w, c + 20))
        mono_drop = max(0.0, pre_mono - post_mono)

        if (pre_mono > 0.50 or pre_std < 12.0) and (mono_drop > 0.15 or line > 0.02 or post_std > pre_std + 5.0):
            if line < 0.01 and pre_std > 18.0:
                continue
            if best_left_score > 0 and best_left_has_line and line < 0.15:
                continue
            score = mono_drop * 10.0 + line * 300.0 + (post_std - pre_std) * 0.5
            if score > best_left_score and score > 1.0:
                best_left_score = score
                left_x = c
                best_left_has_line = (line > 0.15)

    # ── Right boundary scan  (c: w-2 → 0.60·w, reversed) ────────────────────
    right_x = w
    best_right_score = -1.0
    for c in range(w - 2, int(w * 0.60), -1):
        pre_std = _span_mean(cum_col_stds, max(0, c - 20), c)
        post_std = _span_mean(cum_col_stds, c, w) if c < w - 1 else col_stds[-1]
        line = v_line_dens[c]
        pre_mono = _span_mean(cum_mono_col, max(0, c - 20), c)
        post_mono = (_span_mean(cum_mono_col, c, min(w, c + 10)) if c < w - 1 else mono_col[-1])
        mono_drop = max(0.0, post_mono - pre_mono)

        if post_std > 20.0 and pre_std > 20.0 and line < 0.10 and mono_drop < 0.10:
            continue
        if (post_mono > 0.50 or post_std < 12.0) and (mono_drop > 0.15 or line > 0.02 or pre_std > post_std + 5.0):
            score = mono_drop * 10.0 + line * 200.0 + (pre_std - post_std) * 0.5
            if score > best_right_score and score > 1.0:
                best_right_score = score
                right_x = c + 1

    # ── Gradient coherence top-edge candidate ─────────────────────────────────
    coh_cands, _ = _top_edge_scan(gray, left_x, right_x, min_step=2, zone=0.35)
    coh_top_y = int(coh_cands[0]) if coh_cands.size > 0 else 0

    # Long-line coverage within the detected horizontal span
    sub_w = max(50, right_x - left_x)
    kernel_h_long = cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, int(sub_w * 0.08)), 1))
    lines_h_long = cv2.morphologyEx(thresh_y[:, left_x:right_x], cv2.MORPH_OPEN, kernel_h_long)
    h_line_cov = (lines_h_long > 0).mean(axis=1)

    # ── Top boundary scan  (r: 1 → 0.35·h) ──────────────────────────────────
    top_y = 0
    best_top_score = -1.0
    best_top_line = 0.0
    cum_row_means = _make_cum(row_means)

    for r in range(1, int(h * 0.35)):
        # Reject internal landscape horizons above r
        if r >= 60:
            above_std = _span_mean(cum_row_stds, max(0, r - 30), max(0, r - 5))
            above_mean = _span_mean(cum_row_means, max(0, r - 30), max(0, r - 5))
            if above_std > 18.0 and above_mean > 18.0:
                continue

        pre_std = _span_mean(cum_row_stds, 0, r) if r > 0 else row_stds[0]
        post_std = _span_mean(cum_row_stds, r, min(h, r + 20))
        local_pre_std = _span_mean(cum_row_stds, max(0, r - 15), r) if r > 0 else row_stds[0]
        line = h_line_dens[r]
        pre_mono = _span_mean(cum_mono_row, max(0, r - 10), r) if r > 0 else mono_row[0]
        post_mono = _span_mean(cum_mono_row, r, min(h, r + 20))
        mono_drop = max(0.0, pre_mono - post_mono)

        # Translucent outer header: flat above, active below
        is_outer_trans = (local_pre_std < 5.0 and post_std > 10.0 and r >= 35)

        # Toolbar filter: r < 45 must have substantial line coverage
        if r < 45 and h_line_cov[r] < 0.25 and not is_outer_trans:
            continue

        if line < 0.05 and mono_drop < 0.12 and not is_outer_trans:
            continue
        if r < 30 and line < 0.25 and post_mono > 0.70:
            continue
        if (r < 150 and line < 0.30 and mono_drop < 0.12
                and not is_outer_trans
                and _span_mean(cum_mono_row, r, min(h, r + 30)) > 0.70):
            continue

        # Freeze: strong line candidate already found → ignore weaker followers
        if (top_y > 0 and best_top_line > 0.30
                and _span_mean(cum_mono_row, max(0, top_y - 10), top_y) > 0.85
                and gray[min(h - 1, top_y + 5), :].mean() > 70.0
                and r > top_y + 15):
            continue

        if (pre_mono > 0.40 or pre_std < 15.0 or is_outer_trans) and (
                mono_drop > 0.15 or line > 0.02 or post_std > pre_std + 3.0 or is_outer_trans):
            if best_top_score > 0 and best_top_line > 0.15 and line < 0.15:
                continue
            # Thick frame-band guard
            if (sum(h_line_dens25[max(0, r - 2):min(h, r + 3)] > 0.05) >= 4
                    and pre_mono < 0.90):
                continue
            if pre_mono < 0.70 and line < 0.50:
                continue
            if (line < 0.35 and best_top_score > 0 and top_y >= 35
                    and _span_mean(cum_row_stds, top_y, r) > 3.5):
                continue

            score = mono_drop * 10.0 + line * 300.0 + (post_std - local_pre_std) * 0.5
            if is_outer_trans:
                score += 15.0
            if score > best_top_score and score > 1.0:
                best_top_score = score
                top_y = r
                best_top_line = line

    # Gradient-coherence correction
    if coh_top_y > 0 and 20 <= coh_top_y <= 140:
        if best_top_score <= 0 or top_y > coh_top_y + 30:
            top_y = coh_top_y
        elif best_top_line < 0.05 and 45 <= top_y < coh_top_y <= top_y + 25:
            # Ghost candidate: bottom edge of header bar, no horizontal line
            gap = row_means[top_y:coh_top_y]
            above = row_means[max(0, top_y - 8):top_y]
            below = row_means[coh_top_y:min(h, coh_top_y + 5)]
            if (gap.max() < 40.0
                    and below.mean() > gap.mean() + 40.0
                    and above.mean() > gap.mean() + 5.0):
                top_y = coh_top_y

    # Dynamic dark toolbar gap scanner
    max_top_search = int(h * 0.25)
    is_windowed = (left_x > 30 or right_x < w - 30 or (h_line_dens[:45] > 0.25).any())
    has_toolbar_gap = False
    if is_windowed and 0 < top_y < max_top_search:
        gap_start = -1
        gap_len = 0
        for r in range(max(1, top_y), max_top_search):
            if row_stds[r] < 10.0 and row_means[r] < 45.0:
                if gap_start < 0:
                    gap_start = r
                gap_len += 1
            else:
                if gap_len >= 4:
                    cum_row_means = _make_cum(row_means)
                    cum_row_stds = _make_cum(row_stds)
                    after_mean = _span_mean(cum_row_means, r, min(h, r + 5))
                    after_std = _span_mean(cum_row_stds, r, min(h, r + 5))
                    further_std = _span_mean(cum_row_stds, min(h - 1, r + 12), min(h, r + 28))
                    if ((after_mean > row_means[max(0, r - 1)] + 15.0)
                            or (after_std > 25.0)
                            or (h_line_dens[r] > 0.10)):
                        if further_std < 14.0 and h_line_dens[r] < 0.30:
                            gap_start = -1
                            gap_len = 0
                            continue
                        if top_y < r:
                            top_y = r
                            has_toolbar_gap = True
                        break
                gap_start = -1
                gap_len = 0

    # Verification guard: reject top_y if there is no real bar above it
    if top_y > 20 and not has_toolbar_gap:
        cum_row_means = _make_cum(row_means)
        top_margin_std = _span_mean(cum_row_stds, 0, min(top_y, 20))
        top_margin_mean = _span_mean(cum_row_means, 0, min(top_y, 20))
        if top_margin_std > 8.0 and top_margin_mean > 40.0 and not top_white_bar:
            top_y = 0

    # ── Bottom boundary scan  (r: h-2 → 0.60·h, reversed) ───────────────────
    bot_y = h
    best_bot_score = -1.0
    for r in range(h - 2, int(h * 0.60), -1):
        pre_std = _span_mean(cum_row_stds, max(0, r - 20), r)
        post_std = _span_mean(cum_row_stds, r, h) if r < h - 1 else row_stds[-1]
        line = h_line_dens[r]
        pre_mono = _span_mean(cum_mono_row, max(0, r - 20), r)
        post_mono = (_span_mean(cum_mono_row, r, min(h, r + 10)) if r < h - 1 else mono_row[-1])
        mono_drop = max(0.0, post_mono - pre_mono)

        # Hard reset when a near-flat strip appears near the bottom
        if r > 600 and _span_mean(cum_row_stds, max(0, r - 8), r) < 3.0:
            best_bot_score = -1.0
            bot_y = r
            continue

        if ((post_mono > 0.25 or post_std < 15.0)
                and _span_mean(cum_row_stds, r, min(h, r + 20)) < 20.0
                and (mono_drop > 0.20 or line > 0.05 or pre_std > post_std + 5.0)):
            score = mono_drop * 10.0 + line * 200.0 + (pre_std - post_std) * 0.5
            if score > best_bot_score and score > 2.0:
                best_bot_score = score
                bot_y = r + 1

    # ── Dual-cam layout branch ────────────────────────────────────────────────
    if (right_x - left_x) > max(400, int(w * 0.65)) and is_true_divider:
        div_col = (ln_div > 0).any(axis=1) if ln_div.size > 0 else np.zeros(h, dtype=bool)
        div_indices = np.where(div_col)[0]
        valid_div = [i for i in div_indices if int(h * 0.08) <= i <= int(h * 0.40)]
        if valid_div:
            top_y = int(valid_div[0])

        l_top_y, l_h = _refine_cell_y(img, left_x, cx - left_x,
                                       default_top=top_y, default_bot=bot_y,
                                       gray=gray, sobel_y=sobel_y, mono_m=mono_m)
        r_top_y, r_h = _refine_cell_y(img, cx, right_x - cx,
                                       default_top=top_y, default_bot=bot_y,
                                       gray=gray, sobel_y=sobel_y, mono_m=mono_m)
        l_bot_y = l_top_y + l_h
        r_bot_y = r_top_y + r_h

        left_act = _get_cell_activity(gray[l_top_y:l_bot_y, left_x:cx])
        right_act = _get_cell_activity(gray[r_top_y:r_bot_y, cx:right_x])

        # Shared top
        if abs(l_top_y - r_top_y) <= 50 or max(left_act, right_act) > 10.0:
            shared_top = min(l_top_y, r_top_y)
            l_top_y = r_top_y = shared_top

        # Shared bottom
        if abs(l_bot_y - r_bot_y) <= 15:
            shared_bot = min(l_bot_y, r_bot_y)
            l_h = shared_bot - l_top_y
            r_h = shared_bot - r_top_y
        elif l_bot_y >= h - 5 and r_bot_y < h - 20:
            l_h = r_bot_y - l_top_y
            r_h = r_bot_y - r_top_y
        elif r_bot_y >= h - 5 and l_bot_y < h - 20:
            l_h = l_bot_y - l_top_y
            r_h = l_bot_y - r_top_y
        else:
            l_h = l_bot_y - l_top_y
            r_h = r_bot_y - r_top_y

        cell_left = CameraRegion(
            x=left_x, y=l_top_y, w=cx - left_x, h=l_h,
            area=(cx - left_x) * l_h, activity=left_act,
            center_x=(left_x + cx) / 2.0, center_y=l_top_y + l_h / 2.0, rank=1)
        cell_right = CameraRegion(
            x=cx, y=r_top_y, w=right_x - cx, h=r_h,
            area=(right_x - cx) * r_h, activity=right_act,
            center_x=(cx + right_x) / 2.0, center_y=r_top_y + r_h / 2.0, rank=2)

        # Ranking: right wins if it is clearly more active
        if (left_act < 15.0 and right_act > 30.0) or right_act > left_act + 50.0:
            cell_right.rank = 1
            cell_left.rank = 2
            rois = [cell_right, cell_left]
        else:
            rois = [cell_left, cell_right]

        return _apply_telemetry_guard(rois, gray, h, w)

    # ── Single-cam layout branch ──────────────────────────────────────────────
    main_w = right_x - left_x
    main_h = bot_y - top_y

    # Translucent HUD overlay refinement
    if top_y >= 95 and top_y <= 115 and main_w > 800:
        sub_gray = gray[:, left_x:left_x + main_w]
        sub_sat = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)[:, left_x:left_x + main_w, 1]
        edges_y = np.abs(cv2.Sobel(sub_gray, cv2.CV_64F, 0, 1, ksize=3))
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(10, int(main_w * 0.40)), 1))
        lh = cv2.morphologyEx((edges_y > 35).astype(np.uint8) * 255, cv2.MORPH_OPEN, k)
        line_dens_sub = (lh > 0).mean(axis=1)
        outer_cands = [y for y in range(35, 65) if line_dens_sub[y] > 0.15]
        if outer_cands:
            outer_y = outer_cands[0]
            span_std = float(sub_gray[outer_y:top_y].std())
            span_avg = float(sub_gray[outer_y:top_y].mean())
            span_sat = float(sub_sat[outer_y:top_y].mean())
            if span_std > 20.0 and span_sat > 50.0 and span_avg > 20.0:
                main_h += top_y - outer_y
                top_y = outer_y

    act = _get_cell_activity(gray[top_y:bot_y, left_x:right_x])
    main_roi = CameraRegion(
        x=left_x, y=top_y, w=main_w, h=main_h,
        area=main_w * main_h, activity=act,
        center_x=(left_x + right_x) / 2.0, center_y=(top_y + bot_y) / 2.0,
        rank=1)
    return _apply_telemetry_guard([main_roi], gray, h, w)


# ─────────────────────────────────────────────────────────────────────────────
# Public single-frame API
# ─────────────────────────────────────────────────────────────────────────────

def detect_camera_rois(img: np.ndarray) -> List[CameraRegion]:
    """
    Detect camera ROI(s) in *img* (BGR, uint8).

    Returns a list of CameraRegion sorted by rank (rank=1 is the primary
    camera).  Almost always 1 or 2 elements.
    """
    rois = _detect_raw(img)
    return _postprocess_rois(img, rois)


# ─────────────────────────────────────────────────────────────────────────────
# Video tracker
# ─────────────────────────────────────────────────────────────────────────────

class VideoCameraDetector:
    """
    Stateful video-stream wrapper around detect_camera_rois().

    Fast-path: samples ±3 px boundary strips around the last known ROI and
    checks whether line densities have changed by more than `dens_thresh`.
    If stable → returns the cached result in O(1).

    Full detection runs every `check_interval` frames OR when any boundary
    strip density shift exceeds the threshold.
    """

    def __init__(self, check_interval: int = 15, dens_thresh: float = 0.15):
        self.check_interval = check_interval
        self.dens_thresh = dens_thresh
        self.frame_count: int = 0
        self.last_rois: List[CameraRegion] | None = None
        self.last_densities: list = []

    def reset(self) -> None:
        self.frame_count = 0
        self.last_rois = None
        self.last_densities = []

    def _boundary_densities(self, gray: np.ndarray, roi: CameraRegion):
        """Return (d_top, d_bot, d_left, d_right) line densities for the ROI."""
        h, w = gray.shape

        def _strip_h(r0, r1):
            strip = gray[max(0, r0):min(h, r1), max(0, roi.x):min(w, roi.x + roi.w)]
            if strip.size == 0:
                return 0.0
            s = np.abs(cv2.Sobel(strip, cv2.CV_64F, 0, 1, ksize=3))
            by = (s > 35).astype(np.uint8) * 255
            lh = cv2.morphologyEx(by, cv2.MORPH_OPEN,
                                  cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1)))
            return float((lh > 0).mean())

        def _strip_v(c0, c1):
            strip = gray[max(0, roi.y):min(h, roi.y + roi.h), max(0, c0):min(w, c1)]
            if strip.size == 0:
                return 0.0
            s = np.abs(cv2.Sobel(strip, cv2.CV_64F, 1, 0, ksize=3))
            bx = (s > 35).astype(np.uint8) * 255
            lv = cv2.morphologyEx(bx, cv2.MORPH_OPEN,
                                  cv2.getStructuringElement(
                                      cv2.MORPH_RECT, (1, max(10, int(h * 0.25)))))
            return float((lv > 0).mean())

        d_top = _strip_h(roi.y - 3, roi.y + 4)
        d_bot = _strip_h(roi.y + roi.h - 4, roi.y + roi.h + 3)
        d_left = _strip_v(roi.x - 3, roi.x + 4)
        d_right = _strip_v(roi.x + roi.w - 4, roi.x + roi.w + 3)
        return d_top, d_bot, d_left, d_right

    def process_frame(self, img: np.ndarray) -> List[CameraRegion]:
        """Process one video frame and return the current ROI list."""
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        # Fast-path: check boundary strips only
        fast_ok = (self.last_rois is not None
                   and self.frame_count < self.check_interval)
        if fast_ok:
            for i, roi in enumerate(self.last_rois):
                cur = self._boundary_densities(gray, roi)
                prev = self.last_densities[i]
                if any(abs(c - p) > self.dens_thresh for c, p in zip(cur, prev)):
                    fast_ok = False
                    break

        if fast_ok:
            self.frame_count += 1
            return self.last_rois

        # Full detection
        rois = detect_camera_rois(img)
        self.last_rois = rois
        self.last_densities = [self._boundary_densities(gray, r) for r in rois]
        self.frame_count = 1
        return rois
