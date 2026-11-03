"""Rule-based (no NN) camera type classifier: DAY / NIGHT_THERMAL / DUAL.

Standalone copy used by camera_multitask.py (this project does not depend on media_classifier).

Steps: load -> centre-seam test (DUAL) -> crop black borders and UI strips
-> colour/brightness statistics of the video area -> rules (thermal palette, gray, dark, else DAY).
"""
from __future__ import annotations

import cv2
import numpy as np

DAY, NIGHT, DUAL = "DAY", "NIGHT_THERMAL", "DUAL"

# ---- thresholds (tune on the reviewed data) ----
GRAY_CHROMA_P90 = 8.0       # thermal: p90 of (max-min channel) at most this
GRAY_COLORED_FRAC = 0.10    # thermal: fraction of pixels with chroma>=10 below this
SEAM_FRAC_SURE = 0.90       # at or above this the seam alone decides DUAL
PANEL_DIST_MIN = 8.0        # between SEAM_FRAC_MIN and SURE the two halves must also differ (two cameras):
                            # false seam (road at the centre) 2, real DUAL frames >= 18
TINT_ENTROPY_MAX = 2.0      # ...or only a few distinct tints (thermal: 95% of frames <= 1.9, DAY: 5th percentile 2.1)
TINT_PIXEL_CHROMA = 15      # tint_dev90 looks only at pixels with chroma up to this
FOG_DEV_MIN = 4.0           # 'gray' frame with tint deviation >= this AND a bright floor (below) => DAY (haze/fog):
FOG_LUMA_P5_MIN = 78.0      # thermal AGC keeps the darkest pixels dark; flat thermal frames have dev90 ~0
TINT_DEV_MAX = 5.5          # thermal: colour varies little around the frame's own tint (error plateau 5.2-6.4 on 478 frames)
SEAM_FRAC_MIN = 0.68        # DUAL if this fraction of rows jumps across the centre seam (see seam_fraction):
                            # DUAL frames are >= 0.73, all other labelled frames <= 0.63
DARK_PANEL_MEAN = 25.0      # frame with no seam: mean luma below this => very dark (night)
TEAL_HUE = (78, 100)        # OpenCV hue range of the teal/cyan thermal palette (hot spots yellow/red)
TEAL_FRAC_MIN = 0.66        # colour thermal palette: this fraction of pixels teal => NIGHT_THERMAL
                            # (labelled DAY frames reach 0.62 at most, teal thermal frames are >= 0.70)


def imread(path: str) -> np.ndarray:
    data = np.fromfile(path, np.uint8)  # unicode-safe on Windows
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(path)
    return img


def crop_black(img: np.ndarray, pix_thr: int = 2, min_frac: float = 0.15):
    """Remove black letterbox borders. Returns (cropped, (x0,y0,x1,y1)).

    A column/row is content when >= min_frac of its pixels are above pix_thr.
    Real black borders are exactly ~0; a very dark *camera panel* still has
    sensor noise (~4-6), so it is kept (it must not be mistaken for a border).
    """
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = g.shape
    on = g > pix_thr
    cols = np.where(on.mean(0) >= min_frac)[0]
    rows = np.where(on.mean(1) >= min_frac)[0]
    if len(cols) < 10 or len(rows) < 10:
        return img, (0, 0, w, h)
    x0, x1, y0, y1 = cols[0], cols[-1] + 1, rows[0], rows[-1] + 1
    return img[y0:y1, x0:x1], (x0, y0, x1, y1)


def video_band(img: np.ndarray, pix_thr: int = 2, row_frac: float = 0.6, min_h: float = 0.3):
    """Rows (y0, y1) of the actual video, excluding black strips that only carry UI text.

    crop_black keeps such strips because a few UI pixels make the row 'content'.
    Here a row counts as video only if most of its pixels are above pix_thr (a
    dark thermal panel still has sensor noise > 2, a letterbox strip has ~0).
    Falls back to the whole image if no band >= min_h of the height is found.
    """
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h = g.shape[0]
    on = (g > pix_thr).mean(1) >= row_frac
    on = cv2.morphologyEx(on.astype(np.uint8).reshape(-1, 1), cv2.MORPH_CLOSE, np.ones((9, 1), np.uint8)).ravel()
    d = np.diff(np.concatenate([[0], on, [0]]))
    st, en = np.where(d == 1)[0], np.where(d == -1)[0]
    if len(st) == 0:
        return 0, h
    i = int(np.argmax(en - st))
    if (en[i] - st[i]) < min_h * h:
        return 0, h
    return int(st[i]), int(en[i])


def chroma(img: np.ndarray) -> np.ndarray:
    """Per-pixel max channel spread (0 for pure gray)."""
    i = img.astype(np.int16)
    return i.max(2) - i.min(2)


def tint_dev90(c: np.ndarray) -> float:
    """p90 of the colour deviation from the frame's own median tint (in R-B, G-B units).

    A thermal/IR image is a gray ramp with one constant faint cast, so every pixel sits
    close to the median tint (about 0-4). A daytime camera shows a washed-out scene
    (dry field, overcast) whose colour still varies from place to place (about 5-10+).
    Black UI, blown-out pixels and strongly coloured pixels (UI icons, red lines, hot
    spots; chroma > TINT_PIXEL_CHROMA) are ignored: only the faint tint is judged.
    """
    v = cv2.resize(c, (320, 180), interpolation=cv2.INTER_AREA).astype(np.float32)
    lum = v.mean(2)
    keep = (lum > 20) & (lum < 235)
    low = keep & ((v.max(2) - v.min(2)) <= TINT_PIXEL_CHROMA)
    keep = low if low.sum() >= 500 else keep
    if keep.sum() < 500:
        keep[:] = True
    rb, gb = (v[..., 2] - v[..., 0])[keep], (v[..., 1] - v[..., 0])[keep]
    return float(np.percentile(np.hypot(rb - np.median(rb), gb - np.median(gb)), 90))


def tint_entropy(c: np.ndarray) -> float:
    """Shannon entropy (bits) of the faint colour cast (R-B, G-B) at full resolution.

    A thermal/IR frame has only a few distinct tints (a handful of values cover 90% of
    the pixels), a daytime scene has many. Unlike tint_dev90 it does not care how far a
    tint lies from the median, so a thermal frame whose bright areas have a slightly
    different cast (dev90 ~6) still scores low. Black UI, blown-out and strongly coloured
    pixels are ignored.
    """
    v = c.astype(np.int16)
    lum = v.mean(2)
    keep = (lum > 20) & (lum < 235)
    low = keep & ((v.max(2) - v.min(2)) <= TINT_PIXEL_CHROMA)
    keep = low if low.sum() >= 2000 else keep
    if keep.sum() < 2000:
        return 9.0
    code = ((v[..., 2] - v[..., 0])[keep].astype(np.int32) + 256) * 512 + ((v[..., 1] - v[..., 0])[keep] + 256)
    cnt = np.bincount(code)
    p = cnt[cnt > 0] / cnt.sum()
    return float(-(p * np.log2(p)).sum())


def panel_stats(p: np.ndarray) -> dict:
    """Statistics of one panel; outer 15% is ignored to reduce UI influence."""
    h, w = p.shape[:2]
    my, mx = int(h * .15), int(w * .15)
    c = p[my:h - my, mx:w - mx] if h > 40 and w > 40 else p
    ent = tint_entropy(c)                  # before the speed-up resize: needs the native pixels
    if c.shape[1] > 640:  # speed only; area-averaging keeps chroma statistics
        c = cv2.resize(c, (640, int(c.shape[0] * 640 / c.shape[1])), interpolation=cv2.INTER_AREA)
    ch = chroma(c).astype(np.float32)
    g = cv2.cvtColor(c, cv2.COLOR_BGR2GRAY).astype(np.float32)
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)
    teal = (hsv[..., 1] > 70) & (hsv[..., 2] > 40) & (hsv[..., 0] >= TEAL_HUE[0]) & (hsv[..., 0] <= TEAL_HUE[1])
    return {
        "tint_dev90": tint_dev90(c),
        "tint_entropy": ent,
        "teal_frac": float(teal.mean()),
        "luma_mean": float(g.mean()),
        "luma_std": float(g.std()),
        "luma_p5": float(np.percentile(g, 5)),
        "luma_p95": float(np.percentile(g, 95)),
        "chroma_med": float(np.median(ch)),
        "chroma_p90": float(np.percentile(ch, 90)),
        "colored_frac": float((ch >= 10).mean()),
        "sharp": float(cv2.Laplacian(g, cv2.CV_32F).var()),
    }


def is_gray(s: dict) -> bool:
    """Real thermal/IR video: constant faint tint (chroma <= ~6) and almost no
    coloured pixels. Gray-looking DAY frames (fields, dry bushes) still have
    chroma p90 >= 10 and >10% coloured pixels."""
    foggy = s["tint_dev90"] >= FOG_DEV_MIN and s["luma_p5"] >= FOG_LUMA_P5_MIN
    return (s["chroma_p90"] <= GRAY_CHROMA_P90 and s["colored_frac"] < GRAY_COLORED_FRAC
            and (s["tint_dev90"] <= TINT_DEV_MAX or s["tint_entropy"] <= TINT_ENTROPY_MAX) and not foggy)


def seam_fraction(img: np.ndarray, half: int = 12, sep: int = 3, r0: float = 0.30, r1: float = 0.70,
                  base: tuple = (20, 70), min_jump: float = 15.0, k: float = 2.5) -> float:
    """Fraction of rows (30-70% of the height) with a clear BGR jump across the frame centre.

    At every row the jump at the centre (+-half px) is compared with the typical jump
    in a reference band 20-70 px away (median), so a seam that is only a little
    stronger than the local texture still counts, while ordinary textured scenes do
    not (a random edge hits the same column on few rows). Same idea as
    v6_clean/camera_roi_detector.py (_seam_fraction).
    """
    h, w = img.shape[:2]
    cx = w // 2
    lo, hi = cx - base[1] - sep, cx + base[1] + sep + 1
    if lo < 0 or hi > w or h < 50:
        return 0.0
    band = img[int(h * r0):int(h * r1), lo:hi].astype(np.int16)
    diff = np.abs(band[:, 2 * sep:] - band[:, :-2 * sep]).sum(axis=2)
    d = np.abs(np.arange(diff.shape[1]) + lo + sep - cx)
    ref = (d >= base[0]) & (d <= base[1])
    thr = np.maximum(min_jump, k * np.median(diff[:, ref], axis=1))[:, None]
    return float((diff[:, d <= half] > thr).mean(axis=0).max())


def panel_distance(a: dict, b: dict) -> float:
    """How different two panels look: largest gap of mean luma, chroma p90, luma std, luma p95.

    Two halves of ONE camera (a road or a fence at the frame centre) are statistically alike
    (all gaps ~0-3); two cameras differ in at least one of them."""
    return max(abs(a[k] - b[k]) for k in ("luma_mean", "chroma_p90", "luma_std", "luma_p95"))


def classify(img: np.ndarray, dbg: bool = False) -> dict:
    crop, box = crop_black(img)
    by0, by1 = video_band(crop)
    crop = crop[by0:by1]
    h, w = crop.shape[:2]
    sf = seam_fraction(img)          # full frame: the seam sits at its centre
    out = {"crop_w": w, "crop_h": h, "seam_frac": round(sf, 3)}
    whole = panel_stats(crop)
    out.update({f"all_{k}": round(v, 2) for k, v in whole.items()})

    if sf > SEAM_FRAC_MIN:
        cxc = min(max(img.shape[1] // 2 - box[0], 1), w - 1)          # frame centre in crop coordinates
        dist = panel_distance(panel_stats(crop[:, :cxc]), panel_stats(crop[:, cxc:]))
        out["panel_dist"] = round(dist, 1)
        if sf >= SEAM_FRAC_SURE or dist >= PANEL_DIST_MIN:
            out["cls"], out["why"] = DUAL, f"centre seam on {sf:.0%} of rows, panel gap {dist:.0f}"
            return out

    if whole["luma_mean"] < DARK_PANEL_MEAN:
        out["cls"], out["why"] = NIGHT, "very dark"
    elif whole["teal_frac"] >= TEAL_FRAC_MIN:
        out["cls"], out["why"] = NIGHT, f"teal thermal palette teal={whole['teal_frac']:.2f}"
    elif is_gray(whole):
        out["cls"], out["why"] = NIGHT, f"gray chroma_p90={whole['chroma_p90']:.0f} colored={whole['colored_frac']:.2f}"
    else:
        out["cls"], out["why"] = DAY, f"colour chroma_p90={whole['chroma_p90']:.0f} colored={whole['colored_frac']:.2f}"
    return out
