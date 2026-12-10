"""Zoom label reader (../zoom_reader, zoomkit) as an evaluator model.

Every frame: each place the app's zoom label can take (zoom_reader/data/interfaces.json: the main one and the split
screen's) is read by that app's own reader (zoomkit.glyph.LabelReader - no OCR), which also says whether a label is
there and whose it is (zoom / wide / ir / night camera). In video mode a short chain per camera over the last frames'
candidates (zoomkit.chain.least_moving) gives the steady value beside the frame's own reading.

The result is drawn on the frame and kept in `last_zoom` (the server sends it to the page as the separate "zoom"
field):
  dict(layout, value (the zoom camera's steady value or None), raw (this frame's top reading), p, camera, slot,
       labels: [dict(slot, camera, kind, value, p, box)], cameras: {camera: steady value}, stale_frames)

The project's path: config_paths.yaml -> external_paths.zoom_reader (default ../zoom_reader).
Layouts: data/interfaces.json and data/templates/*.json there (the template generator, make_template.py). A layout
reads when its model is learned (data/glyph_<model>.npz + _mlp.npz) - a template may reuse another app's model at
another size - or, for a template without one, with the OCR (only when this Python has rapidocr_onnxruntime).

The template generator here: a video on which no layout finds its label for AUTO_AFTER frames -> the frames seen
(every 10th, up to 60) go to zoom_reader's make_template.py (its own Python, ../zoom_reader/venv, in the
background); the template it saves is read from the next frame on. last_zoom["generator"] says how it went.
"""
from __future__ import annotations

import collections
import os
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

import cv2
import numpy as np

from models.base_model import BaseModel


def _zoom_reader_dir() -> Path:
    root = Path(__file__).resolve().parent.parent
    rel = "../zoom_reader"
    cfg = root / "config_paths.yaml"
    if cfg.exists():
        try:
            import yaml
            rel = (yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}).get("external_paths", {}).get("zoom_reader", rel)
        except Exception:
            pass
    p = (root / rel).resolve()
    if not (p / "zoomkit").is_dir():
        raise FileNotFoundError(f"zoom_reader не знайдено: {p} (config_paths.yaml -> external_paths.zoom_reader)")
    return p


_ZR = _zoom_reader_dir()
if str(_ZR) not in sys.path:
    sys.path.insert(0, str(_ZR))

from zoomkit import chain as _chain, glyph as _glyph, interfaces as _interfaces, labels as _labels  # noqa: E402

# class ids of the web viewer palette: 2 red, 3 green, 4 yellow, 5 purple
_CLASS = {"zoom": 3, "wide": 4, "ir": 2, "night": 5}
_BGR = {"zoom": (80, 220, 80), "wide": (0, 220, 255), "ir": (60, 60, 255), "night": (255, 80, 255)}
_NAME = {"zoom": "ZOOM", "wide": "WIDE", "ir": "IR", "night": "NIGHT"}

WINDOW = 24          # frames of the per-camera chain in video mode
LOCK_AFTER = 5       # a layout found on this many frames is kept for the video (until a new video / no label long)
UNLOCK_AFTER = 300   # frames without any label of the locked layout -> look at every layout again
AUTO_AFTER = 150     # video frames with no layout's label -> the template generator on the frames seen
AUTO_EVERY = 10      # of those frames: every 10th kept for it (up to AUTO_FRAMES)
AUTO_FRAMES = 60


def _has_ocr():
    try:
        import rapidocr_onnxruntime  # noqa: F401
        return True
    except Exception:
        return False


def _zr_python():
    for p in (_ZR / "venv" / "Scripts" / "python.exe", _ZR / "venv" / "bin" / "python"):
        if p.is_file():
            return str(p)
    return sys.executable


class ZoomLabelAdapter(BaseModel):
    def __init__(self, layout=None, task="det"):
        self.task = task
        self.ocr_ok = _has_ocr()
        self._load_layouts()
        if not self.readers:
            raise RuntimeError(f"жодної навченої моделі мітки зуму в {_ZR / 'data'}")
        self.fixed_layout = layout if layout and layout != "auto" else None
        self.is_video_mode = False
        self.last_zoom = None
        self._gen = None                      # the generator's state: dict(state, message, template)
        self._gen_lock = threading.Lock()
        self._new_video()

    def _load_layouts(self):
        _interfaces.reload()
        self.readers, self.specs = {}, {}
        for name in _interfaces.names():
            spec = _interfaces.get(name)
            if spec.model == "ocr" and not self.ocr_ok:
                continue
            r = _labels.reader_of(spec)
            if r is not None:
                self.readers[name], self.specs[name] = r, spec

    # ── state ────────────────────────────────────────────────────────────────
    def _new_video(self):
        self.layout = self.fixed_layout
        self._votes = collections.Counter()
        self._missing = 0
        self._none = 0                        # video frames in a row with no layout's label (no layout locked)
        self._seen = collections.deque(maxlen=AUTO_FRAMES)
        self._n = 0
        with self._gen_lock:
            if self._gen is not None and self._gen.get("state") != "running":
                self._gen = None
        self.reset()

    def reset(self):
        self._hist = collections.defaultdict(lambda: collections.deque(maxlen=WINDOW))
        self._last = {}
        self._stale = 0

    def set_video_mode(self, is_video: bool):
        self.is_video_mode = is_video
        self._new_video()

    # ── reading ──────────────────────────────────────────────────────────────
    def _read_layout(self, img, layout):
        R, spec = self.readers[layout], self.specs[layout]
        h, w = img.shape[:2]
        out = []
        if spec.is_template and not spec.fits(w, h):      # a template is for the screen shape it was made on
            return out
        for slot, ((x0, y0, x1, y1), crop) in spec.crops(img).items():
            r = R.read(crop)
            if r is None:
                continue
            cands = _glyph.LabelReader.value_candidates(r)
            if not cands:
                continue
            out.append(dict(slot=slot, camera=r["camera"], kind=r["kind"], kind_score=round(float(r["kind_score"]), 3),
                            value=float(cands[0][0]), p=round(float(cands[0][1]), 4),
                            cands=[(float(v), float(p)) for v, p in cands[:4]], box=[x0, y0, x1, y1]))
        return out

    def _find(self, img):
        if self.layout is not None:
            labs = self._read_layout(img, self.layout)
            if labs or self.fixed_layout:
                self._missing = 0
                return self.layout, labs
            self._missing += 1
            if self._missing < UNLOCK_AFTER:
                return self.layout, labs
            self.layout, self._votes = None, collections.Counter()
        best = (None, [])
        for name in list(self.readers):
            labs = self._read_layout(img, name)
            if labs and (best[0] is None or max(l["kind_score"] for l in labs) > max(l["kind_score"] for l in best[1])):
                best = (name, labs)
        if best[0] is not None and self.is_video_mode:
            self._votes[best[0]] += 1
            if self._votes[best[0]] >= LOCK_AFTER:
                self.layout, self._missing = best[0], 0
        return best

    def _steady(self, labs):
        """The per-camera chain over the last WINDOW frames: its value at this frame."""
        seen = set()
        for l in labs:
            if l["camera"] in seen:
                continue
            seen.add(l["camera"])
            self._hist[l["camera"]].append(l["cands"])
        out = {}
        for cam, h in self._hist.items():
            if cam not in seen:
                continue
            costs = [[(v, max(_chain.GLYPH_FLOOR, _chain.GLYPH_COST * -np.log(max(p, 1e-9)))) for v, p in c] for c in h]
            picked = _chain.least_moving(costs)
            v = next((x for x in reversed(picked) if x is not None), None)
            if v is not None:
                out[cam] = float(v)
        return out

    def predict(self, image_path_or_array, conf_threshold=0.25):
        if isinstance(image_path_or_array, (str, Path)):
            img = cv2.imdecode(np.fromfile(str(image_path_or_array), dtype=np.uint8), cv2.IMREAD_COLOR)
        else:
            img = image_path_or_array
        if img is None:
            return {"boxes": [], "masks": [], "classes": [], "annotated_img": None, "zoom": None}

        self._apply_generated()
        layout, labs = self._find(img)
        if self.is_video_mode:
            self._n += 1
            self._none = 0 if labs else self._none + 1
            if self.layout is None and self._n % AUTO_EVERY == 0:
                self._seen.append((self._n, img.copy()))
            if self._none >= AUTO_AFTER and self.layout is None and self._gen is None and len(self._seen) >= 12:
                self._start_generator(img.shape)
            steady = self._steady(labs)
            if steady:
                self._last.update(steady)
                self._stale = 0
            else:
                self._stale += 1
            cams = {c: v for c, v in self._last.items()}
        else:
            cams = {}
            for l in labs:
                cams.setdefault(l["camera"], l["value"])
        zl = next((l for l in labs if l["camera"] == "zoom"), None)
        main = zl or (labs[0] if labs else None)
        self.last_zoom = dict(
            layout=layout, value=cams.get("zoom"), raw=zl["value"] if zl else None, p=zl["p"] if zl else None,
            camera=main["camera"] if main else None, slot=main["slot"] if main else None,
            labels=[{k: l[k] for k in ("slot", "camera", "kind", "kind_score", "value", "p", "box")} for l in labs],
            cameras=cams, stale_frames=self._stale, models=sorted(self.readers),
            generator=dict(self._gen) if self._gen else None)

        ann = img.copy()
        for l in labs:
            x0, y0, x1, y1 = l["box"]
            col = _BGR.get(l["camera"], (0, 255, 0))
            cv2.rectangle(ann, (x0, y0), (x1, y1), col, 2)
            txt = f"{_NAME.get(l['camera'], l['camera'])} {l['value']:g}x p={l['p']:.2f}"
            cv2.putText(ann, txt, (x0, y1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
            cv2.putText(ann, txt, (x0, y1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
        z = self.last_zoom["value"]
        head = (f"ZOOM {z:g}x" if z is not None else "ZOOM -") + f"   [{layout or 'no label'}]"
        cv2.rectangle(ann, (0, 0), (min(ann.shape[1], 420), 34), (0, 0, 0), -1)
        cv2.putText(ann, head, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (80, 220, 80) if z is not None else (160, 160, 160), 2)

        boxes = [l["box"] for l in labs]
        return {"boxes": boxes, "masks": [], "classes": [_CLASS.get(l["camera"], 3) for l in labs],
                "annotated_img": ann, "zoom": self.last_zoom}

    # ── the template generator (zoom_reader/make_template.py) ───────────────
    def _start_generator(self, shape):
        h, w = shape[:2]
        name = f"auto_{w}x{h}_{abs(hash(tuple(f for f, _ in self._seen))) % 10 ** 6:06d}"
        frames = list(self._seen)
        self._gen = dict(state="running", message=f"шукаю мітку зуму OCR на {len(frames)} кадрах…", template=name)
        threading.Thread(target=self._run_generator, args=(name, frames), daemon=True).start()

    def _run_generator(self, name, frames):
        tmp = Path(tempfile.gettempdir()) / f"zoom_frames_{name}.npz"
        try:
            np.savez(tmp, fi=np.array([f for f, _ in frames]), frames=np.stack([im for _, im in frames]))
            p = subprocess.run([_zr_python(), str(_ZR / "make_template.py"), "--frames-npz", str(tmp), "--name", name],
                               cwd=str(_ZR), capture_output=True, text=True, encoding="utf-8", errors="replace",
                               timeout=900, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
            out = (p.stdout or "") + (p.stderr or "")
            tail = " | ".join(l for l in out.strip().splitlines()[-4:])
            path = _ZR / "data" / "templates" / f"{name}.json"
            if p.returncode == 0 and path.is_file():
                import json
                t = json.loads(path.read_text(encoding="utf-8"))
                if t.get("model") == "ocr" and not self.ocr_ok:
                    msg = (f"мітку знайдено ({t['slots'].get('main')}), але її нема чим читати тут: навчіть модель - "
                           f"python make_template.py <відео> --train (zoom_reader)")
                    state = "needs_model"
                else:
                    msg, state = f"шаблон {name}: модель {t.get('model')} x{t.get('scale', 1)}", "done"
            else:
                msg, state = "мітку зуму не знайдено: " + tail[-300:], "failed"
        except Exception as e:      # noqa: BLE001
            msg, state = f"генератор впав: {e}", "failed"
        finally:
            try:
                tmp.unlink()
            except OSError:
                pass
        with self._gen_lock:
            self._gen = dict(state=state, message=msg, template=name, fresh=state == "done")

    def _apply_generated(self):
        with self._gen_lock:
            if not self._gen or not self._gen.get("fresh"):
                return
            self._gen["fresh"] = False
        self._load_layouts()
        self.layout, self._votes, self._missing, self._none = None, collections.Counter(), 0, 0

    def predict_and_save(self, image_path, save_dir):
        preds = self.predict(image_path)
        if preds["annotated_img"] is not None:
            save_path = Path(save_dir) / Path(image_path).name
            ok, buf = cv2.imencode(save_path.suffix.lower() or ".jpg", preds["annotated_img"])
            if ok:
                buf.tofile(str(save_path))
