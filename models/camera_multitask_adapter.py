import sys
from pathlib import Path

import cv2
import numpy as np

from models.base_model import BaseModel

_camera_dir = str(Path(__file__).resolve().parent.parent / "camera_detectors")
if _camera_dir not in sys.path:
    sys.path.insert(0, _camera_dir)

from camera_multitask import CameraMultitask, annotate, DAY, NIGHT  # noqa: E402

# class ids understood by the web viewer palette (1 = blue, 2 = red mask overlay)
_CLASS_ID = {DAY: 1, NIGHT: 2}


class CameraMultitaskAdapter(BaseModel):
    """Camera ROI detection + per-camera type classification (DAY / NIGHT_THERMAL)."""

    def __init__(self, task='det'):
        self.task = task
        self._mt = CameraMultitask()
        self.is_video_mode = False

    def reset(self):
        self._mt.reset()

    def set_video_mode(self, is_video: bool):
        self.is_video_mode = is_video
        self._mt.set_video_mode(is_video)

    def predict(self, image_path_or_array, conf_threshold=0.25):
        if isinstance(image_path_or_array, (str, Path)):
            arr = np.fromfile(str(image_path_or_array), dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        else:
            img = image_path_or_array
        if img is None:
            return {'boxes': [], 'masks': [], 'classes': [], 'annotated_img': None}

        h, w = img.shape[:2]
        cams = self._mt.process(img)
        boxes, masks, classes = [], [], []
        for c in cams:
            r = c.region
            x1, y1 = int(max(0, min(w, r.x))), int(max(0, min(h, r.y)))
            x2, y2 = int(max(0, min(w, r.x + r.w))), int(max(0, min(h, r.y + r.h)))
            boxes.append([x1, y1, x2, y2])
            m = np.zeros((h, w), dtype=np.uint8)
            m[y1:y2, x1:x2] = 1
            masks.append(m)
            classes.append(_CLASS_ID.get(c.cls, 0))

        return {
            'boxes': boxes,
            'masks': masks,
            'classes': classes,
            'annotated_img': annotate(img, cams) if cams else img.copy(),
            'cameras': [{'box': b, 'type': c.cls, 'why': c.why} for b, c in zip(boxes, cams)],
        }

    def predict_and_save(self, image_path, save_dir):
        preds = self.predict(image_path)
        if preds['annotated_img'] is not None:
            save_path = Path(save_dir) / Path(image_path).name
            ok, buf = cv2.imencode(save_path.suffix.lower() or ".jpg", preds['annotated_img'])
            if ok:
                buf.tofile(str(save_path))
