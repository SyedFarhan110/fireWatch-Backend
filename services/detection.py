from app.core.config import CONF_THRESHOLD
from app.utils.logger import get_logger

logger = get_logger(__name__)


def detect_fire(frame, model, device):
    """
    Run inference using the provided model instance.
    Each camera passes its own model — no shared state.
    """
    if model is None:
        return [], []

    results = model(frame, device=device, verbose=False)

    boxes = []
    detections = []

    for box in results[0].boxes:
        try:
            conf = float(box.conf[0])
        except Exception:
            conf = 0.0

        if conf < CONF_THRESHOLD:
            continue

        try:
            x1, y1, x2, y2 = [round(float(v), 2) for v in box.xyxy[0]]
        except Exception:
            continue

        try:
            cx, cy, w, h = [round(float(v), 2) for v in box.xywh[0]]
        except Exception:
            cx, cy, w, h = 0.0, 0.0, 0.0, 0.0

        try:
            cls_id = int(box.cls[0])
        except Exception:
            cls_id = 0

        boxes.append(box)
        detections.append({
            "class_id": cls_id,
            "class_name": "fire",
            "confidence": round(conf, 4),
            "bbox_xyxy": [x1, y1, x2, y2],
            "bbox_xywh": [cx, cy, w, h],
            "area": round(max(0.0, x2 - x1) * max(0.0, y2 - y1), 2)
        })

    return boxes, detections