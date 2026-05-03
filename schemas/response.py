from pydantic import BaseModel
from typing import List, Optional


class BBoxXYXY(BaseModel):
    x1: float
    y1: float
    x2: float
    y2: float


class Detection(BaseModel):
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: List[float]   # [x1, y1, x2, y2]
    bbox_xywh: List[float]   # [cx, cy, w, h]
    area: float


class FireResponse(BaseModel):
    frame: int
    fire_detected: bool
    intensity: float
    trend: str
    detection_count: int
    detections: List[Detection]