import os
import torch
from ultralytics import YOLO
from app.core.config import MODEL_PATH, LABELS_PATH
from app.utils.logger import get_logger

logger = get_logger(__name__)


def load_labels(path: str):
    try:
        if not os.path.exists(path):
            return []
        with open(path, "r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]
    except Exception:
        return []


def get_device():
    if torch.cuda.is_available():
        logger.info(f"✅ CUDA available — GPU: {torch.cuda.get_device_name(0)}")
        return "cuda"
    else:
        logger.warning("❌ CUDA not available — falling back to CPU")
        return "cpu"


def load_model_instance(cam_id: str = "unknown"):
    """
    Load a fresh YOLO model instance for a specific camera.
    Each camera gets its own instance so inference runs independently.
    """
    device = get_device()

    if not os.path.exists(MODEL_PATH):
        logger.error(f"❌ Model file not found: {MODEL_PATH}")
        return None, device

    try:
        model = YOLO(MODEL_PATH)
        model.to(device)
        logger.info(f"✅ Model loaded for cam_id={cam_id} | device={device} | file={MODEL_PATH}")
        return model, device
    except Exception as e:
        logger.error(f"❌ Failed to load model for cam_id={cam_id}: {e}")
        return None, device


# Keep labels as a global (read-only, safe to share)
labels = load_labels(LABELS_PATH)
device = get_device()