import threading
import time
import cv2
from ultralytics import YOLO
from app.utils.logger import get_logger

logger = get_logger(__name__)

# Subset of COCO dataset classes that are generally considered highly flammable
# or constitute a significant fire hazard/fuel load.
FLAMMABLE_COCO_CLASSES = {
    "bottle",          # Could contain alcohol/chemicals
    "couch",           # Upholstery
    "bed",             # Mattress/sheets
    "chair",           # Often wood or fabric
    "book",            # Paper
    "backpack",        # Fabric
    "handbag",         # Fabric/Leather
    "suitcase",        # Fabric/Plastics
    "potted plant",    # Dry organic material
    "dining table",    # Wood
}

class FlammableDetector:
    """
    Background worker that runs a lightweight YOLO model (yolo11n.pt) 
    periodically to detect standard flammable objects from the COCO dataset.
    """

    def __init__(self, cam_id: str, interval_seconds: int = 2):
        self.cam_id = cam_id
        # We can run this much faster than Ollama, e.g. every 2 seconds
        self.interval_seconds = interval_seconds
        self.running = False
        self.thread = None
        self.has_flammable = False
        self.latest_objects = []
        self.frame_to_process = None
        self.lock = threading.Lock()
        
        # We will lazy-load the model inside the thread to avoid blocking __init__
        self.model = None

    def start(self):
        if self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        logger.info(f"[{self.cam_id}] FlammableDetector YOLO thread started")

    def stop(self):
        self.running = False

    def update_frame(self, frame):
        """Pass the current frame from the main stream. We only keep the very latest."""
        with self.lock:
            self.frame_to_process = frame.copy()

    def get_latest(self):
        """Returns (has_flammable: bool, list_of_objects: list)"""
        with self.lock:
            return self.has_flammable, list(self.latest_objects)

    def _run(self):
        # Load the ultralytics YOLO11 nano model
        # This will automatically download 'yolo11n.pt' if it doesn't exist
        try:
            self.model = YOLO("yolo11n.pt")
            logger.info(f"[{self.cam_id}] YOLOv11n loaded successfully for flammable detection.")
        except Exception as e:
            logger.error(f"[{self.cam_id}] Failed to load yolo11n.pt: {e}")
            self.running = False
            return

        while self.running:
            frame_to_send = None
            with self.lock:
                if self.frame_to_process is not None:
                    frame_to_send = self.frame_to_process
                    self.frame_to_process = None

            if frame_to_send is not None:
                try:
                    # Run inference on the frame
                    results = self.model(frame_to_send, verbose=False)
                    
                    detected_hazards = set()
                    
                    if len(results) > 0:
                        for box in results[0].boxes:
                            conf = float(box.conf[0])
                            if conf < 0.35:  # Confidence threshold
                                continue
                                
                            cls_id = int(box.cls[0])
                            cls_name = self.model.names[cls_id]
                            
                            if cls_name in FLAMMABLE_COCO_CLASSES:
                                detected_hazards.add(cls_name)

                    with self.lock:
                        self.has_flammable = len(detected_hazards) > 0
                        self.latest_objects = list(detected_hazards)

                    if self.has_flammable:
                        logger.warning(f"[{self.cam_id}] ⚠️ FLAMMABLE HAZARDS: {', '.join(self.latest_objects)}")
                            
                except Exception as e:
                    logger.error(f"[{self.cam_id}] YOLO flammable detection error: {e}")

            # Sleep in short increments to allow quick exit if stop() is called
            for _ in range(int(self.interval_seconds * 10)):
                if not self.running:
                    break
                time.sleep(0.1)
