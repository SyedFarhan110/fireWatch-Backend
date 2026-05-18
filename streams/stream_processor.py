import cv2
import threading
import time
from collections import deque
from app.services.detection import detect_fire
from app.services.intensity import calculate_fire_intensity
from app.services.trend import TrendAnalyzer
from app.services.direction import calculate_direction, DIRECTION_HISTORY
from app.services.fire_nature import FireNatureAnalyzer, fire_nature_label
from app.services.flammable_service import FlammableDetector
from app.core.model_loader import load_model_instance   # ← factory, not global
from app.core.config import MAX_HISTORY, STREAM_TIMEOUT, STREAM_CONNECT_RETRIES
from app.utils.logger import get_logger

logger = get_logger(__name__)


class StreamProcessor:
    def __init__(self, stream_url, cam_id: str = "unknown", frame_skip: int = 0):
        self.stream_url = stream_url
        self.cam_id = cam_id
        self.frame_skip = frame_skip
        self.capture = None
        self.connected = False
        self.running = False
        self.frame_count = 0

        # ── Each camera loads its own model instance ──
        self.model, self.device = load_model_instance(cam_id=cam_id)

        self.trend_analyzer = TrendAnalyzer(MAX_HISTORY)
        self.cx_history = deque(maxlen=DIRECTION_HISTORY)
        self.cy_history = deque(maxlen=DIRECTION_HISTORY)

        # ── Stateful consecutive-frame fire nature classifier ──
        self.fire_nature_analyzer = FireNatureAnalyzer()

        # ── Background Flammable Objects Detector (YOLOv11n) ──
        self.flammable_detector = FlammableDetector(cam_id=cam_id, interval_seconds=2)

        self.latest_result = {}
        self.latest_frame = None
        self.results_history = []
        self.lock = threading.Lock()
        self.new_result_event = threading.Event()
        self.thread = None

        self._initialize_capture()

    def _initialize_capture(self):
        for attempt in range(STREAM_CONNECT_RETRIES):
            try:
                logger.info(f"[{self.cam_id}] Connecting (attempt {attempt + 1}): {self.stream_url}")
                self.capture = cv2.VideoCapture(self.stream_url)

                if self.stream_url.lower().startswith("rtsp://"):
                    self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                elif self.stream_url.lower().startswith(("http://", "https://")):
                    self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 10)

                self.capture.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, STREAM_TIMEOUT * 1000)

                if self.stream_url.lower().startswith(("http://", "https://")):
                    logger.info(f"[{self.cam_id}] ⏳ Buffering remote stream...")
                    time.sleep(3)

                ret, _ = self.capture.read()
                if ret:
                    self.connected = True
                    logger.info(f"[{self.cam_id}] ✅ Connected")
                    return
                else:
                    logger.warning(f"[{self.cam_id}] ⚠️ Failed to read frame during validation")
                    self.capture.release()
            except Exception as e:
                logger.error(f"[{self.cam_id}] ❌ Connection error: {e}")
                if self.capture:
                    self.capture.release()

        logger.error(f"[{self.cam_id}] ❌ Failed to connect after {STREAM_CONNECT_RETRIES} attempts")
        self.connected = False

    def process_stream(self):
        if not self.connected:
            logger.error(f"[{self.cam_id}] Not connected, cannot process")
            return

        self.running = True
        logger.info(f"[{self.cam_id}] 🔄 Producer thread started")

        warmup_failures = 0
        max_warmup_failures = 5
        eof_count = 0
        max_eof_tolerance = 3

        while self.running:
            try:
                ret, frame = self.capture.read()
                if not ret:
                    if warmup_failures < max_warmup_failures:
                        warmup_failures += 1
                        time.sleep(1)
                        eof_count = 0
                        continue
                    else:
                        eof_count += 1
                        if eof_count == 1:
                            logger.info(f"[{self.cam_id}] 📹 End of stream after {self.frame_count} frames")
                        if eof_count >= max_eof_tolerance:
                            logger.info(f"[{self.cam_id}] 🛑 Stream ended. Total: {self.frame_count} frames")
                            with self.lock:
                                self.latest_result["status"] = "stream_ended"
                            self.running = False
                            break
                        time.sleep(0.5)
                        continue

                if warmup_failures > 0:
                    logger.info(f"[{self.cam_id}] ✅ Buffer ready, starting inference")
                warmup_failures = 0
                eof_count = 0

                self.frame_count += 1
                
                # ── Feed frame to background Flammable Detector ──
                self.flammable_detector.update_frame(frame)

                if self.frame_skip > 0 and self.frame_count % self.frame_skip != 0:
                    continue

                # ── Use this camera's own model instance ──
                boxes, detections = detect_fire(frame, self.model, self.device)
                intensity_data = calculate_fire_intensity(boxes)
                self.trend_analyzer.update(intensity_data["raw_area"])
                trend = self.trend_analyzer.get_trend()

                if detections:
                    avg_cx = sum(d["bbox_xywh"][0] for d in detections) / len(detections)
                    avg_cy = sum(d["bbox_xywh"][1] for d in detections) / len(detections)
                    self.cx_history.append(avg_cx)
                    self.cy_history.append(avg_cy)

                direction_data = calculate_direction(self.cx_history, self.cy_history)

                # ── Classify fire nature via consecutive-frame analysis ──
                fire_detected_flag = intensity_data["level_score"] > 0
                nature = self.fire_nature_analyzer.update(
                    fire_detected=fire_detected_flag,
                    intensity_data=intensity_data,
                    direction_data=direction_data,
                    trend=trend,
                )
                nature_label = fire_nature_label(nature)
                
                # ── Flammable objects detection (from background YOLO) ──
                has_flammable, flammable_objs = self.flammable_detector.get_latest()

                # Annotate frame
                annotated_frame = frame.copy()
                for det in detections:
                    x1, y1, x2, y2 = [int(v) for v in det["bbox_xyxy"]]
                    conf = det["confidence"]
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                    label = f"Fire {conf:.2f}"
                    (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                    cv2.rectangle(annotated_frame, (x1, y1 - lh - 8), (x1 + lw, y1), (0, 0, 255), -1)
                    cv2.putText(annotated_frame, label, (x1, y1 - 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                for i, text in enumerate([
                    f"[{self.cam_id}] Frame: {self.frame_count}",
                    f"Level: {intensity_data['level']} ({intensity_data['coverage_pct']}%)",
                    f"Trend: {trend}",
                    f"Direction: {direction_data['direction']}",
                    f"Zone: {direction_data['zone']}",
                    f"Nature: {nature_label}",
                    f"Flammables: {', '.join(flammable_objs) if has_flammable else 'None'}",
                ]):
                    # If flammables are detected, make the text color orange/red, otherwise green
                    color = (0, 165, 255) if (has_flammable and "Flammables" in text) else (0, 255, 0)
                    cv2.putText(annotated_frame, text, (10, 28 + i * 26),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

                result = {
                    "frame": self.frame_count,
                    "cam_id": self.cam_id,
                    "fire_detected": intensity_data["level_score"] > 0,
                    "fire_nature": nature,           # "static_fire" | "dynamic_fire" | None
                    "fire_nature_label": nature_label,  # Human-readable label
                    "intensity": intensity_data,
                    "trend": trend,
                    "direction": direction_data,
                    "detections": detections,
                    "detection_count": len(detections),
                    "has_flammable": has_flammable,
                    "flammable_objects": flammable_objs
                }

                with self.lock:
                    self.latest_result = result
                    self.latest_frame = annotated_frame
                    self.results_history.append(result)
                    if len(self.results_history) > 100:
                        self.results_history.pop(0)

                self.new_result_event.set()

            except Exception as e:
                logger.error(f"[{self.cam_id}] ❌ Error: {e}")
                time.sleep(1)

        self.capture.release()
        logger.info(f"[{self.cam_id}] 🛑 Producer stopped")

    def start(self):
        if not self.connected:
            logger.error(f"[{self.cam_id}] Cannot start: not connected")
            return False
        if self.thread and self.thread.is_alive():
            logger.warning(f"[{self.cam_id}] Already running")
            return False
        self.thread = threading.Thread(target=self.process_stream)
        self.thread.daemon = True
        self.thread.start()
        self.flammable_detector.start()
        logger.info(f"[{self.cam_id}] ✅ Producer thread started")
        return True

    def stop(self):
        self.running = False
        self.flammable_detector.stop()
        self.new_result_event.set()
        logger.info(f"[{self.cam_id}] Stopping stream")

    def get_latest(self, timeout=5.0):
        got_new = self.new_result_event.wait(timeout=timeout)
        self.new_result_event.clear()
        with self.lock:
            return self.latest_result.copy(), got_new

    def get_result(self):
        with self.lock:
            if not self.connected:
                return {"error": "Stream not connected"}
            return self.latest_result.copy()

    def get_latest_frame(self):
        with self.lock:
            if self.latest_frame is None:
                return None
            ret, buffer = cv2.imencode(
                ".jpg", self.latest_frame,
                [cv2.IMWRITE_JPEG_QUALITY, 80]
            )
            return buffer.tobytes() if ret else None