# 🔥 FireWatch — FastAPI Backend

A real-time fire detection inference server built with FastAPI, OpenCV, and YOLOv8. Designed to run on NVIDIA Jetson devices. Supports multiple simultaneous camera streams, each with its own independent YOLO model instance for maximum throughput.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Setup & Installation](#setup--installation)
- [Configuration](#configuration)
- [API Reference](#api-reference)
- [Architecture](#architecture)
- [Multi-Camera Model Isolation](#multi-camera-model-isolation)
- [Fire Detection Pipeline](#fire-detection-pipeline)
- [Intensity Levels](#intensity-levels)
- [Direction Tracking](#direction-tracking)
- [Streaming Modes](#streaming-modes)
- [Performance Tuning](#performance-tuning)
- [Known Issues & Notes](#known-issues--notes)

---

## Overview

FireWatch backend accepts video files or RTSP/HTTP stream URLs, runs YOLO fire detection frame-by-frame in background threads, and exposes the results via REST endpoints. Each registered camera (`cam_id`) runs its own processor thread and its own YOLO model instance — so multiple cameras do not block each other.

```
Video File / RTSP URL
        │
        ▼
  StreamProcessor (per camera)
        │
        ├── OpenCV VideoCapture (reads frames)
        ├── YOLO model instance (dedicated per camera)
        ├── FireDetection → boxes + confidence scores
        ├── IntensityCalculator → area coverage %
        ├── TrendAnalyzer → Increasing / Decreasing / Stable
        └── DirectionTracker → up / down / left / right / diagonals
                │
                ▼
        results_history (last 100 frames)
        latest_result (current frame)
        latest_frame (annotated JPEG)
                │
                ▼
        FastAPI endpoints (REST + SSE + MJPEG)
```

---

## Features

- ✅ Per-camera YOLO model instances — no inference blocking between cameras
- ✅ Video file upload (mp4, avi, mov, mkv) or RTSP/HTTP stream URL
- ✅ Real-time MJPEG video feed with bounding boxes drawn on frames
- ✅ Server-Sent Events (SSE) for push-based result streaming
- ✅ Fire intensity scoring (NONE / LOW / MEDIUM / HIGH / CRITICAL)
- ✅ Fire trend analysis (Increasing / Decreasing / Stable)
- ✅ Fire direction tracking (8 directions + zone mapping)
- ✅ Frame history with per-frame fire summary
- ✅ Jetson health endpoint (GPU, CPU, RAM stats)
- ✅ Strict false-positive filtering (aspect ratio, min box size)
- ✅ Frame skip support to reduce CPU/GPU load

---

## Project Structure

```
app/
├── main.py                        # FastAPI app entry point
├── api/
│   └── routes.py                  # All API endpoints
├── core/
│   ├── config.py                  # Global constants (thresholds, paths, limits)
│   └── model_loader.py            # Per-camera YOLO model factory
├── data/
│   └── response.py                # Pydantic response schemas
├── services/
│   ├── detection.py               # YOLO inference wrapper
│   ├── intensity.py               # Fire intensity calculator
│   ├── trend.py                   # Trend analyzer (moving average)
│   └── direction.py               # Fire direction tracker
├── streams/
│   ├── stream_processor.py        # Per-camera producer thread
│   └── stream_registry.py         # Camera registry (start/stop/list)
├── utils/
│   └── logger.py                  # Shared logger
├── models/
│   ├── fire_model.pt              # YOLOv8 fire detection model weights
│   └── labels.txt                 # Class labels (one per line)
└── uploaded_videos/               # Temporary storage for uploaded video files
```

---

## Setup & Installation

### Prerequisites

- Python 3.10+
- CUDA-capable GPU (NVIDIA Jetson or desktop GPU) — CPU fallback supported
- PyTorch with CUDA support
- A trained YOLOv8 fire detection model (`.pt` file)

### Install dependencies

```bash
pip install fastapi uvicorn ultralytics opencv-python torch torchvision psutil
```

Or using a requirements file:

```bash
pip install -r requirements.txt
```

### `requirements.txt`

```
fastapi
uvicorn[standard]
ultralytics
opencv-python
torch
torchvision
psutil
python-multipart
```

### Place your model

```bash
mkdir -p models
cp your_fire_model.pt models/fire_model.pt
echo "fire" > models/labels.txt
```

### Run the server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

For production on Jetson (no reload, workers=1 because GPU memory is shared):

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1
```

> **Important:** Always use `--workers 1` when running on a single GPU. Multiple workers would each try to load model instances into the same GPU memory.

---

## Configuration

All tunable constants live in `app/core/config.py`:

```python
MODEL_PATH = "models/fire_model.pt"     # Path to YOLO weights
CONF_THRESHOLD = 0.55                   # Minimum confidence to count as detection
MAX_HISTORY = 10                        # Frames used for trend analysis window
LABELS_PATH = "models/labels.txt"       # Class label file
STREAM_TIMEOUT = 10                     # Seconds to wait for RTSP connection
STREAM_CONNECT_RETRIES = 2              # Retry attempts for stream connection
```

Intensity thresholds in `app/services/intensity.py`:

```python
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
MIN_BOX_WIDTH = 30          # Ignore boxes smaller than this
MIN_BOX_HEIGHT = 30
MIN_AREA = 900              # px² minimum
INTENSITY_LOW = 0.01        # >1% of frame
INTENSITY_MEDIUM = 0.03     # >3% of frame
INTENSITY_HIGH = 0.07       # >7% of frame
INTENSITY_CRITICAL = 0.15   # >15% of frame
```

Direction sensitivity in `app/services/direction.py`:

```python
MIN_MOVEMENT_PX = 8         # Pixel movement below this = Stable
DIRECTION_HISTORY = 6       # Frames averaged for smoothed direction
```

---

## API Reference

Base URL: `http://{jetson_ip}:{port}`

### Health

#### `GET /health`
Check server status, GPU availability, CPU and RAM usage.

**Response:**
```json
{
  "status": "ok",
  "message": "Jetson is up and running",
  "timestamp": "2026-05-02T18:45:00.123456",
  "server": {
    "platform": "Linux",
    "processor": "aarch64",
    "python_version": "3.10.12"
  },
  "cpu": { "usage_percent": 34.2, "cores": 6 },
  "ram": { "total_mb": 7772, "used_mb": 3200, "free_mb": 4572, "usage_percent": 41.2 },
  "gpu": {
    "available": true,
    "name": "Orin",
    "memory": { "free_mb": 6200, "total_mb": 8192, "used_mb": 1992 }
  },
  "active_cameras": 2
}
```

---

### Camera Registration

#### `POST /cameras/upload`
Upload a video file and start fire detection.

**Query parameters:**

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `cam_id` | string | ✅ | Unique camera identifier |
| `frame_skip` | int | ❌ | Skip N frames between inference (default 0) |

**Body:** `multipart/form-data` — field `file` (mp4, avi, mov, mkv)

**Response:**
```json
{
  "cam_id": "cam_entrance",
  "status": "started",
  "source": "video",
  "file": "uploaded_videos/cam_entrance_abc123.mp4",
  "original_filename": "fire_test.mp4",
  "frame_skip": 0,
  "message": "✅ Camera 'cam_entrance' started."
}
```

---

#### `POST /cameras/start-stream`
Register a live RTSP or HTTP camera stream.

**Query parameters:**

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `cam_id` | string | ✅ | Unique camera identifier |
| `url` | string | ✅ | RTSP or HTTP stream URL |
| `frame_skip` | int | ❌ | Skip N frames (default 0) |

**Response:**
```json
{
  "cam_id": "roof_cam",
  "status": "started",
  "source": "stream",
  "url": "rtsp://192.168.1.10:554/stream1",
  "frame_skip": 5
}
```

---

### Camera Management

#### `GET /cameras/`
List all registered cameras with their current status.

**Response:**
```json
{
  "total": 2,
  "cameras": [
    {
      "cam_id": "cam_entrance",
      "source_type": "video",
      "running": true,
      "frames_processed": 1240,
      "fire_detected": true,
      "status_label": "🔥 Fire",
      "latest_intensity": 13430.19,
      "latest_intensity_level": "LOW",
      "latest_trend": "Increasing 🔥",
      "snapshot_url": "/cameras/cam_entrance/snapshot",
      "video_url": "/cameras/cam_entrance/video"
    }
  ]
}
```

---

#### `GET /cameras/{cam_id}/status`
Get current status for a single camera.

---

#### `DELETE /cameras/{cam_id}`
Stop inference and remove a camera from the registry.

---

### Results & Detection

#### `GET /cameras/{cam_id}/result`
Latest detection result for a camera — updated every processed frame.

**Response:**
```json
{
  "frame": 442,
  "cam_id": "cam_entrance",
  "fire_detected": true,
  "intensity": {
    "raw_area": 13430.19,
    "coverage_pct": 1.457,
    "level": "LOW",
    "level_score": 1,
    "valid_box_count": 1
  },
  "trend": "Increasing 🔥",
  "direction": {
    "horizontal": "right",
    "vertical": "up",
    "direction": "Moving up-right ↗",
    "movement_px": 14.3,
    "zone": "top-left",
    "dx": 11.2,
    "dy": -8.4
  },
  "detection_count": 1,
  "detections": [
    {
      "class_id": 0,
      "class_name": "fire",
      "confidence": 0.8921,
      "bbox_xyxy": [112.4, 88.1, 340.2, 295.6],
      "bbox_xywh": [226.3, 191.8, 227.8, 207.5],
      "area": 47215.9
    }
  ],
  "fire_summary": {
    "fire_detected": true,
    "verdict": "🔥 FIRE DETECTED",
    "intensity": { ... },
    "trend": "Increasing 🔥"
  }
}
```

---

#### `GET /cameras/{cam_id}/history?limit=100`
Last N processed frame results.

**Query parameters:**

| Param | Type | Default | Max | Description |
|-------|------|---------|-----|-------------|
| `limit` | int | 50 | 500 | Number of frames to return |

**Response includes:**
```json
{
  "cam_id": "cam_entrance",
  "total_frames_processed": 15909,
  "fire_summary": {
    "fire_detected_ever": true,
    "verdict": "🔥 Fire detected in 312/500 frames",
    "fire_frame_count": 312,
    "total_frames_checked": 500,
    "fire_percentage": 62.4,
    "first_fire_frame": 18,
    "last_fire_frame": 499
  },
  "results": [ ... ]
}
```

---

### Video & Streaming

#### `GET /cameras/{cam_id}/snapshot`
Returns a single annotated JPEG frame. Use for thumbnails and polling-based live view.

**Response:** `image/jpeg`

---

#### `GET /cameras/{cam_id}/video?fps=15`
MJPEG stream with bounding boxes and stats overlaid on every frame.

**Query parameters:**

| Param | Type | Default | Range | Description |
|-------|------|---------|-------|-------------|
| `fps` | int | 15 | 1–30 | Target frame rate |

**Response:** `multipart/x-mixed-replace` (MJPEG)

Use directly as image source:
```html
<!-- Browser -->
<img src="http://jetson_ip:8000/cameras/cam_entrance/video" />
```

Bandwidth guide:

| FPS | Approx bandwidth | Recommended for |
|-----|-----------------|-----------------|
| 5 | ~200 KB/s | Cellular / weak WiFi |
| 10 | ~400 KB/s | Normal WiFi |
| 15 | ~600 KB/s | Good WiFi (default) |
| 30 | ~1.2 MB/s | LAN |

---

#### `GET /cameras/{cam_id}/live`
Server-Sent Events stream — pushes a JSON detection result to the client every processed frame. Use for web dashboards or any SSE-capable client.

**Response:** `text/event-stream`

Each event:
```
data: {"frame": 442, "cam_id": "cam_entrance", "fire_detected": true, ...}

data: {"heartbeat": true, "cam_id": "cam_entrance"}
```

Heartbeat events are sent every 5 seconds when no new frame is available, to keep the connection alive.

---

## Architecture

### Threading Model

```
FastAPI main thread  (handles HTTP requests)
        │
        ├── Camera 1 → StreamProcessor thread (producer)
        │                    │
        │                    ├── cv2.VideoCapture (reads frames)
        │                    ├── YOLO model instance 1 (GPU inference)
        │                    ├── threading.Lock (protects latest_result)
        │                    └── threading.Event (signals new frame ready)
        │
        ├── Camera 2 → StreamProcessor thread (producer)
        │                    └── YOLO model instance 2 (GPU inference)
        │
        └── SSE endpoint → asyncio event loop (consumer)
                               └── run_in_executor → get_latest() (blocks on Event)
```

### Producer / Consumer

Each `StreamProcessor` is a **producer** — it reads frames, runs inference, and stores the result. API endpoints are **consumers** — they read `latest_result` or wait on `new_result_event` for SSE. The `threading.Lock` ensures no race conditions when reading/writing results.

---

## Multi-Camera Model Isolation

By default, frameworks share a global model. FireWatch gives each camera its own model instance:

```python
# model_loader.py
def load_model_instance(cam_id: str):
    model = YOLO(MODEL_PATH)   # fresh instance per camera
    model.to(device)
    return model, device

# stream_processor.py
class StreamProcessor:
    def __init__(self, stream_url, cam_id):
        self.model, self.device = load_model_instance(cam_id=cam_id)
```

**Why this matters:**

| Approach | Camera 1 blocks Camera 2? | GPU usage |
|----------|--------------------------|-----------|
| Shared global model | ✅ Yes — sequential | Efficient but slow |
| Per-camera instance | ❌ No — parallel | More VRAM, higher FPS |

Each model instance costs ~200–400MB VRAM depending on model size. Monitor GPU memory if running many cameras:

```bash
nvidia-smi   # desktop GPU
tegrastats   # Jetson
```

---

## Fire Detection Pipeline

```
Frame (BGR numpy array)
        │
        ▼
YOLO inference → raw boxes (xyxy, conf, cls)
        │
        ▼
Confidence filter (>= CONF_THRESHOLD = 0.55)
        │
        ▼
Size filter (width >= 30px, height >= 30px, area >= 900px²)
        │
        ▼
Aspect ratio filter (0.15 <= w/h <= 6.0)  ← removes thin streaks
        │
        ▼
Valid detections → bounding boxes with confidence scores
        │
        ├── IntensityCalculator → total pixel area → coverage %
        ├── TrendAnalyzer → moving average over last 10 values
        └── DirectionTracker → centroid history → dx/dy → direction label
```

---

## Intensity Levels

Fire intensity is based on what percentage of the frame is covered by valid fire bounding boxes:

| Level | Coverage | Score | Description |
|-------|----------|-------|-------------|
| NONE | < 1% | 0 | No significant fire |
| LOW | 1–3% | 1 | Small fire detected |
| MEDIUM | 3–7% | 2 | Moderate fire |
| HIGH | 7–15% | 3 | Large fire |
| CRITICAL | > 15% | 4 | Fire covering most of frame |

`fire_detected` in the API response is `true` only when `level_score > 0` (i.e. NONE does not count as detected).

---

## Direction Tracking

The frame is divided into a 3×3 grid of zones:

```
┌──────────┬──────────┬──────────┐
│ top-left │top-center│top-right │
├──────────┼──────────┼──────────┤
│mid-left  │  center  │mid-right │
├──────────┼──────────┼──────────┤
│bot-left  │bot-center│bot-right │
└──────────┴──────────┴──────────┘
  0–426px    426–853px  853–1280px
```

Direction is computed from the centroid history of all detected boxes over the last 6 frames:

- `dx > 0` → moving right, `dx < 0` → moving left
- `dy > 0` → moving down, `dy < 0` → moving up
- Movement below 8px total → Stable

Possible direction labels: `Moving up ↑`, `Moving down ↓`, `Moving left ←`, `Moving right →`, `Moving up-right ↗`, `Moving up-left ↖`, `Moving down-right ↘`, `Moving down-left ↙`, `Stable 📍`

---

## Streaming Modes

| Mode | Endpoint | Protocol | Best for |
|------|----------|----------|---------|
| Instant poll | `/cameras/{id}/result` | REST GET | Mobile apps polling every 1s |
| History batch | `/cameras/{id}/history` | REST GET | Analysis, logs screen |
| Live push | `/cameras/{id}/live` | SSE | Web dashboards |
| MJPEG video | `/cameras/{id}/video` | MJPEG | Browser `<img>` tag |
| Snapshot | `/cameras/{id}/snapshot` | REST GET | Thumbnails, Flutter Image widget |

---

## Performance Tuning

### Reduce CPU/GPU load
Use `frame_skip` when registering a camera:
```
frame_skip=0   → every frame processed   (highest accuracy)
frame_skip=5   → every 5th frame         (~5x less inference)
frame_skip=10  → every 10th frame        (~10x less inference)
```

### Reduce MJPEG bandwidth
Lower the `fps` parameter on `/cameras/{id}/video`:
```
GET /cameras/cam_entrance/video?fps=5
```

### Reduce history memory
`results_history` keeps the last 100 frames per camera in memory. Change `MAX_HISTORY` in `config.py` if needed. The history list is also capped at 100 items in `stream_processor.py`.

### Jetson-specific
```bash
# Set Jetson to max performance mode
sudo nvpmodel -m 0
sudo jetson_clocks

# Monitor GPU + CPU
tegrastats
```

---

## Known Issues & Notes

**Double `capture.release()` call**
The original `process_stream()` method calls `self.capture.release()` twice at the end. Remove the first call — the second one is the correct one. This does not crash but wastes a call.

**Stream ends but SSE keeps sending**
When a video file finishes, `running` is set to `False` inside the EOF handler. The SSE generator checks `processor.running` and exits cleanly. If the SSE client sees repeated heartbeats after the video ends, confirm that `self.running = False` is set before the `break` in the EOF block of `process_stream()`.

**RTSP reconnection**
If an RTSP stream drops, the processor will exit after `max_eof_tolerance` failures. There is no automatic reconnection. To reconnect, call `DELETE /cameras/{id}` then `POST /cameras/start-stream` again.

**Model is None**
If `GET /result` returns `intensity.level = "NONE"` for every frame on a video that clearly has fire, check:
1. `models/fire_model.pt` exists at the correct path
2. CUDA is available (`torch.cuda.is_available()`)
3. `CONF_THRESHOLD` is not too high (default 0.55 — try 0.4 for debugging)
4. Add `verbose=False` to the `model()` call to silence YOLO output and check for errors

**Uploaded videos not cleaned up**
Files saved to `uploaded_videos/` are not automatically deleted after processing. Add a cleanup job or manually clear the folder periodically.