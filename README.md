# 🔥 Fire Detection Streaming API

A real-time fire detection system using YOLOv8 object detection and FastAPI. This application processes video streams from multiple cameras simultaneously, detects fire in real-time, calculates fire intensity, and provides trending analysis. It's optimized for edge devices like NVIDIA Jetson with GPU acceleration support.

## 📋 Table of Contents

- [Features](#features)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Configuration](#configuration)
- [Usage](#usage)
- [API Endpoints](#api-endpoints)
- [Architecture](#architecture)
- [Components](#components)
- [Contributing](#contributing)

## ✨ Features

- **Real-time Fire Detection**: Uses YOLOv8 for accurate fire/smoke detection
- **Multi-Camera Support**: Process multiple video streams simultaneously with independent model instances
- **GPU Acceleration**: Automatic CUDA detection with fallback to CPU
- **Fire Intensity Analysis**: Calculates fire coverage percentage and severity levels
- **Trend Analysis**: Tracks fire intensity trends (Increasing/Decreasing/Stable)
- **Direction Tracking**: Monitors fire movement direction
- **Stream Management**: Start/stop streams dynamically, list active cameras
- **Video Upload**: Upload local video files for fire detection
- **Health Monitoring**: Server health checks with system resource metrics
- **Comprehensive Logging**: Structured logging with emoji indicators for easy parsing
- **Jetson Optimization**: Built for NVIDIA Jetson deployment with system stats

## 📁 Project Structure

```
app/
├── main.py                 # FastAPI application entry point
├── api/
│   └── routes.py          # API endpoints (cameras, health, upload, stream)
├── core/
│   ├── config.py          # Configuration constants (thresholds, paths)
│   └── model_loader.py    # YOLO model loading with GPU/CPU selection
├── schemas/
│   └── response.py        # Pydantic models for API responses
├── services/
│   ├── detection.py       # Fire detection logic using YOLO
│   ├── intensity.py       # Fire intensity calculation
│   ├── trend.py           # Trend analysis for fire intensity
│   └── direction.py       # Fire direction tracking
├── streams/
│   ├── stream_processor.py # Core stream processing pipeline
│   └── stream_registry.py  # Stream lifecycle management
├── utils/
│   └── logger.py          # Logging configuration
└── README.md              # This file
```

## 🔧 Prerequisites

- Python 3.8+
- CUDA 11.0+ (optional, for GPU acceleration)
- OpenCV
- PyTorch
- Ultralytics YOLOv8
- FastAPI & Uvicorn
- NumPy
- psutil

### Models Required

- `models/fire-smoke.pt` - YOLOv8 model trained on fire/smoke detection
- `models/labels.txt` - Label file containing class names

## 📦 Installation

1. **Clone the repository**
   ```bash
   git clone <repository-url>
   cd app
   ```

2. **Create a virtual environment** (recommended)
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**
   ```bash
   pip install fastapi uvicorn torch torchvision torchaudio ultralytics opencv-python numpy psutil
   ```

4. **Set up model files**
   - Place your YOLOv8 fire detection model at `models/fire-smoke.pt`
   - Place label file at `models/labels.txt` with one class name per line

5. **Verify CUDA (optional)**
   ```bash
   python -c "import torch; print(torch.cuda.is_available())"
   ```

## ⚙️ Configuration

Edit `core/config.py` to adjust settings:

```python
MODEL_PATH = "models/fire-smoke.pt"        # Path to YOLO model
CONF_THRESHOLD = 0.5                       # Detection confidence threshold
MAX_HISTORY = 10                           # Max frames for trend analysis
LABELS_PATH = "models/labels.txt"          # Path to label names
STREAM_TIMEOUT = 10                        # RTSP connection timeout (seconds)
STREAM_CONNECT_RETRIES = 2                 # Connection retry attempts
```

### Intensity Configuration

In `services/intensity.py`:

```python
FRAME_WIDTH = 1280                         # Expected frame width
FRAME_HEIGHT = 720                         # Expected frame height
INTENSITY_LOW = 0.01                       # >1% coverage = LOW
INTENSITY_MEDIUM = 0.03                    # >3% coverage = MEDIUM
INTENSITY_HIGH = 0.07                      # >7% coverage = HIGH
INTENSITY_CRITICAL = 0.15                  # >15% coverage = CRITICAL
```

## 🚀 Usage

### Start the API Server

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

For production with multiple workers:
```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --workers 4
```

### Basic Health Check

```bash
curl http://localhost:8000/health
```

Response includes CPU, RAM, GPU status, and active camera count.

### Upload a Video File

```bash
curl -X POST "http://localhost:8000/cameras/upload?cam_id=entrance&frame_skip=0" \
  -F "file=@video.mp4"
```

### Get Real-time Stream Results

```bash
curl http://localhost:8000/cameras/stream/entrance/results
```

### Get Frame Image

```bash
curl http://localhost:8000/cameras/entrance/frame --output frame.jpg
```

## 🔌 API Endpoints

### Health & Status

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Server health check with system metrics |
| `GET` | `/cameras` | List all active cameras and streams |

### Stream Management

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/cameras/upload` | Upload video file and start detection |
| `POST` | `/cameras/{cam_id}/start` | Start stream processing for camera |
| `POST` | `/cameras/{cam_id}/stop` | Stop stream processing for camera |
| `DELETE` | `/cameras/{cam_id}` | Delete and stop camera stream |

### Results & Monitoring

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/cameras/{cam_id}/results` | Get latest detection result |
| `GET` | `/cameras/{cam_id}/history` | Get detection history |
| `GET` | `/cameras/{cam_id}/stream/results` | Stream results in real-time (SSE) |
| `GET` | `/cameras/{cam_id}/frame` | Get current frame as JPEG image |

### Query Parameters

- `cam_id` - Unique camera identifier (string, required)
- `frame_skip` - Skip N frames per detection (int, default: 0)
- `file` - Video file upload (multipart form)

## 🏗️ Architecture

### Stream Processing Pipeline

```
Video Input (RTSP/HTTP/File)
    ↓
[StreamProcessor] Load Model Instance
    ↓
Frame Capture & Validation
    ↓
Fire Detection (YOLO)
    ↓
Intensity Calculation
    ↓
Trend Analysis
    ↓
Direction Tracking
    ↓
Result Storage & Broadcast
    ↓
Output (REST API / Stream Results)
```

### Multi-Camera Isolation

Each camera gets its own:
- Independent YOLO model instance (prevents shared state conflicts)
- Dedicated processor thread
- Separate inference device (GPU/CPU)
- Isolated result history

This ensures cameras don't interfere with each other.

## 🧩 Components

### 1. **Model Loader** (`core/model_loader.py`)
- Detects available CUDA/GPU devices
- Loads YOLOv8 models with device-specific optimization
- Manages label loading
- Falls back gracefully to CPU if GPU unavailable

### 2. **Detection Service** (`services/detection.py`)
- Runs YOLO inference on video frames
- Filters detections by confidence threshold
- Extracts bounding boxes (XYXY and XYWH formats)
- Calculates detection area

### 3. **Intensity Calculator** (`services/intensity.py`)
- Calculates fire coverage as % of frame
- Assigns severity levels (NONE/LOW/MEDIUM/HIGH/CRITICAL)
- Filters false positives using geometric constraints
- Returns detailed intensity metrics

### 4. **Trend Analyzer** (`services/trend.py`)
- Maintains historical intensity data
- Analyzes 6-frame windows for trend detection
- Returns trend status (Increasing/Decreasing/Stable)

### 5. **Direction Tracker** (`services/direction.py`)
- Tracks centroid movement of detected fire
- Calculates movement direction (N/S/E/W/etc.)
- Maintains direction history

### 6. **Stream Processor** (`streams/stream_processor.py`)
- Manages video capture (RTSP, HTTP, file)
- Runs inference in dedicated thread
- Handles connection retries and EOF conditions
- Manages frame buffering and processing

### 7. **Stream Registry** (`streams/stream_registry.py`)
- Maintains active stream instances
- Provides thread-safe access to results
- Manages stream lifecycle (start/stop/delete)
- Supports real-time result streaming (Server-Sent Events)

### 8. **API Routes** (`api/routes.py`)
- RESTful endpoints for camera management
- Health monitoring with system metrics
- Video file upload handling
- Real-time result streaming
- Frame retrieval

## 📊 Response Format

### Fire Detection Result

```json
{
  "frame": 120,
  "fire_detected": true,
  "intensity": 0.015,
  "trend": "Increasing 🔥",
  "detection_count": 2,
  "detections": [
    {
      "class_id": 0,
      "class_name": "fire",
      "confidence": 0.87,
      "bbox_xyxy": [120.5, 150.2, 320.8, 400.1],
      "bbox_xywh": [220.65, 275.15, 200.3, 249.9],
      "area": 50023.97
    }
  ]
}
```

### Health Check Response

```json
{
  "status": "ok",
  "message": "Jetson is up and running",
  "timestamp": "2024-05-03T12:34:56.789123",
  "server": {
    "platform": "Linux",
    "processor": "aarch64",
    "python_version": "3.9.2"
  },
  "cpu": {
    "usage_percent": 45.2,
    "cores": 4
  },
  "ram": {
    "total_mb": 7850,
    "used_mb": 3420,
    "free_mb": 4430,
    "usage_percent": 43.6
  },
  "gpu": {
    "available": true,
    "name": "NVIDIA Jetson Xavier NX",
    "memory": {
      "free_mb": 2048,
      "total_mb": 4096,
      "used_mb": 2048
    }
  },
  "active_cameras": 2
}
```

## 🛠️ Development

### Adding a New Service

1. Create service file in `services/` directory
2. Import in `streams/stream_processor.py`
3. Call service function in `StreamProcessor.process_stream()`
4. Add result fields to `FireResponse` schema

### Debugging

Enable debug logging by modifying `utils/logger.py`:

```python
logger.setLevel(logging.DEBUG)
```

Monitor logs for connection issues, inference timing, and device availability.

### Performance Tips

- Use frame skipping for lower compute requirements: `frame_skip=2` or `frame_skip=5`
- Adjust confidence threshold in config for fewer false positives
- Monitor GPU memory usage from health endpoint
- Consider model quantization for edge devices

## 📝 License

[Add your license here]

## 👥 Contributors

[Add contributors here]

## 📧 Support

For issues or questions, please open an issue in the repository.

---

**Built for NVIDIA Jetson and Computer Vision Applications** 🚀
