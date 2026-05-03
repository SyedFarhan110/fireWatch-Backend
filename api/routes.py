import os
import shutil
import uuid
import asyncio
from fastapi import APIRouter, Query, UploadFile, File, HTTPException
from fastapi.responses import StreamingResponse, Response
from app.streams.stream_registry import (
    start_stream, stop_stream,
    get_stream_result, get_stream_history,
    stream_results_generator, get_stream_frame,
    list_streams,
    streams
)
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter(prefix="/cameras", tags=["Cameras"])

UPLOAD_DIR = "uploaded_videos"
os.makedirs(UPLOAD_DIR, exist_ok=True)

import torch
import platform
import psutil
from datetime import datetime

@router.get("/health")
def health_check():
    """
    Jetson/server health check.
    Flutter app hits this first with the user-entered IP:port.
    Returns 200 if server is up, with device and GPU info.
    """
    # GPU / CUDA status
    cuda_available = torch.cuda.is_available()
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else None
    gpu_memory = None
    if cuda_available:
        mem = torch.cuda.mem_get_info(0)
        gpu_memory = {
            "free_mb":  round(mem[0] / 1024**2),
            "total_mb": round(mem[1] / 1024**2),
            "used_mb":  round((mem[1] - mem[0]) / 1024**2),
        }

    # CPU / RAM
    cpu_percent = psutil.cpu_percent(interval=0.5)
    ram = psutil.virtual_memory()

    return {
        "status": "ok",
        "message": "Jetson is up and running",
        "timestamp": datetime.utcnow().isoformat(),
        "server": {
            "platform": platform.system(),
            "processor": platform.processor() or platform.machine(),
            "python_version": platform.python_version(),
        },
        "cpu": {
            "usage_percent": cpu_percent,
            "cores": psutil.cpu_count(),
        },
        "ram": {
            "total_mb":     round(ram.total / 1024**2),
            "used_mb":      round(ram.used / 1024**2),
            "free_mb":      round(ram.available / 1024**2),
            "usage_percent": ram.percent,
        },
        "gpu": {
            "available": cuda_available,
            "name": gpu_name,
            "memory": gpu_memory,
        },
        "active_cameras": len(streams),
    }
# ─────────────────────────────────────────────
# SCREEN 1 — Register a camera
# ─────────────────────────────────────────────

@router.post("/upload")
async def upload_video(
    cam_id: str = Query(..., description="Unique camera ID e.g. cam_1, entrance, roof"),
    frame_skip: int = Query(default=0, ge=0),
    file: UploadFile = File(..., description="Video file (mp4, avi, mov, mkv)")
):
    """
    Upload a video file and start fire detection on it.
    Each cam_id is unique — uploading again with the same cam_id
    will stop the old stream and start a new one.
    """
    ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
    ext = os.path.splitext(file.filename)[-1].lower()

    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        )

    unique_filename = f"{cam_id}_{uuid.uuid4().hex}{ext}"
    save_path = os.path.join(UPLOAD_DIR, unique_filename)

    try:
        with open(save_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save file: {str(e)}")
    finally:
        file.file.close()

    logger.info(f"📁 Video uploaded | cam_id={cam_id} | file={save_path}")

    # Stop existing stream for this cam_id if any
    stop_stream(cam_id)

    success = start_stream(cam_id, save_path, frame_skip=frame_skip, source_type="video")
    if not success:
        os.remove(save_path)
        raise HTTPException(status_code=500, detail=f"Failed to start stream for cam '{cam_id}'")

    return {
        "cam_id": cam_id,
        "status": "started",
        "source": "video",
        "file": save_path,
        "original_filename": file.filename,
        "frame_skip": frame_skip,
        "message": f"✅ Camera '{cam_id}' started. Fetch video at GET /cameras/{cam_id}/video"
    }


@router.post("/start-stream")
def start_stream_api(
    cam_id: str = Query(..., description="Unique camera ID"),
    url: str = Query(..., description="RTSP or HTTP stream URL"),
    frame_skip: int = Query(default=0, ge=0)
):
    """
    Register a live RTSP/HTTP camera stream and start detection.
    """
    # Stop existing stream for this cam_id if any
    stop_stream(cam_id)

    success = start_stream(cam_id, url, frame_skip=frame_skip, source_type="stream")
    if not success:
        raise HTTPException(status_code=500, detail=f"Failed to connect to stream '{url}'")

    logger.info(f"▶️ Stream started | cam_id={cam_id} | url={url}")
    return {
        "cam_id": cam_id,
        "status": "started",
        "source": "stream",
        "url": url,
        "frame_skip": frame_skip,
        "message": f"✅ Camera '{cam_id}' streaming. Fetch video at GET /cameras/{cam_id}/video"
    }


# ─────────────────────────────────────────────
# SCREEN 2 — List all cameras
# ─────────────────────────────────────────────

@router.get("/")
def list_cameras():
    """
    List all registered cameras with their current status and fire summary.
    Use this to populate the camera list screen.
    """
    cameras = list_streams()
    return {
        "total": len(cameras),
        "cameras": cameras
    }


@router.get("/{cam_id}/status")
def get_camera_status(cam_id: str):
    """
    Get current status + latest fire result for a single camera.
    Use for the camera card in the list screen.
    """
    result = get_stream_result(cam_id)
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    return result


# ─────────────────────────────────────────────
# SCREEN 3 — Live view for a camera
# ─────────────────────────────────────────────

@router.get("/{cam_id}/video")
async def stream_video(
    cam_id: str,
    fps: int = Query(default=15, ge=1, le=30, description="Target FPS for mobile stream")
):
    """
    MJPEG live video feed with fire detection bounding boxes drawn on frames.

    Use directly as image source in mobile app:
      React Native:  <Image source={{ uri: 'http://host/cameras/cam_1/video' }} />
      Browser:       <img src="http://host/cameras/cam_1/video" />

    fps param controls bandwidth:
      5fps  → ~200 KB/s  (cellular)
      10fps → ~400 KB/s  (WiFi)
      15fps → ~600 KB/s  (default)
    """
    async def mjpeg_generator():
        frame_interval = 1.0 / fps
        boundary = b"--frame"

        while True:
            start = asyncio.get_event_loop().time()
            frame_bytes = get_stream_frame(cam_id)

            if frame_bytes is None:
                await asyncio.sleep(0.1)
                continue

            yield (
                boundary + b"\r\n"
                b"Content-Type: image/jpeg\r\n"
                b"Content-Length: " + str(len(frame_bytes)).encode() + b"\r\n"
                b"\r\n" + frame_bytes + b"\r\n"
            )

            elapsed = asyncio.get_event_loop().time() - start
            await asyncio.sleep(max(0.0, frame_interval - elapsed))

    return StreamingResponse(
        mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
            "Access-Control-Allow-Origin": "*",
        }
    )


@router.get("/{cam_id}/snapshot")
def get_snapshot(cam_id: str):
    """
    Single JPEG frame — use for camera thumbnails on the list screen,
    or as MJPEG fallback on iOS React Native.
    """
    frame_bytes = get_stream_frame(cam_id)
    if frame_bytes is None:
        raise HTTPException(status_code=404, detail=f"No frame available for camera '{cam_id}'")

    return Response(
        content=frame_bytes,
        media_type="image/jpeg",
        headers={
            "Cache-Control": "no-cache",
            "Access-Control-Allow-Origin": "*",
        }
    )


@router.get("/{cam_id}/result")
def get_result(cam_id: str):
    """
    Latest detection result for a camera — fire status, intensity, trend, bboxes.
    Poll this every second to update the UI overlay on Screen 3.
    """
    result = get_stream_result(cam_id)
    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])
    return result


@router.get("/{cam_id}/live")
async def get_live(cam_id: str):
    """
    SSE stream of detection results in real time.
    Alternative to polling /result — push-based updates.
    """
    return StreamingResponse(
        stream_results_generator(cam_id),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
            "Access-Control-Allow-Origin": "*",
        }
    )


@router.get("/{cam_id}/history")
def get_history(
    cam_id: str,
    limit: int = Query(50, ge=1, le=500)
):
    """
    Last N detection results — use for fire timeline chart on Screen 3.
    """
    history = get_stream_history(cam_id, limit=limit)
    if "error" in history:
        raise HTTPException(status_code=404, detail=history["error"])
    return history


@router.delete("/{cam_id}")
def delete_camera(cam_id: str):
    """
    Stop detection and remove camera from registry.
    """
    stop_stream(cam_id)
    logger.info(f"🗑️ Camera removed | cam_id={cam_id}")
    return {"cam_id": cam_id, "status": "removed"}