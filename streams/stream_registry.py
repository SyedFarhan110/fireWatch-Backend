from app.streams.stream_processor import StreamProcessor
from app.utils.logger import get_logger
import asyncio
import json

logger = get_logger(__name__)
streams = {}
stream_meta = {}  # stores source_type, url, started_at per cam_id


def start_stream(stream_id, url, frame_skip: int = 0, source_type: str = "stream"):
    processor = StreamProcessor(url, cam_id=stream_id, frame_skip=frame_skip)  # ← pass cam_id
    if not processor.connected:
        logger.error(f"Failed to start stream {stream_id}: connection failed")
        return False
    success = processor.start()
    if success:
        streams[stream_id] = processor
        stream_meta[stream_id] = {
            "cam_id": stream_id,
            "source_type": source_type,   # "video" or "stream"
            "url": url,
        }
        logger.info(f"✅ Stream {stream_id} registered (type={source_type}, frame_skip={frame_skip})")
    return success


def stop_stream(stream_id):
    if stream_id in streams:
        streams[stream_id].stop()
        del streams[stream_id]
    if stream_id in stream_meta:
        del stream_meta[stream_id]
    logger.info(f"Stream {stream_id} stopped and removed")


def list_streams():
    result = []
    for cam_id, processor in streams.items():
        meta = stream_meta.get(cam_id, {})
        latest = processor.get_result()
        fire = latest.get("fire_detected", False)

        # intensity is now a dict — extract flat values for the list view
        intensity = latest.get("intensity", {})
        if isinstance(intensity, dict):
            intensity_value = intensity.get("raw_area", 0.0)
            intensity_level = intensity.get("level", "NONE")
        else:
            intensity_value = float(intensity) if intensity else 0.0
            intensity_level = "NONE"

        result.append({
            "cam_id": cam_id,
            "source_type": meta.get("source_type", "unknown"),
            "running": processor.running,
            "frames_processed": processor.frame_count,
            "fire_detected": fire,
            "status_label": "🔥 Fire" if fire else "✅ Clear",
            "latest_intensity": intensity_value,         # plain float
            "latest_intensity_level": intensity_level,   # "LOW" / "HIGH" etc
            "latest_trend": latest.get("trend", "N/A"),
            "snapshot_url": f"/cameras/{cam_id}/snapshot",
            "video_url": f"/cameras/{cam_id}/video",
        })
    return result

def get_stream_frame(stream_id: str):
    if stream_id not in streams:
        return None
    return streams[stream_id].get_latest_frame()


def get_stream_result(stream_id):
    if stream_id not in streams:
        return {"error": f"Camera '{stream_id}' not found"}

    result = streams[stream_id].get_result()
    if not result:
        return {"error": "No result yet"}

    fire = result.get("fire_detected", False)
    frame = result.get("frame", "?")
    intensity = result.get("intensity", "N/A")
    trend = result.get("trend", "N/A")

    nature = result.get("fire_nature")          # "static_fire" | "dynamic_fire" | None
    nature_label = result.get("fire_nature_label", "No Fire ✅")

    if fire:
        logger.warning(
            f"🔥 [FIRE] cam={stream_id} | frame={frame} | nature={nature} "
            f"| intensity={intensity} | trend={trend}"
        )
    else:
        logger.info(f"✅ [CLEAR] cam={stream_id} | frame={frame} | intensity={intensity} | trend={trend}")

    return {
        **result,
        "cam_id": stream_id,
        "fire_summary": {
            "fire_detected": fire,
            "fire_nature": nature,
            "fire_nature_label": nature_label,
            "verdict": nature_label if fire else "✅ No fire detected",
            "intensity": intensity,
            "trend": trend,
        }
    }


def get_stream_history(stream_id, limit: int = 50):
    if stream_id not in streams:
        return {"error": f"Camera '{stream_id}' not found"}

    processor = streams[stream_id]
    with processor.lock:
        history = processor.results_history[-limit:]
        total = len(history)
        fire_frames = [r for r in history if r.get("fire_detected")]
        fire_count = len(fire_frames)

        return {
            "cam_id": stream_id,
            "total_frames_processed": processor.frame_count,
            "fire_summary": {
                "fire_detected_ever": fire_count > 0,
                "verdict": (
                    f"🔥 Fire in {fire_count}/{total} frames"
                    if fire_count > 0
                    else f"✅ No fire in {total} frames"
                ),
                "fire_frame_count": fire_count,
                "total_frames_checked": total,
                "fire_percentage": round((fire_count / total) * 100, 1) if total else 0.0,
                "first_fire_frame": fire_frames[0].get("frame") if fire_frames else None,
                "last_fire_frame": fire_frames[-1].get("frame") if fire_frames else None,
            },
            "results": history
        }


async def stream_results_generator(stream_id: str):
    if stream_id not in streams:
        yield f"data: {json.dumps({'error': 'Camera not found'})}\n\n"
        return

    processor = streams[stream_id]
    loop = asyncio.get_event_loop()

    while True:
        if stream_id not in streams or not processor.running:
            yield f"data: {json.dumps({'message': 'Stream stopped', 'cam_id': stream_id})}\n\n"
            break

        result, is_new = await loop.run_in_executor(None, processor.get_latest, 5.0)

        if not is_new:
            yield f"data: {json.dumps({'heartbeat': True, 'cam_id': stream_id})}\n\n"
            continue

        if not result:
            continue

        fire = result.get("fire_detected", False)
        if fire:
            logger.warning(f"🔥 [LIVE] cam={stream_id} | frame={result.get('frame')} | intensity={result.get('intensity')}")
        else:
            logger.info(f"✅ [LIVE] cam={stream_id} | frame={result.get('frame')} | intensity={result.get('intensity')}")

        yield f"data: {json.dumps({**result, 'cam_id': stream_id})}\n\n"