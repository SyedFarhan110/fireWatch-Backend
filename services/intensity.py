# Frame dimensions (1280x720)
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
FRAME_AREA = FRAME_WIDTH * FRAME_HEIGHT  # 921,600 px

# Minimum box size to count as real fire (filters small false positives)
MIN_BOX_WIDTH = 30
MIN_BOX_HEIGHT = 30
MIN_CONFIDENCE = 0.55   # stricter than your current 0.5 threshold
MIN_AREA = MIN_BOX_WIDTH * MIN_BOX_HEIGHT  # 900 px minimum

# Intensity levels based on % of frame covered
# Your current fire is ~13-14K px = ~1.5% of frame → LOW
INTENSITY_NONE       = 0.0
INTENSITY_LOW        = 0.01   # >1%   of frame   (~9,216 px)
INTENSITY_MEDIUM     = 0.03   # >3%   of frame   (~27,648 px)
INTENSITY_HIGH       = 0.07   # >7%   of frame   (~64,512 px)
INTENSITY_CRITICAL   = 0.15   # >15%  of frame   (~138,240 px)


def calculate_fire_intensity(boxes):
    """
    Returns a dict with:
    - raw_area: total pixel area of all valid fire boxes
    - coverage_pct: percentage of frame covered by fire
    - level: NONE / LOW / MEDIUM / HIGH / CRITICAL
    - level_score: 0-4 numeric score
    - valid_box_count: number of boxes that passed strict filter
    """
    total_area = 0.0
    valid_boxes = 0

    for box in boxes:
        try:
            coords = box.xyxy[0].tolist()
        except Exception:
            try:
                coords = [float(v) for v in box.xyxy[0]]
            except Exception:
                continue

        x1, y1, x2, y2 = coords
        w = max(0.0, x2 - x1)
        h = max(0.0, y2 - y1)
        area = w * h

        # Strict filters — skip small/noisy detections
        if w < MIN_BOX_WIDTH:
            continue
        if h < MIN_BOX_HEIGHT:
            continue
        if area < MIN_AREA:
            continue

        # Skip boxes that are suspiciously thin (not fire-shaped)
        aspect_ratio = w / h if h > 0 else 0
        if aspect_ratio > 6.0 or aspect_ratio < 0.15:
            continue

        total_area += area
        valid_boxes += 1

    coverage = total_area / FRAME_AREA

    if coverage == 0.0:
        level, score = "NONE", 0
    elif coverage < INTENSITY_LOW:
        level, score = "NONE", 0       # too small to count
    elif coverage < INTENSITY_MEDIUM:
        level, score = "LOW", 1
    elif coverage < INTENSITY_HIGH:
        level, score = "MEDIUM", 2
    elif coverage < INTENSITY_CRITICAL:
        level, score = "HIGH", 3
    else:
        level, score = "CRITICAL", 4

    return {
        "raw_area": round(total_area, 2),
        "coverage_pct": round(coverage * 100, 3),
        "level": level,
        "level_score": score,
        "valid_box_count": valid_boxes
    }