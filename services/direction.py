from collections import deque

# Frame dimensions
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# Divide frame into 3x3 grid zones
# Horizontal: LEFT (0-426), CENTER (426-853), RIGHT (853-1280)
# Vertical:   TOP (0-240), MIDDLE (240-480), BOTTOM (480-720)
H_LEFT   = FRAME_WIDTH  / 3      # 426.6
H_RIGHT  = FRAME_WIDTH  * 2 / 3  # 853.3
V_TOP    = FRAME_HEIGHT / 3      # 240
V_BOTTOM = FRAME_HEIGHT * 2 / 3  # 480

# Minimum center movement (pixels) to count as real movement
MIN_MOVEMENT_PX = 8

# How many frames of history to use for direction smoothing
DIRECTION_HISTORY = 6


def get_zone(cx, cy):
    """Map center point to a named zone."""
    h = "left" if cx < H_LEFT else ("right" if cx > H_RIGHT else "center")
    v = "top"  if cy < V_TOP  else ("bottom" if cy > V_BOTTOM else "middle")
    return h, v


def calculate_direction(cx_history: deque, cy_history: deque):
    """
    Given history of center x/y positions, return movement direction.
    Uses last vs first position over the history window.

    Returns dict with:
    - horizontal: left / right / stable
    - vertical:   up / down / stable
    - direction:  human-readable combined direction
    - movement_px: total pixel movement magnitude
    - zone: current frame zone (top-left, center, etc.)
    """
    if len(cx_history) < 2:
        return _no_direction()

    # Compare smoothed recent positions vs smoothed earlier positions
    half = max(1, len(cx_history) // 2)

    recent_cx = sum(list(cx_history)[-half:]) / half
    recent_cy = sum(list(cy_history)[-half:]) / half
    prev_cx   = sum(list(cx_history)[:half])  / half
    prev_cy   = sum(list(cy_history)[:half])  / half

    dx = recent_cx - prev_cx   # positive = moving right
    dy = recent_cy - prev_cy   # positive = moving down

    movement = (dx**2 + dy**2) ** 0.5

    if movement < MIN_MOVEMENT_PX:
        return {
            "horizontal": "stable",
            "vertical": "stable",
            "direction": "Stable 📍",
            "movement_px": round(movement, 2),
            "zone": _zone_label(recent_cx, recent_cy),
            "dx": round(dx, 2),
            "dy": round(dy, 2),
        }

    # Determine horizontal direction
    if abs(dx) < MIN_MOVEMENT_PX * 0.5:
        horiz = "stable"
    elif dx > 0:
        horiz = "right"
    else:
        horiz = "left"

    # Determine vertical direction
    if abs(dy) < MIN_MOVEMENT_PX * 0.5:
        vert = "stable"
    elif dy > 0:
        vert = "down"
    else:
        vert = "up"

    direction_label = _direction_label(horiz, vert)

    return {
        "horizontal": horiz,
        "vertical": vert,
        "direction": direction_label,
        "movement_px": round(movement, 2),
        "zone": _zone_label(recent_cx, recent_cy),
        "dx": round(dx, 2),
        "dy": round(dy, 2),
    }


def _direction_label(horiz, vert):
    mapping = {
        ("right",  "up"):     "Moving up-right ↗",
        ("right",  "down"):   "Moving down-right ↘",
        ("right",  "stable"): "Moving right →",
        ("left",   "up"):     "Moving up-left ↖",
        ("left",   "down"):   "Moving down-left ↙",
        ("left",   "stable"): "Moving left ←",
        ("stable", "up"):     "Moving up ↑",
        ("stable", "down"):   "Moving down ↓",
        ("stable", "stable"): "Stable 📍",
    }
    return mapping.get((horiz, vert), "Stable 📍")


def _zone_label(cx, cy):
    h, v = get_zone(cx, cy)
    return f"{v}-{h}"   # e.g. "top-left", "middle-center"


def _no_direction():
    return {
        "horizontal": "unknown",
        "vertical": "unknown",
        "direction": "Not enough data",
        "movement_px": 0.0,
        "zone": "unknown",
        "dx": 0.0,
        "dy": 0.0,
    }