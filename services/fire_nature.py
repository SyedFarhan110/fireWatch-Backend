"""
fire_nature.py — Stateful, consecutive-frame fire nature classifier.

A single frame is NOT enough to decide whether a fire is hazardous.
A stove flame looks exactly like a small wildfire ignition on one frame.
The difference is BEHAVIOUR OVER TIME:

  STATIC FIRE (non-hazardous, e.g. stove / candle):
    - Stays in the SAME ZONE across consecutive frames
    - Bounding-box area does NOT grow
    - Spatial movement is minimal (fire isn't spreading)
    - Intensity stays LOW/MEDIUM and trend is Stable or Decreasing

  DYNAMIC FIRE (hazardous, e.g. spreading fire):
    - Moves to new zones OR covers larger area each frame
    - Area grows significantly over the observation window
    - Intensity reaches HIGH/CRITICAL OR trend is Increasing
    - High average movement across frames

The classifier accumulates evidence over a rolling window of
MIN_FRAMES_TO_DECIDE consecutive fire frames before issuing a verdict.
If fire disappears, the state resets (new fire event = fresh evaluation).
"""

from collections import deque

# ── Thresholds ────────────────────────────────────────────────────────────────

# How many consecutive fire frames we need before issuing a verdict.
# Below this, we return None ("Analyzing…") unless an instant rule fires.
MIN_FRAMES_TO_DECIDE = 10

# Sliding window size (number of recent fire frames to analyse)
WINDOW_SIZE = 20

# Maximum AVERAGE movement (px) across the window → still qualifies as static
STATIC_MAX_AVG_MOVEMENT_PX = 15.0

# Maximum PEAK movement (px) in any single frame inside the window → static
STATIC_MAX_PEAK_MOVEMENT_PX = 35.0

# Maximum frame-coverage (%) that is considered a "small, contained" fire
STATIC_MAX_COVERAGE_PCT = 3.5        # roughly a stove-flame sized region

# Maximum distinct zones the fire may visit and still be called static
# A stove fire stays in 1 zone; a spreading fire moves to neighbours
MAX_UNIQUE_ZONES_STATIC = 2

# Area-growth ratio threshold: (recent_avg - old_avg) / (old_avg + 1)
# If area grew by more than this fraction → fire is spreading → dynamic
AREA_GROWTH_RATIO_DYNAMIC = 0.25    # 25% growth over the window

# Intensity levels that are ALWAYS dynamic, regardless of movement
ALWAYS_DYNAMIC_LEVELS = {"HIGH", "CRITICAL"}

# Trend keywords indicating a growing fire
GROWING_TRENDS = {"Increasing 🔥"}


class FireNatureAnalyzer:
    """
    Stateful per-camera fire nature classifier.

    Instantiate once per StreamProcessor (one per camera).
    Call update() on every frame. It returns the current verdict.

    Verdict values:
        "static_fire"   — non-hazardous (e.g. stove)
        "dynamic_fire"  — hazardous (spreading/growing)
        None            — not enough consecutive frames yet ("Analyzing…")
    """

    def __init__(
        self,
        window: int = WINDOW_SIZE,
        min_frames: int = MIN_FRAMES_TO_DECIDE,
    ):
        self._window = window
        self._min_frames = min_frames

        # Per-frame history buffers (rolling window)
        self._movement_history: deque[float] = deque(maxlen=window)
        self._area_history: deque[float] = deque(maxlen=window)
        self._zone_history: deque[str] = deque(maxlen=window)
        self._coverage_history: deque[float] = deque(maxlen=window)

        # How many consecutive frames fire has been present
        self._consecutive_fire_frames: int = 0

        # Last issued verdict (persists until fire disappears)
        self._last_verdict: str | None = None

    # ── Public API ─────────────────────────────────────────────────────────────

    def update(
        self,
        fire_detected: bool,
        intensity_data: dict,
        direction_data: dict,
        trend: str,
    ) -> str | None:
        """
        Feed one frame's data into the analyzer.

        Args:
            fire_detected:  Whether fire is present this frame.
            intensity_data: Output of calculate_fire_intensity().
            direction_data: Output of calculate_direction().
            trend:          Output of TrendAnalyzer.get_trend().

        Returns:
            "static_fire" | "dynamic_fire" | None
            None means "not enough data yet — still observing".
        """
        if not fire_detected:
            # Fire gone → reset state completely for the next fire event
            self._reset()
            return None

        # Accumulate this frame's evidence
        movement_px: float = direction_data.get("movement_px", 0.0)
        zone: str = direction_data.get("zone", "unknown")
        area: float = intensity_data.get("raw_area", 0.0)
        coverage_pct: float = intensity_data.get("coverage_pct", 0.0)
        level: str = intensity_data.get("level", "NONE")

        self._movement_history.append(movement_px)
        self._area_history.append(area)
        self._zone_history.append(zone)
        self._coverage_history.append(coverage_pct)
        self._consecutive_fire_frames += 1

        # ── Instant rules (single-frame, no waiting required) ─────────────────
        # These override everything when confidence is very high.

        if level in ALWAYS_DYNAMIC_LEVELS:
            self._last_verdict = "dynamic_fire"
            return "dynamic_fire"

        if trend in GROWING_TRENDS and self._consecutive_fire_frames >= 3:
            # Need at least 3 frames so transient spikes don't trigger this
            self._last_verdict = "dynamic_fire"
            return "dynamic_fire"

        # ── Not enough frames yet → return last known verdict or None ──────────
        if self._consecutive_fire_frames < self._min_frames:
            return self._last_verdict   # None until first verdict is issued

        # ── Multi-frame analysis ───────────────────────────────────────────────
        verdict = self._analyse_window(coverage_pct, trend)
        self._last_verdict = verdict
        return verdict

    # ── Private helpers ────────────────────────────────────────────────────────

    def _analyse_window(self, current_coverage_pct: float, trend: str) -> str:
        """
        Analyse the rolling window of consecutive fire frames and return a verdict.
        """
        n = len(self._movement_history)

        # ── 1. Zone stability ──────────────────────────────────────────────────
        # A stove fire stays in the same zone. A spreading fire visits new zones.
        unique_zones = len(set(self._zone_history))
        if unique_zones > MAX_UNIQUE_ZONES_STATIC:
            return "dynamic_fire"

        # ── 2. Average movement ────────────────────────────────────────────────
        avg_movement = sum(self._movement_history) / n
        if avg_movement > STATIC_MAX_AVG_MOVEMENT_PX:
            return "dynamic_fire"

        # ── 3. Peak movement ───────────────────────────────────────────────────
        # Even one large jump indicates fire is spreading
        peak_movement = max(self._movement_history)
        if peak_movement > STATIC_MAX_PEAK_MOVEMENT_PX:
            return "dynamic_fire"

        # ── 4. Coverage size ───────────────────────────────────────────────────
        if current_coverage_pct > STATIC_MAX_COVERAGE_PCT:
            return "dynamic_fire"

        # ── 5. Area growth ratio ───────────────────────────────────────────────
        # Compare mean area of the FIRST half of the window vs the SECOND half.
        # If area grew significantly → fire is spreading → dynamic.
        if n >= 6:
            half = n // 2
            old_avg = sum(list(self._area_history)[:half]) / half
            recent_avg = sum(list(self._area_history)[half:]) / (n - half)
            growth_ratio = (recent_avg - old_avg) / (old_avg + 1.0)  # +1 avoids /0
            if growth_ratio > AREA_GROWTH_RATIO_DYNAMIC:
                return "dynamic_fire"

        # ── 6. Trend (with enough history) ────────────────────────────────────
        if trend in GROWING_TRENDS:
            return "dynamic_fire"

        # ── All checks passed over multiple frames → static (non-hazardous) ───
        return "static_fire"

    def _reset(self):
        """Clear all state when fire disappears between events."""
        self._movement_history.clear()
        self._area_history.clear()
        self._zone_history.clear()
        self._coverage_history.clear()
        self._consecutive_fire_frames = 0
        self._last_verdict = None


# ── Label helper ──────────────────────────────────────────────────────────────

def fire_nature_label(nature: str | None) -> str:
    """
    Return a human-readable label with emoji for the fire nature verdict.
    """
    if nature == "static_fire":
        return "Static Fire 🕯️ (Non-Hazardous)"
    if nature == "dynamic_fire":
        return "Dynamic Fire 🔥 (HAZARDOUS)"
    return "Analyzing… 🔍"
