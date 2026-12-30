"""Timestamp-aware ball motion with legacy 30 Hz thresholds.

Input positions are image pixels; no inference, real-world calibration, or
make/miss adjudication is performed here.
"""
from dataclasses import dataclass
from math import hypot, isfinite

REFERENCE_FPS = 30.0
FLIGHT_PX_S = 18 * REFERENCE_FPS
POSSESS_PX_S = 10 * REFERENCE_FPS
PREDICT_SECONDS = 10 / REFERENCE_FPS
JUMP_PX = 130.0
EPS = 1e-8


class FrameClock:
    """Prefer monotonic OpenCV media timestamps; disclose any fallback."""
    def __init__(self, fps):
        self.assumed = not (isinstance(fps, (int, float)) and isfinite(fps) and fps > 0)
        self.fps = 30.0 if self.assumed else float(fps)
        self.last = None

    def observe(self, position_ms):
        valid = isinstance(position_ms, (int, float)) and isfinite(position_ms) and position_ms >= 0
        pts = float(position_ms) / 1000 if valid else None
        if pts is not None and (self.last is None or pts > self.last + EPS):
            t, source = pts, "opencv_pts"
        else:
            t = 0.0 if self.last is None else self.last + 1 / self.fps
            source = "assumed_30fps" if self.assumed else "nominal_fps"
        self.last = t
        return t, source


def flight_state(previous, speed_px_s):
    """At 30 Hz these are the original strict >18 and <10 px/frame gates."""
    if speed_px_s > FLIGHT_PX_S + EPS:
        return True
    if speed_px_s < POSSESS_PX_S - EPS:
        return False
    return previous


def _at(points, target):
    # Called only for target times inside observed support.
    if target <= points[0][0] + EPS:
        return points[0][1]
    for (ta, a), (tb, b) in zip(points, points[1:]):
        if target <= tb + EPS:
            w = min(1.0, max(0.0, (target - ta) / (tb - ta)))
            return tuple(x + w * (y - x) for x, y in zip(a, b))
    return points[-1][1]


def reference_mean(points, t):
    """Interpolate at four trailing 30-Hz reference instants.

    A regular uninterrupted 30-Hz sequence matches the old average of the
    last four observed points. At other rates the time span remains 100 ms.
    """
    samples = [_at(points, t - i / REFERENCE_FPS) for i in range(4)
               if t - i / REFERENCE_FPS >= points[0][0] - EPS]
    return tuple(sum(p[j] for p in samples) / len(samples) for j in (0, 1))


@dataclass(frozen=True)
class Motion:
    point: tuple | None
    vx_px_s: float
    vy_px_s: float
    accepted: bool
    predicted: bool
    in_flight: bool
    lost_seconds: float

    @property
    def speed_px_s(self):
        return hypot(self.vx_px_s, self.vy_px_s)


class BallMotion:
    """Observation-time motion, hysteresis and time-limited extrapolation."""
    def __init__(self):
        self.raw = []
        self.point = None
        self.velocity = None
        self.observed_at = None
        self.last_time = None
        self.in_flight = False

    def update(self, point, t):
        if not isfinite(t) or (self.last_time is not None and t <= self.last_time):
            raise ValueError("frame timestamps must be finite and increasing")
        # Validate coordinates before consuming the timestamp, so a caller
        # can retry a corrected observation at the same media time.
        accepted = point is not None
        if accepted:
            try:
                if len(point) != 2:
                    raise ValueError("ball coordinates must be finite x/y pixels")
                point = tuple(float(x) for x in point)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("ball coordinates must be finite x/y pixels") from exc
            if not all(isfinite(x) for x in point):
                raise ValueError("ball coordinates must be finite x/y pixels")
        dt = None if self.last_time is None else t - self.last_time
        self.last_time = t
        prev = self.point
        if accepted:
            if prev is not None and hypot(point[0]-prev[0], point[1]-prev[1]) > JUMP_PX * max(1, dt * REFERENCE_FPS):
                accepted = False
        predicted = False
        vel = (0.0, 0.0)
        if accepted:
            # A long acquisition gap begins a new track; don't interpolate across it.
            if self.observed_at is not None and t-self.observed_at >= PREDICT_SECONDS-EPS:
                self.raw.clear()
                prev = None
            self.observed_at = t
            self.raw.append((t, point))
            while len(self.raw) > 2 and self.raw[1][0] < t - 3/REFERENCE_FPS - EPS:
                self.raw.pop(0)
            self.point = reference_mean(self.raw, t)
            if prev is not None:
                vel = tuple((a-b)/dt for a,b in zip(self.point, prev))
                self.velocity = vel
            else:
                self.velocity = None
        else:
            age = 0.0 if self.observed_at is None else t-self.observed_at
            if prev is not None and self.velocity is not None and age < PREDICT_SECONDS-EPS:
                vel = self.velocity
                self.point = tuple(x + v*dt for x,v in zip(prev,vel))
                predicted = True
            else:
                self.point = None
                self.raw.clear()
                self.velocity = None
        speed = hypot(*vel)
        self.in_flight = flight_state(self.in_flight, speed)
        age = 0.0 if self.observed_at is None else t-self.observed_at
        return Motion(self.point, *vel, accepted, predicted, self.in_flight, age)
