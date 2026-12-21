"""Analytical damped-spring physics and 4-edge docking helpers (no Qt/OpenCV dependency)."""

import math
from typing import Sequence

MAX_SUB_STEP_SEC = 0.008
MAX_TILT_DEG = 22.0
DRAG_SPEED_SCALE = 1000.0
DRAG_VELOCITY_LEAD = 5.0
DRAG_HOLD_K, DRAG_HOLD_C = 300.0, 20.0
DRAG_RELEASE_K, DRAG_RELEASE_C = 180.0, 12.0
HAIR_K, HAIR_C = 108.0, 11.5
HEAD_PRESS_K, HEAD_PRESS_C = 155.0, 13.5
HEAD_PET_ROLL_K, HEAD_PET_ROLL_C = 115.0, 11.5
EAR_FLATTEN_K, EAR_FLATTEN_C = 135.0, 13.5
EAR_TWITCH_K, EAR_TWITCH_C = 200.0, 13.5
MAX_EAR_TWITCH_DEG = 12.0
TAIL_FLICK_K, TAIL_FLICK_C = 195.0, 10.5
MAX_TAIL_FLICK_DEG = 11.5
PENDANT_K, PENDANT_C = 28.0, 2.6
MAX_PENDANT_DEG = 14.0

DOCK_PEEK_RATIO = 0.50
DOCK_HOVER_REVEAL_RATIO = 0.90
DOCK_HOVER_HIDE_DELAY_SEC = 0.60
DOCK_SNAP_THRESHOLD_PX = 36
BOTTOM_PEEK_VISIBLE_RATIO = 0.905
VALID_DOCK_EDGES = ("left", "right", "top", "bottom")

BLINK_CLOSING_SEC = 0.095
BLINK_CLOSED_SEC = 0.170
BLINK_OPENING_SEC = 0.095
INTERACTIVE_BLINK_COOLDOWN_SEC = 1.4

WINK_CLOSE_SEC = 0.14
WINK_HOLD_SEC = 0.11
WINK_OPEN_SEC = 0.16
WINK_TOTAL_SEC = WINK_CLOSE_SEC + WINK_HOLD_SEC + WINK_OPEN_SEC
WINK_COOLDOWN_SEC = 0.75

_PEEK_PERIOD = 4.2
_PEEK_GAZE_X_KEYS: tuple[tuple[float, float], ...] = (
    (0.00, -0.58), (0.35, -0.58), (0.50, -0.72), (0.95, -0.72),
    (1.12, -0.44), (1.55, -0.44), (1.72, 0.56), (2.25, 0.56),
    (2.40, 0.00), (2.95, 0.00), (3.12, -0.64), (3.68, -0.64),
    (3.85, -0.58), (4.20, -0.58),
)
_PEEK_GAZE_Y_KEYS: tuple[tuple[float, float], ...] = (
    (0.00, 0.08), (0.35, 0.08), (0.50, -0.58), (0.95, -0.58),
    (1.12, 0.52), (1.55, 0.52), (1.72, -0.18), (2.25, -0.18),
    (2.40, 0.12), (2.95, 0.12), (3.12, 0.36), (3.68, 0.36),
    (3.85, 0.08), (4.20, 0.08),
)
_PEEK_EAR_KEYS: tuple[tuple[float, float], ...] = (
    (0.00, 0.0), (0.28, 4.8), (0.42, -1.6), (0.56, 3.4), (0.85, 0.0),
    (1.70, 0.4), (2.05, -4.0), (2.40, 0.8), (3.00, 0.0),
    (3.30, 4.5), (3.48, -1.4), (3.66, 2.5), (4.00, 0.0), (4.20, 0.0),
)


def step_spring(
    value: float,
    velocity: float,
    target: float,
    stiffness: float,
    damping: float,
    dt: float,
) -> tuple[float, float]:
    """Advance a damped harmonic oscillator analytically (unconditionally stable)."""
    if dt <= 0.0 or stiffness <= 0.0:
        return value, velocity
    y0 = value - target
    v0 = velocity
    omega0 = math.sqrt(stiffness)
    zeta = damping / (2.0 * omega0)

    if zeta < 1.0 - 1e-6:
        omega_d = omega0 * math.sqrt(1.0 - zeta * zeta)
        decay = math.exp(-zeta * omega0 * dt)
        c = math.cos(omega_d * dt)
        s = math.sin(omega_d * dt)
        b = (v0 + zeta * omega0 * y0) / omega_d
        y = decay * (y0 * c + b * s)
        v = decay * (
            (b * omega_d - zeta * omega0 * y0) * c
            - (y0 * omega_d + zeta * omega0 * b) * s
        )
    elif zeta <= 1.0 + 1e-6:
        decay = math.exp(-omega0 * dt)
        b = v0 + omega0 * y0
        y = decay * (y0 + b * dt)
        v = decay * (b - omega0 * (y0 + b * dt))
    else:
        gamma = omega0 * math.sqrt(zeta * zeta - 1.0)
        r1 = -zeta * omega0 + gamma
        r2 = -zeta * omega0 - gamma
        c1 = (v0 - r2 * y0) / (r1 - r2)
        c2 = y0 - c1
        e1 = math.exp(r1 * dt)
        e2 = math.exp(r2 * dt)
        y = c1 * e1 + c2 * e2
        v = c1 * r1 * e1 + c2 * r2 * e2

    return target + y, v


def shape_pointer_deadzone(dx: float, dy: float, deadzone: float = 0.08) -> tuple[float, float]:
    """Apply radial deadzone and gentle tanh saturation so gaze never snaps harshly."""
    if not (math.isfinite(dx) and math.isfinite(dy)):
        return 0.0, 0.0
    mag = math.hypot(dx, dy)
    if mag <= deadzone:
        return 0.0, 0.0
    shaped = math.tanh((mag - deadzone) / (1.0 - deadzone) * 0.85)
    scale = shaped / mag
    return dx * scale, dy * scale


def beckon_curl_wave(phase: float) -> float:
    """Asymmetric downward-curl beckoning arc for the standing purr pose."""
    raw = (math.sin(phase) + 0.28 * math.sin(2.0 * phase)) / 1.12
    return raw * 0.5 - 0.30


def _sample_curve(t: float, keys: Sequence[tuple[float, float]]) -> float:
    if t <= keys[0][0]:
        return keys[0][1]
    for i in range(len(keys) - 1):
        t0, v0 = keys[i]
        t1, v1 = keys[i + 1]
        if t <= t1:
            u = max(0.0, min(1.0, (t - t0) / max(1e-6, t1 - t0)))
            s = u * u * (3.0 - 2.0 * u)
            return v0 + (v1 - v0) * s
    return keys[-1][1]


def compute_peek_gaze(t: float) -> tuple[float, float]:
    """Darting curious eye gaze cycle while peeking from a screen edge."""
    lt = ((t % _PEEK_PERIOD) + _PEEK_PERIOD) % _PEEK_PERIOD
    return _sample_curve(lt, _PEEK_GAZE_X_KEYS), _sample_curve(lt, _PEEK_GAZE_Y_KEYS)


def compute_peek_ear_wave(t: float, offset_sec: float = 0.0) -> float:
    """Asynchronous playful ear twitch wave while peeking."""
    lt = (((t + offset_sec) % _PEEK_PERIOD) + _PEEK_PERIOD) % _PEEK_PERIOD
    sway = math.sin((t + offset_sec) * (2.0 * math.pi / _PEEK_PERIOD)) * 1.1
    return sway + _sample_curve(lt, _PEEK_EAR_KEYS)


def normalize_dock_edge(edge: object) -> str | None:
    if isinstance(edge, str):
        e = edge.strip().lower()
        if e in VALID_DOCK_EDGES:
            return e
    return None


def detect_dock_edge(
    win_left: float,
    win_top: float,
    sprite_left_in_win: float,
    sprite_top_in_win: float,
    sprite_w: float,
    sprite_h: float,
    work_left: float,
    work_top: float,
    work_right: float,
    work_bottom: float,
    threshold_px: float = DOCK_SNAP_THRESHOLD_PX,
) -> str | None:
    """Return the nearest work-area edge within threshold_px, or None."""
    if sprite_w <= 0 or sprite_h <= 0 or work_right <= work_left or work_bottom <= work_top:
        return None
    left_dist = (win_left + sprite_left_in_win) - work_left
    right_dist = work_right - (win_left + sprite_left_in_win + sprite_w)
    top_dist = (win_top + sprite_top_in_win) - work_top
    bottom_dist = work_bottom - (win_top + sprite_top_in_win + sprite_h)

    edge: str | None = None
    best = max(0.0, threshold_px)
    if left_dist <= best:
        best = left_dist
        edge = "left"
    if right_dist < best or (edge is None and right_dist <= best):
        best = right_dist
        edge = "right"
    if top_dist < best or (edge is None and top_dist <= best):
        best = top_dist
        edge = "top"
    if bottom_dist < best or (edge is None and bottom_dist <= best):
        edge = "bottom"
    return edge


def compute_edge_dock_x(
    edge: str,
    visible_ratio: float,
    work_left: int,
    work_right: int,
    displayed_sprite_left: float,
    sprite_w: float,
) -> int:
    peek_w = sprite_w * max(0.25, min(1.0, visible_ratio))
    if edge == "left":
        return int(round(work_left + peek_w - (displayed_sprite_left + sprite_w)))
    if edge == "right":
        return int(round(work_right - peek_w - displayed_sprite_left))
    return work_left


def compute_edge_dock_y(
    edge: str,
    visible_ratio: float,
    work_top: int,
    work_bottom: int,
    sprite_top: float,
    sprite_h: float,
) -> int:
    peek_h = sprite_h * max(0.25, min(1.0, visible_ratio))
    if edge == "top":
        return int(round(work_top + peek_h - (sprite_top + sprite_h)))
    if edge == "bottom":
        return int(round(work_bottom - peek_h - sprite_top))
    return work_top
