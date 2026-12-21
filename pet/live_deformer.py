"""Real-time 60FPS Live2D-style 2D mesh deformation engine powered by NumPy & OpenCV."""

from dataclasses import dataclass
import math
from typing import Any

import cv2
import numpy as np
from PIL import Image
from PySide6.QtGui import QImage, QPixmap

from pet.rig_data import DEFAULT_POSE_RIGS, PoseRigData, RigRegion


def _smoothstep(edge0: float | np.ndarray, edge1: float | np.ndarray, x: np.ndarray) -> np.ndarray:
    denom = edge1 - edge0
    if np.ndim(denom) == 0:
        if abs(float(denom)) < 1e-9:
            return (x >= edge1).astype(np.float32)
        t = np.clip((x - edge0) / denom, 0.0, 1.0)
        return (t * t * (3.0 - 2.0 * t)).astype(np.float32)
    safe_denom = np.where(np.abs(denom) < 1e-9, 1e-9, denom)
    t = np.clip((x - edge0) / safe_denom, 0.0, 1.0)
    res = t * t * (3.0 - 2.0 * t)
    return np.where(np.abs(denom) < 1e-9, (x >= edge1).astype(np.float32), res).astype(np.float32)


def _smoothstep_scalar(edge0: float, edge1: float, x: float) -> float:
    if abs(edge1 - edge0) < 1e-9:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _premultiply_rgba(arr: np.ndarray) -> np.ndarray:
    out = arr.astype(np.float32)
    a = out[..., 3:4] * (1.0 / 255.0)
    out[..., :3] *= a
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _clamp_premultiplied(arr: np.ndarray) -> np.ndarray:
    arr[..., :3] = np.minimum(arr[..., :3], arr[..., 3:4])
    return arr


def _rot_inverse(
    u: np.ndarray,
    v: np.ndarray,
    px: float,
    py: float,
    deg: float | np.ndarray,
    aspect: float,
) -> tuple[np.ndarray, np.ndarray]:
    rad = deg * (math.pi / 180.0)
    c = np.cos(rad)
    s = np.sin(rad)
    ax = (u - px) * aspect
    ay = v - py
    rx = c * ax + s * ay
    ry = -s * ax + c * ay
    return px + rx / aspect, py + ry


def _rot_basis(
    nx: np.ndarray,
    ny: np.ndarray,
    cx: float,
    cy: float,
    weight: np.ndarray,
    max_rad: float,
    w: int,
    h: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build linearised local rotation displacement basis (inverse-map dx, dy in pixels)."""
    rx = (nx - cx) * w
    ry = (ny - cy) * h
    bx = (ry * max_rad * weight).astype(np.float32)
    by = (-rx * max_rad * weight).astype(np.float32)
    return bx, by


def _dist_to_polyline(
    nx: np.ndarray, ny: np.ndarray, pts: list[tuple[float, float]]
) -> tuple[np.ndarray, np.ndarray]:
    """Return (min_distance, normalized_arc_s) to a 2D polyline."""
    seg_lens = [
        math.hypot(pts[i + 1][0] - pts[i][0], pts[i + 1][1] - pts[i][1])
        for i in range(len(pts) - 1)
    ]
    total_len = sum(seg_lens)
    cum = 0.0

    best_d2 = np.full(nx.shape, 1e9, dtype=np.float32)
    best_s = np.zeros(nx.shape, dtype=np.float32)

    for i, slen in enumerate(seg_lens):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        vx, vy = x1 - x0, y1 - y0
        v2 = vx * vx + vy * vy + 1e-9
        t = np.clip(((nx - x0) * vx + (ny - y0) * vy) / v2, 0.0, 1.0)
        px = x0 + t * vx
        py = y0 + t * vy
        d2 = (nx - px) ** 2 + (ny - py) ** 2
        s = (cum + t * slen) / total_len
        better = d2 < best_d2
        best_d2 = np.where(better, d2, best_d2)
        best_s = np.where(better, s, best_s)
        cum += slen

    return np.sqrt(best_d2), best_s


def _dist_to_segment(
    px: np.ndarray,
    py: np.ndarray,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
) -> tuple[np.ndarray, np.ndarray]:
    vx = x1 - x0
    vy = y1 - y0
    v2 = vx * vx + vy * vy + 1e-12
    t = np.clip(((px - x0) * vx + (py - y0) * vy) / v2, 0.0, 1.0)
    dx = px - (x0 + t * vx)
    dy = py - (y0 + t * vy)
    return np.hypot(dx, dy), t


def _ellipse_weight(
    u: np.ndarray,
    v: np.ndarray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    feather: float,
) -> np.ndarray:
    rx = max(0.01, rx)
    ry = max(0.01, ry)
    dist = np.hypot((u - cx) / rx, (v - cy) / ry)
    f_norm = max(0.06, min(0.85, feather / min(rx, ry)))
    inner = max(0.0, 1.0 - f_norm * 0.75)
    outer = 1.0 + f_norm * 0.25
    return 1.0 - _smoothstep(inner, outer, dist)


def _raw_region_weight(u: np.ndarray, v: np.ndarray, region: RigRegion | None) -> np.ndarray:
    if region is None:
        return np.zeros_like(u, dtype=np.float32)
    return _ellipse_weight(u, v, region.cx, region.cy, region.w * 0.5, region.h * 0.5, region.feather)


def _region_weight(u: np.ndarray, v: np.ndarray, region: RigRegion | None) -> np.ndarray:
    if region is None or region.eff_weight <= 0.0:
        return np.zeros_like(u, dtype=np.float32)
    return _raw_region_weight(u, v, region) * region.eff_weight


def _is_wrist_paw(arm: RigRegion | None) -> bool:
    return arm is not None and arm.h < 0.11 and arm.eff_weight > 1e-4


def _has_raised_single_forearm(pose: PoseRigData) -> bool:
    return (
        pose.left_arm is None
        and _is_wrist_paw(pose.arm)
        and pose.arm is not None
        and pose.arm.x < 0.35
        and pose.arm.py > 0.30
    )


def _is_sky_gapped_right_tail(tail: RigRegion | None) -> bool:
    return (
        tail is not None
        and tail.eff_weight > 1e-4
        and tail.right >= 0.99
        and tail.x >= 0.85
        and tail.py > tail.cy
    )


def _is_hair_tone(b: np.ndarray, g: np.ndarray, r: np.ndarray) -> np.ndarray:
    return (b > r + 10.0) & (b > g + 8.0) & (b > 125.0)


@dataclass(slots=True)
class PoseDeformState:
    eye_look_x: float = 0.0
    eye_look_y: float = 0.0
    head_look_x: float = 0.0
    head_look_y: float = 0.0
    head_roll_deg: float = 0.0
    head_press: float = 0.0
    head_turn: float = 0.0
    head_pet_roll_deg: float = 0.0
    ear_flatten: float = 0.0
    ear_splay_deg: float = 0.0
    ear_twitch_l_deg: float = 0.0
    ear_twitch_r_deg: float = 0.0
    body_tilt_deg: float = 0.0
    hair_lag_deg: float = 0.0
    hair_lag_x: float = 0.0
    breath: float = 0.0
    upper_sway_deg: float = 0.0
    arm_wave_deg: float = 0.0
    arm_lift: float = 0.0
    left_arm_wave_deg: float = 0.0
    left_arm_lift: float = 0.0
    tail_sway_deg: float = 0.0
    feet_sway_deg: float = 0.0
    mesh_blink: float = 0.0
    wink_left: float = 0.0
    wink_right: float = 0.0
    blush: float = 0.0
    drag_pivot_weight: float = 0.0


def _to_pixmap(warped: np.ndarray, phys_w: int, phys_h: int, dpr: float) -> QPixmap:
    qimg = QImage(
        warped.data,
        phys_w,
        phys_h,
        phys_w * 4,
        QImage.Format.Format_RGBA8888_Premultiplied,
    ).copy()
    pix = QPixmap.fromImage(qimg)
    pix.setDevicePixelRatio(dpr)
    return pix


class ProneIdleRig:
    """Anatomical Live2D-style continuous mesh deformer for the lying-on-tummy idle pose."""

    PAD_L = 0.07
    PAD_R = 0.09
    PAD_T = 0.12
    PAD_B = 0.04

    def __init__(
        self,
        face_images: dict[str, Image.Image],
        target_logical_w: int,
        target_logical_h: int,
        dpr: float,
    ) -> None:
        self.dpr = dpr
        self.base_logical_w = target_logical_w
        self.base_logical_h = target_logical_h

        phys_base_w = max(1, int(round(target_logical_w * dpr)))
        phys_base_h = max(1, int(round(target_logical_h * dpr)))

        self.pad_l = int(round(phys_base_w * self.PAD_L))
        self.pad_r = int(round(phys_base_w * self.PAD_R))
        self.pad_t = int(round(phys_base_h * self.PAD_T))
        self.pad_b = int(round(phys_base_h * self.PAD_B))

        self.phys_w = phys_base_w + self.pad_l + self.pad_r
        self.phys_h = phys_base_h + self.pad_t + self.pad_b
        self.logical_w = int(round(self.phys_w / dpr))
        self.logical_h = int(round(self.phys_h / dpr))
        self.logical_pad_b = int(round(self.pad_b / dpr))

        self.faces: dict[str, np.ndarray] = {}
        for key, pil_im in face_images.items():
            resized = pil_im.resize((phys_base_w, phys_base_h), Image.Resampling.LANCZOS)
            arr = _premultiply_rgba(np.asarray(resized, dtype=np.uint8))
            padded = np.zeros((self.phys_h, self.phys_w, 4), dtype=np.uint8)
            padded[
                self.pad_t : self.pad_t + phys_base_h,
                self.pad_l : self.pad_l + phys_base_w,
            ] = arr
            self.faces[key] = padded

        self._build_basis_fields(phys_base_w, phys_base_h)

    def _build_basis_fields(self, bw: int, bh: int) -> None:
        yy, xx = np.mgrid[0 : self.phys_h, 0 : self.phys_w].astype(np.float32)
        self.base_x = xx
        self.base_y = yy

        nx = (xx - self.pad_l) / float(bw)
        ny = (yy - self.pad_t) / float(bh)

        # 1. Fluffy cat tail traveling S-wave (root (0.665, 0.515) -> tip (0.605, 0.075))
        tail_pts = [
            (0.665, 0.515),
            (0.680, 0.425),
            (0.625, 0.355),
            (0.540, 0.295),
            (0.510, 0.205),
            (0.535, 0.115),
            (0.605, 0.075),
        ]
        t_dist, t_s = _dist_to_polyline(nx, ny, tail_pts)
        tail_box = (
            _smoothstep(0.43, 0.47, nx)
            * (1.0 - _smoothstep(0.71, 0.745, nx))
            * (1.0 - _smoothstep(0.49, 0.54, ny))
        )
        w_tail = (1.0 - _smoothstep(0.085, 0.135, t_dist)) * tail_box * _smoothstep(0.05, 0.22, t_s)
        self.tail1_x, self.tail1_y = _rot_basis(
            nx, ny, 0.665, 0.515, w_tail * (t_s ** 1.15), math.radians(8.5), bw, bh
        )
        wave_env = w_tail * np.sin(math.pi * np.clip(t_s, 0.0, 1.0)) * (t_s ** 0.5)
        self.tail2_x = (-wave_env * (bw * 0.016)).astype(np.float32)
        self.tail2_y = (-wave_env * (bh * 0.008)).astype(np.float32)

        # 2. Playful kicking feet / lower legs (knee anchor ~(0.885, 0.585))
        w_legs = _smoothstep(0.62, 0.67, nx) * (1.0 - _smoothstep(0.47, 0.61, ny))
        self.feet_x, self.feet_y = _rot_basis(
            nx, ny, 0.885, 0.585, w_legs, math.radians(6.2), bw, bh
        )
        split_l = (1.0 - _smoothstep(0.81, 0.90, nx)) * w_legs * (1.0 - _smoothstep(0.32, 0.46, ny))
        self.foot_l_x, self.foot_l_y = _rot_basis(
            nx, ny, 0.835, 0.42, split_l, math.radians(3.2), bw, bh
        )
        split_r = _smoothstep(0.84, 0.92, nx) * w_legs * (1.0 - _smoothstep(0.35, 0.48, ny))
        self.foot_r_x, self.foot_r_y = _rot_basis(
            nx, ny, 0.885, 0.44, split_r, math.radians(3.5), bw, bh
        )

        # 3. Independent cat ear twitches + bouncy top ahoge
        d_ear_l = np.hypot((nx - 0.150) / 0.080, (ny - 0.180) / 0.105)
        w_ear_l = (
            (1.0 - _smoothstep(0.55, 1.15, d_ear_l))
            * (1.0 - _smoothstep(0.23, 0.28, ny))
            * (1.0 - _smoothstep(0.22, 0.26, nx))
        )
        self.ear_l_x, self.ear_l_y = _rot_basis(
            nx, ny, 0.195, 0.245, w_ear_l, math.radians(-14.0), bw, bh
        )
        d_ear_r = np.hypot((nx - 0.375) / 0.080, (ny - 0.150) / 0.105)
        w_ear_r = (
            (1.0 - _smoothstep(0.55, 1.15, d_ear_r))
            * (1.0 - _smoothstep(0.20, 0.25, ny))
            * _smoothstep(0.315, 0.345, nx)
        )
        self.ear_r_x, self.ear_r_y = _rot_basis(
            nx, ny, 0.340, 0.225, w_ear_r, math.radians(14.0), bw, bh
        )
        d_ahoge = np.hypot((nx - 0.270) / 0.065, (ny - 0.125) / 0.070)
        w_ahoge = (1.0 - _smoothstep(0.4, 1.05, d_ahoge)) * (1.0 - _smoothstep(0.165, 0.195, ny))
        self.ahoge_x, self.ahoge_y = _rot_basis(
            nx, ny, 0.250, 0.185, w_ahoge, math.radians(11.0), bw, bh
        )

        # 4. Gentle breathing (elbows & floor stay anchored!)
        w_breath = (1.0 - _smoothstep(0.76, 0.90, ny)) * (1.0 - _smoothstep(0.52, 0.72, nx))
        self.breath_y = (w_breath * (bh * 0.0055)).astype(np.float32)

        # 5. Subtle mouse-following head lean + rigid head-pat neck cushion (zero face squash)
        d_head = np.hypot((nx - 0.275) / 0.22, (ny - 0.32) / 0.25)
        w_head = (1.0 - _smoothstep(0.55, 1.10, d_head)) * (1.0 - _smoothstep(0.52, 0.65, ny))
        self.head_x = (-w_head * (bw * 0.0055)).astype(np.float32)
        self.head_y = (-w_head * (bh * 0.0045)).astype(np.float32)
        self.head_press_y = (-w_head * (bh * 0.022)).astype(np.float32)
        self.head_roll_x, self.head_roll_y = _rot_basis(
            nx, ny, 0.27, 0.54, w_head, math.radians(1.0), bw, bh
        )

        # 6. Live iris eye-tracking strictly inside the two small pupil zones
        d_iris_l = np.hypot((nx - 0.214) / 0.023, (ny - 0.448) / 0.032)
        d_iris_r = np.hypot((nx - 0.305) / 0.024, (ny - 0.441) / 0.032)
        w_iris = np.maximum(
            1.0 - _smoothstep(0.45, 1.0, d_iris_l),
            1.0 - _smoothstep(0.45, 1.0, d_iris_r),
        )
        self.iris_x = (-w_iris * (bw * 0.0036)).astype(np.float32)
        self.iris_y = (-w_iris * (bh * 0.0028)).astype(np.float32)

        # 7. Flowing hair-tip & right ribbon breeze
        w_hair_l = (
            (1.0 - _smoothstep(0.14, 0.23, nx))
            * _smoothstep(0.44, 0.60, ny)
            * (1.0 - _smoothstep(0.84, 0.92, ny))
        )
        w_ribbon_r = _smoothstep(0.76, 0.86, nx) * _smoothstep(0.74, 0.82, ny)
        w_breeze = np.clip(w_hair_l + w_ribbon_r, 0.0, 1.0)
        self.breeze_x = (-w_breeze * (bw * 0.006)).astype(np.float32)
        self.breeze_y = (-w_breeze * (bh * 0.004)).astype(np.float32)

    def render(
        self,
        face_key: str,
        tail1: float,
        tail2: float,
        feet: float,
        foot_l: float,
        foot_r: float,
        ear_l: float,
        ear_r: float,
        ahoge: float,
        breath: float,
        look_x: float,
        look_y: float,
        iris_scale: float,
        breeze: float,
        head_press: float = 0.0,
        head_pet_roll_deg: float = 0.0,
    ) -> QPixmap:
        src = self.faces.get(face_key)
        if src is None:
            src = self.faces["idle"]

        map_x = (
            self.base_x
            + tail1 * self.tail1_x
            + tail2 * self.tail2_x
            + feet * self.feet_x
            + foot_l * self.foot_l_x
            + foot_r * self.foot_r_x
            + ear_l * self.ear_l_x
            + ear_r * self.ear_r_x
            + ahoge * self.ahoge_x
            + look_x * self.head_x
            + head_pet_roll_deg * self.head_roll_x
            + (look_x * iris_scale) * self.iris_x
            + breeze * self.breeze_x
        )
        map_y = (
            self.base_y
            + tail1 * self.tail1_y
            + tail2 * self.tail2_y
            + feet * self.feet_y
            + foot_l * self.foot_l_y
            + foot_r * self.foot_r_y
            + ear_l * self.ear_l_y
            + ear_r * self.ear_r_y
            + ahoge * self.ahoge_y
            + breath * self.breath_y
            + look_y * self.head_y
            + head_press * self.head_press_y
            + head_pet_roll_deg * self.head_roll_y
            + (look_y * iris_scale) * self.iris_y
            + breeze * self.breeze_y
        )

        warped = cv2.remap(
            src,
            map_x,
            map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )
        return _to_pixmap(warped, self.phys_w, self.phys_h, self.dpr)


class ArticulatedPoseRig:
    """Anatomical coarse-grid mesh deformer with crisp per-pixel paws, tail, eyelids & blush."""

    GRID_COLS = 44
    GRID_ROWS = 44

    def __init__(
        self,
        pil_im: Image.Image,
        target_logical_w: int,
        target_logical_h: int,
        dpr: float,
        pose_kind: str,
        rig: PoseRigData | None = None,
    ) -> None:
        self.dpr = dpr
        self.pose_kind = pose_kind
        self.rig = rig if rig is not None else DEFAULT_POSE_RIGS.get(pose_kind, PoseRigData())
        self.aspect = max(0.1, pil_im.width / max(1.0, float(pil_im.height)))

        phys_bw = max(1, int(round(target_logical_w * dpr)))
        phys_bh = max(1, int(round(target_logical_h * dpr)))
        self.phys_bw = phys_bw
        self.phys_bh = phys_bh

        is_hanging = pose_kind == "peek_top" or (self.rig.body is not None and self.rig.body.py <= 0.01)
        pad_v = 0.22
        pad_u = max(0.22, min(0.60 if is_hanging else 0.55, 0.34 / max(0.45, self.aspect)))
        self.pad_u = pad_u
        self.pad_v = pad_v
        self.pad_x = int(round(phys_bw * pad_u))
        self.pad_y = int(round(phys_bh * pad_v))
        self.phys_w = phys_bw + self.pad_x * 2
        self.phys_h = phys_bh + self.pad_y * 2
        self.logical_w = int(round(self.phys_w / dpr))
        self.logical_h = int(round(self.phys_h / dpr))
        self.logical_pad_b = int(round(self.pad_y / dpr))
        self.logical_pad_t = int(round(self.pad_y / dpr))

        resized = pil_im.resize((phys_bw, phys_bh), Image.Resampling.LANCZOS)
        arr = _premultiply_rgba(np.asarray(resized, dtype=np.uint8))
        padded = np.zeros((self.phys_h, self.phys_w, 4), dtype=np.uint8)
        padded[self.pad_y : self.pad_y + phys_bh, self.pad_x : self.pad_x + phys_bw] = arr
        self.src = padded

        # Exact vertex-aligned grid coordinates matching physical pixel centers [0..phys_w-1].
        # Using cv2.resize on (cols+1) vertices shifts the entire sprite by ~0.5 grid cell (~4-6 px)
        # and creates visible tearing seams around per-pixel paw, tail, eyelid, and blush overlays.
        px_g = np.linspace(0.0, max(0.0, float(self.phys_w - 1)), self.GRID_COLS + 1, dtype=np.float32)
        py_g = np.linspace(0.0, max(0.0, float(self.phys_h - 1)), self.GRID_ROWS + 1, dtype=np.float32)
        gu = (px_g + 0.5 - self.pad_x) / float(self.phys_bw)
        gv = (py_g + 0.5 - self.pad_y) / float(self.phys_bh)
        self._grid_v, self._grid_u = np.meshgrid(gv, gu, indexing="ij")
        ux = (np.arange(self.phys_w, dtype=np.float32) * (self.GRID_COLS / float(max(1, self.phys_w - 1))))[None, :]
        uy = (np.arange(self.phys_h, dtype=np.float32) * (self.GRID_ROWS / float(max(1, self.phys_h - 1))))[:, None]
        self._up_x = np.broadcast_to(ux, (self.phys_h, self.phys_w)).copy()
        self._up_y = np.broadcast_to(uy, (self.phys_h, self.phys_w)).copy()
        self._gentle_lid = (
            self.rig.left_hair_tip is not None
            and self.rig.right_hair_tip is not None
            and self.rig.head is not None
            and self.rig.head.cy < 0.22
        )
        self._wink_palette = self._sample_wink_palette(arr, phys_bw, phys_bh)

    def _sample_wink_palette(
        self, arr: np.ndarray, w: int, h: int
    ) -> tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float]]:
        eye = self.rig.left_eye or self.rig.right_eye
        if eye is None:
            return (253.0, 224.0, 215.0), (253.0, 224.0, 215.0), (76.0, 44.0, 58.0)

        if self.rig.left_eye is not None and self.rig.right_eye is not None:
            bu = (self.rig.left_eye.right + self.rig.right_eye.x) * 0.5
            bv = (self.rig.left_eye.cy + self.rig.right_eye.cy) * 0.5
        else:
            bu, bv = eye.cx, eye.cy

        def _avg_skin(cu: float, cv: float, rx: int, ry: int, min_r: float, min_g: float) -> tuple[float, float, float] | None:
            cx = max(0, min(w - 1, int(round(cu * w))))
            cy = max(0, min(h - 1, int(round(cv * h))))
            patch = arr[max(0, cy - ry) : min(h, cy + ry + 1), max(0, cx - rx) : min(w, cx + rx + 1)].astype(np.float32)
            a = patch[..., 3]
            valid = a >= 200.0
            if not np.any(valid):
                return None
            rgb = np.zeros_like(patch[..., :3])
            rgb[valid] = patch[..., :3][valid] * (255.0 / a[valid, None])
            hair = _is_hair_tone(rgb[..., 2], rgb[..., 1], rgb[..., 0])
            keep = valid & (~hair) & (rgb[..., 0] >= min_r) & (rgb[..., 1] >= min_g)
            if not np.any(keep):
                return None
            m = rgb[keep].mean(axis=0)
            return float(m[0]), float(m[1]), float(m[2])

        lid = _avg_skin(bu, bv, 2, 2, 225.0, 195.0) or (253.0, 224.0, 215.0)
        cheek = _avg_skin(eye.cx, eye.bottom + 0.004, 2, 1, 185.0, 0.0) or lid

        x0 = max(0, min(w - 1, int(eye.x * w)))
        x1 = max(x0 + 1, min(w, int(eye.right * w) + 1))
        y0 = max(0, min(h - 1, int(eye.y * h)))
        y1 = max(y0 + 1, min(h, int((eye.y + eye.h * 0.45) * h) + 1))
        ep = arr[y0:y1, x0:x1].astype(np.float32)
        ea = ep[..., 3]
        valid = ea >= 200.0
        lash = (76.0, 44.0, 58.0)
        if np.any(valid):
            ergb = np.zeros_like(ep[..., :3])
            ergb[valid] = ep[..., :3][valid] * (255.0 / ea[valid, None])
            keep = valid & (~_is_hair_tone(ergb[..., 2], ergb[..., 1], ergb[..., 0]))
            if np.any(keep):
                cand = ergb[keep]
                lum = 0.299 * cand[:, 0] + 0.587 * cand[:, 1] + 0.114 * cand[:, 2]
                best = cand[int(np.argmin(lum))]
                lash = (max(68.0, float(best[0])), max(40.0, float(best[1])), max(52.0, float(best[2])))
        return lid, cheek, lash

    def _compute_tilt_pivot(self, drag_pivot_weight: float) -> tuple[float, float]:
        rest_px = self.rig.body.px if self.rig.body is not None else 0.50
        rest_py = self.rig.body.py if self.rig.body is not None else 0.52
        scruff_px = self.rig.head.px if self.rig.head is not None else rest_px
        scruff_py = max(0.16, min(0.30, self.rig.head.py)) if self.rig.head is not None else 0.24
        w = max(0.0, min(1.0, drag_pivot_weight))
        return rest_px + (scruff_px - rest_px) * w, rest_py + (scruff_py - rest_py) * w

    def _hair_exclusion(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        rig = self.rig
        excl = np.zeros_like(u, dtype=np.float32)
        for eye in (rig.left_eye, rig.right_eye):
            if eye is not None:
                excl = np.maximum(
                    excl,
                    _ellipse_weight(u, v, eye.cx, eye.cy, max(0.070, eye.w * 0.95), max(0.060, eye.h * 0.95), 0.022),
                )
        for ear in (rig.left_ear, rig.right_ear):
            if ear is not None:
                excl = np.maximum(excl, _raw_region_weight(u, v, ear) * 0.95)
        if rig.head is not None:
            excl = np.maximum(
                excl,
                _ellipse_weight(u, v, rig.head.cx, rig.head.y + rig.head.h * 0.64, rig.head.w * 0.38, rig.head.h * 0.38, 0.040),
            )
        if rig.body is not None:
            excl = np.maximum(
                excl,
                _ellipse_weight(u, v, rig.body.cx, rig.body.cy, rig.body.w * 0.46, rig.body.h * 0.48, 0.05),
            )
            if rig.head is not None:
                neck_cy = (rig.head.bottom + rig.body.y) * 0.5
                neck_ry = max(0.05, abs(rig.body.y - rig.head.bottom) + 0.06)
                excl = np.maximum(
                    excl,
                    _ellipse_weight(u, v, rig.head.px, neck_cy, rig.body.w * 0.38, neck_ry, 0.04),
                )
        if rig.arm is not None:
            excl = np.maximum(excl, _raw_region_weight(u, v, rig.arm) * 0.85)
        return np.clip(excl, 0.0, 1.0)

    def _hair_tip_travel(self, u: np.ndarray, v: np.ndarray, tip: RigRegion | None, left: bool) -> np.ndarray:
        if tip is None:
            return np.zeros_like(u, dtype=np.float32)
        inner = tip.right if left else tip.x
        free = max(tip.x, min(tip.right, tip.px))
        travel = min(0.054, abs(inner - free) * 0.4)
        rise = _smoothstep(tip.y, max(tip.y, tip.py - tip.feather), v)
        fall = _smoothstep(tip.bottom, min(tip.bottom, tip.py + tip.feather), v)
        in_y = (v > tip.y) & (v < tip.bottom)
        return np.where(in_y, travel * _smoothstep(inner, free, u) * rise * fall * tip.eff_weight, 0.0).astype(np.float32)

    def _hair_travel(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        return np.maximum(
            self._hair_tip_travel(u, v, self.rig.left_hair_tip, True),
            self._hair_tip_travel(u, v, self.rig.right_hair_tip, False),
        )

    def _apply_arm(
        self,
        u: np.ndarray,
        v: np.ndarray,
        arm: RigRegion | None,
        wave_deg: float,
        lift: float,
        protect_cutout: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        rig = self.rig
        if arm is None or (abs(wave_deg) <= 1e-4 and abs(lift) <= 1e-4):
            return u, v
        w_arm = _region_weight(u, v, arm)
        if rig.left_arm is not None and rig.head is not None:
            w_arm *= 1.0 - _raw_region_weight(u, v, rig.head) * 0.90
        if protect_cutout and rig.body is not None:
            cutout = (
                _smoothstep(rig.body.px + 0.045, rig.body.px + 0.025, u)
                * _smoothstep(arm.y, arm.y + 0.02, v)
                * _smoothstep(arm.bottom, arm.bottom - 0.02, v)
            )
            w_arm *= 1.0 - cutout * 0.85
        if abs(wave_deg) > 1e-4:
            u, v = _rot_inverse(u, v, arm.px, arm.py, wave_deg * w_arm, self.aspect)
        shy_chest_tuck = (
            rig.left_hair_tip is not None
            and rig.right_hair_tip is not None
            and rig.left_arm is not None
            and rig.arm is not None
            and rig.head is not None
            and rig.head.cy < 0.22
        )
        if shy_chest_tuck and lift > 1e-4 and rig.head is not None:
            mid_x = rig.head.px + 0.03
            side = -1.0 if arm.cx < mid_x else 1.0
            u = u + side * w_arm * lift * 0.038
            v = v + w_arm * lift * arm.h * 0.22
        else:
            v = v + w_arm * lift * arm.h * 0.14
        return u, v

    def _apply_raised_forearm(
        self, u: np.ndarray, v: np.ndarray, arm: RigRegion, forearm_deg: float
    ) -> tuple[np.ndarray, np.ndarray]:
        elbow_x = arm.px + 0.036
        elbow_y = arm.py + 0.115
        star_guard = np.where((u < 0.264) & (v < 0.290), _smoothstep(0.242, 0.258, u), 1.0)
        left_edge = np.where(v < 0.39, 0.228, 0.215)
        right_edge = np.where(v < 0.39, 0.384, 0.396)
        w_left = _smoothstep(0.0, 0.022, u - left_edge)
        w_right = 1.0 - _smoothstep(-0.014, 0.010, u - right_edge)
        w_bot = 1.0 - _smoothstep(elbow_y - 0.045, elbow_y + 0.065, v)
        w_top = _smoothstep(arm.y - 0.025, arm.y + 0.005, v)
        w = w_left * w_right * w_top * w_bot * star_guard
        return _rot_inverse(u, v, elbow_x, elbow_y, forearm_deg * w, self.aspect)

    def _evaluate_tail_weight(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        tail = self.rig.tail
        if tail is None or tail.eff_weight <= 0.0:
            return np.zeros_like(u, dtype=np.float32)
        open_sky = self.rig.feet is not None or (
            (tail.y <= 0.04 or tail.x <= 0.05 or tail.right >= 0.985)
            and abs(tail.py - tail.cy) > tail.h * 0.15
        )
        if not open_sky:
            return _region_weight(u, v, tail)

        edge_f = max(0.008, min(0.012, tail.feather * 0.42))
        left_edge = np.full_like(u, tail.x, dtype=np.float32)
        shift_x = tail.px - tail.cx
        shift_y = tail.py - tail.cy
        if shift_y > 0.04 and shift_x > 0.02:
            shoulder = _smoothstep(tail.y + tail.h * 0.38, tail.y + tail.h * 0.43, v) * 0.46
            stem = _smoothstep(tail.y + tail.h * 0.45, tail.py, v) * 1.25
            left_edge = left_edge + shift_x * np.minimum(1.55, shoulder + stem)
        left = np.ones_like(u, dtype=np.float32) if tail.x <= 0.01 else _smoothstep(0.0, edge_f, u - left_edge)
        right = np.ones_like(u, dtype=np.float32) if tail.right >= 0.99 else _smoothstep(tail.right, tail.right - edge_f, u)
        top = np.ones_like(v, dtype=np.float32) if tail.y <= 0.01 else _smoothstep(tail.y, tail.y + edge_f, v)
        bottom = np.ones_like(v, dtype=np.float32) if tail.bottom >= 0.99 else _smoothstep(tail.bottom, tail.bottom - edge_f, v)
        box = left * right * top * bottom
        if abs(shift_y) >= abs(shift_x):
            along = (tail.py - v) if shift_y > 0 else (v - tail.py)
            span = tail.h
        else:
            along = ((tail.px - u) if shift_x > 0 else (u - tail.px)) * self.aspect
            span = tail.w * self.aspect
        hinge = _smoothstep(max(0.01, span * 0.03), max(0.04, span * 0.28), along)
        return box * hinge * tail.eff_weight

    def _eval_inverse_uv(
        self, u: np.ndarray, v: np.ndarray, state: PoseDeformState, include_wrist_paws: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        rig = self.rig
        aspect = self.aspect

        # 1. Root rigid tilt (hanging charm pivot at top cord, drag pivot blends body->scruff)
        if abs(state.body_tilt_deg) > 1e-4:
            px, py = self._compute_tilt_pivot(state.drag_pivot_weight)
            u, v = _rot_inverse(u, v, px, py, state.body_tilt_deg, aspect)

        # 1b. Gentle waist/hip upper-body sway for upright & seated poses
        if rig.body is not None and abs(state.upper_sway_deg) > 1e-4:
            py = rig.body.bottom
            standing = py < 0.62 and rig.head is not None and rig.head.cy < 0.22
            if standing:
                ankle_y = 0.86
                w_st = _smoothstep(ankle_y, py, v) * rig.body.eff_weight
                u, v = _rot_inverse(u, v, rig.body.px, ankle_y, state.upper_sway_deg * 0.28 * w_st, aspect)
                w_waist = _smoothstep(py, max(0.05, py - 0.22), v) * rig.body.eff_weight
                u, v = _rot_inverse(u, v, rig.body.px, py, state.upper_sway_deg * 0.72 * w_waist, aspect)
            else:
                w = _smoothstep(py, max(0.05, py - 0.28), v) * rig.body.eff_weight
                u, v = _rot_inverse(u, v, rig.body.px, py, state.upper_sway_deg * w, aspect)

        # 2. Free outer hair tips (drag/stretch) or soft excluded hair lag
        hair_rel_deg = max(-18.0, min(18.0, state.hair_lag_deg - state.body_tilt_deg)) * 0.65
        if rig.left_hair_tip is not None or rig.right_hair_tip is not None:
            drive = max(-1.0, min(1.0, (hair_rel_deg / (18.0 * 0.65) + state.hair_lag_x) * 0.5)) * (
                rig.hair.eff_weight if rig.hair is not None else 1.0
            )
            if abs(drive) > 1e-4:
                mid_u = u + 0.5 * drive * self._hair_travel(u, v)
                u = u + drive * self._hair_travel(mid_u, v)
        elif rig.hair is not None and (abs(hair_rel_deg) > 1e-4 or abs(state.hair_lag_x) > 1e-4):
            w_hair = _region_weight(u, v, rig.hair) * (1.0 - self._hair_exclusion(u, v))
            su, sv = u, v
            if abs(hair_rel_deg) > 1e-4:
                su, sv = _rot_inverse(su, sv, rig.hair.px, rig.hair.py, hair_rel_deg * w_hair, aspect)
            su = su + w_hair * state.hair_lag_x * min(rig.hair.w, 0.60) * 0.10
            keep = 1.0 - self._hair_exclusion(su, sv)
            u = u + (su - u) * keep
            v = v + (sv - v) * keep

        # 3. Cohesive breathing
        breath_w = rig.body.eff_weight if rig.body is not None else 1.0
        if breath_w > 1e-4 and abs(state.breath) > 1e-4:
            body_bottom = rig.body.bottom if rig.body is not None else 0.88
            upright = (
                rig.head is not None
                and rig.body is not None
                and abs(rig.head.cx - rig.body.cx) < 0.12
                and rig.head.cy < rig.body.y
            )
            standing = upright and body_bottom < 0.62 and rig.head is not None and rig.head.cy < 0.22
            foot_mask = _smoothstep(0.86, 0.60, v) if standing else _smoothstep(body_bottom, body_bottom - 0.18, v)
            if upright:
                v = v + (breath_w * foot_mask) * state.breath * 0.010
            else:
                bw = _region_weight(u, v, rig.body) * foot_mask
                bpx = rig.body.px if rig.body is not None else 0.50
                v = v + bw * state.breath * 0.010
                u = u - bw * state.breath * (u - bpx) * 0.004

        # 4. Arms & wrist-pivoted paws
        if _has_raised_single_forearm(rig) and abs(state.arm_wave_deg) > 1e-4 and rig.arm is not None:
            u, v = self._apply_raised_forearm(u, v, rig.arm, state.arm_wave_deg * 0.40)

        if _is_wrist_paw(rig.left_arm):
            if include_wrist_paws and rig.left_arm is not None:
                u, v = self._apply_wrist_paw(u, v, rig.left_arm, state.left_arm_wave_deg)
        else:
            u, v = self._apply_arm(u, v, rig.left_arm, state.left_arm_wave_deg, state.left_arm_lift, False)

        if _is_wrist_paw(rig.arm):
            if include_wrist_paws and rig.arm is not None:
                wrist_deg = state.arm_wave_deg * 0.72 if _has_raised_single_forearm(rig) else state.arm_wave_deg
                u, v = self._apply_wrist_paw(u, v, rig.arm, wrist_deg)
        else:
            u, v = self._apply_arm(u, v, rig.arm, state.arm_wave_deg, state.arm_lift, rig.left_arm is not None)

        # 5. Tail sway (skip sky-gapped right tail; handled per-pixel in render())
        if rig.tail is not None and not _is_sky_gapped_right_tail(rig.tail) and abs(state.tail_sway_deg) > 1e-4:
            w_tail = self._evaluate_tail_weight(u, v)
            u, v = _rot_inverse(u, v, rig.tail.px, rig.tail.py, state.tail_sway_deg * w_tail, aspect)

        # 6. Head assembly (rigid neck cushion — never squashes face)
        if rig.head is not None:
            w_head = _region_weight(u, v, rig.head)
            head_scale = rig.head.eff_weight
            head_bottom = rig.head.bottom
            body_mask = 1.0 - _raw_region_weight(u, v, rig.body) * 0.85
            anchored_hands = rig.arm is not None and rig.arm.eff_weight < 0.1
            chin_anchor = _smoothstep(head_bottom + 0.03, rig.head.py - 0.08, v) if anchored_hands else 1.0
            hair_fade_bot = head_bottom + 0.03 if anchored_hands else head_bottom + 0.10
            w_hair_upper = _region_weight(u, v, rig.hair) * _smoothstep(hair_fade_bot, head_bottom - 0.03, v) * body_mask * 0.80
            w_ear_max = np.maximum(_raw_region_weight(u, v, rig.left_ear), _raw_region_weight(u, v, rig.right_ear))
            w_eye_max = np.maximum(_raw_region_weight(u, v, rig.left_eye), _raw_region_weight(u, v, rig.right_eye))
            w_group = np.maximum(w_head, np.maximum(w_hair_upper, np.maximum(w_ear_max, w_eye_max)) * head_scale) * chin_anchor
            w_press = w_group
            if head_scale > 0.0 and (abs(state.head_press) > 1e-4 or abs(state.head_pet_roll_deg) > 1e-4):
                w_crown = _ellipse_weight(
                    u, v, rig.head.px, rig.head.y + rig.head.h * 0.12, rig.head.w * 0.42, rig.head.h * 0.34, rig.head.feather
                ) * body_mask
                w_hair_raw = _raw_region_weight(u, v, rig.hair) * _smoothstep(hair_fade_bot, head_bottom - 0.03, v) * body_mask * 0.85
                raw_head = np.maximum(_raw_region_weight(u, v, rig.head), np.maximum(w_crown, np.maximum(w_hair_raw, np.maximum(w_ear_max, w_eye_max))))
                w_press = np.maximum(w_group, raw_head * chin_anchor)
            roll = state.head_roll_deg * w_group + state.head_pet_roll_deg * w_press
            u, v = _rot_inverse(u, v, rig.head.px, rig.head.py, roll, aspect)
            u = u - w_group * (state.head_look_x * 0.012 + state.head_turn * 0.010)
            v = v - w_group * state.head_look_y * 0.010
            if abs(state.head_press) > 1e-4:
                v = v - w_press * state.head_press * rig.head.h * 0.075

        # 7. Ears in head-local UV
        for ear, sign, twitch in (
            (rig.left_ear, -1.0, state.ear_twitch_l_deg),
            (rig.right_ear, 1.0, state.ear_twitch_r_deg),
        ):
            if ear is None:
                continue
            w_ear = _region_weight(u, v, ear)
            ang = (sign * state.ear_splay_deg + twitch) * w_ear
            u, v = _rot_inverse(u, v, ear.px, ear.py, ang, aspect)
            if abs(state.ear_flatten) > 1e-4:
                v = v - w_ear * state.ear_flatten * ear.h * 0.20
                squash = np.clip(1.0 - w_ear * state.ear_flatten * 0.25, 0.65, 1.06)
                v = ear.py + (v - ear.py) / squash

        # 8. Eyes in head-local UV (procedural lid overlay avoids UV bangs drag)
        use_proc_lid = (
            rig.left_eye is not None
            and rig.right_eye is not None
            and rig.left_eye.eff_weight > 0.5
            and rig.right_eye.eff_weight > 0.5
        )
        for eye, wink_amt in ((rig.left_eye, state.wink_left), (rig.right_eye, state.wink_right)):
            if eye is None or wink_amt > 0.05:
                continue
            if use_proc_lid and state.mesh_blink > 0.45:
                continue
            w_eye = _region_weight(u, v, eye)
            u = u - w_eye * state.eye_look_x * eye.w * 0.22
            v = v - w_eye * state.eye_look_y * eye.h * 0.20

        return u, v

    def _apply_wrist_paw(
        self, u: np.ndarray, v: np.ndarray, arm: RigRegion, wave_deg: float
    ) -> tuple[np.ndarray, np.ndarray]:
        if abs(wave_deg) <= 1e-4:
            return u, v
        u0, v0 = _rot_inverse(u, v, arm.px, arm.py, wave_deg, self.aspect)
        tip_x = arm.x + arm.w * 0.16 if (arm.px - arm.x) > (arm.right - arm.px) else arm.right - arm.w * 0.16
        tip_y = arm.y + arm.h * 0.38 if (arm.py - arm.y) > (arm.bottom - arm.py) else arm.bottom - arm.h * 0.38
        bx = (tip_x - arm.px) * self.aspect
        by = tip_y - arm.py
        length = math.hypot(bx, by)
        if length < 1e-5:
            return u, v

        if abs(by) >= abs(bx) * 0.75 and arm.py >= arm.bottom - arm.h * 0.25:
            hinge_top = arm.py - 0.006
            hinge_bot = arm.py + 0.012
            x_min = arm.x - 0.002
            x_max = arm.right + 0.002
            w_h = _smoothstep(hinge_bot, hinge_top, v0)
            w_r = _smoothstep(x_max, arm.right - 0.004, u0)
            w_up = w_h * w_r * arm.eff_weight
            ru, rv = _rot_inverse(u, v, arm.px, arm.py, wave_deg * w_up, self.aspect)
            protect_prop = (u < x_min) & (v < arm.y + 0.018)
            in_rot = (u0 >= x_min) & (u0 <= x_max) & (v0 >= arm.y - 0.004) & (v0 <= hinge_bot)
            in_rest = (u >= arm.x) & (u <= arm.right - 0.004) & (v >= arm.y) & (v <= hinge_top)
            out_u = np.where(protect_prop, u, np.where(in_rot, ru, np.where(in_rest, -1.0, u)))
            out_v = np.where(protect_prop, v, np.where(in_rot, rv, np.where(in_rest, -1.0, v)))
            return out_u, out_v

        ux, uy = bx / length, by / length
        qx = (u0 - arm.px) * self.aspect
        qy = v0 - arm.py
        s = qx * ux + qy * uy
        along = _smoothstep(-0.006, 0.010, s)
        sc = np.clip(s, 0.0, length)
        dist = np.hypot(qx - sc * ux, qy - sc * uy)
        r_hand = max(0.015, min(0.038, min(arm.w * self.aspect, arm.h) * 0.38))
        margin = max(0.011, min(0.020, arm.feather))
        margin_eff = np.where((qx - sc * ux) * 0.0 + (qy - sc * uy) < 0.0, margin * 0.80, margin)
        w = along * (1.0 - _smoothstep(r_hand, r_hand + margin_eff, dist))
        pivot_on_right = (arm.px - arm.x) > (arm.right - arm.px)
        tip_guard = (
            _smoothstep(arm.x - 0.009, arm.x + 0.003, u0)
            if pivot_on_right
            else _smoothstep(arm.right + 0.009, arm.right - 0.003, u0)
        )
        w = w * tip_guard
        if self.rig.head is not None:
            chin_stop = _smoothstep(
                self.rig.head.y + self.rig.head.h * 0.90, self.rig.head.y + self.rig.head.h * 0.78, v0
            ) * _smoothstep(0.065, 0.020, np.abs(u0 - self.rig.head.px))
            w = w * (1.0 - chin_stop * 0.92)
        w = w * arm.eff_weight
        return _rot_inverse(u, v, arm.px, arm.py, wave_deg * w, self.aspect)

    def _norm_to_px_box(self, x0: float, y0: float, x1: float, y1: float) -> tuple[int, int, int, int]:
        px0 = max(0, min(self.phys_w, int(math.floor(self.pad_x + x0 * self.phys_bw))))
        px1 = max(px0, min(self.phys_w, int(math.ceil(self.pad_x + x1 * self.phys_bw))))
        py0 = max(0, min(self.phys_h, int(math.floor(self.pad_y + y0 * self.phys_bh))))
        py1 = max(py0, min(self.phys_h, int(math.ceil(self.pad_y + y1 * self.phys_bh))))
        return px0, py0, px1, py1

    def _patch_wrist_paws(self, map_x: np.ndarray, map_y: np.ndarray, state: PoseDeformState) -> None:
        rig = self.rig
        has_forearm = _has_raised_single_forearm(rig)
        for arm, raw_wave, is_right in (
            (rig.left_arm, state.left_arm_wave_deg, False),
            (rig.arm, state.arm_wave_deg, True),
        ):
            if not _is_wrist_paw(arm) or arm is None or abs(raw_wave) <= 1e-4:
                continue
            pad = (
                max(0.018, min(0.032, arm.feather * 1.4))
                + max(arm.w, arm.h) * abs(raw_wave) * (math.pi / 180.0) * 1.2
                + (abs(state.body_tilt_deg) + abs(state.upper_sway_deg)) * 0.010
                + (0.028 if (is_right and has_forearm) else 0.012)
            )
            x0, y0, x1, y1 = self._norm_to_px_box(arm.x - pad, arm.y - pad, arm.right + pad, arm.bottom + pad)
            if x1 <= x0 or y1 <= y0:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            u = (xx + 0.5 - self.pad_x) / float(self.phys_bw)
            v = (yy + 0.5 - self.pad_y) / float(self.phys_bh)
            su, sv = self._eval_inverse_uv(u, v, state, include_wrist_paws=True)
            map_x[y0:y1, x0:x1] = su * self.phys_bw + self.pad_x - 0.5
            map_y[y0:y1, x0:x1] = sv * self.phys_bh + self.pad_y - 0.5

    def _composite_sky_gapped_tail(self, dst: np.ndarray, state: PoseDeformState) -> None:
        tail = self.rig.tail
        if tail is None or not _is_sky_gapped_right_tail(tail):
            return
        sway = state.tail_sway_deg
        rad = abs(sway) * (math.pi / 180.0)
        c, s = math.cos(rad), math.sin(rad)
        inv_asp = 1.0 / max(0.1, self.aspect)
        min_u, max_u = tail.x, tail.right
        min_v, max_v = tail.y, tail.py
        for cu in (tail.x, tail.right):
            for cv in (tail.y, tail.py):
                dx = (cu - tail.px) * self.aspect
                dy = cv - tail.py
                for sign in (-1.0, 1.0):
                    ru = tail.px + (dx * c - dy * sign * s) * inv_asp
                    rv = tail.py + (dx * sign * s + dy * c)
                    min_u, max_u = min(min_u, ru), max(max_u, ru)
                    min_v, max_v = min(min_v, rv), max(max_v, rv)
        x0, y0, x1, y1 = self._norm_to_px_box(min_u - 0.04, min_v - 0.04, max_u + 0.04, max_v + 0.04)
        if x1 <= x0 or y1 <= y0:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
        u = (xx + 0.5 - self.pad_x) / float(self.phys_bw)
        v = (yy + 0.5 - self.pad_y) / float(self.phys_bh)
        bu, bv = self._eval_inverse_uv(u, v, state, include_wrist_paws=False)

        hinge_top = tail.py - tail.h * 0.28
        h = _smoothstep(tail.py, hinge_top, bv)
        _, tv = _rot_inverse(bu, bv, tail.px, tail.py, sway * h, self.aspect)
        h = _smoothstep(tail.py, hinge_top, tv)
        tu, tv = _rot_inverse(bu, bv, tail.px, tail.py, sway * h, self.aspect)

        # Sample swinging tail layer (strictly above hinge pivot)
        tail_mx = (tu * self.phys_bw + self.pad_x - 0.5).astype(np.float32)
        tail_my = (tv * self.phys_bh + self.pad_y - 0.5).astype(np.float32)
        tail_px = cv2.remap(self.src, tail_mx, tail_my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        tail_mask = (bv < tail.py) & (h > 1e-4) & (tu >= tail.x) & (tv >= tail.y) & (tv <= tail.py)

        # Sample foreground hair/body layer, suppressing only the tail's rest footprint above the hinge
        fg_mx = (bu * self.phys_bw + self.pad_x - 0.5).astype(np.float32)
        fg_my = (bv * self.phys_bh + self.pad_y - 0.5).astype(np.float32)
        fg_px = cv2.remap(self.src, fg_mx, fg_my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
        keep_fg = (bv >= tail.py) | (bu < tail.x) | (bv < tail.y) | (h <= 1e-4)

        out = np.zeros_like(fg_px, dtype=np.float32)
        out[tail_mask] = tail_px[tail_mask].astype(np.float32)
        fg_f = fg_px.astype(np.float32)
        fa = fg_f[..., 3:4] * (1.0 / 255.0)
        comp = fg_f + out * (1.0 - fa)
        out[keep_fg] = comp[keep_fg]
        dst[y0:y1, x0:x1] = np.clip(np.rint(out), 0, 255).astype(np.uint8)

    def _eye_angle_cos_sin(self, state: PoseDeformState) -> tuple[float, float]:
        ang = (state.body_tilt_deg + state.upper_sway_deg + state.head_roll_deg + state.head_pet_roll_deg) * (math.pi / 180.0)
        return math.cos(ang), math.sin(ang)

    def _apply_eyelid_overlay(
        self,
        dst: np.ndarray,
        src_u: np.ndarray,
        src_v: np.ndarray,
        eye: RigRegion,
        amount: float,
        state: PoseDeformState,
    ) -> None:
        if amount <= 1e-3:
            return
        pad = 0.045 + (abs(state.head_roll_deg) + abs(state.head_pet_roll_deg) + abs(state.upper_sway_deg)) * 0.004 + abs(state.head_press) * 0.03
        x0, y0, x1, y1 = self._norm_to_px_box(eye.x - pad, eye.y - pad, eye.right + pad, eye.bottom + pad)
        if x1 <= x0 or y1 <= y0:
            return

        patch = dst[y0:y1, x0:x1].astype(np.float32)
        a = patch[..., 3]
        valid = a >= 20.0
        if not np.any(valid):
            return

        su = src_u[y0:y1, x0:x1]
        sv = src_v[y0:y1, x0:x1]
        eye_cos, eye_sin = self._eye_angle_cos_sin(state)
        rx = max(0.01, eye.w * 0.56 * self.aspect)
        ry = max(0.01, eye.h * 0.58)
        qx = (su - eye.cx) * self.aspect
        qy = sv - eye.cy
        lx = eye_cos * qx + eye_sin * qy
        ly = -eye_sin * qx + eye_cos * qy
        dist = np.hypot(lx / rx, ly / ry)
        ny = ly / ry

        alpha_norm = np.maximum(a * (1.0 / 255.0), 1e-5)
        r = patch[..., 0]
        g = patch[..., 1]
        b = patch[..., 2]
        hair_raw = _is_hair_tone(b / alpha_norm, g / alpha_norm, r / alpha_norm)
        hair = hair_raw & ((not self._gentle_lid) | (ny < -0.74) | (b / alpha_norm > 165.0))

        p = _smoothstep_scalar(0.0, 1.0, amount)
        mid_y = -ry * 0.72 + ry * 0.76 * p
        arch = ry * (0.18 - 0.32 * _smoothstep_scalar(0.55, 0.98, p)) if self._gentle_lid else ry * (0.10 + 0.10 * p)
        lower_fade = _smoothstep_scalar(0.55, 0.98, p)
        in_sock = valid & (dist <= 1.15)

        lid_rgb, chk_rgb, lash_rgb = self._wink_palette
        span = max(0.01, rx * 0.86)
        tc = np.clip(lx / span, -1.0, 1.0)
        lid_y = mid_y + arch * tc * tc
        above_lid = 1.0 - _smoothstep(-0.002, 0.003, ly - lid_y)
        socket_mask = 1.0 - _smoothstep(0.76, 1.08, dist)
        cover = np.where(in_sock & (~hair), socket_mask * np.maximum(above_lid, lower_fade), 0.0)
        vt = np.clip((ny + 0.4) / 1.4, 0.0, 1.0)
        r = r + ((lid_rgb[0] + (chk_rgb[0] - lid_rgb[0]) * vt) * alpha_norm - r) * cover
        g = g + ((lid_rgb[1] + (chk_rgb[1] - lid_rgb[1]) * vt) * alpha_norm - g) * cover
        b = b + ((lid_rgb[2] + (chk_rgb[2] - lid_rgb[2]) * vt) * alpha_norm - b) * cover

        if self._gentle_lid:
            span_g = rx * 0.88
            outer_sign = -1.0 if eye.cx < 0.5 else 1.0
            u_outer = lx * outer_sign / max(0.01, span_g)
            lash_vis = _smoothstep_scalar(0.0, 0.28, amount)
            in_band = in_sock & (np.abs(lx) <= span_g * 1.24)
            t = np.clip(lx / span_g, -1.0, 1.0)
            lid_cy = mid_y + arch * t * t
            crease_y = lid_cy - ry * (0.28 + 0.14 * p)
            cr_vis = np.where(
                in_band & (~hair),
                (1.0 - _smoothstep(0.0012, 0.0034, np.abs(ly - crease_y)))
                * np.sin((np.clip(u_outer, -1.0, 1.0) * 0.5 + 0.5) * math.pi)
                * 0.30
                * lash_vis,
                0.0,
            )
            r = r + (156.0 * alpha_norm - r) * cr_vis
            g = g + (112.0 * alpha_norm - g) * cr_vis
            b = b + (112.0 * alpha_norm - b) * cr_vis

            sh_d = ly - (lid_cy + 0.006)
            sh_vis = np.where(
                in_band & (~hair) & (sh_d > -0.002) & (sh_d < 0.010) & (np.abs(u_outer) < 0.96),
                (1.0 - np.abs(sh_d - 0.003) / 0.007) * (1.0 - u_outer * u_outer * 0.7) * 0.22 * lash_vis,
                0.0,
            )
            r = r + (218.0 * alpha_norm - r) * sh_vis
            g = g + (132.0 * alpha_norm - g) * sh_vis
            b = b + (138.0 * alpha_norm - b) * sh_vis

            w_prof = _smoothstep(-1.05, 0.25, u_outer)
            half_thick = (0.0014 + 0.0038 * w_prof * (1.0 - 0.35 * _smoothstep(0.70, 1.15, u_outer))) * (0.74 + 0.26 * p)
            close_mix = _smoothstep_scalar(0.58, 0.92, p)
            outer_wing_y = lid_cy - ry * 0.10 * _smoothstep(0.58, 1.18, u_outer) * close_mix
            x_lim = np.where(outer_sign * lx > 0.0, span_g * 1.16, span_g * 0.90)
            d_band = np.hypot(np.abs(ly - outer_wing_y), np.maximum(0.0, np.abs(lx) - x_lim))
            outer_mask = 1.0 - _smoothstep(half_thick * 0.68, half_thick * 1.15, d_band)
            core_mask = 1.0 - _smoothstep(half_thick * 0.20, half_thick * 0.60, d_band)

            sp1_x = outer_sign * span_g * 0.56
            sp1_y = mid_y + arch * 0.56 * 0.56 - half_thick * 0.45
            d_sp1, ts1 = _dist_to_segment(lx, ly, sp1_x, sp1_y, sp1_x + outer_sign * rx * 0.14, sp1_y - ry * 0.22)
            w_sp1 = np.maximum(0.0012, 0.0028 * (1.0 - 0.52 * ts1))
            ink_sp1 = (1.0 - _smoothstep(w_sp1 * 0.32, w_sp1, d_sp1)) * close_mix

            sp2_x = outer_sign * span_g * 0.84
            sp2_y = mid_y + arch * 0.84 * 0.84 - half_thick * 0.25
            d_sp2, ts2 = _dist_to_segment(lx, ly, sp2_x, sp2_y, sp2_x + outer_sign * rx * 0.24, sp2_y - ry * 0.14)
            w_sp2 = np.maximum(0.0012, 0.0032 * (1.0 - 0.52 * ts2))
            ink_sp2 = (1.0 - _smoothstep(w_sp2 * 0.32, w_sp2, d_sp2)) * close_mix

            band_alpha = np.where(
                in_band,
                np.maximum(outer_mask, np.maximum(ink_sp1, ink_sp2)) * np.where(hair, 0.22, 1.0) * lash_vis,
                0.0,
            )
            tr = 114.0 + (30.0 - 114.0) * core_mask
            tg = 24.0 + (10.0 - 24.0) * core_mask
            tb = 26.0 + (14.0 - 26.0) * core_mask
            d_gl1 = np.hypot(lx - outer_sign * span_g * 0.18, ly - outer_wing_y)
            d_gl2 = np.hypot(lx - outer_sign * span_g * 0.40, ly - (outer_wing_y - 0.0006))
            glint_vis = _smoothstep_scalar(0.55, 0.85, amount)
            glint = np.maximum(1.0 - _smoothstep(0.0007, 0.0020, d_gl1), (1.0 - _smoothstep(0.0006, 0.0017, d_gl2)) * 0.85) * core_mask * glint_vis
            tr = tr + (236.0 - tr) * glint * 0.72
            tg = tg + (204.0 - tg) * glint * 0.72
            tb = tb + (198.0 - tb) * glint * 0.72
            r = r + (tr * alpha_norm - r) * band_alpha
            g = g + (tg * alpha_norm - g) * band_alpha
            b = b + (tb * alpha_norm - b) * band_alpha
        else:
            span_l = rx * 0.82
            t = np.clip(lx / span_l, -1.0, 1.0)
            lid_cy = mid_y + arch * t * t
            ld = np.hypot(np.abs(ly - lid_cy), np.maximum(0.0, np.abs(lx) - span_l))
            thick = 0.0038 - 0.0016 * t * t
            lash_vis = _smoothstep_scalar(0.0, 0.25, amount)
            ink = np.where(
                in_sock & (np.abs(lx) <= span_l * 1.08),
                (1.0 - _smoothstep(thick * 0.42, thick * 1.25, ld)) * np.where(hair, 0.22, 1.0) * lash_vis,
                0.0,
            )
            r = r + (lash_rgb[0] * alpha_norm - r) * ink
            g = g + (lash_rgb[1] * alpha_norm - g) * ink
            b = b + (lash_rgb[2] * alpha_norm - b) * ink

        patch[..., 0] = np.clip(np.rint(r), 0.0, a)
        patch[..., 1] = np.clip(np.rint(g), 0.0, a)
        patch[..., 2] = np.clip(np.rint(b), 0.0, a)
        dst[y0:y1, x0:x1] = patch.astype(np.uint8)

    def _apply_blush_overlay(
        self, dst: np.ndarray, src_u: np.ndarray, src_v: np.ndarray, state: PoseDeformState
    ) -> None:
        amount = state.blush
        if amount <= 0.01 or self.rig.left_eye is None or self.rig.right_eye is None:
            return
        eye_cos, eye_sin = self._eye_angle_cos_sin(state)

        for eye in (self.rig.left_eye, self.rig.right_eye):
            cx, cy = eye.cx, eye.cy + eye.h * 0.72
            x0, y0, x1, y1 = self._norm_to_px_box(cx - eye.w * 0.85, cy - eye.h * 0.72, cx + eye.w * 0.85, cy + eye.h * 0.72)
            if x1 <= x0 or y1 <= y0:
                continue
            patch = dst[y0:y1, x0:x1].astype(np.float32)
            a = patch[..., 3]
            r, g, b = patch[..., 0], patch[..., 1], patch[..., 2]
            valid = (a >= 200.0) & (r >= 175.0) & (~((b > r + 10.0) & (b > g + 8.0)))
            if not np.any(valid):
                continue
            su = src_u[y0:y1, x0:x1]
            sv = src_v[y0:y1, x0:x1]
            dx = (su - eye.cx) * self.aspect
            dy = sv - (eye.cy + eye.h * 0.68)
            lx = dx * eye_cos + dy * eye_sin
            ly = -dx * eye_sin + dy * eye_cos
            rx = max(0.012, eye.w * 0.56 * self.aspect)
            ry = max(0.008, eye.h * 0.34)
            q = (lx / rx) ** 2 + (ly / ry) ** 2
            inside = valid & (q < 1.0)
            glow = np.where(inside, (1.0 - q) ** 2 * 0.42 * amount, 0.0)
            s = (lx + ly * 0.55) / (rx * 0.34)
            stripe = np.zeros_like(q)
            in_y = inside & (np.abs(ly) < ry * 0.55)
            for k in (-1.0, 0.0, 1.0):
                d = np.abs(s - k)
                t = np.maximum(0.0, 1.0 - d / 0.16)
                stripe = np.maximum(stripe, np.where(in_y & (d < 0.16), t * 0.38 * amount * (1.0 - q * 0.7), 0.0))
            alpha = np.clip(glow + stripe, 0.0, 0.62)
            inv = 1.0 - alpha
            an = a * (1.0 / 255.0)
            patch[..., 0] = np.clip(np.rint(r * inv + 255.0 * alpha * an), 0.0, a)
            patch[..., 1] = np.clip(np.rint(g * inv + 122.0 * alpha * an), 0.0, a)
            patch[..., 2] = np.clip(np.rint(b * inv + 162.0 * alpha * an), 0.0, a)
            dst[y0:y1, x0:x1] = patch.astype(np.uint8)

        if self._gentle_lid:
            le, re = self.rig.left_eye, self.rig.right_eye
            cy = (le.cy + re.cy) * 0.5 + le.h * 0.60
            x0, y0, x1, y1 = self._norm_to_px_box(
                le.cx - le.w * 0.45, cy - le.h * 0.55, re.cx + re.w * 0.45, cy + le.h * 0.55
            )
            if x1 > x0 and y1 > y0:
                patch = dst[y0:y1, x0:x1].astype(np.float32)
                a = patch[..., 3]
                r, g, b = patch[..., 0], patch[..., 1], patch[..., 2]
                valid = (a >= 200.0) & (r >= 175.0) & (~((b > r + 10.0) & (b > g + 8.0)))
                if np.any(valid):
                    su = src_u[y0:y1, x0:x1]
                    sv = src_v[y0:y1, x0:x1]
                    cx = (le.cx + re.cx) * 0.5
                    dx = (su - cx) * self.aspect
                    dy = sv - cy
                    lx = dx * eye_cos + dy * eye_sin
                    ly = -dx * eye_sin + dy * eye_cos
                    rx = max(0.025, (re.cx - le.cx) * 0.72 * self.aspect)
                    ry = max(0.008, le.h * 0.30)
                    q = (lx / rx) ** 2 + (ly / ry) ** 2
                    alpha = np.where(valid & (q < 1.0), np.clip((1.0 - q) ** 2 * 0.32 * amount, 0.0, 0.36), 0.0)
                    inv = 1.0 - alpha
                    an = a * (1.0 / 255.0)
                    patch[..., 0] = np.clip(np.rint(r * inv + 255.0 * alpha * an), 0.0, a)
                    patch[..., 1] = np.clip(np.rint(g * inv + 116.0 * alpha * an), 0.0, a)
                    patch[..., 2] = np.clip(np.rint(b * inv + 158.0 * alpha * an), 0.0, a)
                    dst[y0:y1, x0:x1] = patch.astype(np.uint8)

    def render(self, state_or_t: PoseDeformState | float) -> QPixmap:
        if isinstance(state_or_t, (int, float)):
            t = float(state_or_t)
            state = PoseDeformState(breath=math.sin(t * 1.8) * 0.65, upper_sway_deg=math.sin(t * 1.1) * 0.9)
        else:
            state = state_or_t

        gu, gv = self._eval_inverse_uv(self._grid_u, self._grid_v, state, include_wrist_paws=False)
        map_x = cv2.remap(
            (gu * self.phys_bw + self.pad_x - 0.5).astype(np.float32),
            self._up_x,
            self._up_y,
            cv2.INTER_LINEAR,
        )
        map_y = cv2.remap(
            (gv * self.phys_bh + self.pad_y - 0.5).astype(np.float32),
            self._up_x,
            self._up_y,
            cv2.INTER_LINEAR,
        )

        # Refine wrist-pivoted paws per-pixel so fingers stay razor rigid.
        self._patch_wrist_paws(map_x, map_y, state)

        warped = cv2.remap(
            self.src,
            map_x,
            map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0, 0),
        )

        # Two-layer sky-gapped right tail (e.g. groom) so hair stays sharp in front.
        if _is_sky_gapped_right_tail(self.rig.tail):
            self._composite_sky_gapped_tail(warped, state)

        use_proc_lid = (
            self.rig.left_eye is not None
            and self.rig.right_eye is not None
            and self.rig.left_eye.eff_weight > 0.5
            and self.rig.right_eye.eff_weight > 0.5
        )
        lid_l = max(state.wink_left, state.mesh_blink) if use_proc_lid else state.wink_left
        lid_r = max(state.wink_right, state.mesh_blink) if use_proc_lid else state.wink_right
        need_src_uv = (use_proc_lid and (lid_l > 1e-3 or lid_r > 1e-3)) or state.blush > 0.01
        if need_src_uv:
            src_u = (map_x + 0.5 - self.pad_x) / float(self.phys_bw)
            src_v = (map_y + 0.5 - self.pad_y) / float(self.phys_bh)
            if state.blush > 0.01:
                self._apply_blush_overlay(warped, src_u, src_v, state)
            if use_proc_lid and self.rig.left_eye is not None and lid_l > 1e-3:
                self._apply_eyelid_overlay(warped, src_u, src_v, self.rig.left_eye, lid_l, state)
            if use_proc_lid and self.rig.right_eye is not None and lid_r > 1e-3:
                self._apply_eyelid_overlay(warped, src_u, src_v, self.rig.right_eye, lid_r, state)

        return _to_pixmap(warped, self.phys_w, self.phys_h, self.dpr)


SoftPoseRig = ArticulatedPoseRig
