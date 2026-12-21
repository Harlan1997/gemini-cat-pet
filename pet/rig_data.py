"""Anatomical UV rig metadata and eye-span proportion normalization for all poses."""

from dataclasses import dataclass
import math
from typing import Mapping, Sequence


@dataclass(frozen=True, slots=True)
class RigRegion:
    x: float
    y: float
    w: float
    h: float
    px: float
    py: float
    feather: float = 0.08
    weight: float = 1.0

    @property
    def right(self) -> float:
        return min(1.0, max(0.0, self.x + self.w))

    @property
    def bottom(self) -> float:
        return min(1.0, max(0.0, self.y + self.h))

    @property
    def cx(self) -> float:
        return self.x + self.w * 0.5

    @property
    def cy(self) -> float:
        return self.y + self.h * 0.5

    @property
    def eff_weight(self) -> float:
        return min(1.0, max(0.0, self.weight))

    def contains(self, u: float, v: float, pad: float = 0.0) -> bool:
        return (
            (self.x - pad) <= u <= (self.right + pad)
            and (self.y - pad) <= v <= (self.bottom + pad)
        )


@dataclass(frozen=True, slots=True)
class PoseRigData:
    head: RigRegion | None = None
    left_eye: RigRegion | None = None
    right_eye: RigRegion | None = None
    left_ear: RigRegion | None = None
    right_ear: RigRegion | None = None
    hair: RigRegion | None = None
    left_hair_tip: RigRegion | None = None
    right_hair_tip: RigRegion | None = None
    body: RigRegion | None = None
    arm: RigRegion | None = None
    left_arm: RigRegion | None = None
    tail: RigRegion | None = None
    feet: RigRegion | None = None


PEEK_POSE_KEYS: tuple[str, ...] = ("peek", "peek_bottom", "peek_top")
CLOSED_EYE_POSES: frozenset[str] = frozenset(
    {"nap", "side_sleep", "purr", "groom", "sleepy", "stretch"}
)
SLEEP_POSES: frozenset[str] = frozenset({"nap", "side_sleep", "sleepy"})


DEFAULT_POSE_RIGS: dict[str, PoseRigData] = {
    "idle": PoseRigData(
        head=RigRegion(0.11, 0.16, 0.32, 0.39, 0.27, 0.54, 0.055, 0.25),
        left_eye=RigRegion(0.186, 0.412, 0.056, 0.072, 0.214, 0.448, 0.018),
        right_eye=RigRegion(0.277, 0.405, 0.056, 0.072, 0.305, 0.441, 0.018),
        left_ear=RigRegion(0.105, 0.125, 0.105, 0.155, 0.195, 0.255, 0.030),
        right_ear=RigRegion(0.315, 0.095, 0.100, 0.155, 0.335, 0.230, 0.030),
        hair=RigRegion(0.03, 0.09, 0.44, 0.76, 0.27, 0.18, 0.07),
        body=RigRegion(0.28, 0.50, 0.44, 0.34, 0.46, 0.72, 0.08, 0.65),
        arm=RigRegion(0.28, 0.56, 0.18, 0.30, 0.36, 0.62, 0.05, 0.0),
        tail=RigRegion(0.442, 0.010, 0.278, 0.530, 0.665, 0.515, 0.028),
        feet=RigRegion(0.605, 0.0, 0.395, 0.590, 0.885, 0.585, 0.038),
    ),
    "nap": PoseRigData(
        head=RigRegion(0.14, 0.14, 0.26, 0.49, 0.28, 0.58, 0.06, 0.30),
        left_eye=RigRegion(0.200, 0.480, 0.055, 0.055, 0.227, 0.508, 0.015, 0.0),
        right_eye=RigRegion(0.300, 0.455, 0.055, 0.055, 0.327, 0.483, 0.015, 0.0),
        left_ear=RigRegion(0.068, 0.245, 0.105, 0.165, 0.160, 0.340, 0.030, 0.70),
        right_ear=RigRegion(0.280, 0.080, 0.115, 0.160, 0.310, 0.210, 0.030, 0.70),
        hair=RigRegion(0.02, 0.06, 0.44, 0.78, 0.26, 0.20, 0.07, 0.65),
        body=RigRegion(0.34, 0.44, 0.38, 0.38, 0.52, 0.66, 0.08),
        arm=RigRegion(0.12, 0.60, 0.26, 0.28, 0.32, 0.66, 0.05, 0.0),
        tail=RigRegion(0.430, 0.010, 0.275, 0.470, 0.650, 0.460, 0.030, 0.75),
    ),
    "side_sleep": PoseRigData(
        head=RigRegion(0.14, 0.15, 0.24, 0.44, 0.30, 0.52, 0.06, 0.25),
        left_eye=RigRegion(0.228, 0.460, 0.052, 0.054, 0.254, 0.487, 0.015, 0.0),
        right_eye=RigRegion(0.312, 0.428, 0.052, 0.054, 0.338, 0.455, 0.015, 0.0),
        left_ear=RigRegion(0.085, 0.360, 0.095, 0.165, 0.165, 0.430, 0.028, 0.65),
        right_ear=RigRegion(0.200, 0.025, 0.105, 0.180, 0.260, 0.190, 0.028, 0.65),
        hair=RigRegion(0.01, 0.50, 0.38, 0.38, 0.24, 0.54, 0.06, 0.45),
        body=RigRegion(0.35, 0.26, 0.41, 0.50, 0.52, 0.56, 0.08),
        arm=RigRegion(0.21, 0.45, 0.24, 0.30, 0.40, 0.50, 0.05, 0.0),
        tail=RigRegion(0.42, 0.66, 0.26, 0.24, 0.67, 0.83, 0.028, 0.45),
    ),
    "purr": PoseRigData(
        head=RigRegion(0.31, 0.06, 0.34, 0.16, 0.49, 0.21, 0.045),
        left_eye=RigRegion(0.395, 0.150, 0.070, 0.040, 0.430, 0.170, 0.014, 0.0),
        right_eye=RigRegion(0.486, 0.156, 0.070, 0.040, 0.521, 0.176, 0.014, 0.0),
        left_ear=RigRegion(0.300, 0.040, 0.130, 0.090, 0.400, 0.110, 0.025),
        right_ear=RigRegion(0.515, 0.015, 0.130, 0.095, 0.550, 0.095, 0.025),
        hair=RigRegion(0.04, 0.02, 0.88, 0.56, 0.48, 0.10, 0.07),
        body=RigRegion(0.28, 0.22, 0.40, 0.34, 0.46, 0.40, 0.06),
        arm=RigRegion(0.506, 0.245, 0.120, 0.052, 0.602, 0.285, 0.013),
        left_arm=RigRegion(0.355, 0.203, 0.103, 0.048, 0.376, 0.245, 0.013),
        tail=RigRegion(0.66, 0.11, 0.32, 0.36, 0.69, 0.44, 0.04),
    ),
    "drag": PoseRigData(
        head=RigRegion(0.34, 0.06, 0.34, 0.22, 0.51, 0.26, 0.05),
        left_eye=RigRegion(0.435, 0.162, 0.070, 0.052, 0.470, 0.188, 0.015),
        right_eye=RigRegion(0.524, 0.172, 0.070, 0.052, 0.559, 0.198, 0.015),
        left_ear=RigRegion(0.295, 0.065, 0.130, 0.090, 0.405, 0.125, 0.025),
        right_ear=RigRegion(0.585, 0.080, 0.130, 0.090, 0.605, 0.135, 0.025),
        hair=RigRegion(0.01, 0.02, 0.98, 0.68, 0.51, 0.12, 0.07),
        left_hair_tip=RigRegion(0.0, 0.165, 0.294, 0.485, 0.153, 0.445, 0.040),
        right_hair_tip=RigRegion(0.720, 0.21, 0.280, 0.294, 0.855, 0.415, 0.030),
        body=RigRegion(0.30, 0.35, 0.42, 0.33, 0.51, 0.46, 0.06),
        arm=RigRegion(0.585, 0.285, 0.155, 0.135, 0.675, 0.385, 0.032, 0.85),
        left_arm=RigRegion(0.340, 0.285, 0.175, 0.135, 0.385, 0.385, 0.032, 0.85),
        tail=RigRegion(0.73, 0.69, 0.21, 0.14, 0.75, 0.79, 0.025, 0.70),
    ),
    "groom": PoseRigData(
        head=RigRegion(0.33, 0.07, 0.29, 0.26, 0.50, 0.31, 0.05, 0.40),
        left_eye=RigRegion(0.398, 0.244, 0.058, 0.044, 0.427, 0.266, 0.014, 0.0),
        right_eye=RigRegion(0.495, 0.221, 0.058, 0.044, 0.524, 0.243, 0.014, 0.0),
        left_ear=RigRegion(0.280, 0.100, 0.120, 0.100, 0.380, 0.170, 0.025),
        right_ear=RigRegion(0.490, 0.015, 0.115, 0.125, 0.520, 0.120, 0.025),
        hair=RigRegion(0.12, 0.04, 0.73, 0.66, 0.47, 0.12, 0.07),
        body=RigRegion(0.34, 0.34, 0.32, 0.38, 0.48, 0.54, 0.06),
        arm=RigRegion(0.24, 0.27, 0.20, 0.29, 0.32, 0.46, 0.045, 0.0),
        tail=RigRegion(0.858, 0.340, 0.142, 0.380, 0.900, 0.650, 0.025),
    ),
    "pounce": PoseRigData(
        head=RigRegion(0.37, 0.06, 0.27, 0.25, 0.52, 0.30, 0.05),
        left_eye=RigRegion(0.431, 0.212, 0.056, 0.050, 0.459, 0.237, 0.015),
        right_eye=RigRegion(0.515, 0.192, 0.056, 0.050, 0.543, 0.217, 0.015),
        left_ear=RigRegion(0.345, 0.065, 0.105, 0.110, 0.420, 0.150, 0.025),
        right_ear=RigRegion(0.525, 0.015, 0.110, 0.120, 0.550, 0.115, 0.025),
        hair=RigRegion(0.14, 0.04, 0.78, 0.68, 0.50, 0.12, 0.07),
        body=RigRegion(0.36, 0.32, 0.29, 0.34, 0.50, 0.50, 0.06),
        arm=RigRegion(0.252, 0.270, 0.120, 0.095, 0.320, 0.360, 0.015),
        tail=RigRegion(0.740, 0.165, 0.260, 0.285, 0.780, 0.425, 0.025),
    ),
    "shy": PoseRigData(
        head=RigRegion(0.35, 0.06, 0.29, 0.24, 0.50, 0.29, 0.05, 0.55),
        left_eye=RigRegion(0.431, 0.210, 0.056, 0.050, 0.459, 0.235, 0.015),
        right_eye=RigRegion(0.512, 0.190, 0.056, 0.050, 0.540, 0.215, 0.015),
        left_ear=RigRegion(0.335, 0.060, 0.110, 0.110, 0.415, 0.145, 0.025),
        right_ear=RigRegion(0.520, 0.015, 0.110, 0.115, 0.545, 0.115, 0.025),
        hair=RigRegion(0.14, 0.04, 0.75, 0.68, 0.50, 0.12, 0.07),
        body=RigRegion(0.34, 0.32, 0.32, 0.40, 0.50, 0.52, 0.06),
        arm=RigRegion(0.34, 0.27, 0.21, 0.25, 0.38, 0.48, 0.04, 0.0),
        tail=RigRegion(0.000, 0.520, 0.280, 0.220, 0.255, 0.710, 0.025),
    ),
    "sleepy": PoseRigData(
        head=RigRegion(0.38, 0.07, 0.28, 0.28, 0.50, 0.32, 0.05, 0.40),
        left_eye=RigRegion(0.430, 0.248, 0.058, 0.046, 0.459, 0.271, 0.014, 0.0),
        right_eye=RigRegion(0.533, 0.257, 0.058, 0.046, 0.562, 0.280, 0.014, 0.0),
        left_ear=RigRegion(0.455, 0.015, 0.130, 0.115, 0.510, 0.115, 0.025, 0.75),
        right_ear=RigRegion(0.635, 0.145, 0.120, 0.100, 0.655, 0.205, 0.025, 0.75),
        hair=RigRegion(0.03, 0.18, 0.41, 0.57, 0.38, 0.20, 0.06, 0.75),
        body=RigRegion(0.28, 0.33, 0.34, 0.43, 0.44, 0.54, 0.06),
        arm=RigRegion(0.31, 0.35, 0.35, 0.27, 0.38, 0.44, 0.05, 0.0),
        tail=RigRegion(0.65, 0.27, 0.18, 0.17, 0.66, 0.34, 0.035, 0.35),
    ),
    "stretch": PoseRigData(
        head=RigRegion(0.40, 0.10, 0.26, 0.24, 0.53, 0.33, 0.05),
        left_eye=RigRegion(0.448, 0.252, 0.058, 0.046, 0.477, 0.275, 0.014, 0.0),
        right_eye=RigRegion(0.539, 0.240, 0.058, 0.046, 0.568, 0.263, 0.014, 0.0),
        left_ear=RigRegion(0.370, 0.115, 0.105, 0.085, 0.450, 0.175, 0.025),
        right_ear=RigRegion(0.545, 0.045, 0.095, 0.120, 0.570, 0.145, 0.025),
        hair=RigRegion(0.22, 0.08, 0.66, 0.58, 0.54, 0.22, 0.07),
        left_hair_tip=RigRegion(0.14, 0.33, 0.19, 0.21, 0.23, 0.43, 0.045),
        right_hair_tip=RigRegion(0.65, 0.32, 0.30, 0.37, 0.85, 0.52, 0.065),
        body=RigRegion(0.38, 0.34, 0.28, 0.34, 0.52, 0.50, 0.06),
        arm=RigRegion(0.61, 0.03, 0.25, 0.31, 0.64, 0.32, 0.030, 0.70),
        left_arm=RigRegion(0.25, 0.03, 0.16, 0.30, 0.39, 0.31, 0.030, 0.70),
        tail=RigRegion(0.64, 0.66, 0.35, 0.32, 0.73, 0.69, 0.030, 1.0),
    ),
    "peek": PoseRigData(
        head=RigRegion(0.206, 0.160, 0.619, 0.433, 0.520, 0.563, 0.055, 0.45),
        left_eye=RigRegion(0.344, 0.427, 0.138, 0.082, 0.416, 0.468, 0.016),
        right_eye=RigRegion(0.558, 0.364, 0.145, 0.082, 0.627, 0.405, 0.016),
        left_ear=RigRegion(0.0, 0.170, 0.266, 0.171, 0.216, 0.266, 0.025),
        right_ear=RigRegion(0.482, 0.0, 0.266, 0.155, 0.616, 0.140, 0.024),
        hair=RigRegion(0.002, 0.022, 0.870, 0.960, 0.482, 0.160, 0.065, 0.45),
        body=RigRegion(0.405, 0.558, 0.460, 0.438, 0.665, 0.772, 0.060, 0.0),
        arm=RigRegion(0.726, 0.384, 0.274, 0.449, 0.891, 0.609, 0.040, 0.0),
    ),
    "peek_bottom": PoseRigData(
        head=RigRegion(0.232, 0.193, 0.527, 0.706, 0.497, 0.847, 0.055, 0.45),
        left_eye=RigRegion(0.303, 0.617, 0.128, 0.098, 0.368, 0.667, 0.016),
        right_eye=RigRegion(0.557, 0.602, 0.128, 0.098, 0.620, 0.654, 0.016),
        left_ear=RigRegion(0.093, 0.070, 0.239, 0.259, 0.255, 0.269, 0.025),
        right_ear=RigRegion(0.631, 0.043, 0.236, 0.205, 0.714, 0.218, 0.024),
        hair=RigRegion(0.007, 0.034, 0.983, 0.868, 0.497, 0.215, 0.065, 0.40),
        body=RigRegion(0.175, 0.765, 0.641, 0.140, 0.497, 0.854, 0.050, 0.0),
        arm=RigRegion(0.033, 0.825, 0.926, 0.175, 0.497, 0.905, 0.040, 0.0),
    ),
    "peek_top": PoseRigData(
        # Rigid pendulum charm hangs around the top-center starlight cord (0.495, 0.0).
        head=RigRegion(0.358, 0.280, 0.283, 0.136, 0.499, 0.406, 0.045, 0.0),
        left_eye=RigRegion(0.410, 0.354, 0.068, 0.036, 0.444, 0.372, 0.012),
        right_eye=RigRegion(0.514, 0.354, 0.068, 0.036, 0.548, 0.372, 0.012),
        left_ear=RigRegion(0.331, 0.267, 0.115, 0.053, 0.407, 0.306, 0.018, 0.60),
        right_ear=RigRegion(0.545, 0.262, 0.107, 0.054, 0.579, 0.305, 0.018, 0.60),
        hair=RigRegion(0.006, 0.274, 0.994, 0.371, 0.499, 0.303, 0.060, 0.0),
        body=RigRegion(0.319, 0.405, 0.344, 0.254, 0.495, 0.000, 0.050, 0.0),
        arm=RigRegion(0.176, 0.169, 0.641, 0.178, 0.499, 0.205, 0.040, 0.0),
        tail=RigRegion(0.310, 0.726, 0.545, 0.134, 0.539, 0.784, 0.025, 0.35),
    ),
}


def compute_eye_span_ratios(
    keys: Sequence[str],
    aspects: Mapping[str, float],
    base_ratios: Mapping[str, float],
    rigs: Mapping[str, PoseRigData] = DEFAULT_POSE_RIGS,
) -> dict[str, float]:
    """Compute balanced per-pose display height ratios from rig eye-to-eye spans.

    Main poses align to their median eye span; edge-peek close-ups keep a gentle
    1.30x readability bonus; cord-hanging poses (body.py <= 0.01) allow slightly
    taller headroom so the suspended silhouette stays harmonious with standing poses.
    """
    spans: dict[str, float] = {}
    main_targets: list[float] = []

    for key in keys:
        if key.startswith("idle_"):
            continue
        rig = rigs.get(key)
        if rig is None or rig.left_eye is None or rig.right_eye is None:
            continue
        aspect = aspects.get(key, 1.0)
        if not math.isfinite(aspect) or aspect <= 0.05:
            aspect = 1.0
        dx = (rig.right_eye.px - rig.left_eye.px) * aspect
        dy = rig.right_eye.py - rig.left_eye.py
        eye_norm_h = math.hypot(dx, dy)
        if eye_norm_h < 0.01:
            continue
        spans[key] = eye_norm_h
        if key not in PEEK_POSE_KEYS:
            main_targets.append(float(base_ratios.get(key, 1.0)) * eye_norm_h)

    if not main_targets:
        return {k: float(base_ratios.get(k, 1.0)) for k in keys}

    main_targets.sort()
    target_eye = main_targets[len(main_targets) // 2]

    result: dict[str, float] = {}
    for key in keys:
        if key.startswith("idle_"):
            continue
        eye_norm_h = spans.get(key)
        if eye_norm_h is None:
            result[key] = float(base_ratios.get(key, 1.0))
            continue
        rig = rigs.get(key)
        is_hanging = key == "peek_top" or (rig is not None and rig.body is not None and rig.body.py <= 0.01)
        if is_hanging:
            ratio = max(0.40, min(1.24, target_eye / eye_norm_h))
        elif key in PEEK_POSE_KEYS:
            ratio = max(0.34, min(0.72, target_eye * 1.30 / eye_norm_h))
        else:
            ratio = max(0.36, min(1.16, target_eye / eye_norm_h))
        result[key] = round(ratio, 3)

    idle_ratio = result.get("idle", float(base_ratios.get("idle", 0.58)))
    for key in keys:
        if key.startswith("idle_"):
            result[key] = idle_ratio
    return result
