"""Main transparent 2D desktop pet window with real-time Live2D-style micro-animations."""

import math
import random
import time
from typing import Any

from PIL import Image
from PySide6.QtCore import QPoint, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QCursor,
    QMouseEvent,
    QPainter,
    QPixmap,
    QWheelEvent,
)
from PySide6.QtWidgets import QApplication, QMenu, QWidget

from pet.activity_watcher import ActivityReactor, ActivitySnapshot, inspect_current_activity
from pet.bubble import SpeechBubble
from pet.config import ASSETS_DIR, save_config
from pet.dialogue import pick_line
from pet.fullscreen import is_fullscreen_on_widget_monitor
from pet.live_deformer import ArticulatedPoseRig, PoseDeformState, ProneIdleRig
from pet.particles import ParticleSystem
from pet.physics import (
    BLINK_CLOSED_SEC,
    BLINK_CLOSING_SEC,
    BLINK_OPENING_SEC,
    BOTTOM_PEEK_VISIBLE_RATIO,
    DOCK_HOVER_HIDE_DELAY_SEC,
    DOCK_HOVER_REVEAL_RATIO,
    DOCK_PEEK_RATIO,
    DOCK_SNAP_THRESHOLD_PX,
    DRAG_HOLD_C,
    DRAG_HOLD_K,
    DRAG_RELEASE_C,
    DRAG_RELEASE_K,
    DRAG_SPEED_SCALE,
    DRAG_VELOCITY_LEAD,
    EAR_FLATTEN_C,
    EAR_FLATTEN_K,
    EAR_TWITCH_C,
    EAR_TWITCH_K,
    HAIR_C,
    HAIR_K,
    HEAD_PET_ROLL_C,
    HEAD_PET_ROLL_K,
    HEAD_PRESS_C,
    HEAD_PRESS_K,
    INTERACTIVE_BLINK_COOLDOWN_SEC,
    MAX_EAR_TWITCH_DEG,
    MAX_PENDANT_DEG,
    MAX_SUB_STEP_SEC,
    MAX_TAIL_FLICK_DEG,
    MAX_TILT_DEG,
    PENDANT_C,
    PENDANT_K,
    TAIL_FLICK_C,
    TAIL_FLICK_K,
    WINK_CLOSE_SEC,
    WINK_COOLDOWN_SEC,
    WINK_HOLD_SEC,
    WINK_OPEN_SEC,
    WINK_TOTAL_SEC,
    beckon_curl_wave,
    compute_edge_dock_x,
    compute_edge_dock_y,
    compute_peek_ear_wave,
    compute_peek_gaze,
    detect_dock_edge,
    normalize_dock_edge,
    shape_pointer_deadzone,
    step_spring,
)
from pet.reminder import ReminderManager, ReminderSettingsDialog
from pet.rig_data import (
    CLOSED_EYE_POSES,
    DEFAULT_POSE_RIGS,
    PEEK_POSE_KEYS,
    SLEEP_POSES,
    compute_eye_span_ratios,
)

EXPRESSION_LABELS: dict[str, str] = {
    "idle": "趴桌晃脚 (默认活体待机) 💭",
    "nap": "趴桌瞌睡 🌙",
    "side_sleep": "侧躺安睡 🌠",
    "purr": "摸头呼噜噜 😻",
    "groom": "猫猫爪爪洗脸 🐱",
    "pounce": "盘腿玩星芒 ✦",
    "shy": "害羞鸭子坐 💕",
    "sleepy": "抱尾打盹 💤",
    "stretch": "伸懒腰打哈欠 🌟",
    "drag": "拎猫悬空 🎀",
}

IDLE_FACE_KEYS = ("idle", "idle_half", "idle_closed", "idle_happy", "idle_talk")

SECONDARY_POSE_KEYS = (
    "nap",
    "side_sleep",
    "purr",
    "groom",
    "pounce",
    "shy",
    "sleepy",
    "stretch",
    "drag",
    *PEEK_POSE_KEYS,
)

# Balanced relative visual height vs standing pose (fallback when scale_mode != "eyeSpan")
POSE_HEIGHT_RATIO: dict[str, float] = {
    "idle": 0.56,
    "nap": 0.38,
    "side_sleep": 0.44,
    "purr": 1.12,
    "groom": 0.71,
    "pounce": 0.78,
    "shy": 0.79,
    "sleepy": 0.72,
    "stretch": 0.78,
    "drag": 0.98,
    "peek": 0.56,
    "peek_bottom": 0.37,
    "peek_top": 1.24,
}


class GeminiPetWindow(QWidget):
    """Frameless transparent HD 2D desktop pet window with silky live micro-animations."""

    tray_notify_requested = Signal(str, str)  # (title, message)

    def __init__(self, config: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.config = config
        self._pet_height: int = int(config.get("pet_height", 300))
        self._scale_mode: str = "eyeSpan" if str(config.get("scale_mode", "eyeSpan")).lower() == "eyespan" else ""
        self._always_on_top: bool = bool(config.get("always_on_top", True))
        self._auto_pose: bool = bool(config.get("auto_pose", True))
        self._hide_on_fullscreen: bool = bool(config.get("hide_on_fullscreen", True))
        self._activity_aware: bool = bool(config.get("activity_aware", True))
        self._hidden_by_fullscreen: bool = False
        self._manually_hidden: bool = False

        self._apply_window_flags()
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setMouseTracking(True)

        # Raw full-HD PIL images and real-time OpenCV live deformer rigs
        self._raw_images: dict[str, Image.Image] = {}
        self._idle_rig: ProneIdleRig | None = None
        self._pose_rigs: dict[str, ArticulatedPoseRig] = {}
        self._pose_logical_sizes: dict[str, tuple[int, int]] = {}
        self._effective_ratios: dict[str, float] = dict(POSE_HEIGHT_RATIO)
        self._cached_dpr: float = 0.0
        self._load_raw_images()

        self._expression = "idle"
        self._expr_revert_at = 0.0
        self._state = "idle"  # "idle" or "sleepy"

        # Smooth crossfade state
        self._last_drawn_key: str = "idle"
        self._last_drawn_pix: QPixmap | None = None
        self._last_drawn_meta: tuple[int, int, int] = (0, 0, 0)  # (w, h, pad_b)
        self._prev_pix: QPixmap | None = None
        self._prev_meta: tuple[int, int, int] = (0, 0, 0)
        self._prev_key: str = "idle"
        self._crossfade_elapsed: float = 1.0
        self._crossfade_duration: float = 0.26

        # Live organic micro-animation states
        now = time.monotonic()
        self._t0 = now
        self._tail_phase = 0.0
        self._feet_phase = 0.0
        self._pointer_target_x = 0.0
        self._pointer_target_y = 0.0
        self._pointer_active = False
        self._pointer_last_moved_at = now - 10.0
        self._eye_look_x = 0.0
        self._eye_look_y = 0.0
        self._head_look_x = 0.0
        self._head_look_y = 0.0

        # Slower blinking (~2x calmer than v1.0.0): open -> closing -> closed -> opening -> open
        self._blink_phase = "open"
        self._blink_stage_until = 0.0
        self._next_blink_at = now + random.uniform(2.8, 5.2)
        self._double_blink_pending = False
        self._last_interactive_blink_at = now - 10.0

        # Procedural wink state (pounce head hover)
        self._wink_elapsed = -1.0
        self._wink_side = 0
        self._next_wink_side = 1
        self._wink_left = 0.0
        self._wink_right = 0.0
        self._last_wink_at = now - 10.0

        # Shy blush state (shy + drag)
        self._shy_blush = 0.0
        self._shy_blush_target = 0.0

        # Head pat cushion & roll springs
        self._head_press = 0.0
        self._head_press_vel = 0.0
        self._head_press_target = 0.0
        self._head_pet_roll_deg = 0.0
        self._head_pet_roll_vel = 0.0
        self._head_pet_roll_target = 0.0
        self._last_pet_move_at = now - 10.0

        # Head turn & arm wave replay (purr paw hover / pounce click)
        self._head_turn = 0.0
        self._head_turn_dir = 1.0
        self._head_turn_sign = 1.0
        self._head_turn_elapsed = -1.0
        self._head_turn_duration = 0.85
        self._wave_elapsed = -1.0
        self._wave_duration = 1.10
        self._arm_wave_deg = 0.0
        self._arm_lift = 0.0
        self._was_over_wave_arm = False
        self._last_wave_arm_trigger_at = now - 10.0

        # Independent ear flatten & twitch springs (degrees)
        self._ear_flatten = 0.0
        self._ear_flatten_vel = 0.0
        self._ear_l_deg = 0.0
        self._ear_r_deg = 0.0
        self._ear_l_vel = 0.0
        self._ear_r_vel = 0.0
        self._last_ear_twitch_at = now - 10.0
        self._next_ear_twitch_at = now + random.uniform(3.0, 7.0)

        # Groom hover tail flick spring
        self._tail_flick_deg = 0.0
        self._tail_flick_vel = 0.0
        self._tail_flick_sign = 1.0
        self._tail_excite = 0.0
        self._last_tail_flick_at = now - 10.0

        # Top-edge starlight cord pendulum spring
        self._pendant_deg = 0.0
        self._pendant_vel = 0.0
        self._pendant_push_sign = 1.0

        # Continuous mouse-rub petting bliss (0..1)
        self._pet_bliss = 0.0
        self._last_hover_pos: QPoint | None = None
        self._next_pet_particle_at = 0.0
        self._pet_line_cooldown_until = 0.0

        # Talking lip-sync window
        self._talk_until = 0.0

        # Calm autonomous behavior rhythm (kept aligned with upstream)
        self._next_behavior_at = now + random.uniform(45.0, 80.0)
        self._next_zzz_at = 0.0

        # Drag & analytical pendulum physics state
        self._dragging = False
        self._drag_moved = False
        self._drag_offset = QPoint()
        self._press_pos = QPoint()
        self._last_drag_x = 0
        self._drag_pending_dx = 0.0
        self._drag_drive = 0.0
        self._drag_target = 0.0
        self._tilt_angle = 0.0
        self._tilt_vel = 0.0
        self._hair_lag_deg = 0.0
        self._hair_lag_vel = 0.0
        self._drag_pivot_weight = 0.0
        self._drag_line_shown = False

        # 4-edge screen peeking dock state
        self._dock_edge: str | None = normalize_dock_edge(config.get("dock_edge"))
        self._dock_visible_ratio = self._dock_ratio_for_edge(self._dock_edge)
        self._dock_last_hover_at = now - 10.0
        self._dock_snap_immediate = self._dock_edge is not None

        # Sub-components
        self._particles = ParticleSystem()
        self._bubble = SpeechBubble()
        self._reminder_mgr = ReminderManager(self.config["reminders"], self)
        self._reminder_mgr.reminder_triggered.connect(self._on_reminder)
        self._activity_reactor = ActivityReactor()

        self._pad = 28
        self._rebuild_rigs()
        self._restore_position()

        # 60 FPS live animation loop
        self._last_tick = time.monotonic()
        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(16)
        self._anim_timer.timeout.connect(self._on_frame)
        self._anim_timer.start()

        # Lightweight 500ms fullscreen watcher
        self._fs_timer = QTimer(self)
        self._fs_timer.setInterval(500)
        self._fs_timer.timeout.connect(self._check_fullscreen)
        self._fs_timer.start()

        # Lightweight 5s foreground-app / music / battery watcher
        self._activity_timer = QTimer(self)
        self._activity_timer.setInterval(5000)
        self._activity_timer.timeout.connect(self._poll_activity)
        self._activity_timer.start()

        QTimer.singleShot(550, lambda: self.say(pick_line("greeting"), duration_ms=5000))

    def _apply_window_flags(self) -> None:
        flags = Qt.WindowType.FramelessWindowHint | Qt.WindowType.Tool
        if self._always_on_top:
            flags |= Qt.WindowType.WindowStaysOnTopHint
        self.setWindowFlags(flags)

    def _load_raw_images(self) -> None:
        self._raw_images.clear()
        for key in (*IDLE_FACE_KEYS, *SECONDARY_POSE_KEYS):
            path = ASSETS_DIR / f"{key}.png"
            if path.exists():
                with Image.open(path) as im:
                    self._raw_images[key] = im.convert("RGBA")

    def _current_dpr(self) -> float:
        screen = self.screen() or QApplication.primaryScreen()
        return max(1.0, float(screen.devicePixelRatio())) if screen else 1.0

    def _resolve_peek_pose_for_edge(self, edge: str | None) -> str | None:
        if edge in ("left", "right") and "peek" in self._pose_rigs:
            return "peek"
        if edge == "bottom" and "peek_bottom" in self._pose_rigs:
            return "peek_bottom"
        if edge == "top" and "peek_top" in self._pose_rigs:
            return "peek_top"
        return None

    def _dock_ratio_for_edge(self, edge: str | None) -> float:
        peek = self._resolve_peek_pose_for_edge(edge)
        if peek == "peek_bottom":
            return BOTTOM_PEEK_VISIBLE_RATIO
        if peek is not None:
            return 1.0
        return DOCK_PEEK_RATIO

    def _compute_ratios(self) -> dict[str, float]:
        keys = [k for k in self._raw_images if not k.startswith("idle_")]
        if self._scale_mode == "eyeSpan":
            aspects = {k: self._raw_images[k].width / max(1.0, self._raw_images[k].height) for k in keys}
            computed = compute_eye_span_ratios(list(self._raw_images.keys()), aspects, POSE_HEIGHT_RATIO)
            return computed
        return dict(POSE_HEIGHT_RATIO)

    def _rebuild_rigs(self) -> None:
        dpr = self._current_dpr()
        self._cached_dpr = dpr
        self._pose_rigs.clear()
        self._pose_logical_sizes.clear()
        self._prev_pix = None
        self._last_drawn_pix = None
        self._effective_ratios = self._compute_ratios()

        max_w = int(self._pet_height * 0.85)
        max_h = int(self._pet_height * 1.15)

        idle_faces = {k: self._raw_images[k] for k in IDLE_FACE_KEYS if k in self._raw_images}
        if "idle" in idle_faces:
            base_im = idle_faces["idle"]
            lh = max(40, int(round(self._pet_height * self._effective_ratios.get("idle", 0.56))))
            lw = max(40, int(round(lh * (base_im.width / base_im.height))))
            self._idle_rig = ProneIdleRig(idle_faces, lw, lh, dpr)
            self._pose_logical_sizes["idle"] = (lw, lh)
            max_w = max(max_w, self._idle_rig.logical_w)
            max_h = max(max_h, self._idle_rig.logical_h)

        for key in SECONDARY_POSE_KEYS:
            im = self._raw_images.get(key)
            if im is None:
                continue
            ratio = self._effective_ratios.get(key, POSE_HEIGHT_RATIO.get(key, 1.0))
            lh = max(40, int(round(self._pet_height * ratio)))
            lw = max(40, int(round(lh * (im.width / im.height))))
            rig = ArticulatedPoseRig(im, lw, lh, dpr, pose_kind=key, rig=DEFAULT_POSE_RIGS.get(key))
            self._pose_rigs[key] = rig
            self._pose_logical_sizes[key] = (lw, lh)
            max_w = max(max_w, rig.logical_w)
            max_h = max(max_h, rig.logical_h)

        self.setFixedSize(max_w + self._pad * 2, max_h + self._pad * 2)
        if self._dock_edge is not None:
            self._dock_snap_immediate = True

    def _sprite_rect_in_win(self, key: str | None = None) -> tuple[float, float, float, float]:
        k = key or self._active_pose_key()
        sw, sh = self._pose_logical_sizes.get(k, self._pose_logical_sizes.get("idle", (240, 174)))
        left = (self.width() - sw) * 0.5
        top = float(self.height() - self._pad - sh)
        return left, top, float(sw), float(sh)

    def _snap_to_edge_if_near(self) -> None:
        screen = QApplication.screenAt(self.frameGeometry().center()) or QApplication.primaryScreen()
        avail = screen.availableGeometry() if screen else QRect(0, 0, 1920, 1080)
        sl, st, sw, sh = self._sprite_rect_in_win()
        edge = detect_dock_edge(
            self.x(),
            self.y(),
            sl,
            st,
            sw,
            sh,
            avail.left(),
            avail.top(),
            avail.right() + 1,
            avail.bottom() + 1,
            DOCK_SNAP_THRESHOLD_PX,
        )
        self._dock_edge = edge
        self._dock_visible_ratio = self._dock_ratio_for_edge(edge)
        self._dock_last_hover_at = time.monotonic() - 10.0
        self._dock_snap_immediate = edge is not None

        if edge is not None:
            peek_key = self._resolve_peek_pose_for_edge(edge) or self._active_pose_key()
            psl, pst, psw, psh = self._sprite_rect_in_win(peek_key)
            if edge in ("left", "right"):
                x = compute_edge_dock_x(edge, self._dock_visible_ratio, avail.left(), avail.right() + 1, psl, psw)
                y = max(avail.top(), min(self.y(), avail.bottom() - self.height() + self._pad))
            else:
                x = max(avail.left(), min(self.x(), avail.right() + 1 - self.width()))
                y = compute_edge_dock_y(edge, self._dock_visible_ratio, avail.top(), avail.bottom() + 1, pst, psh)
            self.move(x, y)
            if edge == "top":
                self._pendant_vel += 36.0
        else:
            x = max(avail.left(), min(self.x(), avail.right() + 1 - self.width()))
            y = max(avail.top(), min(self.y(), avail.bottom() + 1 - self.height() + self._pad))
            self.move(x, y)

    def _restore_position(self) -> None:
        screen = QApplication.primaryScreen()
        avail = screen.availableGeometry() if screen else QRect(0, 0, 1920, 1080)
        px = self.config.get("pos_x")
        py = self.config.get("pos_y")
        if self._dock_edge in ("left", "right", "top", "bottom"):
            peek_key = self._resolve_peek_pose_for_edge(self._dock_edge) or "idle"
            psl, pst, psw, psh = self._sprite_rect_in_win(peek_key)
            self._dock_visible_ratio = self._dock_ratio_for_edge(self._dock_edge)
            if self._dock_edge in ("left", "right"):
                x = compute_edge_dock_x(
                    self._dock_edge, self._dock_visible_ratio, avail.left(), avail.right() + 1, psl, psw
                )
                base_y = py if isinstance(py, int) else avail.bottom() - self.height() + self._pad - 4
                y = max(avail.top(), min(base_y, avail.bottom() - self.height() + self._pad))
            else:
                base_x = px if isinstance(px, int) else avail.right() - self.width() - 32
                x = max(avail.left(), min(base_x, avail.right() + 1 - self.width()))
                y = compute_edge_dock_y(
                    self._dock_edge, self._dock_visible_ratio, avail.top(), avail.bottom() + 1, pst, psh
                )
            self.move(x, y)
            self._dock_snap_immediate = False
        elif isinstance(px, int) and isinstance(py, int):
            x = max(avail.left(), min(px, avail.right() + 1 - self.width()))
            y = max(avail.top(), min(py, avail.bottom() + 1 - self.height() + self._pad))
            self.move(x, y)
        else:
            x = avail.right() - self.width() - 32
            y = avail.bottom() - self.height() + self._pad - 4
            self.move(x, y)

    def _save_position(self) -> None:
        self.config["pos_x"] = self.x()
        self.config["pos_y"] = self.y()
        self.config["dock_edge"] = self._dock_edge
        save_config(self.config)

    def _active_pose_key(self) -> str:
        if self._dragging and self._drag_moved and "drag" in self._pose_rigs:
            return "drag"
        if not self._dragging and self._dock_edge is not None:
            peek = self._resolve_peek_pose_for_edge(self._dock_edge)
            if peek is not None:
                return peek
        if self._expression == "idle" or self._expression in self._pose_rigs:
            return self._expression
        return "idle"

    def set_expression(self, expr: str, duration_sec: float = 0.0) -> None:
        target = expr if (expr == "idle" or expr in self._pose_rigs) else "idle"
        self._expression = target
        self._expr_revert_at = time.monotonic() + duration_sec if duration_sec > 0 else 0.0
        self.update()

    def say(self, text: str, duration_ms: int = 4500, title: str | None = None) -> None:
        if not self.isVisible():
            return
        self._talk_until = time.monotonic() + min(2.2, 0.65 + len(text) * 0.05)
        anchor = self._bubble_anchor_rect()
        self._bubble.show_message(
            text,
            anchor,
            duration_ms=duration_ms,
            title=title,
            always_on_top=self._always_on_top,
        )

    def _bubble_anchor_rect(self) -> QRect:
        key = self._active_pose_key()
        left_x, top_y, sw, sh = self._sprite_rect_in_win(key)
        sx, sy, iw, ih = int(round(self.x() + left_x)), int(round(self.y() + top_y)), int(round(sw)), int(round(sh))
        if self._dock_edge == "left" and key not in PEEK_POSE_KEYS:
            peek_w = int(round(sw * self._dock_visible_ratio))
            return QRect(sx + iw - peek_w, sy, peek_w, ih)
        if self._dock_edge == "right" and key not in PEEK_POSE_KEYS:
            peek_w = int(round(sw * self._dock_visible_ratio))
            return QRect(sx, sy, peek_w, ih)
        return QRect(sx, sy, iw, ih)

    def _on_reminder(self, title: str, message: str, expr: str) -> None:
        if self._hidden_by_fullscreen:
            self.tray_notify_requested.emit(title, message)
            return
        if not self.isVisible():
            self._manually_hidden = False
            self.show()
        self._state = "sleepy" if expr == "sleepy" else "idle"
        if self._dock_edge is None:
            self.set_expression(expr, duration_sec=11.0)
        self._particles.spawn_stars(self.width() / 2, self.height() * 0.42, count=12, spread=70)
        self.say(message, duration_ms=12_000, title=title)
        self.tray_notify_requested.emit(title, message)

    def _check_fullscreen(self) -> None:
        if not self._hide_on_fullscreen:
            if self._hidden_by_fullscreen:
                self._restore_from_fullscreen()
            return
        if self._manually_hidden or self._dragging:
            return

        fs_active = is_fullscreen_on_widget_monitor(int(self.winId()))
        if fs_active and not self._hidden_by_fullscreen:
            self._hidden_by_fullscreen = True
            self._bubble.hide()
            self.hide()
            self._anim_timer.stop()
        elif not fs_active and self._hidden_by_fullscreen:
            self._restore_from_fullscreen()

    def _restore_from_fullscreen(self) -> None:
        self._hidden_by_fullscreen = False
        self._last_tick = time.monotonic()
        if not self._anim_timer.isActive():
            self._anim_timer.start()
        if not self._manually_hidden:
            self.show()

    def _poll_activity(self) -> None:
        if (
            not self._activity_aware
            or not self.isVisible()
            or self._hidden_by_fullscreen
            or self._dragging
            or self._bubble.isVisible()
        ):
            return
        snap = self._activity_reactor.poll()
        if snap is not None:
            self._react_to_activity(snap)

    def _react_to_activity(self, snap: ActivitySnapshot) -> None:
        cat = snap.category or "activity_unknown"
        self._add_ear_twitch(-70.0, 85.0)
        self._particles.spawn_stars(self.width() * 0.42, self.height() * 0.45, count=4, spread=32)
        if cat == "low_battery":
            self.say(pick_line("low_battery"), duration_ms=6500, title=f"低电量警告 ({snap.app_name})")
        else:
            self.say(pick_line(cat), duration_ms=4800)

    def inspect_activity_now(self) -> None:
        QTimer.singleShot(120, lambda: self._react_to_activity(inspect_current_activity()))

    def _add_ear_twitch(self, left_vel: float, right_vel: float) -> None:
        l_room = max(0.0, 1.0 - abs(self._ear_l_vel) / 170.0)
        r_room = max(0.0, 1.0 - abs(self._ear_r_vel) / 170.0)
        self._ear_l_vel += left_vel * l_room
        self._ear_r_vel += right_vel * r_room

    def _push_pendant(self, speed_deg_per_sec: float) -> None:
        self._pendant_push_sign = -self._pendant_push_sign
        headroom = max(0.0, 1.0 - abs(self._pendant_vel) / 65.0)
        self._pendant_vel += self._pendant_push_sign * speed_deg_per_sec * headroom

    def _trigger_wave_hand(self, duration_sec: float = 1.10) -> None:
        self._wave_duration = max(0.3, min(3.0, duration_sec))
        self._wave_elapsed = 0.0

    def _trigger_head_turn(self, direction: float = 0.0, duration_sec: float = 0.85) -> None:
        if abs(direction) < 1e-6:
            self._head_turn_sign = -self._head_turn_sign
            direction = self._head_turn_sign
        else:
            direction = 1.0 if direction > 0 else -1.0
        self._head_turn_dir = direction
        self._head_turn_duration = max(0.25, min(2.5, duration_sec))
        self._head_turn_elapsed = 0.0
        self._add_ear_twitch(-65.0 * (1.0 - 0.15 * direction), 65.0 * (1.0 + 0.15 * direction))

    def _update_blink(self, now: float) -> None:
        key = self._active_pose_key()
        if key in PEEK_POSE_KEYS or key == "shy":
            if self._blink_phase != "open":
                self._blink_phase = "open"
            return
        if self._blink_phase == "open":
            if now >= self._next_blink_at:
                self._blink_phase = "closing"
                self._blink_stage_until = now + BLINK_CLOSING_SEC
                self._double_blink_pending = random.random() < 0.20
        elif now >= self._blink_stage_until:
            if self._blink_phase == "closing":
                self._blink_phase = "closed"
                self._blink_stage_until = now + BLINK_CLOSED_SEC
            elif self._blink_phase == "closed":
                self._blink_phase = "opening"
                self._blink_stage_until = now + BLINK_OPENING_SEC
            else:
                self._blink_phase = "open"
                if self._double_blink_pending:
                    self._double_blink_pending = False
                    self._next_blink_at = now + 0.22
                else:
                    self._next_blink_at = now + random.uniform(3.4, 6.4)

    def _compute_mesh_blink(self, now: float, key: str) -> float:
        if self._blink_phase == "open" or key in CLOSED_EYE_POSES or key == "idle" or key in PEEK_POSE_KEYS:
            return 0.0
        if self._blink_phase == "closed":
            return 1.0
        remaining = max(0.0, self._blink_stage_until - now)
        if self._blink_phase == "closing":
            return max(0.0, min(1.0, 1.0 - remaining / BLINK_CLOSING_SEC))
        return max(0.0, min(1.0, remaining / BLINK_OPENING_SEC))

    def _update_cursor_target(self, now: float) -> None:
        key = self._active_pose_key()
        if self._dragging or key in SLEEP_POSES:
            self._pointer_active = False
            return
        sl, st, sw, sh = self._sprite_rect_in_win(key)
        rig = DEFAULT_POSE_RIGS.get(key)
        if rig is not None and rig.left_eye is not None and rig.right_eye is not None:
            head_u = (rig.left_eye.cx + rig.right_eye.cx) * 0.5
            head_v = (rig.left_eye.cy + rig.right_eye.cy) * 0.5
        elif rig is not None and rig.head is not None:
            head_u, head_v = rig.head.cx, rig.head.cy
        else:
            head_u, head_v = 0.27, 0.44
        if self._dock_edge == "left":
            head_u = 1.0 - head_u
        head_gx = self.x() + sl + sw * head_u
        head_gy = self.y() + st + sh * head_v
        cur = QCursor.pos()
        dx = cur.x() - head_gx
        dy = cur.y() - head_gy
        rx = max(140.0, sh * 0.78)
        ry = max(120.0, sh * 0.68)
        if math.hypot(dx, dy) < rx * 2.8:
            nx, ny = shape_pointer_deadzone(dx / rx, dy / ry)
            if self._dock_edge == "left":
                nx = -nx
            if not self._pointer_active or abs(nx - self._pointer_target_x) + abs(ny - self._pointer_target_y) > 0.004:
                self._pointer_target_x = nx
                self._pointer_target_y = ny
                self._pointer_last_moved_at = now
            self._pointer_active = True
        else:
            self._pointer_active = False

    def _update_dock_slide(self, now: float, dt: float) -> None:
        if self._dock_edge is None or self._dragging:
            return
        peek_pose = self._resolve_peek_pose_for_edge(self._dock_edge)
        screen = QApplication.screenAt(self.frameGeometry().center()) or QApplication.primaryScreen()
        avail = screen.availableGeometry() if screen else QRect(0, 0, 1920, 1080)
        key = self._active_pose_key()
        sl, st, sw, sh = self._sprite_rect_in_win(key)

        if peek_pose is not None:
            target = self._dock_ratio_for_edge(self._dock_edge)
        else:
            cur = QCursor.pos()
            vis_rect = QRect(
                max(avail.left(), int(self.x() + sl)),
                max(avail.top(), int(self.y() + st)),
                int(sw),
                int(sh),
            ).intersected(avail)
            hovering = vis_rect.contains(cur)
            if hovering:
                self._dock_last_hover_at = now
            target = (
                DOCK_HOVER_REVEAL_RATIO
                if hovering or (now - self._dock_last_hover_at <= DOCK_HOVER_HIDE_DELAY_SEC)
                else DOCK_PEEK_RATIO
            )

        if self._dock_snap_immediate or abs(target - self._dock_visible_ratio) < 0.002:
            self._dock_visible_ratio = target
        else:
            alpha = 1.0 - math.exp(-dt * 12.0)
            self._dock_visible_ratio += (target - self._dock_visible_ratio) * alpha

        if self._dock_edge in ("left", "right"):
            nx = compute_edge_dock_x(
                self._dock_edge, self._dock_visible_ratio, avail.left(), avail.right() + 1, sl, sw
            )
            ny = max(avail.top(), min(self.y(), avail.bottom() - self.height() + self._pad))
        else:
            nx = max(avail.left(), min(self.x(), avail.right() + 1 - self.width()))
            ny = compute_edge_dock_y(
                self._dock_edge, self._dock_visible_ratio, avail.top(), avail.bottom() + 1, st, sh
            )
        if nx != self.x() or ny != self.y():
            self.move(nx, ny)
        self._dock_snap_immediate = False

    def _step_physics(self, sub_dt: float, now: float, key: str) -> None:
        pointer_alive = (
            self._pointer_active
            and key not in SLEEP_POSES
            and (now - self._pointer_last_moved_at <= 2.5)
        )
        tx = self._pointer_target_x if pointer_alive else 0.0
        ty = self._pointer_target_y if pointer_alive else 0.0
        ea = 1.0 - math.exp(-sub_dt * 14.0)
        ha = 1.0 - math.exp(-sub_dt * 4.0)
        self._eye_look_x += (tx - self._eye_look_x) * ea
        self._eye_look_y += (ty - self._eye_look_y) * ea
        self._head_look_x += (tx - self._head_look_x) * ha
        self._head_look_y += (ty - self._head_look_y) * ha

        if now - self._last_pet_move_at > 0.15:
            self._head_press_target *= math.exp(-sub_dt * 10.5)
            if self._head_press_target < 0.01:
                self._head_press_target = 0.0
        self._head_press, self._head_press_vel = step_spring(
            self._head_press, self._head_press_vel, self._head_press_target, HEAD_PRESS_K, HEAD_PRESS_C, sub_dt
        )
        self._head_press = max(-0.16, min(1.05, self._head_press))
        if self._head_press_target == 0.0 and abs(self._head_press) < 0.003 and abs(self._head_press_vel) < 0.02:
            self._head_press = self._head_press_vel = 0.0

        self._head_pet_roll_target *= math.exp(-sub_dt * 9.0)
        if abs(self._head_pet_roll_target) < 0.04:
            self._head_pet_roll_target = 0.0
        self._head_pet_roll_deg, self._head_pet_roll_vel = step_spring(
            self._head_pet_roll_deg,
            self._head_pet_roll_vel,
            self._head_pet_roll_target,
            HEAD_PET_ROLL_K,
            HEAD_PET_ROLL_C,
            sub_dt,
        )
        self._head_pet_roll_deg = max(-7.5, min(7.5, self._head_pet_roll_deg))
        if self._head_pet_roll_target == 0.0 and abs(self._head_pet_roll_deg) < 0.03 and abs(self._head_pet_roll_vel) < 0.15:
            self._head_pet_roll_deg = self._head_pet_roll_vel = 0.0

        self._ear_flatten, self._ear_flatten_vel = step_spring(
            self._ear_flatten, self._ear_flatten_vel, self._head_press * 0.92, EAR_FLATTEN_K, EAR_FLATTEN_C, sub_dt
        )
        self._ear_flatten = max(-0.14, min(1.08, self._ear_flatten))

        self._ear_l_deg, self._ear_l_vel = step_spring(self._ear_l_deg, self._ear_l_vel, 0.0, EAR_TWITCH_K, EAR_TWITCH_C, sub_dt)
        self._ear_r_deg, self._ear_r_vel = step_spring(self._ear_r_deg, self._ear_r_vel, 0.0, EAR_TWITCH_K, EAR_TWITCH_C, sub_dt)
        self._ear_l_deg = max(-MAX_EAR_TWITCH_DEG, min(MAX_EAR_TWITCH_DEG, self._ear_l_deg))
        self._ear_r_deg = max(-MAX_EAR_TWITCH_DEG, min(MAX_EAR_TWITCH_DEG, self._ear_r_deg))
        if abs(self._ear_l_deg) < 0.04 and abs(self._ear_l_vel) < 0.25:
            self._ear_l_deg = self._ear_l_vel = 0.0
        if abs(self._ear_r_deg) < 0.04 and abs(self._ear_r_vel) < 0.25:
            self._ear_r_deg = self._ear_r_vel = 0.0

        self._tail_flick_deg, self._tail_flick_vel = step_spring(
            self._tail_flick_deg, self._tail_flick_vel, 0.0, TAIL_FLICK_K, TAIL_FLICK_C, sub_dt
        )
        self._tail_flick_deg = max(-MAX_TAIL_FLICK_DEG, min(MAX_TAIL_FLICK_DEG, self._tail_flick_deg))
        if abs(self._tail_flick_deg) < 0.05 and abs(self._tail_flick_vel) < 0.3:
            self._tail_flick_deg = self._tail_flick_vel = 0.0

        self._pendant_deg, self._pendant_vel = step_spring(
            self._pendant_deg, self._pendant_vel, 0.0, PENDANT_K, PENDANT_C, sub_dt
        )
        self._pendant_deg = max(-MAX_PENDANT_DEG, min(MAX_PENDANT_DEG, self._pendant_deg))
        if abs(self._pendant_deg) < 0.05 and abs(self._pendant_vel) < 0.3:
            self._pendant_deg = self._pendant_vel = 0.0

        if key not in ("shy", "drag"):
            self._shy_blush_target = 0.0
        elif now - self._last_pet_move_at > 0.55:
            self._shy_blush_target *= math.exp(-sub_dt * 2.2)
            if self._shy_blush_target < 0.01:
                self._shy_blush_target = 0.0
        self._shy_blush += (self._shy_blush_target - self._shy_blush) * (1.0 - math.exp(-sub_dt * 8.0))
        if self._shy_blush_target == 0.0 and self._shy_blush < 0.01:
            self._shy_blush = 0.0

        wink_allowed = key not in CLOSED_EYE_POSES and key not in ("idle", "shy", "drag") and key not in PEEK_POSE_KEYS
        if not wink_allowed:
            self._wink_elapsed = -1.0
            self._wink_side = 0
            self._wink_left = self._wink_right = 0.0
        elif self._wink_elapsed >= 0.0:
            self._wink_elapsed += sub_dt
            if self._wink_elapsed < WINK_CLOSE_SEC:
                amt = self._wink_elapsed / WINK_CLOSE_SEC
            elif self._wink_elapsed < WINK_CLOSE_SEC + WINK_HOLD_SEC:
                amt = 1.0
            elif self._wink_elapsed < WINK_TOTAL_SEC:
                amt = 1.0 - (self._wink_elapsed - WINK_CLOSE_SEC - WINK_HOLD_SEC) / WINK_OPEN_SEC
            else:
                amt = 0.0
                self._wink_elapsed = -1.0
                self._wink_side = 0
            self._wink_left = amt if self._wink_side < 0 else 0.0
            self._wink_right = amt if self._wink_side > 0 else 0.0

        if self._dragging:
            change = (self._drag_target - self._drag_drive) * (1.0 - math.exp(-sub_dt / 0.012))
            self._tilt_vel += change * DRAG_VELOCITY_LEAD
            self._drag_drive += change
            if self._drag_target == 0.0 and abs(self._drag_drive) < 0.001:
                self._drag_drive = 0.0
        k = DRAG_HOLD_K if self._dragging else DRAG_RELEASE_K
        c = DRAG_HOLD_C if self._dragging else DRAG_RELEASE_C
        self._tilt_angle, self._tilt_vel = step_spring(self._tilt_angle, self._tilt_vel, self._drag_drive, k, c, sub_dt)
        if abs(self._tilt_angle) > MAX_TILT_DEG:
            self._tilt_angle = math.copysign(MAX_TILT_DEG, self._tilt_angle)
            if self._tilt_angle * self._tilt_vel > 0:
                self._tilt_vel = 0.0
        if self._drag_drive == 0.0 and abs(self._tilt_angle) < 0.02 and abs(self._tilt_vel) < 0.18:
            self._tilt_angle = self._tilt_vel = 0.0

        self._hair_lag_deg, self._hair_lag_vel = step_spring(
            self._hair_lag_deg, self._hair_lag_vel, self._tilt_angle, HAIR_K, HAIR_C, sub_dt
        )
        if self._tilt_angle == 0.0 and abs(self._hair_lag_deg) < 0.03 and abs(self._hair_lag_vel) < 0.15:
            self._hair_lag_deg = self._hair_lag_vel = 0.0
            if not self._dragging:
                self._drag_pivot_weight = 0.0

        if self._wave_elapsed >= 0.0:
            self._wave_elapsed += sub_dt
            if self._wave_elapsed >= self._wave_duration:
                self._wave_elapsed = -1.0
                self._arm_lift = self._arm_wave_deg = 0.0
            else:
                u = self._wave_elapsed / self._wave_duration
                env = math.sin(math.pi * u)
                self._arm_lift = env
                self._arm_wave_deg = env * math.sin(u * math.pi * 4.0) * 12.0

        if self._head_turn_elapsed >= 0.0:
            self._head_turn_elapsed += sub_dt
            if self._head_turn_elapsed >= self._head_turn_duration:
                self._head_turn_elapsed = -1.0
                self._head_turn = 0.0
            else:
                u = self._head_turn_elapsed / self._head_turn_duration
                self._head_turn = self._head_turn_dir * math.sin(math.pi * u) * (1.0 - 0.25 * u)

    def _on_frame(self) -> None:
        now = time.monotonic()
        dt = min(0.05, max(0.001, now - self._last_tick))
        self._last_tick = now

        if abs(self._current_dpr() - self._cached_dpr) > 0.05:
            self._rebuild_rigs()

        if self._expr_revert_at > 0 and now >= self._expr_revert_at:
            self._expr_revert_at = 0.0
            self._state = "idle"
            self._expression = "idle"

        if (
            self._auto_pose
            and not self._dragging
            and self._dock_edge is None
            and self._pet_bliss < 0.1
            and now >= self._next_behavior_at
        ):
            self._choose_next_behavior(now)

        if self._dragging and not (QApplication.mouseButtons() & Qt.MouseButton.LeftButton):
            self._cancel_drag()

        key = self._active_pose_key()
        self._update_cursor_target(now)

        if self._dragging:
            self._drag_target = MAX_TILT_DEG * math.tanh(self._drag_pending_dx / (dt * DRAG_SPEED_SCALE))
            self._drag_pending_dx = 0.0

        sub_steps = max(1, int(math.ceil(dt / MAX_SUB_STEP_SEC)))
        sub_dt = dt / sub_steps
        for _ in range(sub_steps):
            self._step_physics(sub_dt, now, key)

        excitement = 1.0 + 0.55 * self._pet_bliss + 0.90 * self._tail_excite
        self._tail_phase += dt * 1.55 * excitement
        self._feet_phase += dt * 1.85 * (1.0 + 0.35 * self._pet_bliss)
        self._pet_bliss = max(0.0, self._pet_bliss - dt * 0.42)
        self._tail_excite = max(0.0, self._tail_excite - dt * 0.55)

        self._update_blink(now)

        if now >= self._next_ear_twitch_at:
            self._next_ear_twitch_at = now + random.uniform(2.5, 5.5)
            choice = random.choice(["left", "right", "both"])
            if choice == "left":
                self._add_ear_twitch(-95.0, 0.0)
            elif choice == "right":
                self._add_ear_twitch(0.0, 95.0)
            else:
                self._add_ear_twitch(-85.0, 95.0)

        if self._crossfade_elapsed < self._crossfade_duration:
            self._crossfade_elapsed = min(self._crossfade_duration, self._crossfade_elapsed + dt)

        if (
            self._state == "sleepy" or self._expression in SLEEP_POSES
        ) and self._dock_edge is None and now >= self._next_zzz_at:
            self._next_zzz_at = now + 1.15
            if self._expression in ("nap", "side_sleep"):
                self._particles.spawn_zzz(self.width() * 0.34, self.height() * 0.56)
            else:
                self._particles.spawn_zzz(self.width() * 0.56, self.height() * 0.42)

        self._update_dock_slide(now, dt)
        self._particles.update(dt)
        self.update()

    def _choose_next_behavior(self, now: float) -> None:
        roll = random.random()
        if roll < 0.18:
            self._state = "sleepy"
            self.set_expression("nap", duration_sec=14.0)
            if random.random() < 0.45:
                self.say(pick_line("nap"), duration_ms=4200)
        elif roll < 0.36:
            self._state = "sleepy"
            self.set_expression("side_sleep", duration_sec=15.0)
            if random.random() < 0.45:
                self.say(pick_line("side_sleep"), duration_ms=4200)
        elif roll < 0.52:
            self._state = "idle"
            self.set_expression("groom", duration_sec=7.0)
            if random.random() < 0.45:
                self.say(pick_line("groom"), duration_ms=4000)
        elif roll < 0.66:
            self._state = "sleepy"
            self.set_expression("sleepy", duration_sec=12.0)
            if random.random() < 0.45:
                self.say(pick_line("sleepy"), duration_ms=4200)
        elif roll < 0.78:
            self._state = "idle"
            self.set_expression("stretch", duration_sec=5.2)
            self._particles.spawn_stars(self.width() / 2, self.height() * 0.30, count=5, spread=45)
            if random.random() < 0.5:
                self.say(pick_line("stretch"), duration_ms=4000)
        elif roll < 0.90:
            self._state = "idle"
            self.set_expression("pounce", duration_sec=6.0)
            self._trigger_wave_hand()
            self._particles.spawn_stars(self.width() * 0.38, self.height() * 0.44, count=5, spread=34)
            if random.random() < 0.45:
                self.say(pick_line("pounce"), duration_ms=4000)
        else:
            self._state = "idle"
            self.set_expression("idle")
            self.say(pick_line(random.choice(["idle", "thinking"])), duration_ms=4200)
        self._next_behavior_at = now + random.uniform(50.0, 90.0)

    def _sync_bubble_position(self) -> None:
        self._bubble.reposition(self._bubble_anchor_rect())

    def _build_deform_state(self, key: str, now: float) -> PoseDeformState:
        t = now - self._t0
        sleeping = key in SLEEP_POSES
        closed_eye = key in CLOSED_EYE_POSES
        tail_wave = math.sin(self._tail_phase) * 0.82 + math.sin(self._tail_phase * 0.43 + 1.1) * 0.18
        head_lx = 0.0 if sleeping else self._head_look_x
        head_ly = 0.0 if sleeping else self._head_look_y
        eye_lx = 0.0 if closed_eye else self._eye_look_x
        eye_ly = 0.0 if closed_eye else self._eye_look_y

        breath = idle_sway = tail_sway = upper_sway = feet_sway = 0.0
        if key == "drag":
            lag_whip = max(-14.0, min(14.0, (self._hair_lag_deg - self._tilt_angle) * 0.85))
            breath = math.sin(t * 2.2) * 0.65
            tail_sway = tail_wave * 6.0 + lag_whip
        elif key in ("nap", "side_sleep"):
            slow_tail = math.sin(self._tail_phase * 0.45) * 0.8 + math.sin(self._tail_phase * 0.21 + 1.0) * 0.2
            breath = math.sin(t * 1.25) * 1.05
            idle_sway = math.sin(t * 0.70 + 0.3) * 0.30
            tail_sway = slow_tail * 3.0
        elif key == "sleepy":
            breath = math.sin(t * 1.30) * 1.0
            idle_sway = math.sin(t * 0.75 + 0.2) * 0.45
            tail_sway = math.sin(self._tail_phase * 0.50) * 3.5
            upper_sway = math.sin(t * 0.70 + 0.4) * 0.55
        elif key == "purr":
            breath = math.sin(t * 1.65) * 0.52
            idle_sway = math.sin(t * 1.35 + 0.5) * 0.90
            tail_sway = tail_wave * 6.5
            upper_sway = math.sin(t * 1.25 + 0.2) * 2.0
        elif key == "groom":
            breath = math.sin(t * 1.70) * 0.55
            idle_sway = math.sin(t * 1.40 + 0.3) * 0.80
            tail_sway = max(-16.5, min(16.5, tail_wave * (5.5 + 3.0 * self._tail_excite) + self._tail_flick_deg + head_lx * 2.8 * (0.4 + 0.6 * self._tail_excite)))
            upper_sway = math.sin(t * 1.25 + 0.5) * 1.2
        elif key == "pounce":
            breath = math.sin(t * 1.75) * 0.55
            idle_sway = math.sin(t * 1.20 + 0.4) * 1.0
            tail_sway = tail_wave * 7.0
            upper_sway = math.sin(t * 1.15 + 0.3) * 1.4
        elif key == "shy":
            breath = math.sin(t * 1.55) * 0.55
            idle_sway = math.sin(t * 0.95 + 0.4) * 0.75
            tail_sway = tail_wave * 5.0
            upper_sway = math.sin(t * 0.90 + 0.4) * 1.0
        elif key == "stretch":
            breath = 0.25 + 0.55 * math.sin(t * 1.45)
            idle_sway = math.sin(t * 0.95 + 0.3) * 0.65
            tail_sway = tail_wave * 6.0
            upper_sway = math.sin(t * 0.95 + 0.2) * 1.2
        else:
            breath = math.sin(t * 1.75) * 0.75
            idle_sway = math.sin(t * 0.85 + 0.4) * 0.55
            tail_sway = tail_wave * 5.2
            upper_sway = math.sin(t * 1.0 + 0.4) * 1.0

        head_roll = head_lx * 4.0 + idle_sway + self._head_turn * 2.5
        arm_wave = self._arm_wave_deg
        arm_lift = self._arm_lift
        l_arm_wave = 0.0
        l_arm_lift = 0.0
        is_purr = key == "purr"
        is_peek = key in PEEK_POSE_KEYS
        is_peek_top = key == "peek_top"

        if not sleeping and key not in ("idle", "drag") and not is_peek:
            upper_sway += head_lx * (1.6 if is_purr else 1.8) + self._head_pet_roll_deg * (0.18 if is_purr else 0.22) + self._head_turn * (1.0 if is_purr else 0.9)
            breath -= head_ly * (0.20 if is_purr else 0.22) + self._head_press * (0.22 if is_purr else 0.16)

        if is_purr:
            paw_amp = 1.0 + 0.22 * self._pet_bliss
            paw_phase = t * 2.55 + self._pet_bliss * 1.0
            paw_r = beckon_curl_wave(paw_phase) * 11.5 * paw_amp
            paw_l = -beckon_curl_wave(paw_phase + 0.85) * 10.5 * paw_amp
            bob_r = math.sin(paw_phase + 0.45) * 0.22 * paw_amp
            bob_l = math.sin(paw_phase + 1.30) * 0.20 * paw_amp
            sway_follow = head_lx * 1.0 + self._head_pet_roll_deg * 0.14 + self._head_turn * 0.8
            counter = head_lx * 0.08
            look_dip = -head_ly * 0.08 + self._head_press * 0.18
            arm_wave += paw_r + sway_follow
            arm_lift += bob_r + counter + look_dip
            l_arm_wave = -self._arm_wave_deg + paw_l + sway_follow
            l_arm_lift = self._arm_lift + bob_l - counter + look_dip
        elif key == "stretch":
            reach = math.sin(t * 1.45) * 2.4
            arm_wave -= reach - head_lx * 1.2
            l_arm_wave = reach + head_lx * 1.2
        elif key == "pounce":
            arm_wave += math.sin(t * 2.0) * 2.2 + head_lx * 1.4
        elif key == "drag" and self._shy_blush > 1e-3:
            arm_wave -= self._shy_blush * 3.0
            l_arm_wave += self._shy_blush * 3.0
            arm_lift += self._shy_blush * 0.72
            l_arm_lift += self._shy_blush * 0.72

        if is_peek:
            breath = upper_sway = feet_sway = 0.0
            head_roll = 0.0 if is_peek_top else (head_lx * 2.2 + idle_sway + self._head_turn * 2.0)
            idle_mix = max(0.0, min(1.0, (now - self._pointer_last_moved_at - 1.2) / 0.45))
            if idle_mix > 1e-3:
                px, py = compute_peek_gaze(t)
                eye_lx += (px - eye_lx) * idle_mix
                eye_ly += (py - eye_ly) * idle_mix

        mesh_blink = 0.0 if (self._wink_left > 0.05 or self._wink_right > 0.05 or is_peek) else self._compute_mesh_blink(now, key)
        if key == "drag" and self._shy_blush > 1e-3:
            tremble = math.sin(t * 26.0) * 0.04 * self._shy_blush
            target_ax = tremble
            target_ay = 0.52 + math.sin(t * 19.0) * 0.03 * self._shy_blush
            eye_lx += (target_ax - eye_lx) * self._shy_blush
            eye_ly += (target_ay - eye_ly) * self._shy_blush
            head_lx *= 1.0 - self._shy_blush * 0.65
            head_ly += (0.28 - head_ly) * (self._shy_blush * 0.55)
            head_roll = head_lx * 4.0 + idle_sway + self._head_turn * 2.5 + math.sin(t * 22.0) * 0.30 * self._shy_blush
            mesh_blink = max(mesh_blink, self._shy_blush * 0.36)

        ear_l = self._ear_l_deg
        ear_r = self._ear_r_deg
        if key == "nap":
            ear_l += math.sin(t * 1.15) * 2.6 + math.sin(t * 2.35 + 0.7) * 1.1
            ear_r += math.sin(t * 1.05 + 0.9) * 2.6 + math.sin(t * 2.15 + 1.4) * 1.0
        elif is_peek:
            ear_l += compute_peek_ear_wave(t, 0.0)
            ear_r += compute_peek_ear_wave(t, 1.35)

        if is_peek_top:
            body_tilt = max(
                -MAX_PENDANT_DEG,
                min(MAX_PENDANT_DEG, math.sin(t * 1.65) * 4.5 + math.sin(t * 0.72 + 0.6) * 1.4 + self._pendant_deg),
            )
            hair_lag = body_tilt
            hair_lag_x = 0.0
        elif key == "drag":
            body_tilt = self._tilt_angle
            hair_lag = self._hair_lag_deg
            hair_lag_x = max(-1.0, min(1.0, (self._hair_lag_deg - self._tilt_angle) / MAX_TILT_DEG))
        else:
            body_tilt = 0.0
            hair_lag = 0.0
            hair_lag_x = 0.0

        return PoseDeformState(
            eye_look_x=eye_lx,
            eye_look_y=eye_ly,
            head_look_x=head_lx,
            head_look_y=head_ly,
            head_roll_deg=head_roll,
            head_press=self._head_press,
            head_turn=self._head_turn,
            head_pet_roll_deg=self._head_pet_roll_deg,
            ear_flatten=self._ear_flatten,
            ear_splay_deg=self._ear_flatten * 12.0,
            ear_twitch_l_deg=ear_l,
            ear_twitch_r_deg=ear_r,
            body_tilt_deg=body_tilt,
            hair_lag_deg=hair_lag,
            hair_lag_x=hair_lag_x,
            breath=breath,
            upper_sway_deg=upper_sway,
            arm_wave_deg=arm_wave,
            arm_lift=arm_lift,
            left_arm_wave_deg=l_arm_wave,
            left_arm_lift=l_arm_lift,
            tail_sway_deg=tail_sway,
            feet_sway_deg=feet_sway,
            mesh_blink=mesh_blink,
            wink_left=self._wink_left,
            wink_right=self._wink_right,
            blush=self._shy_blush * 0.85 if key == "drag" else self._shy_blush,
            drag_pivot_weight=self._drag_pivot_weight if key == "drag" else 0.0,
        )

    def _render_live_frame(self, key: str, now: float) -> tuple[QPixmap | None, int, int, int]:
        t = now - self._t0

        if key == "idle" and self._idle_rig is not None:
            if self._pet_bliss > 0.28:
                face_key, iris_scale = "idle_happy", 0.0
            elif self._blink_phase == "closed":
                face_key, iris_scale = "idle_closed", 0.0
            elif self._blink_phase in ("closing", "opening"):
                face_key, iris_scale = "idle_half", 0.35
            elif now < self._talk_until and int(t * 7.0) % 2 == 0:
                face_key, iris_scale = "idle_talk", 1.0
            else:
                face_key, iris_scale = "idle", 1.0

            tail1 = math.sin(self._tail_phase) * 0.85 + math.sin(self._tail_phase * 0.43 + 1.1) * 0.2
            tail2 = math.cos(self._tail_phase - 0.55) * 0.85
            feet = math.sin(self._feet_phase) * 0.72 + math.sin(self._feet_phase * 2.0 + 0.4) * 0.18
            foot_l = math.sin(self._feet_phase + 0.8) * 0.75
            foot_r = math.sin(self._feet_phase + 3.6) * 0.75
            ear_l = (self._ear_l_deg / 14.0) + math.sin(t * 1.6) * 0.14 + self._pet_bliss * (0.45 + math.sin(t * 9.0) * 0.12)
            ear_r = (self._ear_r_deg / 14.0) + math.sin(t * 1.6 + 0.75) * 0.14 + self._pet_bliss * (0.45 - math.sin(t * 9.0) * 0.12)
            ahoge = math.sin(t * 2.1 - 0.4) * 0.45 + self._pet_bliss * math.sin(t * 7.5) * 0.4
            breath = math.sin(t * 1.75)
            breeze = math.sin(t * 1.35 + 0.7) * 0.75

            pix = self._idle_rig.render(
                face_key=face_key,
                tail1=tail1,
                tail2=tail2,
                feet=feet,
                foot_l=foot_l,
                foot_r=foot_r,
                ear_l=ear_l,
                ear_r=ear_r,
                ahoge=ahoge,
                breath=breath,
                look_x=self._eye_look_x,
                look_y=self._eye_look_y,
                iris_scale=iris_scale,
                breeze=breeze,
                head_press=self._head_press,
                head_pet_roll_deg=self._head_pet_roll_deg,
            )
            return pix, self._idle_rig.logical_w, self._idle_rig.logical_h, self._idle_rig.logical_pad_b

        rig = self._pose_rigs.get(key)
        if rig is not None:
            pix = rig.render(self._build_deform_state(key, now))
            return pix, rig.logical_w, rig.logical_h, rig.logical_pad_b

        return None, 0, 0, 0

    def _draw_pose_pixmap(
        self,
        painter: QPainter,
        pix: QPixmap,
        key: str,
        lw: int,
        lh: int,
        pad_b: int,
        opacity: float,
        settle_scale: float = 1.0,
    ) -> None:
        if opacity <= 0.01:
            return
        baseline_y = float(self.height() - self._pad)
        center_x = self.width() / 2.0
        mirror_x = (self._dock_edge == "left") and not (self._dragging and self._drag_moved)
        dpr = max(1.0, float(pix.devicePixelRatio()))
        draw_w = pix.width() / dpr
        draw_h = pix.height() / dpr
        pad_b_exact = (
            (self._idle_rig.pad_b / dpr)
            if (key == "idle" and self._idle_rig is not None)
            else (self._pose_rigs[key].pad_y / dpr if key in self._pose_rigs else float(pad_b))
        )
        dst_left = round((center_x - draw_w * 0.5) * dpr) / dpr
        dst_top = round((baseline_y + pad_b_exact - draw_h) * dpr) / dpr

        painter.save()
        painter.setOpacity(opacity)
        painter.translate(dst_left + draw_w * 0.5, dst_top + draw_h)
        if key not in ("drag", "peek_top"):
            painter.rotate(0.0 if key in PEEK_POSE_KEYS else self._tilt_angle)
        painter.scale(-settle_scale if mirror_x else settle_scale, settle_scale)
        painter.drawPixmap(
            QRectF(-draw_w * 0.5, -draw_h, draw_w, draw_h),
            pix,
            QRectF(0.0, 0.0, float(pix.width()), float(pix.height())),
        )
        painter.restore()

    def paintEvent(self, event) -> None:
        now = time.monotonic()
        key = self._active_pose_key()

        if key != self._last_drawn_key and self._last_drawn_pix is not None:
            self._prev_pix = self._last_drawn_pix
            self._prev_meta = self._last_drawn_meta
            self._prev_key = self._last_drawn_key
            self._crossfade_elapsed = 0.0
            self._crossfade_duration = 0.12 if (key == "drag" or self._prev_key == "drag") else 0.26

        pix, lw, lh, pad_b = self._render_live_frame(key, now)
        if pix is None or pix.isNull():
            return

        self._last_drawn_key = key
        self._last_drawn_pix = pix
        self._last_drawn_meta = (lw, lh, pad_b)

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        if self._prev_pix is not None and self._crossfade_elapsed < self._crossfade_duration:
            u = self._crossfade_elapsed / self._crossfade_duration
            ease = u * u * (3.0 - 2.0 * u)
            in_scale = 0.97 + 0.03 * ease
            pw, ph, ppad_b = self._prev_meta
            self._draw_pose_pixmap(painter, self._prev_pix, self._prev_key, pw, ph, ppad_b, 1.0 - ease)
            self._draw_pose_pixmap(painter, pix, key, lw, lh, pad_b, ease, settle_scale=in_scale)
        else:
            self._prev_pix = None
            self._draw_pose_pixmap(painter, pix, key, lw, lh, pad_b, 1.0)

        self._particles.draw(painter)

    def _cancel_drag(self) -> None:
        if not self._dragging:
            return
        was_moved = self._drag_moved
        self._dragging = False
        self._drag_moved = False
        self._drag_pending_dx = self._drag_drive = self._drag_target = 0.0
        if was_moved:
            self._save_position()
            if self._dock_edge is None:
                self.set_expression("idle")
            self._pet_bliss = 0.0

    def focusOutEvent(self, event) -> None:
        self._cancel_drag()
        super().focusOutEvent(event)

    def hideEvent(self, event) -> None:
        self._cancel_drag()
        super().hideEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._drag_moved = False
            self._drag_line_shown = False
            self._press_pos = event.globalPosition().toPoint()
            self._drag_offset = self._press_pos - self.frameGeometry().topLeft()
            self._last_drag_x = self._press_pos.x()
            self._state = "idle"
            event.accept()
        elif event.button() == Qt.MouseButton.RightButton:
            self._cancel_drag()
            self._show_context_menu(event.globalPosition().toPoint())
            event.accept()

    def _on_head_brush(self, key: str, move_dist: float, dx: float, pos: QPoint, now: float) -> None:
        self._pet_bliss = min(1.0, self._pet_bliss + move_dist * 0.008)
        self._head_press_target = min(0.36, max(0.0, self._head_press_target + move_dist * 0.009))
        press_gap = max(0.0, self._head_press_target - self._head_press)
        if press_gap > 0.0 and self._head_press_vel < 0.9:
            self._head_press_vel = min(0.95, self._head_press_vel + press_gap * 2.2)

        if abs(dx) > 0.2:
            clamped_dx = max(-45.0, min(45.0, dx))
            next_roll = max(-3.5, min(3.5, self._head_pet_roll_target + clamped_dx * 0.08))
            self._head_pet_roll_vel = max(-18.0, min(18.0, self._head_pet_roll_vel + (next_roll - self._head_pet_roll_deg) * 2.0))
            self._head_pet_roll_target = next_roll

        self._last_pet_move_at = now
        if key == "shy":
            self._shy_blush_target = min(1.0, self._shy_blush_target + max(0.25, min(0.65, move_dist * 0.045)))
            if self._blink_phase == "open" and now - self._last_interactive_blink_at >= INTERACTIVE_BLINK_COOLDOWN_SEC:
                self._blink_phase = "closing"
                self._blink_stage_until = now + BLINK_CLOSING_SEC
                self._last_interactive_blink_at = now
        elif key == "drag":
            self._shy_blush_target = min(1.0, self._shy_blush_target + max(0.30, min(0.75, move_dist * 0.055)))
        elif key == "peek_top" and abs(dx) > 0.6:
            headroom = max(0.0, 1.0 - abs(self._pendant_vel) / 65.0)
            self._pendant_vel += max(-20.0, min(20.0, dx * 0.9)) * headroom
        elif key not in CLOSED_EYE_POSES and key not in ("idle", "drag") and key not in PEEK_POSE_KEYS:
            if self._wink_elapsed < 0.0 and now - self._last_wink_at >= WINK_COOLDOWN_SEC:
                self._wink_side = self._next_wink_side
                self._next_wink_side = -self._next_wink_side
                self._wink_elapsed = 0.0
                self._last_wink_at = now

        if now - self._last_ear_twitch_at >= 0.14:
            self._last_ear_twitch_at = now
            mag = max(28.0, min(75.0, move_dist * 2.2))
            bias = max(-0.45, min(0.45, dx / 24.0))
            self._add_ear_twitch(-mag * (1.0 - bias), mag * (1.0 + bias))

        if self._pet_bliss > 0.35 and now >= self._next_pet_particle_at:
            self._next_pet_particle_at = now + 0.26
            self._particles.spawn_heart(pos.x(), pos.y() - 10)
            if random.random() < 0.45:
                self._particles.spawn_stars(pos.x(), pos.y(), count=2, spread=28)
        if key == "idle" and self._pet_bliss > 0.72 and now >= self._pet_line_cooldown_until:
            self._pet_line_cooldown_until = now + 8.0
            self.say(pick_line("purr"), duration_ms=3600)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging:
            if not (event.buttons() & Qt.MouseButton.LeftButton):
                self._cancel_drag()
                return
            gpos = event.globalPosition().toPoint()
            if (gpos - self._press_pos).manhattanLength() > 6:
                self._drag_moved = True
                self._dock_edge = None
                self._drag_pivot_weight = 1.0
            dx = gpos.x() - self._last_drag_x
            self._last_drag_x = gpos.x()
            self._drag_pending_dx += dx

            self.move(gpos - self._drag_offset)
            if self._bubble.isVisible():
                self._sync_bubble_position()

            if self._drag_moved and not self._drag_line_shown and abs(dx) > 3:
                self._drag_line_shown = True
                self.say(pick_line("drag"), duration_ms=3000)
            event.accept()
            return

        pos = event.position().toPoint()
        key = self._active_pose_key()
        now = time.monotonic()
        sl, st, sw, sh = self._sprite_rect_in_win(key)
        rel_x = (pos.x() - sl) / max(1.0, sw)
        if self._dock_edge == "left":
            rel_x = 1.0 - rel_x
        rel_y = (pos.y() - st) / max(1.0, sh)
        rig = DEFAULT_POSE_RIGS.get(key)

        if self._last_hover_pos is not None and key not in SLEEP_POSES:
            move_dist = float((pos - self._last_hover_pos).manhattanLength())
            dx = float(pos.x() - self._last_hover_pos.x())
            if self._dock_edge == "left":
                dx = -dx

            # Purr paw hover triggers beckoning wave replay.
            if key == "purr" and rig is not None:
                over_arm = (
                    (rig.arm is not None and rig.arm.contains(rel_x, rel_y, 0.04))
                    or (rig.left_arm is not None and rig.left_arm.contains(rel_x, rel_y, 0.04))
                )
                if over_arm and not self._was_over_wave_arm and now - self._last_wave_arm_trigger_at >= 0.45:
                    self._last_wave_arm_trigger_at = now
                    self._trigger_wave_hand(1.15)
                self._was_over_wave_arm = over_arm
            else:
                self._was_over_wave_arm = False

            # Groom tail hover triggers elastic tail flick.
            if key == "groom" and rig is not None and rig.tail is not None and rig.tail.contains(rel_x, rel_y, 0.04):
                if 1.0 <= move_dist <= 60.0:
                    self._tail_excite = min(1.0, self._tail_excite + max(0.08, min(0.45, move_dist * 0.028)))
                    if now - self._last_tail_flick_at >= 0.16:
                        self._last_tail_flick_at = now
                        direction = (1.0 if dx > 0 else -1.0) if abs(dx) > 0.6 else -self._tail_flick_sign
                        self._tail_flick_sign = direction
                        mag = max(95.0, min(210.0, move_dist * 4.5))
                        room = max(0.0, 1.0 - abs(self._tail_flick_vel) / 260.0)
                        self._tail_flick_vel += direction * mag * room

            # Head / ear hover petting across awake poses (including drag shy & peek_top push).
            over_head = False
            if rig is not None:
                over_head = (
                    (rig.head is not None and rig.head.contains(rel_x, rel_y, 0.05))
                    or (rig.left_ear is not None and rig.left_ear.contains(rel_x, rel_y, 0.06))
                    or (rig.right_ear is not None and rig.right_ear.contains(rel_x, rel_y, 0.06))
                )
            elif 0.08 <= rel_x <= 0.46 and 0.06 <= rel_y <= 0.56:
                over_head = True

            if over_head and 1.0 <= move_dist <= 60.0:
                self._on_head_brush(key, move_dist, dx, pos, now)

        self._last_hover_pos = pos

    def leaveEvent(self, event) -> None:
        self._last_hover_pos = None
        self._was_over_wave_arm = False
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            if self._drag_moved:
                self._snap_to_edge_if_near()
                self._save_position()
                if self._dock_edge is None:
                    self.set_expression("idle")
                self._pet_bliss = 0.0
            else:
                self._handle_click(event.position().toPoint())
            self._next_behavior_at = time.monotonic() + random.uniform(45.0, 85.0)
            event.accept()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self._drag_moved = False
            self._state = "idle"
            if self._dock_edge is not None and self._resolve_peek_pose_for_edge(self._dock_edge) is not None:
                self._add_ear_twitch(-90.0, 105.0)
                if self._active_pose_key() == "peek_top":
                    self._push_pendant(48.0)
            else:
                self.set_expression("purr", duration_sec=4.5)
                self._trigger_wave_hand()
                self._particles.spawn_heart(self.width() / 2, self.height() * 0.34)
                self._particles.spawn_stars(self.width() / 2, self.height() * 0.38, count=10, spread=65)
                self.say(pick_line("happy"), duration_ms=4000)
            event.accept()

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        step = 24 if delta > 0 else -24
        self.set_pet_height(self._pet_height + step)
        event.accept()

    def _handle_click(self, pos: QPoint) -> None:
        self._state = "idle"
        key = self._active_pose_key()
        if key in PEEK_POSE_KEYS:
            self._add_ear_twitch(-85.0, 95.0)
            self._head_press_target = 0.34
            self._head_press_vel = max(self._head_press_vel, 1.1)
            if key == "peek_top":
                self._push_pendant(42.0)
            return

        sl, st, sw, sh = self._sprite_rect_in_win(key)
        rel_x = (pos.x() - sl) / max(1.0, sw)
        if self._dock_edge == "left":
            rel_x = 1.0 - rel_x
        rel_y = (pos.y() - st) / max(1.0, sh)

        if key == "idle":
            if rel_x <= 0.50 and rel_y <= 0.72:
                self._pet_bliss = 1.0
                self._head_press_target = 0.45
                self._head_press_vel = max(self._head_press_vel, 1.4)
                self._add_ear_twitch(-105.0, 120.0)
                self._particles.spawn_heart(pos.x(), pos.y() - 12)
                self._particles.spawn_stars(pos.x(), pos.y(), count=6, spread=38)
                self.say(pick_line("purr"), duration_ms=3800)
                return
            expr = random.choice(["pounce", "groom", "shy", "stretch"])
            self.set_expression(expr, duration_sec=5.0)
            if expr == "pounce":
                self._trigger_wave_hand()
            self._particles.spawn_stars(pos.x(), pos.y(), count=6, spread=38)
            line_cat = expr if expr in ("pounce", "groom", "stretch") else "poke_body"
            self.say(pick_line(line_cat), duration_ms=4000)
        elif rel_y <= 0.36:
            self._head_press_target = 0.45
            self._head_press_vel = max(self._head_press_vel, 1.4)
            self._add_ear_twitch(-95.0, 110.0)
            self._trigger_head_turn()
            self.set_expression("purr", duration_sec=4.5)
            self._trigger_wave_hand()
            self._particles.spawn_heart(pos.x(), pos.y() - 8)
            self._particles.spawn_stars(pos.x(), pos.y(), count=8, spread=42)
            self.say(pick_line("purr"), duration_ms=3800)
        else:
            self.set_expression("idle")
            self._particles.spawn_stars(pos.x(), pos.y(), count=5, spread=32)

    def set_pet_height(self, new_height: int) -> None:
        clamped = max(180, min(520, int(new_height)))
        if clamped == self._pet_height:
            return
        old_bottom = self.y() + self.height()
        old_center_x = self.x() + self.width() // 2

        self._pet_height = clamped
        self.config["pet_height"] = self._pet_height
        save_config(self.config)
        self._rebuild_rigs()

        if self._dock_edge is not None:
            self._dock_snap_immediate = True
            self._restore_position()
        else:
            self.move(old_center_x - self.width() // 2, old_bottom - self.height())
        if self._bubble.isVisible():
            self._sync_bubble_position()
        self.update()

    def set_scale_mode(self, mode: str) -> None:
        normalized = "eyeSpan" if mode.lower() == "eyespan" else ""
        if normalized == self._scale_mode:
            return
        self._scale_mode = normalized
        self.config["scale_mode"] = normalized
        save_config(self.config)
        old_bottom = self.y() + self.height()
        old_center_x = self.x() + self.width() // 2
        self._rebuild_rigs()
        if self._dock_edge is not None:
            self._restore_position()
        else:
            self.move(old_center_x - self.width() // 2, old_bottom - self.height())
        self.update()

    def set_always_on_top(self, enabled: bool) -> None:
        self._always_on_top = enabled
        self.config["always_on_top"] = enabled
        save_config(self.config)
        self._apply_window_flags()
        self.show()

    def set_auto_pose(self, enabled: bool) -> None:
        self._auto_pose = enabled
        self.config["auto_pose"] = enabled
        save_config(self.config)
        if not enabled:
            self._state = "idle"
            self.set_expression("idle")

    def set_hide_on_fullscreen(self, enabled: bool) -> None:
        self._hide_on_fullscreen = enabled
        self.config["hide_on_fullscreen"] = enabled
        save_config(self.config)
        if not enabled and self._hidden_by_fullscreen:
            self._restore_from_fullscreen()

    def set_activity_aware(self, enabled: bool) -> None:
        self._activity_aware = enabled
        self.config["activity_aware"] = enabled
        save_config(self.config)

    def undock_to_desktop(self) -> None:
        self._dock_edge = None
        self._dock_visible_ratio = 1.0
        screen = QApplication.primaryScreen()
        avail = screen.availableGeometry() if screen else QRect(0, 0, 1920, 1080)
        x = avail.right() - self.width() - 32
        y = avail.bottom() - self.height() + self._pad - 4
        self.move(x, y)
        self.set_expression("idle")
        self._save_position()

    def open_reminder_settings(self) -> None:
        dlg = ReminderSettingsDialog(
            self.config["reminders"],
            on_test_callback=self._reminder_mgr.trigger_now,
            parent=self,
        )
        if dlg.exec():
            new_rem = dlg.get_config()
            self.config["reminders"] = new_rem
            save_config(self.config)
            self._reminder_mgr.update_config(new_rem)
            self._pet_bliss = 1.0
            self.say("提醒设置已更新！我会准时叫你喵~ ✦", duration_ms=3500)

    def _show_context_menu(self, global_pos: QPoint) -> None:
        menu = QMenu(self)

        scan_act = QAction("看看我在干嘛 👀", menu)
        scan_act.triggered.connect(self.inspect_activity_now)
        menu.addAction(scan_act)

        expr_menu = menu.addMenu("切换姿势 / 表情")
        expr_group = QActionGroup(expr_menu)
        expr_group.setExclusive(True)
        for key, label in EXPRESSION_LABELS.items():
            act = QAction(label, expr_menu, checkable=True)
            act.setChecked(self._expression == key)
            act.triggered.connect(lambda _=False, k=key: self._manual_expression(k))
            expr_group.addAction(act)
            expr_menu.addAction(act)

        size_menu = menu.addMenu("缩放大小")
        for label, val in [("小 (240px)", 240), ("中 (300px)", 300), ("大 (380px)", 380), ("超大 (460px)", 460)]:
            act = QAction(label, size_menu)
            act.triggered.connect(lambda _=False, v=val: self.set_pet_height(v))
            size_menu.addAction(act)

        eye_span_act = QAction("按眼距自动统一比例 (eyeSpan)", menu, checkable=True)
        eye_span_act.setChecked(self._scale_mode == "eyeSpan")
        eye_span_act.triggered.connect(lambda checked: self.set_scale_mode("eyeSpan" if checked else ""))
        menu.addAction(eye_span_act)

        if self._dock_edge is not None:
            undock_act = QAction("解除贴边停靠", menu)
            undock_act.triggered.connect(self.undock_to_desktop)
            menu.addAction(undock_act)

        auto_act = QAction("空闲时偶尔切换大姿势", menu, checkable=True)
        auto_act.setChecked(self._auto_pose)
        auto_act.triggered.connect(self.set_auto_pose)
        menu.addAction(auto_act)

        fs_act = QAction("全屏时自动隐藏", menu, checkable=True)
        fs_act.setChecked(self._hide_on_fullscreen)
        fs_act.triggered.connect(self.set_hide_on_fullscreen)
        menu.addAction(fs_act)

        act_aware = QAction("应用/进程感知互动", menu, checkable=True)
        act_aware.setChecked(self._activity_aware)
        act_aware.triggered.connect(self.set_activity_aware)
        menu.addAction(act_aware)

        top_act = QAction("窗口置顶", menu, checkable=True)
        top_act.setChecked(self._always_on_top)
        top_act.triggered.connect(self.set_always_on_top)
        menu.addAction(top_act)

        menu.addSeparator()

        rem_act = QAction("吃饭/睡觉/学习提醒设置...", menu)
        rem_act.triggered.connect(self.open_reminder_settings)
        menu.addAction(rem_act)

        test_menu = menu.addMenu("立即触发提醒")
        for label, kind in [("吃饭提醒", "lunch"), ("睡觉提醒", "sleep"), ("学习休息提醒", "study")]:
            act = QAction(label, test_menu)
            act.triggered.connect(lambda _=False, k=kind: self._reminder_mgr.trigger_now(k))
            test_menu.addAction(act)

        menu.addSeparator()

        hide_act = QAction("隐藏到系统托盘", menu)
        hide_act.triggered.connect(self.hide_pet)
        menu.addAction(hide_act)

        quit_act = QAction("退出桌宠", menu)
        quit_act.triggered.connect(QApplication.quit)
        menu.addAction(quit_act)

        menu.exec(global_pos)

    def _manual_expression(self, expr: str) -> None:
        self._dock_edge = None
        self._state = "sleepy" if expr in SLEEP_POSES else "idle"
        self.set_expression(expr, duration_sec=0.0)
        if expr == "pounce":
            self._trigger_wave_hand()
        self._particles.spawn_stars(self.width() / 2, self.height() * 0.42, count=6, spread=42)
        if expr in ("nap", "side_sleep", "purr", "groom", "pounce", "shy", "sleepy", "stretch", "drag"):
            self.say(pick_line(expr), duration_ms=3800)

    def hide_pet(self) -> None:
        self._manually_hidden = True
        self._hidden_by_fullscreen = False
        self._bubble.hide()
        self.hide()
        self._anim_timer.stop()

    def show_pet(self) -> None:
        self._manually_hidden = False
        self._hidden_by_fullscreen = False
        self._last_tick = time.monotonic()
        if not self._anim_timer.isActive():
            self._anim_timer.start()
        self.show()
        self.raise_()
        self._pet_bliss = 0.8
        self.say("从托盘里丝滑钻回来啦喵~ ✦", duration_ms=3000)
