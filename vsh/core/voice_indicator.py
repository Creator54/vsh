import base64
import math
import os
import re
import secrets
import select
import sys
import threading
import time
import zlib

import numpy as np
from numpy.typing import NDArray

from vsh.core.logger import logger
from vsh.core.voice_input import VoiceState

CURSOR_RESET = b"\033]112\a\033[0 q"

_SYNC_START = b"\033[?2026h"
_SYNC_END = b"\033[?2026l"
_FRAME_DURATION_MS = 45
_LOOP_FRAME_COUNT = 16
_TRANSITION_STEPS = 3
_LIVE_INTERVAL = 0.045
_SCROLL_SETTLE_DELAY = 0.05
_MAX_SCROLL_REPIN_INTERVAL = 0.15
_MAX_CHUNK_BYTES = 4096

_GRAPHICS_RESPONSE = rb"\x1b_Gi={image_id}(?:,[^;]*)?;[ -~]*\x1b\\"
_DEVICE_ATTRIBUTES_RESPONSE = re.compile(rb"\x1b\[\?[0-9;]*c")
_ALT_SCREEN_RE = re.compile(rb"\x1b\[\?([0-9;]+)(h|l)")
_ERASE_DISPLAY_RE = re.compile(rb"\x1b\[([0-9;]*)J")
_FULL_RESET_RE = re.compile(rb"\x1bc")

_STATE_COLORS: dict[VoiceState, tuple[int, int, int]] = {
    VoiceState.MUTED: (255, 130, 50),
    VoiceState.IDLE: (0, 210, 255),
    VoiceState.LISTENING: (255, 0, 180),
    VoiceState.TRANSCRIBING: (0, 210, 255),
    VoiceState.THINKING: (255, 174, 0),
    VoiceState.TYPING: (50, 220, 100),
    VoiceState.SPEAKING: (50, 220, 100),
}
_CURSOR_SHAPES = {
    VoiceState.MUTED: b"\033[4 q",
    VoiceState.IDLE: b"\033[6 q",
    VoiceState.LISTENING: b"\033[1 q",
    VoiceState.TRANSCRIBING: b"\033[3 q",
    VoiceState.THINKING: b"\033[4 q",
    VoiceState.TYPING: b"\033[6 q",
    VoiceState.SPEAKING: b"\033[5 q",
}
_LOOPING_STATES = frozenset(
    {
        VoiceState.MUTED,
        VoiceState.IDLE,
        VoiceState.TRANSCRIBING,
        VoiceState.THINKING,
        VoiceState.TYPING,
        VoiceState.SPEAKING,
    }
)


def _encode_kitty_command(control: str, payload: bytes = b"", *, frame_continuation: bool = False) -> bytes:
    if not payload or len(payload) <= _MAX_CHUNK_BYTES:
        return b"\033_G" + control.encode() + b";" + payload + b"\033\\"
    chunks = [payload[i : i + _MAX_CHUNK_BYTES] for i in range(0, len(payload), _MAX_CHUNK_BYTES)]
    cont = "a=f," if frame_continuation else ""
    parts = [b"\033_G" + f"{control},m=1;".encode() + chunks[0] + b"\033\\"]
    for chunk in chunks[1:-1]:
        parts.append(b"\033_G" + f"{cont}m=1,q=2;".encode() + chunk + b"\033\\")
    parts.append(b"\033_G" + f"{cont}m=0,q=2;".encode() + chunks[-1] + b"\033\\")
    return b"".join(parts)


def _compress_frame(rgba: NDArray[np.uint8]) -> bytes:
    return base64.standard_b64encode(zlib.compress(rgba.tobytes(), 1))


def _smoothstep(edge0: float, edge1: float, val: NDArray[np.float32]) -> NDArray[np.float32]:
    t = np.clip((val - edge0) / (edge1 - edge0), np.float32(0.0), np.float32(1.0))
    return np.asarray(t * t * (np.float32(3.0) - np.float32(2.0) * t), dtype=np.float32)


def _sdf_round_box(
    x: NDArray[np.float32],
    y: NDArray[np.float32],
    cx: float,
    cy: float,
    hw: float,
    hh: float,
    r: float,
) -> NDArray[np.float32]:
    qx = np.abs(x - np.float32(cx)) - np.float32(hw - r)
    qy = np.abs(y - np.float32(cy)) - np.float32(hh - r)
    outside = np.hypot(np.maximum(qx, np.float32(0.0)), np.maximum(qy, np.float32(0.0)))
    inside = np.minimum(np.maximum(qx, qy), np.float32(0.0))
    return np.asarray(outside + inside - np.float32(r), dtype=np.float32)


def _sdf_arc(
    x: NDArray[np.float32],
    y: NDArray[np.float32],
    cx: float,
    cy: float,
    radius: float,
    aperture: float,
    half_t: float,
) -> NDArray[np.float32]:
    px = x - np.float32(cx)
    py = np.abs(y - np.float32(cy))
    sc_x = np.float32(math.cos(aperture))
    sc_y = np.float32(math.sin(aperture))
    ring_d = np.abs(np.hypot(px, py) - np.float32(radius))
    end_d = np.hypot(px - np.float32(radius) * sc_x, py - np.float32(radius) * sc_y)
    d = np.where(sc_y * px > sc_x * py, ring_d, end_d)
    return np.asarray(d - np.float32(half_t), dtype=np.float32)


def _seg_dist2(
    px: NDArray[np.float32],
    py: NDArray[np.float32],
    ax: float,
    ay: float,
    bx: float,
    by: float,
) -> NDArray[np.float32]:
    ex = np.float32(bx - ax)
    ey = np.float32(by - ay)
    wx = px - np.float32(ax)
    wy = py - np.float32(ay)
    t = np.clip((wx * ex + wy * ey) / (ex * ex + ey * ey), np.float32(0.0), np.float32(1.0))
    dx = wx - ex * t
    dy = wy - ey * t
    return (dx * dx + dy * dy).astype(np.float32)


def _sdf_speaker_cone(
    x: NDArray[np.float32],
    y: NDArray[np.float32],
    x0: float,
    x1: float,
    h0: float,
    h1: float,
) -> NDArray[np.float32]:
    ay = np.abs(y)
    d2 = np.minimum(
        _seg_dist2(x, ay, x0, 0.0, x0, h0),
        np.minimum(_seg_dist2(x, ay, x0, h0, x1, h1), _seg_dist2(x, ay, x1, 0.0, x1, h1)),
    )
    slope_t = np.clip((x - np.float32(x0)) / np.float32(x1 - x0), np.float32(0.0), np.float32(1.0))
    limit_y = np.float32(h0) + np.float32(h1 - h0) * slope_t
    inside = (x >= np.float32(x0)) & (x <= np.float32(x1)) & (ay <= limit_y)
    dist = np.sqrt(d2)
    return np.where(inside, -dist, dist).astype(np.float32)


def _coord_grid(w: int, h: int) -> tuple[NDArray[np.float32], NDArray[np.float32], float]:
    scale = min(w, h) / 2.0
    xs = ((np.arange(w, dtype=np.float32) + np.float32(0.5 - w / 2.0)) / np.float32(scale))[None, :]
    ys = ((np.arange(h, dtype=np.float32) + np.float32(0.5 - h / 2.0)) / np.float32(scale))[:, None]
    x = np.broadcast_to(xs, (h, w))
    y = np.broadcast_to(ys, (h, w))
    return x, y, 1.5 / scale


def _render_sdf_rgba(
    state: VoiceState,
    w: int,
    h: int,
    phase_idx: int,
    *,
    energy: float = 0.0,
    total_frames: int = _LOOP_FRAME_COUNT,
) -> NDArray[np.uint8]:
    x, y, aa = _coord_grid(w, h)
    color = _STATE_COLORS.get(state, _STATE_COLORS[VoiceState.IDLE])
    t = (phase_idx % total_frames) / float(total_frames)
    angle = 2.0 * math.pi * t
    alpha = np.zeros((h, w), dtype=np.float32)

    if state == VoiceState.MUTED:
        pulse = 0.5 + 0.5 * math.sin(angle)
        d_left = _sdf_round_box(x, y, -0.26, 0.0, 0.13, 0.50, 0.11)
        d_right = _sdf_round_box(x, y, 0.26, 0.0, 0.13, 0.50, 0.11)
        d_bars = np.minimum(d_left, d_right)
        fill = _smoothstep(aa, -aa, d_bars) * np.float32(0.72 + 0.28 * pulse)
        glow = np.exp(-np.maximum(d_bars, np.float32(0.0)) * np.float32(5.5)) * np.float32(0.16 + 0.22 * pulse)
        alpha = np.maximum(fill, glow)
    elif state == VoiceState.IDLE:
        dot_r = 0.21 + 0.02 * math.cos(angle)
        d_dot = (np.hypot(x, y) - np.float32(dot_r)).astype(np.float32)
        dot_alpha = _smoothstep(aa, -aa, d_dot)
        ring_r = 0.24 + 0.64 * t
        d_ring = (np.abs(np.hypot(x, y) - np.float32(ring_r)) - np.float32(0.045)).astype(np.float32)
        ring_alpha = _smoothstep(aa, -aa, d_ring) * np.float32(((1.0 - t) ** 1.4) * 0.88)
        alpha = np.maximum(dot_alpha, ring_alpha)
    elif state == VoiceState.LISTENING:
        weights = (0.55, 0.82, 1.0, 0.82, 0.55)
        xs = (-0.60, -0.30, 0.0, 0.30, 0.60)
        d = np.full((h, w), np.float32(10.0), dtype=np.float32)
        for i, (cx, weight) in enumerate(zip(xs, weights, strict=True)):
            wave = 0.5 + 0.5 * math.sin(angle - i * 0.9)
            hh = min(0.84, 0.14 + (0.20 + 0.48 * energy) * weight * (0.65 + 0.35 * wave))
            d = np.minimum(d, _sdf_round_box(x, y, cx, 0.0, 0.09, hh, 0.08))
        alpha = _smoothstep(aa, -aa, d)
    elif state == VoiceState.TRANSCRIBING:
        d = np.full((h, w), np.float32(10.0), dtype=np.float32)
        for i in range(7):
            cx = -0.72 + i * 0.24
            wave = 0.5 + 0.5 * math.cos(angle - i * (2.0 * math.pi / 7.0))
            hh = 0.14 + 0.52 * wave
            d = np.minimum(d, _sdf_round_box(x, y, cx, 0.0, 0.062, hh, 0.055))
        alpha = _smoothstep(aa, -aa, d)
    elif state == VoiceState.THINKING:
        for i, cx in enumerate((-0.54, 0.0, 0.54)):
            s = math.sin(angle - i * (2.0 * math.pi / 3.0))
            cy = -0.22 * max(0.0, s)
            d_dot = (np.hypot(x - np.float32(cx), y - np.float32(cy)) - np.float32(0.17)).astype(np.float32)
            dot_a = _smoothstep(aa, -aa, d_dot) * np.float32(0.45 + 0.55 * (0.5 + 0.5 * s))
            alpha = np.maximum(alpha, dot_a)
    elif state == VoiceState.TYPING:
        d_outline = (np.abs(_sdf_round_box(x, y, 0.0, 0.0, 0.78, 0.54, 0.16)) - np.float32(0.065)).astype(np.float32)
        d_keys = np.full((h, w), np.float32(10.0), dtype=np.float32)
        for kx, ky in ((-0.38, -0.14), (-0.12, -0.14), (-0.38, 0.14), (-0.12, 0.14)):
            d_keys = np.minimum(d_keys, _sdf_round_box(x, y, kx, ky, 0.075, 0.065, 0.04))
        body_alpha = _smoothstep(aa, -aa, np.minimum(d_outline, d_keys))
        d_cursor = _sdf_round_box(x, y, 0.34, 0.0, 0.065, 0.25, 0.055)
        cursor_alpha = _smoothstep(aa, -aa, d_cursor) * np.float32(0.28 + 0.72 * (0.5 + 0.5 * math.cos(angle)))
        alpha = np.maximum(body_alpha, cursor_alpha)
    elif state == VoiceState.SPEAKING:
        d_body = _sdf_round_box(x, y, -0.58, 0.0, 0.15, 0.20, 0.06)
        d_cone = (_sdf_speaker_cone(x, y, -0.46, -0.14, 0.18, 0.48) - np.float32(0.03)).astype(np.float32)
        cone_alpha = _smoothstep(aa, -aa, np.minimum(d_body, d_cone))
        d_arc1 = _sdf_arc(x, y, -0.18, 0.0, 0.36, 0.65, 0.055)
        d_arc2 = _sdf_arc(x, y, -0.18, 0.0, 0.62, 0.72, 0.055)
        p1 = 0.40 + 0.60 * (0.5 + 0.5 * math.sin(angle))
        p2 = 0.30 + 0.70 * (0.5 + 0.5 * math.sin(angle - 1.2))
        arc1_alpha = _smoothstep(aa, -aa, d_arc1) * np.float32(p1)
        arc2_alpha = _smoothstep(aa, -aa, d_arc2) * np.float32(p2)
        alpha = np.maximum(cone_alpha, np.maximum(arc1_alpha, arc2_alpha))

    rgba = np.empty((h, w, 4), dtype=np.uint8)
    rgba[..., 0] = color[0]
    rgba[..., 1] = color[1]
    rgba[..., 2] = color[2]
    rgba[..., 3] = np.clip(np.rint(alpha * np.float32(255.0)), 0, 255).astype(np.uint8)
    return rgba


def _crossfade_rgba(src: NDArray[np.uint8], dst: NDArray[np.uint8], t: float) -> NDArray[np.uint8]:
    a0 = src[..., 3:4].astype(np.float32) / np.float32(255.0)
    a1 = dst[..., 3:4].astype(np.float32) / np.float32(255.0)
    alpha = np.float32(1.0 - t) * a0 + np.float32(t) * a1
    rgb_pre = np.float32(1.0 - t) * (src[..., :3].astype(np.float32) * a0) + np.float32(t) * (
        dst[..., :3].astype(np.float32) * a1
    )
    rgb = np.where(alpha > np.float32(1e-4), rgb_pre / np.maximum(alpha, np.float32(1e-4)), dst[..., :3])
    out = np.empty_like(dst)
    out[..., :3] = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    out[..., 3:4] = np.clip(np.rint(alpha * np.float32(255.0)), 0, 255).astype(np.uint8)
    return out


class VoiceIndicator:
    """Show voice state without occupying terminal cells."""

    def __init__(self, configured_mode: str, vad_threshold: int, terminal_lock=None):
        self.configured_mode = configured_mode
        self.mode = "none"
        self.cols = 80
        self.rows = 24
        self.xpixel = 0
        self.ypixel = 0
        self.pending_input = b""
        self.energy = 0
        self.threshold = vad_threshold
        self._smoothed_energy = 0.0
        base_id = secrets.randbelow(2**31 - 1) + 1
        self._image_id = base_id
        self._image_ids = (base_id, base_id + 1)
        self._active_image_id: int | None = None
        self._placement_id = 1
        self._graphics_visible = False
        self._native_loop_active = False
        self._anim_frame = 0
        self._typing_until = 0.0
        self._alternate_screen = False
        self._control_tail = b""
        self._active = False
        self._current_state: VoiceState | None = None
        self._last_rgba: NDArray[np.uint8] | None = None
        self._transition_from: NDArray[np.uint8] | None = None
        self._transition_to: NDArray[np.uint8] | None = None
        self._transition_step = 0
        self._last_live_render = 0.0
        self._needs_repin = False
        self._scroll_started_at = 0.0
        self._scroll_settled_at = 0.0
        self._frame_cache: dict[tuple[VoiceState, int, int], tuple[NDArray[np.uint8], list[bytes]]] = {}
        self._lock = terminal_lock or threading.RLock()

    def select_mode(self, tty_available: bool) -> None:
        with self._lock:
            configured = self.configured_mode.lower()
            if configured not in ("auto", "kitty", "none"):
                logger.warning(f"Unknown overlay mode {configured!r}; using auto")
                configured = "auto"
            if configured == "none" or not tty_available:
                self.mode = "none"
            elif os.environ.get("TMUX"):
                self.mode = "cursor"
            elif configured == "kitty" or self._probe_graphics_support():
                self.mode = "graphics"
            else:
                self.mode = "cursor"

    def take_pending_input(self) -> bytes:
        with self._lock:
            pending, self.pending_input = self.pending_input, b""
            return pending

    def _pixel_size(self) -> tuple[int, int]:
        if self.xpixel > 0 and self.ypixel > 0 and self.cols > 0 and self.rows > 0:
            w = min(128, max(32, (self.xpixel // self.cols) * 2))
            h = min(128, max(32, self.ypixel // self.rows))
            return (w, h)
        return (48, 48)

    def resize(self, cols: int, xpixel: int = 0, ypixel: int = 0, rows: int | None = None) -> None:
        with self._lock:
            old_cols = self.cols
            old_size = self._pixel_size()
            self.cols = cols
            self.xpixel = xpixel
            self.ypixel = ypixel
            if rows is not None:
                self.rows = rows
            new_size = self._pixel_size()
            if self.mode != "graphics" or not self._graphics_visible:
                return
            if self.cols < 2 or self._alternate_screen or time.monotonic() < self._typing_until:
                self._delete_graphics()
                return
            if new_size != old_size:
                self._transition_step = 0
                self._transition_from = None
                self._transition_to = None
                self._native_loop_active = False
                self._needs_repin = False
                if self._current_state is not None:
                    self._render_graphics(self._current_state, force_reupload=True)
            elif self.cols != old_cols:
                self._repin_graphics()

    def update_volume(self, energy: int, threshold: int) -> None:
        with self._lock:
            self.energy = energy
            self.threshold = threshold

    def render(self, state: VoiceState | str | None) -> None:
        with self._lock:
            state = VoiceState(state) if state is not None else None
            self._active = state is not None
            if state is None:
                self._typing_until = 0.0
            if self.mode == "cursor":
                self._render_cursor(state)
            elif self.mode == "graphics":
                self._render_graphics(state)

    def user_started_typing(self, active: bool | None = None) -> None:
        with self._lock:
            is_active = self._active if active is None else active
            if self.mode == "graphics" and is_active:
                self._typing_until = time.monotonic() + 0.6
                self._delete_graphics()
            elif self.mode == "cursor" and is_active:
                self._typing_until = time.monotonic() + 0.6
                self._render_cursor(VoiceState.TYPING)

    def tick(self, state: VoiceState | str | None) -> None:
        with self._lock:
            state = VoiceState(state) if state is not None else None
            if self.mode == "graphics":
                self._render_graphics(state, from_tick=True)
            elif self.mode == "cursor" and self._typing_until and time.monotonic() >= self._typing_until:
                self._typing_until = 0.0
                self._render_cursor(state)

    def track_output(self, data: bytes) -> bool:
        with self._lock:
            stream = self._control_tail + data
            events: list[tuple[int, int, str, bytes | None]] = []
            for match in _ALT_SCREEN_RE.finditer(stream):
                params = set(match.group(1).split(b";"))
                if params & {b"1049", b"1047", b"47"}:
                    events.append((match.start(), match.end(), "alt", match.group(2)))
            for match in _ERASE_DISPLAY_RE.finditer(stream):
                params = set(match.group(1).split(b";"))
                if params & {b"2", b"3"}:
                    events.append((match.start(), match.end(), "clear", None))
            for match in _FULL_RESET_RE.finditer(stream):
                events.append((match.start(), match.end(), "reset", None))
            events.sort(key=lambda item: item[0])

            last_end = 0
            needs_redraw = False
            for _, end, kind, arg in events:
                last_end = end
                if kind == "alt":
                    entering = arg == b"h"
                    if entering != self._alternate_screen:
                        self._alternate_screen = entering
                        if entering:
                            if self.mode == "graphics":
                                self._delete_graphics()
                            needs_redraw = False
                        else:
                            if self.mode == "graphics":
                                self._invalidate_graphics()
                            needs_redraw = True
                elif kind == "clear":
                    if self.mode == "graphics":
                        self._invalidate_graphics()
                    needs_redraw = True
                elif kind == "reset":
                    self._alternate_screen = False
                    if self.mode == "graphics":
                        self._invalidate_graphics()
                    needs_redraw = True

            if (
                self.mode == "graphics"
                and self._graphics_visible
                and not self._alternate_screen
                and not needs_redraw
                and b"\n" in data
            ):
                now = time.monotonic()
                if not self._needs_repin:
                    self._scroll_started_at = now
                self._needs_repin = True
                self._scroll_settled_at = now + _SCROLL_SETTLE_DELAY

            self._control_tail = stream[last_end:][-32:]
            return needs_redraw

    def restore(self) -> None:
        with self._lock:
            self._active = False
            self._typing_until = 0.0
            self._reset_render_state()
            if self.mode == "graphics":
                self._delete_graphics()
            elif self.mode == "cursor":
                sys.stdout.buffer.write(CURSOR_RESET)
                sys.stdout.buffer.flush()

    def _probe_graphics_support(self, timeout: float = 0.25) -> bool:
        image_id = str(self._image_id).encode()
        query = b"\033_Gi=" + image_id + b",s=1,v=1,a=q,t=d,f=24;AAAA\033\\\033[c"
        sys.stdout.buffer.write(self._terminal_sequence(query))
        sys.stdout.buffer.flush()

        response = bytearray()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                ready, _, _ = select.select([sys.stdin.fileno()], [], [], remaining)
            except InterruptedError:
                continue
            if not ready:
                break
            try:
                chunk = os.read(sys.stdin.fileno(), 1024)
            except InterruptedError:
                continue
            if not chunk:
                break
            response.extend(chunk)
            if _DEVICE_ATTRIBUTES_RESPONSE.search(response):
                break

        graphics_response = re.compile(_GRAPHICS_RESPONSE.replace(b"{image_id}", image_id))
        graphics_match = graphics_response.search(response)
        attributes_match = _DEVICE_ATTRIBUTES_RESPONSE.search(response)
        supported = bool(graphics_match and (not attributes_match or graphics_match.start() < attributes_match.start()))

        pending = graphics_response.sub(b"", bytes(response))
        self.pending_input += _DEVICE_ATTRIBUTES_RESPONSE.sub(b"", pending)
        return supported

    @staticmethod
    def _terminal_sequence(sequence: bytes) -> bytes:
        if os.environ.get("TMUX"):
            # tmux passthrough requires every embedded escape byte to be doubled.
            return b"\033Ptmux;" + sequence.replace(b"\033", b"\033\033") + b"\033\\"
        return sequence

    def _render_cursor(self, state: VoiceState | None) -> None:
        if state is None:
            sequence = CURSOR_RESET
        else:
            color = _STATE_COLORS.get(state, _STATE_COLORS[VoiceState.IDLE])
            sequence = f"\033]12;#{color[0]:02x}{color[1]:02x}{color[2]:02x}\a".encode() + _CURSOR_SHAPES.get(
                state, CURSOR_RESET
            )
        sys.stdout.buffer.write(sequence)
        sys.stdout.buffer.flush()

    def _reset_render_state(self) -> None:
        self._current_state = None
        self._last_rgba = None
        self._transition_from = None
        self._transition_to = None
        self._transition_step = 0

    def _invalidate_graphics(self) -> None:
        self._graphics_visible = False
        self._native_loop_active = False
        self._active_image_id = None
        self._needs_repin = False
        self._transition_step = 0
        self._transition_from = None
        self._transition_to = None

    def _next_image_pair(self) -> tuple[int, int | None]:
        prev_id = self._active_image_id if self._graphics_visible else None
        next_id = self._image_ids[1] if self._active_image_id == self._image_ids[0] else self._image_ids[0]
        return next_id, prev_id

    def _update_smoothed_energy(self) -> float:
        threshold = max(1, self.threshold)
        raw_energy = min(1.0, max(0.0, (self.energy - threshold) / (threshold * 6.0)))
        self._smoothed_energy = 0.4 * raw_energy + 0.6 * self._smoothed_energy
        return self._smoothed_energy

    def _get_loop_animation(self, state: VoiceState, w: int, h: int) -> tuple[NDArray[np.uint8], list[bytes]]:
        key = (state, w, h)
        cached = self._frame_cache.get(key)
        if cached is not None:
            return cached
        frames_rgba = [
            _render_sdf_rgba(state, w, h, idx, total_frames=_LOOP_FRAME_COUNT) for idx in range(_LOOP_FRAME_COUNT)
        ]
        encoded = [_compress_frame(frame) for frame in frames_rgba]
        entry = (frames_rgba[0], encoded)
        self._frame_cache[key] = entry
        return entry

    def _target_rgba(self, state: VoiceState, w: int, h: int) -> NDArray[np.uint8]:
        if state in _LOOPING_STATES:
            first_rgba, _ = self._get_loop_animation(state, w, h)
            return first_rgba
        energy = self._update_smoothed_energy()
        return _render_sdf_rgba(state, w, h, self._anim_frame, energy=energy, total_frames=_LOOP_FRAME_COUNT)

    def _graphics_delete_sequence(self, image_id: int | None = None) -> bytes:
        target_id = image_id if image_id is not None else (self._active_image_id or self._image_id)
        return _encode_kitty_command(f"a=d,d=I,i={target_id},p={self._placement_id},q=2")

    def _delete_graphics(self) -> None:
        if not self._graphics_visible:
            return
        sys.stdout.buffer.write(self._terminal_sequence(self._graphics_delete_sequence()))
        sys.stdout.buffer.flush()
        self._invalidate_graphics()

    def _place_sequence(self, image_id: int) -> bytes:
        col = max(1, self.cols - 1)
        return (
            f"\0337\033[1;{col}H".encode()
            + _encode_kitty_command(f"a=p,i={image_id},p={self._placement_id},c=2,r=1,C=1,z=1,q=2")
            + b"\0338"
        )

    def _write_graphics_swap(
        self,
        upload: bytes,
        next_id: int,
        prev_id: int | None,
        *,
        start_loop: bool = False,
    ) -> None:
        sync_parts = [_SYNC_START, self._place_sequence(next_id)]
        if start_loop:
            sync_parts.append(_encode_kitty_command(f"a=a,i={next_id},s=3,v=1,q=2"))
        if prev_id is not None:
            sync_parts.append(self._graphics_delete_sequence(prev_id))
        sync_parts.append(_SYNC_END)
        sys.stdout.buffer.write(self._terminal_sequence(upload + b"".join(sync_parts)))
        sys.stdout.buffer.flush()
        self._active_image_id = next_id
        self._graphics_visible = True
        self._needs_repin = False

    def _repin_graphics(self, now: float | None = None) -> None:
        if not self._graphics_visible:
            return
        target_id = self._active_image_id or self._image_id
        seq = _SYNC_START + self._place_sequence(target_id) + _SYNC_END
        sys.stdout.buffer.write(self._terminal_sequence(seq))
        sys.stdout.buffer.flush()
        self._needs_repin = False
        self._scroll_started_at = time.monotonic() if now is None else now

    def _swap_single_frame(self, rgba: NDArray[np.uint8], w: int, h: int) -> None:
        next_id, prev_id = self._next_image_pair()
        payload = _compress_frame(rgba)
        upload = _encode_kitty_command(f"a=t,f=32,o=z,s={w},v={h},i={next_id},q=2", payload)
        self._write_graphics_swap(upload, next_id, prev_id, start_loop=False)
        self._last_rgba = rgba
        self._native_loop_active = False

    def _commit_listening_frame(self, w: int, h: int, now: float) -> None:
        energy = self._update_smoothed_energy()
        phase = self._anim_frame
        self._anim_frame += 1
        rgba = _render_sdf_rgba(VoiceState.LISTENING, w, h, phase, energy=energy, total_frames=_LOOP_FRAME_COUNT)
        self._swap_single_frame(rgba, w, h)
        self._last_live_render = now

    def _commit_state_graphics(self, state: VoiceState, w: int, h: int, now: float) -> None:
        if state in _LOOPING_STATES:
            first_rgba, b64_frames = self._get_loop_animation(state, w, h)
            next_id, prev_id = self._next_image_pair()
            upload_parts = [_encode_kitty_command(f"a=t,f=32,o=z,s={w},v={h},i={next_id},q=2", b64_frames[0])]
            for b64_frame in b64_frames[1:]:
                upload_parts.append(
                    _encode_kitty_command(
                        f"a=f,f=32,o=z,s={w},v={h},i={next_id},z={_FRAME_DURATION_MS},q=2",
                        b64_frame,
                        frame_continuation=True,
                    )
                )
            upload_parts.append(_encode_kitty_command(f"a=a,i={next_id},r=1,z={_FRAME_DURATION_MS},q=2"))
            self._write_graphics_swap(b"".join(upload_parts), next_id, prev_id, start_loop=True)
            self._last_rgba = first_rgba
            self._native_loop_active = True
            return

        self._commit_listening_frame(w, h, now)

    def _render_graphics(
        self,
        state: VoiceState | None,
        *,
        from_tick: bool = False,
        force_reupload: bool = False,
    ) -> None:
        now = time.monotonic()
        if state is None:
            self._reset_render_state()
            self._delete_graphics()
            return

        if self._typing_until and now >= self._typing_until:
            self._typing_until = 0.0

        if self.cols < 2 or self._alternate_screen or now < self._typing_until:
            self._delete_graphics()
            return

        w, h = self._pixel_size()
        target_changed = state != self._current_state

        if force_reupload or not self._graphics_visible:
            self._transition_step = 0
            self._transition_from = None
            self._transition_to = None
            self._current_state = state
            self._commit_state_graphics(state, w, h, now)
            return

        if target_changed:
            prev_rgba = self._last_rgba
            target_rgba = self._target_rgba(state, w, h)
            self._current_state = state
            if prev_rgba is not None and prev_rgba.shape == target_rgba.shape:
                self._transition_from = prev_rgba
                self._transition_to = target_rgba
                self._transition_step = 1
                self._native_loop_active = False
                blended = _crossfade_rgba(prev_rgba, target_rgba, 1.0 / _TRANSITION_STEPS)
                self._swap_single_frame(blended, w, h)
                return
            self._transition_step = 0
            self._transition_from = None
            self._transition_to = None
            self._commit_state_graphics(state, w, h, now)
            return

        if not from_tick:
            if self._needs_repin:
                self._repin_graphics(now)
            return

        if self._transition_step > 0 and self._transition_from is not None and self._transition_to is not None:
            self._transition_step += 1
            if self._transition_step < _TRANSITION_STEPS:
                blended = _crossfade_rgba(
                    self._transition_from,
                    self._transition_to,
                    self._transition_step / _TRANSITION_STEPS,
                )
                self._swap_single_frame(blended, w, h)
            else:
                self._transition_step = 0
                self._transition_from = None
                self._transition_to = None
                self._commit_state_graphics(state, w, h, now)
            return

        if state == VoiceState.LISTENING:
            if now - self._last_live_render >= _LIVE_INTERVAL:
                self._commit_listening_frame(w, h, now)
            return

        if self._native_loop_active:
            if self._needs_repin and (
                now >= self._scroll_settled_at or now - self._scroll_started_at >= _MAX_SCROLL_REPIN_INTERVAL
            ):
                self._repin_graphics(now)
            return

        self._commit_state_graphics(state, w, h, now)
