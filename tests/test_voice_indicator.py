import re
import threading
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from vsh.core.voice_indicator import CURSOR_RESET, VoiceIndicator, _encode_kitty_command, _render_sdf_rgba
from vsh.core.voice_input import VoiceState


@pytest.mark.parametrize(
    ("state", "expected"),
    [
        (None, CURSOR_RESET),
        (VoiceState.MUTED, b"\033]12;#ff8232\a\033[4 q"),
        (VoiceState.IDLE, b"\033]12;#00d2ff\a\033[6 q"),
        (VoiceState.LISTENING, b"\033]12;#ff00b4\a\033[1 q"),
        (VoiceState.TRANSCRIBING, b"\033]12;#00d2ff\a\033[3 q"),
        (VoiceState.THINKING, b"\033]12;#ffae00\a\033[4 q"),
        (VoiceState.TYPING, b"\033]12;#32dc64\a\033[6 q"),
        (VoiceState.SPEAKING, b"\033]12;#32dc64\a\033[5 q"),
    ],
)
def test_cursor_sequences_remain_exact(state, expected):
    indicator = VoiceIndicator("auto", 1000)
    indicator.mode = "cursor"
    output = MagicMock()

    with patch("sys.stdout") as stdout:
        stdout.buffer = output
        indicator.render(state)

    output.write.assert_called_once_with(expected)


def test_tmux_graphics_passthrough_remains_exact():
    sequence = b"\033_Gi=1;AAAA\033\\"

    with patch.dict("os.environ", {"TMUX": "/tmp/tmux"}):
        wrapped = VoiceIndicator._terminal_sequence(sequence)

    assert wrapped == b"\033Ptmux;\033\033_Gi=1;AAAA\033\033\\\033\\"


def test_restore_waits_for_inflight_graphics_render_and_writes_last():
    indicator = VoiceIndicator("kitty", 1000)
    indicator.mode = "graphics"
    render_started = threading.Event()
    release_render = threading.Event()
    restored = threading.Event()
    writes = []

    class BlockingOutput:
        def write(self, data):
            writes.append(data)
            if len(writes) == 1:
                render_started.set()
                assert release_render.wait(timeout=1)

        def flush(self):
            pass

    with patch("sys.stdout") as stdout:
        stdout.buffer = BlockingOutput()
        renderer = threading.Thread(target=indicator.render, args=(VoiceState.IDLE,))
        restorer = threading.Thread(target=lambda: (indicator.restore(), restored.set()))
        renderer.start()
        assert render_started.wait(timeout=1)
        restorer.start()
        assert not restored.wait(timeout=0.1)
        release_render.set()
        renderer.join(timeout=1)
        restorer.join(timeout=1)

    assert restored.is_set()
    assert b"a=d,d=I" in writes[-1]
    assert not indicator._graphics_visible


def test_select_mode_uses_cursor_in_tmux():
    indicator = VoiceIndicator("kitty", 1000)

    with (
        patch.dict("os.environ", {"TMUX": "/tmp/tmux-1000/default,1,0"}),
        patch.object(indicator, "_probe_graphics_support") as probe,
    ):
        indicator.select_mode(True)

    assert indicator.mode == "cursor"
    probe.assert_not_called()


def test_track_output_handles_multiparam_csi_and_tail_slicing():
    indicator = VoiceIndicator("kitty", 1000)
    indicator.mode = "graphics"
    indicator._graphics_visible = True
    buf = MagicMock()

    with patch("sys.stdout") as stdout:
        stdout.buffer = buf
        assert indicator.track_output(b"\x1b[?25;1049h") is False
        assert indicator._alternate_screen is True
        assert not indicator._graphics_visible

        buf.reset_mock()
        assert indicator.track_output(b"\x1b[?25;1049l") is True
        assert indicator._alternate_screen is False

        buf.reset_mock()
        indicator._graphics_visible = True
        assert indicator.track_output(b"plain prompt") is False
        buf.write.assert_not_called()


def test_probe_graphics_support_handles_interrupted_error():
    indicator = VoiceIndicator("auto", 1000)
    response = f"\x1b_Gi={indicator._image_id};OK\x1b\\\x1b[?1;2c".encode()
    with (
        patch("sys.stdout") as stdout,
        patch("sys.stdin.fileno", return_value=0),
        patch("select.select", side_effect=[InterruptedError(), ([0], [], [])]),
        patch("os.read", return_value=response),
    ):
        stdout.buffer = MagicMock()
        assert indicator._probe_graphics_support(timeout=0.5) is True


def test_user_started_typing_cursor_requires_active_state():
    indicator = VoiceIndicator("auto", 1000)
    indicator.mode = "cursor"
    buf = MagicMock()

    with patch("sys.stdout") as stdout:
        stdout.buffer = buf
        indicator.user_started_typing()
        buf.write.assert_not_called()

        indicator.render(VoiceState.IDLE)
        buf.reset_mock()
        indicator.user_started_typing()
        buf.write.assert_called_once()
        assert b"#32dc64" in buf.write.call_args.args[0]


def test_pixel_geometry_from_tiocgwinsz_and_fallback():
    indicator = VoiceIndicator("kitty", 1000)
    assert indicator._pixel_size() == (48, 48)

    indicator.resize(160, xpixel=3840, ypixel=2160, rows=48)
    assert indicator._pixel_size() == (48, 45)

    indicator.resize(60, xpixel=3840, ypixel=2160, rows=20)
    assert indicator._pixel_size() == (128, 108)

    indicator.resize(80, xpixel=640, ypixel=480, rows=24)
    assert indicator._pixel_size() == (32, 32)

    indicator.resize(80, xpixel=0, ypixel=480, rows=24)
    assert indicator._pixel_size() == (48, 48)


def test_sdf_frames_anti_aliased_and_aspect_corrected():
    for state in VoiceState:
        rgba = _render_sdf_rgba(state, 48, 48, 3, energy=0.6)
        assert rgba.shape == (48, 48, 4)
        assert rgba.dtype == np.uint8
        alpha = rgba[..., 3]
        assert np.any((alpha > 0) & (alpha < 255))

    idle_rect = _render_sdf_rgba(VoiceState.IDLE, 64, 32, 0)
    ys, xs = np.where(idle_rect[..., 3] > 128)
    assert abs(int(xs.max() - xs.min()) - int(ys.max() - ys.min())) <= 1


@pytest.mark.parametrize(
    "state",
    [
        VoiceState.MUTED,
        VoiceState.IDLE,
        VoiceState.TRANSCRIBING,
        VoiceState.THINKING,
        VoiceState.TYPING,
        VoiceState.SPEAKING,
    ],
)
def test_looping_states_use_native_animation_and_zero_byte_steady_tick(state):
    indicator = VoiceIndicator("kitty", 1000)
    indicator.mode = "graphics"
    buf = MagicMock()

    with patch("sys.stdout") as stdout:
        stdout.buffer = buf
        indicator.render(state)
        written = b"".join(call.args[0] for call in buf.write.call_args_list)
        assert b"a=t,f=32,o=z,s=48,v=48" in written
        assert b"a=f,f=32,o=z,s=48,v=48" in written
        assert b"z=45" in written
        assert b"r=1,z=45" in written
        assert b"a=p" in written
        assert b"s=3,v=1" in written
        assert b"\033[?2026h" in written
        assert b"\033[?2026l" in written
        assert b"\0337\033[1;79H" in written
        assert b"\0338" in written
        assert b"\033[?25l" not in written
        assert b"\033[?25h" not in written

        buf.reset_mock()
        indicator.tick(state)
        indicator.tick(state)
        buf.write.assert_not_called()


def test_looping_frame_cache_reuses_compressed_frames_on_reentry():
    indicator = VoiceIndicator("kitty", 1000)
    indicator.mode = "graphics"
    buf = MagicMock()

    with (
        patch("sys.stdout") as stdout,
        patch("vsh.core.voice_indicator._render_sdf_rgba", wraps=_render_sdf_rgba) as spy,
    ):
        stdout.buffer = buf
        indicator.render(VoiceState.IDLE)
        first_calls = spy.call_count
        indicator.render(None)
        indicator.render(VoiceState.IDLE)
        assert spy.call_count == first_calls


def test_state_transition_crossfades_over_three_steps_then_commits_loop():
    indicator = VoiceIndicator("kitty", 1000)
    indicator.mode = "graphics"
    buf = MagicMock()

    with patch("sys.stdout") as stdout:
        stdout.buffer = buf
        indicator.render(VoiceState.IDLE)
        id0 = indicator._active_image_id

        buf.reset_mock()
        indicator.render(VoiceState.THINKING)
        step1 = buf.write.call_args.args[0]
        id1 = indicator._active_image_id
        assert id1 != id0
        assert b"a=t" in step1
        assert b"a=f" not in step1
        assert step1.index(b"a=p") < step1.index(f"a=d,d=I,i={id0}".encode())
        assert b"\033[?2026h" in step1 and b"\033[?2026l" in step1

        buf.reset_mock()
        indicator.tick(VoiceState.THINKING)
        step2 = buf.write.call_args.args[0]
        id2 = indicator._active_image_id
        assert id2 == id0
        assert b"a=f" not in step2
        assert step2.index(b"a=p") < step2.index(f"a=d,d=I,i={id1}".encode())

        buf.reset_mock()
        indicator.tick(VoiceState.THINKING)
        step3 = buf.write.call_args.args[0]
        id3 = indicator._active_image_id
        assert id3 == id1
        assert b"a=f" in step3
        assert b"s=3,v=1" in step3
        assert step3.index(b"a=p") < step3.index(f"a=d,d=I,i={id2}".encode())

        buf.reset_mock()
        indicator.tick(VoiceState.THINKING)
        buf.write.assert_not_called()


def test_listening_ema_energy_and_throttled_live_updates():
    indicator = VoiceIndicator("kitty", 1000)
    indicator.mode = "graphics"
    buf = MagicMock()
    clock = [10.0]

    with patch("sys.stdout") as stdout, patch("time.monotonic", side_effect=lambda: clock[0]):
        stdout.buffer = buf
        indicator.update_volume(7000, 1000)
        indicator.render(VoiceState.LISTENING)
        e1 = indicator._smoothed_energy
        assert 0.0 < e1 < 1.0

        buf.reset_mock()
        clock[0] = 10.01
        indicator.tick(VoiceState.LISTENING)
        buf.write.assert_not_called()

        clock[0] = 10.05
        indicator.tick(VoiceState.LISTENING)
        e2 = indicator._smoothed_energy
        assert e1 < e2 < 1.0
        written = buf.write.call_args.args[0]
        assert b"a=t,f=32,o=z" in written
        assert b"a=p" in written
        assert b"a=d,d=I" in written
        assert written.index(b"a=p") < written.index(b"a=d,d=I")

        clock[0] = 10.10
        indicator.tick(VoiceState.LISTENING)
        assert e2 < indicator._smoothed_energy <= 1.0


def test_resize_repins_on_cols_change_and_reuploads_on_pixel_size_change():
    indicator = VoiceIndicator("kitty", 1000)
    indicator.mode = "graphics"
    indicator.resize(80, xpixel=1920, ypixel=1080, rows=24)
    buf = MagicMock()

    with patch("sys.stdout") as stdout:
        stdout.buffer = buf
        indicator.render(VoiceState.IDLE)
        first_id = indicator._active_image_id

        buf.reset_mock()
        indicator.resize(100, xpixel=2400, ypixel=1080, rows=24)
        repin = buf.write.call_args.args[0]
        assert b"a=t" not in repin
        assert b"a=p" in repin
        assert b"\0337\033[1;99H" in repin
        assert indicator._active_image_id == first_id

        buf.reset_mock()
        indicator.resize(100, xpixel=4000, ypixel=2400, rows=24)
        reupload = buf.write.call_args.args[0]
        assert b"a=t,f=32,o=z,s=80,v=100" in reupload
        assert reupload.index(b"a=p") < reupload.index(f"a=d,d=I,i={first_id}".encode())


def test_track_output_clear_reset_and_scroll_repin():
    indicator = VoiceIndicator("kitty", 1000)
    indicator.mode = "graphics"
    buf = MagicMock()
    clock = [10.0]

    with patch("sys.stdout") as stdout, patch("time.monotonic", side_effect=lambda: clock[0]):
        stdout.buffer = buf
        indicator.render(VoiceState.IDLE)

        buf.reset_mock()
        assert indicator.track_output(b"line1\n") is False
        clock[0] = 10.01
        indicator.tick(VoiceState.IDLE)
        buf.write.assert_not_called()

        clock[0] = 10.06
        indicator.tick(VoiceState.IDLE)
        repin = buf.write.call_args.args[0]
        assert b"a=p" in repin
        assert b"a=t" not in repin

    for seq in (b"\x1b[2J", b"\x1b[3J", b"\x1bc"):
        indicator._graphics_visible = True
        indicator._alternate_screen = True
        assert indicator.track_output(seq) is True
        assert not indicator._graphics_visible
        if seq == b"\x1bc":
            assert not indicator._alternate_screen


def test_chunked_kitty_encoding_over_4096_bytes():
    payload = b"A" * 9000
    encoded_t = _encode_kitty_command("a=t,f=32,o=z,s=128,v=128,i=7,q=2", payload)
    parts_t = re.findall(rb"\x1b_G([^;]+);([^\x1b]*)\x1b\\", encoded_t)
    assert len(parts_t) == 3
    assert b"m=1" in parts_t[0][0] and b"a=t" in parts_t[0][0]
    assert parts_t[1][0] == b"m=1,q=2"
    assert parts_t[2][0] == b"m=0,q=2"
    assert b"".join(chunk for _, chunk in parts_t) == payload

    encoded_f = _encode_kitty_command("a=f,f=32,o=z,s=128,v=128,i=7,z=45,q=2", payload, frame_continuation=True)
    parts_f = re.findall(rb"\x1b_G([^;]+);([^\x1b]*)\x1b\\", encoded_f)
    assert len(parts_f) == 3
    assert parts_f[1][0] == b"a=f,m=1,q=2"
    assert parts_f[2][0] == b"a=f,m=0,q=2"

    indicator = VoiceIndicator("kitty", 1000)
    indicator.mode = "graphics"
    indicator.resize(80, xpixel=5120, ypixel=3072, rows=24)
    buf = MagicMock()
    with patch("sys.stdout") as stdout:
        stdout.buffer = buf
        indicator.render(VoiceState.MUTED)
    written = buf.write.call_args.args[0]
    assert b",m=1;" in written
    assert b",m=0,q=2;" in written
