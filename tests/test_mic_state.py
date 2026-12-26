import threading
from unittest.mock import MagicMock, patch

from vsh.core.mic_state import JsonStreamDecoder, PipeWireMicMonitor, PipeWireState


def _source(source_id, name, muted):
    return {
        "id": source_id,
        "type": "PipeWire:Interface:Node",
        "info": {
            "props": {
                "media.class": "Audio/Source",
                "node.name": name,
            },
            "params": {"Props": [{"mute": muted}]},
        },
    }


def _default_source(name):
    return {
        "id": 41,
        "type": "PipeWire:Interface:Metadata",
        "metadata": [
            {
                "subject": 0,
                "key": "default.audio.source",
                "type": "Spa:String:JSON",
                "value": {"name": name},
            }
        ],
    }


def test_pipewire_state_resolves_the_default_audio_source():
    state = PipeWireState()

    muted = state.update(
        [
            _source(10, "other", False),
            _source(11, "default", True),
            _default_source("default"),
        ]
    )

    assert muted is True


def test_pipewire_state_tracks_param_only_mute_updates():
    state = PipeWireState()
    state.update([_source(11, "default", False), _default_source("default")])

    muted = state.update(
        [
            {
                "id": 11,
                "type": "PipeWire:Interface:Node",
                "info": {"params": {"Props": [{"mute": True}]}},
            }
        ]
    )

    assert muted is True


def test_pipewire_state_tracks_default_source_changes():
    state = PipeWireState()
    state.update(
        [
            _source(11, "built-in", False),
            _source(12, "headset", True),
            _default_source("built-in"),
        ]
    )

    muted = state.update([_default_source("headset")])

    assert muted is True


def test_pipewire_state_returns_unknown_without_a_default_source():
    state = PipeWireState()

    assert state.update([_source(11, "built-in", False)]) is None


def test_json_stream_decoder_handles_split_pipewire_documents():
    decoder = JsonStreamDecoder()

    assert decoder.feed('[{"id": 1') == []
    assert decoder.feed('}]\n[{"id": 2}]\n') == [[{"id": 1}], [{"id": 2}]]


def test_missing_pipewire_monitor_reports_unknown_without_failing():
    states = []
    with patch("vsh.core.mic_state.shutil.which", return_value=None):
        monitor = PipeWireMicMonitor(states.append)

    monitor.run()

    assert not monitor.available
    assert states == [None]


def test_pipewire_monitor_ignores_stdout_closed_during_stop():
    states = []
    with patch("vsh.core.mic_state.shutil.which", return_value="/bin/pw-dump"):
        monitor = PipeWireMicMonitor(states.append)

    class ClosingStream:
        def __iter__(self):
            return self

        def __next__(self):
            monitor._stop_event.set()
            raise ValueError("I/O operation on closed file")

    process = MagicMock(stdout=ClosingStream())
    process.poll.return_value = 0
    with patch("vsh.core.mic_state.subprocess.Popen", return_value=process):
        monitor.run()


def test_pipewire_monitor_stop_catches_process_published_after_stop():
    entered = threading.Event()
    release = threading.Event()

    class Process:
        stdout = iter(())
        returncode = None

        def poll(self):
            return self.returncode

        def terminate(self):
            self.returncode = -15

        def kill(self):
            self.returncode = -9

        def wait(self, timeout=None):
            self.returncode = self.returncode or 0
            return self.returncode

    process = Process()

    def delayed_popen(*_args, **_kwargs):
        entered.set()
        release.wait()
        return process

    with patch("vsh.core.mic_state.shutil.which", return_value="/bin/pw-dump"):
        monitor = PipeWireMicMonitor(lambda _state: None)
    with patch("vsh.core.mic_state.subprocess.Popen", side_effect=delayed_popen):
        monitor.start()
        assert entered.wait(1)
        monitor.stop()
        release.set()
        monitor.join(1)

    assert not monitor.is_alive()
    assert process.returncode is not None


def test_pipewire_state_removes_destroyed_source_when_info_is_null():
    state = PipeWireState()
    assert state.update([_source(11, "usb-mic", True), _default_source("usb-mic")]) is True

    assert state.update([{"id": 11, "type": "PipeWire:Interface:Node", "info": None}]) is None
    assert state.update([_source(12, "usb-mic", False)]) is False


def test_json_stream_decoder_recovers_from_malformed_lines_and_keeps_multiline():
    decoder = JsonStreamDecoder()

    assert decoder.feed("warning: pipewire notice\n") == []
    assert decoder.feed('[\n  {"id": 1}\n') == []
    assert decoder.feed(']\nbad json line\n[{"id": 2}]\n') == [[{"id": 1}], [{"id": 2}]]


def test_pipewire_monitor_stop_wakes_without_closing_stdout_across_threads():
    import os

    read_fd, write_fd = os.pipe()
    stdout = os.fdopen(read_fd, "r", encoding="utf-8")
    closed_by_stop = []

    class LiveProcess:
        def __init__(self):
            self.stdout = stdout
            self.returncode = None

        def poll(self):
            return self.returncode

        def terminate(self):
            closed_by_stop.append("terminated")

        def kill(self):
            self.returncode = -9

        def wait(self, timeout=None):
            self.returncode = self.returncode or 0
            return self.returncode

    process = LiveProcess()
    with patch("vsh.core.mic_state.shutil.which", return_value="/bin/pw-dump"):
        monitor = PipeWireMicMonitor(lambda _state: None)
    with patch("vsh.core.mic_state.subprocess.Popen", return_value=process):
        monitor.start()
        while monitor._wakeup_w is None:
            threading.Event().wait(0.01)
        monitor.stop()
        assert not stdout.closed
        monitor.join(timeout=1)

    os.close(write_fd)
    assert not monitor.is_alive()
    assert "terminated" in closed_by_stop


def test_pipewire_monitor_ignores_callback_exceptions():
    with patch("vsh.core.mic_state.shutil.which", return_value=None):
        monitor = PipeWireMicMonitor(lambda _state: (_ for _ in ()).throw(RuntimeError("boom")))

    monitor.run()
