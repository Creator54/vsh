import codecs
import json
import os
import select
import shutil
import subprocess
import threading
from collections.abc import Callable

from loguru import logger


class JsonStreamDecoder:
    def __init__(self):
        self._buffer = ""
        self._decoder = json.JSONDecoder()

    def feed(self, chunk: str) -> list:
        self._buffer += chunk
        values = []
        while self._buffer:
            self._buffer = self._buffer.lstrip()
            if not self._buffer:
                break
            try:
                value, end = self._decoder.raw_decode(self._buffer)
            except json.JSONDecodeError as error:
                if "\n" in self._buffer[error.pos :]:
                    _, self._buffer = self._buffer.split("\n", 1)
                    continue
                if len(self._buffer) > 16 * 1024 * 1024:
                    self._buffer = ""
                break
            values.append(value)
            self._buffer = self._buffer[end:]
        return values


class PipeWireState:
    def __init__(self):
        self._default_source = None
        self._sources = {}

    @property
    def mic_muted(self) -> bool | None:
        for source in self._sources.values():
            if source.get("name") == self._default_source:
                val = source.get("muted")
                return val if isinstance(val, bool) else None
        return None

    def update(self, objects) -> bool | None:
        if not isinstance(objects, list):
            return self.mic_muted

        for item in objects:
            if not isinstance(item, dict):
                continue
            object_id = item.get("id")
            if item.get("type") == "PipeWire:Interface:Metadata":
                self._update_metadata(item.get("metadata"))

            info = item.get("info")
            if info is None and isinstance(object_id, int):
                self._sources.pop(object_id, None)
                continue
            if not isinstance(info, dict) or not isinstance(object_id, int):
                continue
            props = info.get("props")
            if isinstance(props, dict) and props.get("media.class") == "Audio/Source":
                source = self._sources.setdefault(object_id, {})
                if isinstance(props.get("node.name"), str):
                    source["name"] = props["node.name"]

            source = self._sources.get(object_id)
            if source is not None:
                muted = self._props_mute(info.get("params"))
                if muted is not None:
                    source["muted"] = muted

        return self.mic_muted

    def _update_metadata(self, entries):
        if not isinstance(entries, list):
            return
        for entry in entries:
            if not isinstance(entry, dict) or entry.get("key") != "default.audio.source":
                continue
            value = entry.get("value")
            if isinstance(value, str):
                try:
                    value = json.loads(value)
                except json.JSONDecodeError:
                    value = None
            self._default_source = value.get("name") if isinstance(value, dict) else None

    @staticmethod
    def _props_mute(params) -> bool | None:
        if not isinstance(params, dict):
            return None
        props = params.get("Props")
        if not isinstance(props, list):
            return None
        for prop in props:
            if isinstance(prop, dict):
                val = prop.get("mute")
                if isinstance(val, bool):
                    return val
        return None


class PipeWireMicMonitor(threading.Thread):
    def __init__(self, callback: Callable[[bool | None], None]):
        super().__init__(name="PipeWireMicMonitor", daemon=True)
        self._callback = callback
        self._command = shutil.which("pw-dump")
        self._stop_event = threading.Event()
        self._process_lock = threading.Lock()
        self._process = None
        self._wakeup_w: int | None = None

    @property
    def available(self) -> bool:
        return self._command is not None

    def _emit(self, value: bool | None) -> None:
        try:
            self._callback(value)
        except Exception as error:
            logger.debug("PipeWire microphone state callback failed: {}", error)

    def stop(self):
        self._stop_event.set()
        with self._process_lock:
            process = self._process
            if self._wakeup_w is not None:
                try:
                    os.write(self._wakeup_w, b"\x00")
                except OSError:
                    pass
        if process and process.poll() is None:
            try:
                process.terminate()
            except OSError:
                pass

    @staticmethod
    def _reap(process):
        if process is None:
            return
        if process.poll() is None:
            try:
                process.terminate()
            except OSError:
                pass
        try:
            process.wait(timeout=1)
        except subprocess.TimeoutExpired:
            try:
                process.kill()
            except OSError:
                pass
            try:
                process.wait()
            except OSError:
                pass
        close = getattr(getattr(process, "stdout", None), "close", None)
        if callable(close):
            try:
                close()
            except (OSError, ValueError):
                pass

    @staticmethod
    def _stdout_fd(stdout) -> int | None:
        fileno = getattr(stdout, "fileno", None)
        if not callable(fileno):
            return None
        try:
            fd = fileno()
        except (OSError, ValueError):
            return None
        return fd if isinstance(fd, int) and fd >= 0 else None

    def run(self):
        if not self._command:
            self._emit(None)
            return

        last_state = object()
        while not self._stop_event.is_set():
            decoder = JsonStreamDecoder()
            state = PipeWireState()
            process = None
            wakeup_r, wakeup_w = os.pipe()
            try:
                with self._process_lock:
                    if self._stop_event.is_set():
                        break
                    self._wakeup_w = wakeup_w
                process = subprocess.Popen(
                    [self._command, "--monitor"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    bufsize=1,
                )
                with self._process_lock:
                    self._process = process
                    stopped = self._stop_event.is_set()
                if stopped:
                    continue
                if process.stdout is None:
                    raise OSError("pw-dump stdout is unavailable")

                def handle_chunk(chunk: str, doc_decoder=decoder, pipewire_state=state) -> None:
                    nonlocal last_state
                    for document in doc_decoder.feed(chunk):
                        current = pipewire_state.update(document)
                        if current != last_state:
                            last_state = current
                            self._emit(current)

                stdout_fd = self._stdout_fd(process.stdout)
                if stdout_fd is not None:
                    text_decoder = codecs.getincrementaldecoder("utf-8")("replace")
                    while not self._stop_event.is_set():
                        try:
                            ready, _, _ = select.select([stdout_fd, wakeup_r], [], [])
                        except InterruptedError:
                            continue
                        if wakeup_r in ready or self._stop_event.is_set():
                            break
                        if stdout_fd in ready:
                            try:
                                raw = os.read(stdout_fd, 4096)
                            except InterruptedError:
                                continue
                            if not raw:
                                trailing = text_decoder.decode(b"", final=True)
                                if trailing:
                                    handle_chunk(trailing)
                                break
                            handle_chunk(text_decoder.decode(raw))
                else:
                    for line in process.stdout:
                        if self._stop_event.is_set():
                            break
                        handle_chunk(line)
            except (OSError, ValueError) as error:
                if not self._stop_event.is_set():
                    logger.debug("PipeWire microphone monitor unavailable: {}", error)
            finally:
                with self._process_lock:
                    if self._process is process:
                        self._process = None
                    self._wakeup_w = None
                    for fd in (wakeup_r, wakeup_w):
                        try:
                            os.close(fd)
                        except OSError:
                            pass
                self._reap(process)

            if self._stop_event.wait(1):
                break
            if last_state is not None:
                last_state = None
                self._emit(None)
