import os
import signal
import subprocess
import threading


def _bind_prompt_arg(command: str) -> tuple[str, bool]:
    """Rewrite {}, "{}", and '{}' placeholders to positional "$1"."""
    out: list[str] = []
    i, n = 0, len(command)
    in_double = False
    replaced = False
    while i < n:
        ch = command[i]
        if ch == "\\" and i + 1 < n:
            out.append(command[i : i + 2])
            i += 2
        elif ch == "'" and not in_double:
            if command.startswith("'{}'", i):
                out.append('"$1"')
                replaced = True
                i += 4
            else:
                end = command.find("'", i + 1)
                chunk = command[i:] if end == -1 else command[i : end + 1]
                out.append(chunk)
                i += len(chunk)
        elif ch == '"':
            in_double = not in_double
            out.append(ch)
            i += 1
        elif command.startswith("{}", i):
            out.append("$1" if in_double else '"$1"')
            replaced = True
            i += 2
        else:
            out.append(ch)
            i += 1
    return "".join(out), replaced


class CliThinker:
    """Run a command-line tool with the prompt as input."""

    def __init__(self, command: str, timeout: float = 15, **kwargs):
        self.command = command
        self.timeout = timeout
        self._lock = threading.Lock()
        self._cancelled = threading.Event()
        self._process: subprocess.Popen[str] | None = None

    @staticmethod
    def _kill(process: subprocess.Popen) -> None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except OSError:
            pass

    @staticmethod
    def _close_pipes(process: subprocess.Popen) -> None:
        for pipe in (process.stdin, process.stdout, process.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass

    @classmethod
    def _reap(cls, process: subprocess.Popen) -> None:
        try:
            process.wait(timeout=1)
            return
        except (subprocess.TimeoutExpired, OSError):
            pass
        try:
            process.kill()
        except OSError:
            pass
        try:
            process.wait(timeout=1)
        except (subprocess.TimeoutExpired, OSError):
            pass

    def cancel(self) -> None:
        """Cancel the active command and prevent new commands during shutdown."""
        self._cancelled.set()
        with self._lock:
            process = self._process
        if process is not None:
            self._kill(process)
            self._reap(process)
            self._close_pipes(process)

    def ask(self, prompt: str) -> str:
        if not prompt.strip():
            return "I did not catch that."
        if self._cancelled.is_set():
            return ""
        try:
            script, uses_arg = _bind_prompt_arg(self.command)
            if uses_arg:
                cmd_args = ["sh", "-c", script, "vsh", prompt]
                stdin_input: str | None = None
            else:
                cmd_args = ["sh", "-c", script]
                stdin_input = prompt

            process = subprocess.Popen(
                cmd_args,
                shell=False,
                stdin=subprocess.PIPE if stdin_input is not None else subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            with self._lock:
                self._process = process
                cancelled = self._cancelled.is_set()
            if cancelled:
                self._kill(process)
            try:
                stdout, stderr = process.communicate(input=stdin_input, timeout=self.timeout)
            except subprocess.TimeoutExpired:
                self._kill(process)
                try:
                    process.communicate(timeout=1)
                except (subprocess.TimeoutExpired, OSError, ValueError):
                    self._close_pipes(process)
                    self._reap(process)
                return "Command timed out"
            except (OSError, ValueError):
                if self._cancelled.is_set():
                    return ""
                raise
            finally:
                with self._lock:
                    if self._process is process:
                        self._process = None
            if self._cancelled.is_set():
                return ""
            return (stdout or stderr or "").strip()
        except FileNotFoundError:
            return f"Command not found: {self.command}"
        except (subprocess.SubprocessError, ValueError) as e:
            return f"Subprocess error: {e}"
