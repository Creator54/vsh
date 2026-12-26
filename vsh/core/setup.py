import contextlib
import fcntl
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import tomllib
from collections.abc import Callable
from pathlib import Path

from vsh.core.config import _get_config_path


def get_audio_devices():
    import pyaudio

    from vsh.core.audio import no_stderr

    with no_stderr():
        p = None
        try:
            p = pyaudio.PyAudio()
            devices = []
            for i in range(p.get_device_count()):
                info = p.get_device_info_by_index(i)
                if info.get("maxInputChannels", 0) > 0:
                    devices.append((i, info["name"]))
            return devices
        except Exception:
            return []
        finally:
            if p is not None:
                try:
                    p.terminate()
                except Exception:
                    pass


def _keybind_data_from_name(name: str, triggers: list[str] | None = None) -> dict:
    normalized = name.lower().strip()
    if normalized in ("ctrl+\\", "ctrl+\\\\"):
        return {
            "name": "ctrl+\\",
            "triggers": triggers
            or [
                b"\x1c".hex(),
                b"\x1b[92;5u".hex(),
                b"\x1b[92;133u".hex(),
                b"\x1b[28;5u".hex(),
                b"\x1b[28;133u".hex(),
            ],
            "bash": "\\C-\\\\",
            "zsh": "^\\\\",
            "fish": "\\c\\\\",
        }
    if normalized == "ctrl+]":
        return {
            "name": "ctrl+]",
            "triggers": triggers or [b"\x1d".hex(), b"\x1b[93;5u".hex(), b"\x1b[93;133u".hex()],
            "bash": "\\C-]",
            "zsh": "^]",
            "fish": "\\c]",
        }
    if normalized == "ctrl+space":
        return {
            "name": "ctrl+space",
            "triggers": triggers or [b"\x00".hex(), b"\x1b[32;5u".hex(), b"\x1b[32;133u".hex()],
            "bash": "\\C-@",
            "zsh": "^@",
            "fish": "\\c@",
        }
    match = re.fullmatch(r"ctrl\+([a-z])", normalized)
    if match:
        char = match.group(1)
        code = ord(char) - ord("a") + 1
        return {
            "name": f"ctrl+{char}",
            "triggers": triggers
            or [bytes([code]).hex(), f"\x1b[{ord(char)};5u".encode().hex(), f"\x1b[{ord(char)};133u".encode().hex()],
            "bash": f"\\C-{char}",
            "zsh": f"^{char.upper()}",
            "fish": f"\\c{char}",
        }
    return {"name": name, "triggers": triggers or [], "bash": None, "zsh": None, "fish": None}


def capture_keybind():
    import termios
    import tty

    sys.stdout.write("\nPress the key combination you want to use to toggle the microphone...\n")
    sys.stdout.write("      (Press Enter or Esc to cancel)\n")
    sys.stdout.flush()

    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        while True:
            ch = os.read(fd, 32)
            if not ch or ch in (b"\r", b"\n", b"\x1b"):
                return None

            csi_u = re.fullmatch(rb"\x1b\[(\d+);(\d+)u", ch)
            if csi_u:
                codepoint = int(csi_u.group(1))
                modifier = int(csi_u.group(2))
                if ((modifier - 1) & ~(64 | 128)) == 4:
                    if codepoint in (28, 92):
                        return _keybind_data_from_name("ctrl+\\")
                    if codepoint == 93:
                        return _keybind_data_from_name("ctrl+]")
                    if codepoint == 32:
                        return _keybind_data_from_name("ctrl+space")
                    if 97 <= codepoint <= 122:
                        name = f"ctrl+{chr(codepoint)}"
                        if name in ("ctrl+c", "ctrl+d", "ctrl+z"):
                            sys.stdout.write(
                                f"\r\nCannot bind reserved key {name}; press another key or Enter/Esc to cancel.\r\n"
                            )
                            sys.stdout.flush()
                            continue
                        return _keybind_data_from_name(name)

            if ch == b"\x1c":
                return _keybind_data_from_name("ctrl+\\")

            if ch == b"\x1d":
                return _keybind_data_from_name("ctrl+]")

            if ch == b"\x00":
                return _keybind_data_from_name("ctrl+space")

            if len(ch) == 1 and 1 <= ch[0] <= 26 and ch[0] not in (9, 10, 13, 27):
                char = chr(ch[0] + ord("a") - 1)
                name = f"ctrl+{char}"
                if name in ("ctrl+c", "ctrl+d", "ctrl+z"):
                    sys.stdout.write(
                        f"\r\nCannot bind reserved key {name}; press another key or Enter/Esc to cancel.\r\n"
                    )
                    sys.stdout.flush()
                    continue
                return _keybind_data_from_name(name)

            if len(ch) == 1 and 32 <= ch[0] <= 126:
                char = chr(ch[0])
                return _keybind_data_from_name(f"custom ('{char}')", [ch.hex()])

            hex_repr = ch.hex()
            return _keybind_data_from_name(f"custom ({hex_repr})", [hex_repr])
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)


def get_default_rc(shell_path: str) -> str:
    name = os.path.basename(shell_path or "").lower()
    if "fish" in name:
        return "~/.config/fish/config.fish"
    if "zsh" in name:
        return "~/.zshrc"
    if "oil" in name or "osh" in name:
        return "~/.config/oil/oshrc"
    if "sh" in name and "bash" not in name:
        return "~/.profile"
    return "~/.bashrc"


@contextlib.contextmanager
def _locked_file(path: Path):
    target = path.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    lock_path = target.with_name(f"{target.name}.vsh.lock")
    with lock_path.open("a+") as lock:
        os.chmod(lock_path, 0o600)
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield target


@contextlib.contextmanager
def _setup_lock(config_path: Path):
    """Serialize setup transactions across VSH processes."""
    config_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    lock_path = config_path.parent / ".setup.vsh.lock"
    with lock_path.open("a+") as lock:
        os.chmod(lock_path, 0o600)
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _atomic_write_text(path: Path, content: str, default_mode: int = 0o600) -> None:
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else default_mode
    fd, pending = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, text=True)
    pending_path = Path(pending)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.chmod(pending_path, mode)
        os.replace(pending_path, path)
        directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        try:
            pending_path.unlink()
        except FileNotFoundError:
            pass


def _atomic_write_texts(updates: list[tuple[Path, str, int]]) -> None:
    """Publish complete files and roll back failures catchable by this process.

    Process death between replacements can expose a mixed pair; separate files
    cannot be atomically replaced as one filesystem operation.
    """
    staged = []
    snapshots = []
    try:
        for path, content, default_mode in updates:
            existed = path.exists()
            snapshots.append((path, existed, path.read_text() if existed else "", default_mode))
            mode = stat.S_IMODE(path.stat().st_mode) if existed else default_mode
            fd, pending = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, text=True)
            pending_path = Path(pending)
            staged.append((pending_path, path))
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            os.chmod(pending_path, mode)

        replaced = []
        try:
            for staged_pending, path in staged:
                os.replace(staged_pending, path)
                replaced.append(path)
        except BaseException:
            for path, existed, content, default_mode in reversed(snapshots):
                if path not in replaced:
                    continue
                if existed:
                    _atomic_write_text(path, content, default_mode)
                else:
                    path.unlink(missing_ok=True)
            raise

        for directory in {path.parent for _, path in staged}:
            directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        for staged_pending, _ in staged:
            staged_pending.unlink(missing_ok=True)


def _render_shell_rc_bind(target: Path, rc_file: str, keybind_data: dict | None, set_default: bool) -> str | None:
    rc_name = os.path.basename(rc_file).lower()
    is_zsh = "zsh" in rc_name
    is_fish = "fish" in rc_name

    append_cmd = ""
    if keybind_data:
        name = keybind_data["name"]
        if is_zsh:
            binding = keybind_data.get("zsh")
            command = f"bindkey -s '{binding}' 'vsh --voice\\n'\n" if binding else ""
        elif is_fish:
            binding = keybind_data.get("fish")
            command = f"bind {binding} 'vsh --voice; commandline -f repaint'\n" if binding else ""
        else:
            binding = keybind_data.get("bash")
            command = f'bind \'"{binding}":"vsh --voice\\n"\'\n' if binding else ""
        if not command:
            raise ValueError(
                f"Could not auto-generate {('fish' if is_fish else 'zsh' if is_zsh else 'bash')} binding for {name}"
            )
        append_cmd += command

    if set_default:
        if is_fish:
            append_cmd += (
                'if status is-interactive; and isatty 1; and begin; not set -q VSH_ACTIVE_TTY; or test "$VSH_ACTIVE_TTY" != (tty); end\n'
                "    exec vsh\n"
                "end\n"
            )
        else:
            append_cmd += (
                'case $- in *i*) if [ -t 1 ] && [ "${VSH_ACTIVE_TTY:-}" != "$(tty)" ]; then\n    exec vsh\nfi ;; esac\n'
            )

    if not append_cmd:
        return None

    block_start = "# --- vsh configuration start ---"
    block_end = "# --- vsh configuration end ---"
    block = f"\n{block_start}\n{append_cmd}{block_end}\n"
    content = target.read_text() if target.exists() else ""
    pattern = re.compile(f"\\n?{block_start}.*?{block_end}\\n?", re.DOTALL)
    if pattern.search(content):
        return pattern.sub(lambda _: block, content)
    if set_default:
        return block.lstrip() + ("\n" + content.lstrip() if content else "")
    return content.rstrip() + block


def _report_shell_rc_update(rc_file: str, keybind_data: dict | None, set_default: bool) -> None:
    if keybind_data:
        sys.stdout.write(f"\nAdded shortcut {keybind_data['name']} to {rc_file}!\n")
    if set_default:
        sys.stdout.write(f"\nSet vsh as default shell in {rc_file}!\n")


def _write_setup_transaction(
    config_path: Path,
    config_content: str | Callable[[Path], str],
    rc_file: str = "",
    keybind_data: dict | None = None,
    set_default: bool = False,
) -> None:
    """Validate and publish individually atomic setup files under their locks."""
    if rc_file and Path(rc_file).expanduser().resolve() == config_path.resolve():
        raise ValueError("Configuration and shell RC paths must be different")
    with contextlib.ExitStack() as stack:
        config_target = stack.enter_context(_locked_file(config_path))
        rendered_config = config_content(config_target) if callable(config_content) else config_content
        updates = [(config_target, rendered_config, 0o600)]
        rendered_rc = None
        if rc_file:
            rc_target = stack.enter_context(_locked_file(Path(rc_file).expanduser()))
            rendered_rc = _render_shell_rc_bind(rc_target, rc_file, keybind_data, set_default)
            if rendered_rc is not None:
                updates.append((rc_target, rendered_rc, 0o644))
        _atomic_write_texts(updates)
    if rendered_rc is not None:
        _report_shell_rc_update(rc_file, keybind_data, set_default)


def update_shell_rc_bind(rc_file: str, keybind_data: dict | None, set_default: bool) -> bool:
    rc_path = Path(rc_file).expanduser()
    try:
        with _locked_file(rc_path) as target:
            content = _render_shell_rc_bind(target, rc_file, keybind_data, set_default)
            if content is not None:
                _atomic_write_text(target, content, default_mode=0o644)
        if content is not None:
            _report_shell_rc_update(rc_file, keybind_data, set_default)
        return True
    except ValueError as error:
        sys.stdout.write(f"\nWarning: {error}.\n")
        return False
    except Exception as e:
        sys.stdout.write(f"\nFailed to write shortcut: {e}\n")
        return False


def _toml_value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list | tuple):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    if value is None:
        raise TypeError("TOML does not support null values")
    return json.dumps(value)


def _toml_key(key: str) -> str:
    return key if re.fullmatch(r"[A-Za-z0-9_-]+", key) else json.dumps(key)


def _dump_toml(data: dict) -> str:
    """Serialize the simple tables and scalar values used by VSH config."""
    lines: list[str] = []

    def emit_table(path: tuple[str, ...], table: dict) -> None:
        if path:
            if lines:
                lines.append("")
            lines.append("[" + ".".join(_toml_key(part) for part in path) + "]")

        for key, value in table.items():
            if not isinstance(value, dict) and value is not None:
                lines.append(f"{_toml_key(str(key))} = {_toml_value(value)}")

        for key, value in table.items():
            if isinstance(value, dict):
                emit_table((*path, str(key)), value)

    emit_table((), data)
    return "\n".join(lines) + "\n"


def _update_toml_scan_state(line: str, triple_quote: str | None, bracket_depth: int) -> tuple[str | None, int]:
    i = 0
    n = len(line)
    in_single = False
    in_double = False
    while i < n:
        ch = line[i]
        if triple_quote is not None:
            if line.startswith(triple_quote, i):
                i += 3
                triple_quote = None
                continue
            if triple_quote == '"""' and ch == "\\":
                i += 2
                continue
            i += 1
            continue
        if in_single:
            if ch == "'":
                in_single = False
            i += 1
            continue
        if in_double:
            if ch == "\\":
                i += 2
                continue
            if ch == '"':
                in_double = False
            i += 1
            continue
        if ch == "#":
            break
        if line.startswith('"""', i):
            triple_quote = '"""'
            i += 3
            continue
        if line.startswith("'''", i):
            triple_quote = "'''"
            i += 3
            continue
        if ch == '"':
            in_double = True
        elif ch == "'":
            in_single = True
        elif ch == "[":
            bracket_depth += 1
        elif ch == "]" and bracket_depth > 0:
            bracket_depth -= 1
        i += 1
    return triple_quote, bracket_depth


def _toml_header_name(line: str) -> str | None:
    in_single = False
    in_double = False
    i = 0
    code_chars = []
    while i < len(line):
        ch = line[i]
        if in_single:
            if ch == "'":
                in_single = False
            code_chars.append(ch)
        elif in_double:
            if ch == "\\":
                code_chars.append(line[i : i + 2])
                i += 2
                continue
            if ch == '"':
                in_double = False
            code_chars.append(ch)
        elif ch == "#":
            break
        else:
            if ch == '"':
                in_double = True
            elif ch == "'":
                in_single = True
            code_chars.append(ch)
        i += 1
    code = "".join(code_chars).strip()
    if code.startswith("[[") and code.endswith("]]"):
        return code
    match = re.fullmatch(r"\[([^\[\]]+)\]", code)
    return match.group(1).strip() if match else None


def _render_keybind_config(target: Path, keybind_data: dict) -> str:
    with target.open("rb") as stream:
        data = tomllib.load(stream)

    keybinds = dict(data.get("keybinds", {}))
    keybinds["toggle_listen"] = keybind_data["name"]
    keybinds["toggle_listen_triggers"] = keybind_data["triggers"]
    keybind_lines = [
        f"{_toml_key(str(key))} = {_toml_value(value)}"
        for key, value in keybinds.items()
        if not isinstance(value, dict) and value is not None
    ]

    lines = target.read_text().splitlines()
    output = []
    in_keybinds = False
    replaced = False
    triple_quote: str | None = None
    bracket_depth = 0
    for line in lines:
        header = _toml_header_name(line) if triple_quote is None and bracket_depth == 0 else None
        if in_keybinds:
            if header is not None:
                in_keybinds = False
                output.append(line)
            triple_quote, bracket_depth = _update_toml_scan_state(line, triple_quote, bracket_depth)
            continue
        if header == "keybinds":
            output.append(line)
            output.extend(keybind_lines)
            replaced = True
            in_keybinds = True
            triple_quote, bracket_depth = _update_toml_scan_state(line, triple_quote, bracket_depth)
            continue
        output.append(line)
        triple_quote, bracket_depth = _update_toml_scan_state(line, triple_quote, bracket_depth)

    if not replaced:
        if output and output[-1].strip():
            output.append("")
        output.append("[keybinds]")
        output.extend(keybind_lines)

    return "\n".join(output) + "\n"


def update_keybind_config(config_path: Path, keybind_data: dict) -> None:
    """Update only the keybind table, preserving the rest of the file."""
    with _locked_file(config_path) as target:
        _atomic_write_text(target, _render_keybind_config(target, keybind_data))


def update_keybind_setup(config_path: Path, keybind_data: dict, rc_file: str = "") -> None:
    _write_setup_transaction(
        config_path,
        lambda target: _render_keybind_config(target, keybind_data),
        rc_file,
        keybind_data,
        False,
    )


def interactive_setup(section: str | None = None, *, skip_if_configured: bool = False) -> None:
    """Prompt the user for configuration and write config.toml."""
    cfg_path = _get_config_path()
    with _setup_lock(cfg_path):
        if skip_if_configured and cfg_path.exists():
            return
        _interactive_setup(section, cfg_path)


def _interactive_setup(section: str | None, cfg_path: Path) -> None:
    from InquirerPy import inquirer
    from InquirerPy.base.control import Choice

    existing = {}
    if cfg_path.exists():
        try:
            with open(cfg_path, "rb") as f:
                existing = tomllib.load(f)
        except Exception:
            pass

    def get_val(*keys, default):
        d = existing
        for k in keys:
            if not isinstance(d, dict) or k not in d:
                return default
            d = d[k]
        return d

    sys.stdout.write(f"\nConfiguration Setup ({section or 'All'})\n")

    if section in (None, "core", "shell"):
        default_shell = get_val(
            "shell",
            "inner_shell",
            default=os.environ.get("SHELL") or shutil.which("bash") or shutil.which("sh") or "/bin/sh",
        )
        inner_shell = inquirer.text(message="Inner shell:", default=default_shell).execute()
        voice_on_start = inquirer.confirm(
            message="Enable voice automatically on start?", default=get_val("shell", "voice_on_start", default=False)
        ).execute()
        auto_submit = inquirer.confirm(
            message="Run the AI's commands automatically? (Warning: skips manual review)",
            default=get_val("shell", "auto_submit", default=False),
        ).execute()
    else:
        inner_shell = get_val("shell", "inner_shell", default=os.environ.get("SHELL") or "/bin/sh")
        voice_on_start = get_val("shell", "voice_on_start", default=False)
        auto_submit = get_val("shell", "auto_submit", default=False)

    model = get_val("llm", "model", default="")
    endpoint = get_val("llm", "endpoint", default="")
    api_key_env = get_val("llm", "api_key_env", default="")
    llm_format = get_val("llm", "custom_http", "format", default="openai")
    cli_cmd = get_val("llm", "command", default="")

    if section in (None, "llm", "thinker"):
        thinker = inquirer.select(
            message="Default AI provider:",
            choices=[
                Choice("none", "None (use recognized speech directly)"),
                Choice("ollama", "Ollama (local)"),
                Choice("custom_http", "Cloud provider (OpenAI, Anthropic, custom)"),
                Choice("custom_cli", "Command-line tool (for example, codex)"),
            ],
            default=get_val("llm", "provider", default="none"),
        ).execute()

        if thinker == "ollama":
            model = inquirer.text(message="Ollama model:", default=get_val("llm", "model", default="llama3")).execute()
        elif thinker == "custom_http":
            endpoint = inquirer.text(
                message="API Endpoint:",
                default=get_val("llm", "custom_http", "endpoint", default="https://api.openai.com/v1/chat/completions"),
            ).execute()
            api_key_env = inquirer.text(
                message="API Key Env Var:",
                default=get_val("llm", "custom_http", "api_key_env", default="OPENAI_API_KEY"),
            ).execute()
            llm_format = inquirer.select(
                message="API Format:",
                choices=[
                    Choice("openai", "OpenAI"),
                    Choice("anthropic", "Anthropic"),
                    Choice("gemini", "Gemini"),
                ],
                default=get_val("llm", "custom_http", "format", default="openai"),
            ).execute()
            model = inquirer.text(
                message="Model name:", default=get_val("llm", "custom_http", "model", default="gpt-4o-mini")
            ).execute()
        elif thinker == "custom_cli":
            cli_cmd = inquirer.text(
                message="CLI Command:", default=get_val("llm", "custom_cli", "command", default="codex exec {}")
            ).execute()

        output_mode = "speak_and_command"
        if thinker != "none":
            output_mode = inquirer.select(
                message="How should the AI respond?",
                choices=[
                    Choice("speak_and_command", "Conversation and commands (default)"),
                    Choice("command_only", "Commands only"),
                    Choice("speak_only", "Conversation only (do not run commands)"),
                ],
                default=get_val("llm", "output_mode", default="speak_and_command"),
            ).execute()
    else:
        thinker = get_val("llm", "provider", default="none")
        output_mode = get_val("llm", "output_mode", default="speak_and_command")
        if thinker == "custom_http":
            endpoint = get_val("llm", "custom_http", "endpoint", default="")
            api_key_env = get_val("llm", "custom_http", "api_key_env", default="")
            llm_format = get_val("llm", "custom_http", "format", default="openai")
            model = get_val("llm", "custom_http", "model", default="")
        elif thinker == "custom_cli":
            cli_cmd = get_val("llm", "custom_cli", "command", default="")

    prev_stt = get_val("stt", "provider", default="vosk")
    vosk_model_name = get_val("stt", "model", default="") if prev_stt == "vosk" else ""
    vosk_model_url = get_val("stt", "url", default="") if prev_stt == "vosk" else ""
    stt_http = {
        "endpoint": get_val("stt", "endpoint", default=""),
        "api_key_env": get_val("stt", "api_key_env", default=""),
        "format": get_val("stt", "format", default=""),
        "model": get_val("stt", "model", default=""),
    }

    if section in (None, "stt", "voice"):
        default_stt = prev_stt
        if default_stt == "custom_http" and "groq.com" in get_val("stt", "endpoint", default=""):
            default_stt = "groq"

        stt_provider = inquirer.select(
            message="Speech recognition provider:",
            choices=[
                Choice("vosk", "Vosk (local, offline)"),
                Choice("groq", "Groq Whisper (cloud)"),
                Choice("sarvam", "Sarvam AI (cloud, Indian languages)"),
                Choice("gcp", "Google Cloud Speech-to-Text"),
                Choice("custom_http", "Custom provider (OpenAI, Gemini, etc.)"),
            ],
            default=default_stt,
        ).execute()

        if stt_provider == "vosk":
            sys.stdout.write("\nFetching official Vosk model list...\n")
            sys.stdout.flush()
            import urllib.request

            try:
                with urllib.request.urlopen("https://alphacephei.com/vosk/models/model-list.json", timeout=5) as r:
                    models = json.loads(r.read().decode("utf-8"))
                choices = []
                for m in models:
                    if str(m.get("obsolete", "false")).lower() == "true":
                        continue
                    name = f"[{m.get('lang', '?')}] {m.get('lang_text', '?')} | {m.get('name', '?')} | {m.get('type', '?')} | {m.get('size_text', '?')}"
                    choices.append(Choice(m, name))
                selected_m = inquirer.fuzzy(
                    message="Search and select a Vosk model:", choices=choices, match_exact=True
                ).execute()
                if selected_m:
                    vosk_model_name = selected_m["name"]
                    vosk_model_url = selected_m["url"]
            except Exception as e:
                sys.stderr.write(f"\nFailed to fetch official Vosk model list: {e}\n")
                vosk_model_name = inquirer.text(message="Vosk Model Name:", default=vosk_model_name).execute()
                vosk_model_url = inquirer.text(message="Vosk Model Download URL:", default=vosk_model_url).execute()
        elif stt_provider == "sarvam":
            default_sarvam_key = get_val("stt", "api_key_env", default="") if prev_stt == "sarvam" else ""
            stt_http["api_key_env"] = inquirer.text(
                message="Sarvam API Key Env Var:", default=default_sarvam_key or "SARVAM_API_KEY"
            ).execute()
        elif stt_provider == "groq":
            stt_http["endpoint"] = "https://api.groq.com/openai/v1/audio/transcriptions"
            default_groq_key = get_val("stt", "api_key_env", default="") if default_stt == "groq" else ""
            stt_http["api_key_env"] = inquirer.text(
                message="Groq API Key Env Var:", default=default_groq_key or "GROQ_API_KEY"
            ).execute()
            stt_http["format"] = "openai_whisper"
            stt_http["model"] = "whisper-large-v3"
        elif stt_provider == "custom_http":
            use_prev = prev_stt == "custom_http" and default_stt != "groq"
            stt_http["endpoint"] = inquirer.text(
                message="STT API Endpoint:",
                default=(get_val("stt", "endpoint", default="") if use_prev else "")
                or "https://api.openai.com/v1/audio/transcriptions",
            ).execute()
            stt_http["api_key_env"] = inquirer.text(
                message="STT API Key Env Var:",
                default=(get_val("stt", "api_key_env", default="") if use_prev else "") or "OPENAI_API_KEY",
            ).execute()
            stt_http["format"] = inquirer.select(
                message="STT API Format:",
                choices=[Choice("openai_whisper", "OpenAI Whisper"), Choice("gemini", "Gemini Base64")],
                default=(get_val("stt", "format", default="") if use_prev else "") or "openai_whisper",
            ).execute()
            stt_http["model"] = inquirer.text(
                message="STT Model name:",
                default=(get_val("stt", "model", default="") if use_prev else "") or "whisper-1",
            ).execute()
    else:
        stt_provider = prev_stt

    prev_tts = get_val("tts", "provider", default="supertonic")
    tts_http = {
        "endpoint": get_val("tts", "endpoint", default=""),
        "api_key_env": get_val("tts", "api_key_env", default=""),
        "format": get_val("tts", "format", default=""),
        "model": get_val("tts", "model", default=""),
    }

    if section in (None, "tts", "voice"):
        tts_provider = inquirer.select(
            message="Voice output provider:",
            choices=[
                Choice("supertonic", "Supertonic (local, offline)"),
                Choice("polly", "AWS Polly (cloud)"),
                Choice("sarvam", "Sarvam AI (cloud, Indian languages)"),
                Choice("custom_http", "Custom provider (OpenAI, ElevenLabs, etc.)"),
                Choice("none", "None (disable voice output)"),
            ],
            default=prev_tts,
        ).execute()

        if tts_provider == "sarvam":
            default_sarvam_tts_key = get_val("tts", "api_key_env", default="") if prev_tts == "sarvam" else ""
            default_sarvam_voice = get_val("tts", "model", default="") if prev_tts == "sarvam" else ""
            tts_http["api_key_env"] = inquirer.text(
                message="Sarvam API Key Env Var:", default=default_sarvam_tts_key or "SARVAM_API_KEY"
            ).execute()
            tts_http["model"] = inquirer.select(
                message="Sarvam Voice:",
                choices=[Choice("priya", "Priya"), Choice("aditya", "Aditya")],
                default=default_sarvam_voice if default_sarvam_voice in ("priya", "aditya") else "priya",
            ).execute()
        elif tts_provider == "custom_http":
            use_prev_tts = prev_tts == "custom_http"
            tts_http["endpoint"] = inquirer.text(
                message="TTS API Endpoint:",
                default=(get_val("tts", "endpoint", default="") if use_prev_tts else "")
                or "https://api.openai.com/v1/audio/speech",
            ).execute()
            tts_http["api_key_env"] = inquirer.text(
                message="TTS API Key Env Var:",
                default=(get_val("tts", "api_key_env", default="") if use_prev_tts else "") or "OPENAI_API_KEY",
            ).execute()
            default_tts_fmt = get_val("tts", "format", default="") if use_prev_tts else ""
            tts_http["format"] = inquirer.select(
                message="TTS API Format:",
                choices=[Choice("openai_tts", "OpenAI TTS"), Choice("elevenlabs", "ElevenLabs")],
                default=default_tts_fmt if default_tts_fmt in ("openai_tts", "elevenlabs") else "openai_tts",
            ).execute()
            tts_http["model"] = inquirer.text(
                message="TTS Model name:",
                default=(get_val("tts", "model", default="") if use_prev_tts else "") or "tts-1",
            ).execute()
        elif tts_provider == "polly":
            default_polly_voice = get_val("tts", "model", default="") if prev_tts == "polly" else ""
            tts_http["model"] = inquirer.select(
                message="AWS Polly Voice:",
                choices=[Choice("Matthew", "Matthew"), Choice("Joanna", "Joanna")],
                default=default_polly_voice if default_polly_voice in ("Matthew", "Joanna") else "Matthew",
            ).execute()
    else:
        tts_provider = prev_tts

    if section in (None, "device"):
        devices = get_audio_devices()
        device_choices = [Choice(None, "Default System Mic")] + [Choice(d[0], f"[{d[0]}] {d[1]}") for d in devices]
        device_index = inquirer.select(
            message="Input microphone:", choices=device_choices, default=get_val("stt", "device_index", default=None)
        ).execute()
    else:
        device_index = get_val("stt", "device_index", default=None)

    existing_keybind_name = get_val("keybinds", "toggle_listen", default="ctrl+\\")
    existing_triggers = get_val("keybinds", "toggle_listen_triggers", default=None)
    keybind_data = _keybind_data_from_name(
        existing_keybind_name,
        existing_triggers if isinstance(existing_triggers, list) else None,
    )

    add_shortcut = False
    set_default = False
    rc_file = ""

    if section in (None, "keybind", "keybinds"):
        if inquirer.confirm(message="Set a custom keybind to toggle the microphone?", default=False).execute():
            while True:
                kb = capture_keybind()
                if not kb:
                    break
                if inquirer.confirm(message=f"You pressed {kb['name']}. Use this keybind?", default=True).execute():
                    keybind_data = kb
                    break
        sys.stdout.write(f"Selected keybind: {keybind_data['name']}\n")

        add_shortcut = inquirer.confirm(
            message="Add a global shell shortcut to launch vsh on demand?", default=False
        ).execute()
        set_default = inquirer.confirm(message="Set vsh as your default interactive shell?", default=False).execute()

        if add_shortcut or set_default:
            default_rc = get_default_rc(inner_shell)
            rc_file = inquirer.text(message="Shell config file to update:", default=default_rc).execute()

    def apply_updates(data: dict) -> None:
        def table(name: str) -> dict:
            value = data.get(name)
            if not isinstance(value, dict):
                value = {}
                data[name] = value
            return value

        if section in (None, "core", "shell"):
            table("shell").update(
                {
                    "inner_shell": inner_shell,
                    "voice_on_start": voice_on_start,
                    "auto_submit": auto_submit,
                }
            )

        if section in (None, "keybind", "keybinds"):
            table("keybinds").update(
                {
                    "toggle_listen": keybind_data["name"],
                    "toggle_listen_triggers": keybind_data["triggers"],
                }
            )

        if section in (None, "stt", "voice"):
            stt = table("stt")
            for stale_key in ("type", "endpoint", "api_key_env", "format", "model", "url"):
                stt.pop(stale_key, None)
            stt["provider"] = "custom_http" if stt_provider == "groq" else stt_provider
            if stt_provider in ("custom_http", "groq"):
                stt.update({"type": "http", **stt_http})
            elif stt_provider == "sarvam":
                stt["api_key_env"] = stt_http["api_key_env"]
            elif stt_provider == "vosk" and vosk_model_name:
                stt.update({"model": vosk_model_name, "url": vosk_model_url})

        if section in (None, "device"):
            stt = table("stt")
            if device_index is None:
                stt.pop("device_index", None)
            else:
                stt["device_index"] = device_index

        if section in (None, "tts", "voice"):
            tts = table("tts")
            for stale_key in ("type", "endpoint", "api_key_env", "format", "model"):
                tts.pop(stale_key, None)
            tts["provider"] = tts_provider
            if tts_provider == "custom_http":
                tts.update({"type": "http", **tts_http})
            elif tts_provider == "sarvam":
                tts["api_key_env"] = tts_http["api_key_env"]
                if tts_http.get("model"):
                    tts["model"] = tts_http["model"]
            elif tts_provider == "polly" and tts_http.get("model"):
                tts["model"] = tts_http["model"]

        if section in (None, "llm", "thinker"):
            llm = table("llm")
            llm["provider"] = thinker
            llm["output_mode"] = output_mode
            if thinker == "custom_http":
                profile = llm.get("custom_http")
                if not isinstance(profile, dict):
                    profile = {}
                    llm["custom_http"] = profile
                profile.update(
                    {
                        "type": "http",
                        "endpoint": endpoint,
                        "api_key_env": api_key_env,
                        "format": llm_format,
                        "model": model,
                    }
                )
            elif thinker == "custom_cli":
                profile = llm.get("custom_cli")
                if not isinstance(profile, dict):
                    profile = {}
                    llm["custom_cli"] = profile
                profile.update({"type": "cli", "command": cli_cmd})
            elif thinker == "ollama" and model:
                llm["model"] = model

    def render_config(target: Path) -> str:
        latest = {}
        if target.exists():
            try:
                with target.open("rb") as stream:
                    latest = tomllib.load(stream)
            except Exception:
                pass
        apply_updates(latest)
        return _dump_toml(latest)

    try:
        _write_setup_transaction(
            cfg_path,
            render_config,
            rc_file,
            keybind_data if add_shortcut else None,
            set_default,
        )
    except Exception as error:
        sys.stdout.write(f"\nFailed to update configuration: {error}\n")
        return
    sys.stdout.write(f"\nConfiguration successfully written to {cfg_path}\n")
