import os
import runpy
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

from vsh import main as main_module
from vsh.core.config import VshConfig
from vsh.core.pty_shell import PtyShell


def _run_main(monkeypatch, *, serve=False, instance_id=None):
    config = VshConfig()
    config.tts.provider = ""
    shell = MagicMock()

    monkeypatch.delenv("VSH_ACTIVE", raising=False)
    monkeypatch.delenv("VSH_ACTIVE_TTY", raising=False)
    monkeypatch.setattr(main_module, "setup_logger", lambda _verbose: None)
    monkeypatch.setattr(main_module, "load_config", lambda: config)
    resolve_tts = MagicMock()
    monkeypatch.setattr(main_module, "resolve_tts", resolve_tts)
    constructor = MagicMock(return_value=shell)
    monkeypatch.setattr(main_module, "PtyShell", constructor)

    main_module.main(
        SimpleNamespace(invoked_subcommand=None),
        voice=False,
        v=False,
        echo=False,
        no_overlay=False,
        serve=serve,
        instance_id=instance_id,
    )
    shell.resolve_tts = resolve_tts
    shell.constructor = constructor
    return shell


def test_serve_is_deferred_to_the_pty_parent(monkeypatch):
    shell = _run_main(monkeypatch, serve=True, instance_id="test-shell")

    assert shell.constructor.call_args.kwargs["serve"] is True
    assert shell.constructor.call_args.kwargs["instance_id"] == "test-shell"
    shell.run.assert_called_once_with()
    shell.resolve_tts.assert_not_called()


def test_server_is_disabled_by_default(monkeypatch):
    shell = _run_main(monkeypatch)

    assert shell.constructor.call_args.kwargs["serve"] is False
    shell.run.assert_called_once_with()


def test_default_shell_arguments_include_argv_zero():
    shell = PtyShell(VshConfig())

    assert shell.inner_shell_args == [shell.inner_shell]


def test_module_fast_path_configures_logging(monkeypatch):
    from loguru import logger

    from vsh.core import config as config_module

    config = VshConfig()
    config.llm.provider = ""
    monkeypatch.setattr(sys, "argv", ["vsh"])
    monkeypatch.delenv("VSH_ACTIVE_TTY", raising=False)
    monkeypatch.setattr(config_module, "load_config", lambda: config)
    monkeypatch.setattr(PtyShell, "run", lambda _self: None)

    with (
        patch.object(logger, "remove") as remove,
        patch.object(logger, "add"),
        patch.object(logger, "level"),
        patch("vosk.SetLogLevel") as set_vosk_log_level,
    ):
        runpy.run_path(str(Path(main_module.__file__)), run_name="__main__")

    remove.assert_called_once_with()
    set_vosk_log_level.assert_called_once_with(-1)


def test_unknown_command_returns_usage_error():
    result = CliRunner().invoke(main_module.app, ["definitely-not-a-command"])

    assert result.exit_code == 2


def test_tts_loads_config_before_resolving_provider(monkeypatch):
    from vsh.core import audio

    config = VshConfig()
    config.tts.device_index = 3
    provider = object()
    load_config = MagicMock(return_value=config)
    resolve_tts = MagicMock(return_value=provider)
    play_audio = MagicMock()

    monkeypatch.setattr(main_module, "_is_vsh_active_on_this_terminal", lambda: False)
    monkeypatch.setattr(main_module, "load_config", load_config)
    monkeypatch.setattr(main_module, "resolve_tts", resolve_tts)
    monkeypatch.setattr(audio, "no_stderr", nullcontext)
    monkeypatch.setattr(audio, "synthesize_pcm16", lambda _provider, _text: (b"audio", 16000))
    monkeypatch.setattr(audio, "play_audio", play_audio)

    result = CliRunner().invoke(main_module.app, ["tts", "hello"])

    assert result.exit_code == 0, result.output
    load_config.assert_called_once_with()
    resolve_tts.assert_called_once_with(config)
    play_audio.assert_called_once_with(b"audio", 16000, device_index=3)


def test_active_vsh_guard_is_scoped_to_the_current_terminal(monkeypatch):
    monkeypatch.setenv("VSH_ACTIVE_TTY", "/dev/pts/old")
    monkeypatch.setattr(main_module.sys, "stdin", SimpleNamespace(fileno=lambda: 0))
    monkeypatch.setattr(main_module.os, "ttyname", lambda _fd: "/dev/pts/new")
    assert not main_module._is_vsh_active_on_this_terminal()

    monkeypatch.setattr(main_module.os, "ttyname", lambda _fd: "/dev/pts/old")
    assert main_module._is_vsh_active_on_this_terminal()


def test_subcommands_are_not_blocked_inside_active_vsh_session(monkeypatch):
    from vsh.core import audio

    config = VshConfig()
    provider = object()
    monkeypatch.setattr(main_module, "_is_vsh_active_on_this_terminal", lambda: True)
    monkeypatch.setattr(main_module, "load_config", lambda: config)
    monkeypatch.setattr(main_module, "resolve_tts", lambda _cfg: provider)
    monkeypatch.setattr(audio, "no_stderr", nullcontext)
    monkeypatch.setattr(audio, "synthesize_pcm16", lambda _p, _t: (b"audio", 16000))
    play_audio = MagicMock()
    monkeypatch.setattr(audio, "play_audio", play_audio)

    result = CliRunner().invoke(main_module.app, ["tts", "hello"])

    assert result.exit_code == 0, result.output
    play_audio.assert_called_once()


def test_c_fast_path_checks_basename_skips_setup_and_uses_execvp(monkeypatch):
    from vsh.core import config as config_module

    config = VshConfig()
    config.shell.inner_shell = "/nix/store/123-vsh-env/bin/fish"
    load_calls = []

    def fake_load_config(*, allow_setup=True):
        load_calls.append(allow_setup)
        return config

    execvp = MagicMock(side_effect=SystemExit(0))
    monkeypatch.setattr(sys, "argv", ["vsh", "-c", "echo hi"])
    monkeypatch.setattr(config_module, "load_config", fake_load_config)
    monkeypatch.setattr(os, "execvp", execvp)

    try:
        runpy.run_path(str(Path(main_module.__file__)), run_name="__main__")
    except SystemExit as exc:
        assert exc.code == 0

    assert load_calls == [False]
    execvp.assert_called_once_with(
        "/nix/store/123-vsh-env/bin/fish", ["/nix/store/123-vsh-env/bin/fish", "-c", "echo hi"]
    )


def test_wrap_guards_vsh_shell_passes_wrap_flag_and_exits_nonzero_on_crash(monkeypatch):
    config = VshConfig()
    config.shell.inner_shell = "/bin/zsh"
    shell = MagicMock()
    shell.run.side_effect = RuntimeError("boom")
    constructor = MagicMock(return_value=shell)

    monkeypatch.setenv("SHELL", "/usr/local/bin/vsh")
    monkeypatch.setattr(main_module, "load_config", lambda: config)
    monkeypatch.setattr(main_module, "PtyShell", constructor)

    result = CliRunner().invoke(main_module.app, ["wrap", "aichat"])

    assert result.exit_code == 1
    assert config.shell.inner_shell == "/bin/zsh"
    assert constructor.call_args.kwargs["wrap"] is True


def test_stt_file_validates_wav_and_provider_errors(monkeypatch, tmp_path: Path):
    import wave

    stereo_wav = tmp_path / "stereo.wav"
    with wave.open(str(stereo_wav), "wb") as wav:
        wav.setnchannels(2)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(b"\x00\x00\x00\x00")

    config = VshConfig()
    monkeypatch.setattr(main_module, "load_config", lambda: config)
    monkeypatch.setattr(main_module, "resolve_stt", lambda _cfg, raise_errors=False: MagicMock())

    result = CliRunner().invoke(main_module.app, ["stt", "--file", str(stereo_wav)])
    assert result.exit_code == 1
    assert "mono 16-bit PCM" in result.output

    def fail_resolve(_cfg, raise_errors=False):
        raise ValueError("missing API key")

    monkeypatch.setattr(main_module, "resolve_stt", fail_resolve)
    result = CliRunner().invoke(main_module.app, ["stt", "--file", str(stereo_wav)])
    assert result.exit_code == 1
    assert "missing API key" in result.output


def test_tts_exits_nonzero_when_disabled_or_failing(monkeypatch):
    from vsh.core import audio

    config = VshConfig()
    config.tts.provider = "none"
    monkeypatch.setattr(main_module, "load_config", lambda: config)
    monkeypatch.setattr(audio, "no_stderr", nullcontext)

    result = CliRunner().invoke(main_module.app, ["tts", "hello"])
    assert result.exit_code == 1

    config.tts.provider = "sarvam"
    monkeypatch.setattr(main_module, "resolve_tts", lambda _cfg: None)
    result = CliRunner().invoke(main_module.app, ["tts", "hello"])
    assert result.exit_code == 1

    monkeypatch.setattr(main_module, "resolve_tts", lambda _cfg: object())
    monkeypatch.setattr(audio, "synthesize_pcm16", lambda _p, _t: (_ for _ in ()).throw(RuntimeError("tts down")))
    result = CliRunner().invoke(main_module.app, ["tts", "hello"])
    assert result.exit_code == 1


def test_main_exits_nonzero_on_pty_crash(monkeypatch):
    config = VshConfig()
    config.llm.provider = ""
    shell = MagicMock()
    shell.run.side_effect = RuntimeError("pty boom")

    monkeypatch.delenv("VSH_ACTIVE_TTY", raising=False)
    monkeypatch.setattr(main_module, "setup_logger", lambda _v: None)
    monkeypatch.setattr(main_module, "load_config", lambda: config)
    monkeypatch.setattr(main_module, "PtyShell", MagicMock(return_value=shell))

    try:
        main_module.main(
            SimpleNamespace(invoked_subcommand=None),
            voice=False,
            v=False,
            echo=False,
            no_overlay=False,
            serve=False,
            instance_id=None,
        )
    except Exception as exc:
        assert getattr(exc, "exit_code", None) == 1
    else:
        raise AssertionError("main did not exit non-zero on crash")
