import os
from pathlib import Path
from unittest.mock import patch

from vsh.core.config import _get_config_path, load_config


def test_load_config_preserves_sections_profiles_and_environment_precedence(tmp_path: Path):
    config_dir = tmp_path / "vsh"
    config_dir.mkdir()
    (config_dir / "config.toml").write_text(
        """
[shell]
inner_shell = "/bin/fish"
voice_on_start = false
overlay_mode = "kitty"
response_bridge = "fish-signal"

[keybinds]
toggle_listen = "ctrl+]"
toggle_listen_triggers = ["1d"]

[stt]
provider = "custom_http"
endpoint = "https://speech.example"
api_key_env = "STT_TEST_KEY"
vad_threshold = 2345

[tts]
provider = "none"

[llm]
provider = "saved"
output_mode = "command_only"

[llm.saved]
type = "cli"
command = "assistant --stdin"
api_key_env = "LLM_TEST_KEY"
"""
    )
    environment = {
        "XDG_CONFIG_HOME": str(tmp_path),
        "STT_TEST_KEY": "speech-secret",
        "LLM_TEST_KEY": "llm-secret",
        "VSH_VOICE": "true",
        "VSH_OUTPUT_MODE": "speak_only",
    }

    with patch.dict(os.environ, environment, clear=True):
        config = load_config()

    assert config.shell.inner_shell == "/bin/fish"
    assert config.shell.voice_on_start is True
    assert config.shell.overlay_mode == "kitty"
    assert config.keybinds.toggle_listen_triggers == ["1d"]
    assert config.stt.api_key == "speech-secret"
    assert config.stt.vad_threshold == 2345
    assert config.llm.output_mode == "speak_only"
    assert config.custom_thinkers["saved"] == {
        "type": "cli",
        "command": "assistant --stdin",
        "api_key_env": "LLM_TEST_KEY",
        "api_key": "llm-secret",
    }


def test_load_config_ignores_unknown_section_keys(tmp_path: Path):
    config_dir = tmp_path / "vsh"
    config_dir.mkdir()
    (config_dir / "config.toml").write_text('[shell]\ninner_shell = "/bin/fish"\nunknown = "ignored"\n')

    with patch.dict(os.environ, {"XDG_CONFIG_HOME": str(tmp_path)}, clear=True):
        config = load_config()

    assert config.shell.inner_shell == "/bin/fish"
    assert not hasattr(config.shell, "unknown")


def test_load_config_skips_interactive_setup_without_tty(tmp_path: Path):
    with (
        patch.dict(os.environ, {"XDG_CONFIG_HOME": str(tmp_path)}, clear=True),
        patch("vsh.core.config.sys.stdin.isatty", return_value=False),
        patch("vsh.core.config.interactive_setup") as interactive_setup,
    ):
        config = load_config()

    assert config.stt.provider == "vosk"
    interactive_setup.assert_not_called()


def test_empty_xdg_config_home_uses_home_default(tmp_path: Path):
    with patch.dict(os.environ, {"XDG_CONFIG_HOME": ""}), patch("pathlib.Path.home", return_value=tmp_path):
        assert _get_config_path() == tmp_path / ".config/vsh/config.toml"


def test_load_config_guards_non_dict_llm_and_preserves_explicit_api_key(tmp_path: Path):
    config_dir = tmp_path / "vsh"
    config_dir.mkdir()
    (config_dir / "config.toml").write_text(
        """
llm = "invalid-scalar"

[stt]
provider = "sarvam"
"""
    )
    with patch.dict(os.environ, {"XDG_CONFIG_HOME": str(tmp_path)}, clear=True):
        config = load_config()
    assert config.stt.provider == "sarvam"

    (config_dir / "config.toml").write_text(
        """
[llm]
provider = "custom"

[llm.custom]
type = "http"
endpoint = "https://example.test"
api_key = "explicit-secret"
api_key_env = ""
"""
    )
    with patch.dict(os.environ, {"XDG_CONFIG_HOME": str(tmp_path)}, clear=True):
        config = load_config()
    assert config.custom_thinkers["custom"]["api_key"] == "explicit-secret"


def test_load_config_skips_setup_when_disallowed_and_avoids_recursion(tmp_path: Path):
    with (
        patch.dict(os.environ, {"XDG_CONFIG_HOME": str(tmp_path)}, clear=True),
        patch("vsh.core.config.sys.stdin.isatty", return_value=True),
        patch("vsh.core.config.interactive_setup") as interactive_setup,
    ):
        config = load_config(allow_setup=False)
        interactive_setup.assert_not_called()
        assert config.stt.provider == "vosk"

        config = load_config(allow_setup=True)
        interactive_setup.assert_called_once_with(skip_if_configured=True)
        assert config.stt.provider == "vosk"
