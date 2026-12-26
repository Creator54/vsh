# vsh: Voice Shell

An interactive terminal controlled by voice, with local or cloud speech and AI providers.

## Features

- Control Bash, Zsh, or Fish by voice.
- Use Ollama, OpenAI, Anthropic, or any command-line AI.
- Pick local, cloud, or custom HTTP speech providers.
- Ignore steady background noise before transcription.

## How it works

```mermaid
flowchart LR
    User((User))
    Voice[Voice input]
    Recognition[Speech recognition]
    Route{Transcript route}
    Processor[Response processor]
    Reply[Speech + command]
    Speech[Speech output]
    Session[VSH session]
    Shell[Interactive shell]
    Client[Monitoring client]
    HTTP[Read-only HTTP interface]

    User -->|keyboard input| Session
    User -->|voice| Voice --> Recognition --> Route
    Route -->|direct command| Session
    Route -->|process| Processor --> Reply
    Reply -->|speech| Speech --> User
    Reply -->|command| Session
    Client -->|request| HTTP
    Session -->|status + output| HTTP
    HTTP -->|response| Client
    Session -->|shell input| Shell
    Shell -->|shell output| Session
    Session -->|terminal output| User
```

Keyboard and voice commands operate on the same live shell session. The optional HTTP interface only observes it.

## Installation

The Nix package (Linux `x86_64` / `aarch64`) bundles native C libraries (`portaudio`, `alsa-lib`, compiler/pkg-config) and runs the Python environment via `uv` into `${XDG_CACHE_HOME:-$HOME/.cache}/vsh/venv` (first launch syncs Python packages). For `uv` installs, install PortAudio; Linux also requires ALSA development libraries.

```bash
# uv
uv tool install git+https://github.com/creator54/vsh.git

# Nix
nix profile install github:creator54/vsh
```

- Local checkout: `uv tool install -e .`

## Usage

- `vsh`: start the shell.
  - `--voice`: start listening immediately.
  - `--verbose`, `-v`: show logs.
  - `--echo`: return recognized speech without an AI.
  - `--no-overlay`: hide the voice indicator and use the normal terminal cursor.
  - `--serve [--instance-id NAME]`: expose read-only shell status and output over a private Unix socket; prints the socket path. IDs default to random and accept 1–32 ASCII letters, digits, underscores or hyphens.
- `vsh setup [section]`: configure all settings or a specific section (`shell`, `llm`, `stt`, `tts`, `voice`, `device`, `keybind`).
- `vsh wrap <command>`: run a command or CLI tool inside vsh (for example, `vsh wrap aichat`).
- `vsh bind`: change the VSH toggle keybind.
- `vsh stt [--file <audio.wav> | -]`: transcribe microphone input, a 16-bit mono PCM WAV file, or raw 16kHz 16-bit mono PCM from stdin (`-`).
- `vsh tts ["<text>"] [--save <out.wav>] [--stream]`: speak text (or read stdin when omitted), save to WAV, or write raw PCM audio to stdout.

## Voice replies

- Format: `{"speech":"Opening it.","command":"cd ~/project"}`
  - Use `null` when there is no command.
  - Invalid JSON is shown as text and never run.
- Speech comes first.
  - TTS available: play it.
  - TTS off or failed: print it.
- Command comes next.
  - `auto_submit = true`: run it.
  - `auto_submit = false`: leave it editable.

## Environment overrides

- Shell and voice: `VSH_SHELL`, `VSH_VOICE` (`1`, `true`, `yes`, or `on` to start listening).
- AI provider: `VSH_LLM`, `VSH_LLM_KEY`.
- Output: `VSH_OUTPUT_MODE` (`speak_and_command`, `command_only`, or `speak_only`).
- Visual: `VSH_OVERLAY` (`auto`, `kitty`, or `none`; `0`, `off`, and `false` also map to `none`).
- Voice command: `VSH_VOICE_HANDLER='command {}'`.
- Local bridge: HTTP over `$XDG_RUNTIME_DIR/vsh/<instance-id>.sock`, or `${TMPDIR:-/tmp}/vsh-<uid>/<instance-id>.sock` when `XDG_RUNTIME_DIR` is unset. The directory is 0700 and the socket is 0600; access is restricted to the same OS user (and privileged processes), without bearer tokens or a TCP listener. Unsafe existing directories are rejected, not repaired.
  - Read-only endpoints: `GET /health`, `GET /tools` (empty), `GET /io/output`. `/health` retains the existing shell state field; it is not a reliable command-readiness signal. `POST /execute_tool` remains disabled (410).
  - Example: `curl --unix-socket "$XDG_RUNTIME_DIR/vsh/demo.sock" http://localhost/health` after starting `vsh --serve --instance-id demo`.
  - Replaces `--port` and `VSH_SERVER_TOKEN`. Consumers must connect through the socket; do not forward it over TCP. Live paths and unrelated files are never overwritten; refused connections on owned stale sockets allow reclamation.

## Keybinds

- Press the configured keybind (default `Ctrl+\`), `Ctrl+G`, or `Ctrl+]` to toggle voice capture.
  - Off: remove the voice indicator and restore the normal cursor.
  - On: follow the system microphone's mute state (Linux/PipeWire).
