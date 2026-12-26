{ pkgs ? import <nixpkgs> {} }:

pkgs.mkShell {
  buildInputs = with pkgs; [ portaudio alsa-lib pkg-config python311 uv ruff ];

  shellHook = ''
    export LD_LIBRARY_PATH="${pkgs.lib.makeLibraryPath [ pkgs.portaudio pkgs.alsa-lib ]}''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export C_INCLUDE_PATH="${pkgs.portaudio}/include''${C_INCLUDE_PATH:+:$C_INCLUDE_PATH}"
    export LIBRARY_PATH="${pkgs.portaudio}/lib''${LIBRARY_PATH:+:$LIBRARY_PATH}"

    # unset any outer VIRTUAL_ENV so uv does not see a mismatch
    unset VIRTUAL_ENV
    if [ -f "pyproject.toml" ]; then
      if [ ! -d ".venv" ]; then
        uv venv --python "${pkgs.python311}/bin/python" && uv sync --frozen --quiet || echo "vsh: uv sync failed; run 'uv sync' manually" >&2
      elif ! uv sync --frozen --check --quiet 2>/dev/null; then
        uv sync --frozen --quiet || echo "vsh: uv sync failed; run 'uv sync' manually" >&2
      fi
      case ":$PATH:" in
        *":$PWD/.venv/bin:"*) ;;
        *) [ -d ".venv/bin" ] && export PATH="$PWD/.venv/bin:$PATH" ;;
      esac
    fi
  '';
}
