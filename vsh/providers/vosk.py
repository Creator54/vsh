import fcntl
import json
import os
import shutil
import urllib.request
import warnings
from collections.abc import Iterator
from pathlib import Path

from loguru import logger

from vsh.providers._url import redact_url_text, validate_http_url

with warnings.catch_warnings():
    warnings.simplefilter("ignore", DeprecationWarning)
    from vosk import KaldiRecognizer, Model

_MAX_MODEL_BYTES = 2 * 1024 * 1024 * 1024


def _validate_model_name(model_name: str | None) -> str:
    if not model_name:
        raise ValueError("No Vosk model name configured. Run 'vsh setup' to select a model.")
    if (
        "\x00" in model_name
        or "/" in model_name
        or "\\" in model_name
        or model_name in (".", "..")
        or Path(model_name).name != model_name
    ):
        raise ValueError(f"Invalid Vosk model name: {model_name!r}")
    return model_name


# ponytail: minimal direct vosk model resolution without hardcoded model defaults
class VoskSTTProvider:
    """Vosk Offline Speech-to-Text provider."""

    def __init__(self, model_name: str | None = None, model_url: str | None = None):
        self.model_name = _validate_model_name(model_name)
        self.model_url = model_url

        data_home = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
        model_path = data_home / "vsh" / "models" / self.model_name

        self._ensure_model(model_path, self.model_url)
        self.model = Model(str(model_path))

    def _ensure_model(self, model_path: str | Path, model_url: str | None):
        model_path = Path(model_path)
        _validate_model_name(model_path.name)
        if os.path.islink(model_path):
            raise ValueError(f"Refusing to use symlinked Vosk model path: {model_path}")
        parent = model_path.parent
        parent.mkdir(parents=True, exist_ok=True)
        lock_path = parent / f".{model_path.name}.lock"
        staging = parent / f".{model_path.name}.installing"

        lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
        with os.fdopen(lock_fd, "a+") as lock:
            os.chmod(lock_path, 0o600)
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                logger.info(f"Waiting for another VSH session to install {self.model_name}...")
                fcntl.flock(lock, fcntl.LOCK_EX)

            if os.path.islink(staging):
                staging.unlink(missing_ok=True)
            else:
                shutil.rmtree(staging, ignore_errors=True)
            if os.path.islink(model_path):
                raise ValueError(f"Refusing to use symlinked Vosk model path: {model_path}")
            if model_path.exists():
                return
            if not model_url:
                raise ValueError(
                    f"Vosk model '{self.model_name}' is not installed at '{model_path}' and no download URL is configured."
                )

            extracted = staging / "extracted"
            archive = staging / "model.zip"
            extracted.mkdir(parents=True)
            try:
                self._download_model(archive, model_url)
                logger.info("Extracting...")
                shutil.unpack_archive(archive, extracted)
                staged_model = extracted / model_path.name
                if not staged_model.is_dir() or os.path.islink(staged_model):
                    raise ValueError(f"Downloaded archive does not contain {model_path.name!r}")
                os.replace(staged_model, model_path)
                logger.info("Model ready.")
            finally:
                shutil.rmtree(staging, ignore_errors=True)

    def _download_model(self, archive: Path, model_url: str):
        validated_url = validate_http_url(model_url)
        logger.info(f"Downloading model {self.model_name} from {redact_url_text(validated_url)}...")

        with urllib.request.urlopen(validated_url, timeout=30) as r, archive.open("wb") as f:
            headers = getattr(r, "headers", None) or {}
            content_length = headers.get("Content-Length") if hasattr(headers, "get") else None
            if isinstance(content_length, str) and content_length.strip().isdigit():
                if int(content_length.strip()) > _MAX_MODEL_BYTES:
                    raise ValueError(f"Vosk model download exceeds limit ({_MAX_MODEL_BYTES} bytes)")
            chunk_size = 128 * 1024
            downloaded = 0
            while True:
                chunk = r.read(chunk_size)
                if not chunk:
                    break
                downloaded += len(chunk)
                if downloaded > _MAX_MODEL_BYTES:
                    raise ValueError(f"Vosk model download exceeds limit ({_MAX_MODEL_BYTES} bytes)")
                f.write(chunk)

    def transcribe_stream(self, audio_stream: Iterator[bytes], on_phrase=None, rate: int = 16000) -> str:
        rec, res = KaldiRecognizer(self.model, rate), []
        chunk_count = 0
        for chunk in audio_stream:
            if not chunk:
                continue
            chunk_count += 1
            if rec.AcceptWaveform(chunk):
                t = json.loads(rec.Result()).get("text", "")
                if t:
                    logger.debug(f"Vosk result: {t}")
                    res.append(t)
                    if on_phrase:
                        on_phrase(t)
        logger.debug(f"Vosk stream finished. Total chunks: {chunk_count}")
        f = json.loads(rec.FinalResult()).get("text", "")
        if f:
            logger.debug(f"Vosk final: {f}")
            res.append(f)
            if on_phrase:
                on_phrase(f)
        return " ".join(filter(None, res))
