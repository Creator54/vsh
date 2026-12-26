import fcntl
import os
import threading
from pathlib import Path
from typing import Any

import numpy as np

from vsh.core.logger import logger


class SupertonicTTSProvider:
    """Supertonic text-to-speech provider."""

    def __init__(self, voice: str = "F1"):
        voice = (voice or "F1").strip() or "F1"
        if "/" in voice or "\\" in voice or voice in (".", "..") or Path(voice).name != voice:
            raise ValueError(f"Invalid Supertonic voice: {voice!r}")
        self.voice = voice
        self.sample_rate = 44100
        self.engine: Any = None
        self.voice_style = None
        self._lock = threading.Lock()

    def _load(self):
        from supertonic import TTS
        from supertonic.loader import download_model, get_cache_dir, has_all_onnx_modules

        model_dir = get_cache_dir()
        lock_path = model_dir.parent / f".{model_dir.name}.vsh.lock"
        with lock_path.open("a+") as lock:
            os.chmod(lock_path, 0o600)
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                logger.info("Waiting for another VSH session to install the Supertonic model...")
                fcntl.flock(lock, fcntl.LOCK_EX)
            if not has_all_onnx_modules(model_dir):
                download_model(model_dir)
        engine = TTS(auto_download=False)
        self.voice_style = engine.get_voice_style(voice_name=self.voice)
        self.sample_rate = engine.sample_rate
        self.engine = engine

    def synthesize(self, text: str) -> np.ndarray:
        with self._lock:
            if self.engine is None:
                self._load()

            # Eight steps balance quality and speed.
            wav, _ = self.engine.synthesize(
                text=text, voice_style=self.voice_style, total_steps=8, speed=1.0, lang="en"
            )
        res: np.ndarray = wav.flatten()
        return res
