import base64
from collections.abc import Iterator

import numpy as np
import requests
from loguru import logger

from vsh.providers._url import (
    log_http_error,
    raise_for_redirect_or_status,
    validate_http_url,
)
from vsh.providers.audio_format import decode_pcm16_wav_with_rate, encode_pcm_wav


class SarvamSTTProvider:
    """Translate spoken Indian languages to English with Sarvam AI."""

    def __init__(self, config):
        self.config = config
        self.api_key = self.config.api_key
        if not self.api_key:
            raise ValueError("Sarvam API key is required")

        self.endpoint = validate_http_url("https://api.sarvam.ai/speech-to-text-translate")

    def transcribe_stream(self, audio_stream: Iterator[bytes], on_phrase=None, rate: int = 16000) -> str:
        pcm_bytes = b"".join(audio_stream)
        if not pcm_bytes:
            return ""
        wav_data = encode_pcm_wav(pcm_bytes, rate)

        headers = {"api-subscription-key": self.api_key}
        files = {"file": ("audio.wav", wav_data, "audio/wav")}
        data = {"prompt": "Terminal command voice input."}

        try:
            endpoint = validate_http_url(self.endpoint)
            response = requests.post(
                endpoint, headers=headers, files=files, data=data, timeout=15, allow_redirects=False
            )
            raise_for_redirect_or_status(response)
            resp_json = response.json()

            if not isinstance(resp_json, dict) or ("transcript" not in resp_json and "text" not in resp_json):
                logger.warning(f"Unexpected Sarvam STT response format: {resp_json}")
                return ""
            text = resp_json.get("transcript")
            if text is None or text == "":
                text = resp_json.get("text")
            if text is None or text == "":
                return ""
            if not isinstance(text, str):
                logger.warning(f"Unexpected Sarvam STT response format: {resp_json}")
                return ""
            if not text.strip():
                return ""
            if on_phrase:
                on_phrase(text)
            return text

        except Exception as e:
            log_http_error("Sarvam STT failed", e)
            return ""


class SarvamTTSProvider:
    """Generate speech with Sarvam AI."""

    def __init__(self, config):
        self.config = config
        self.sample_rate = 24000
        self.api_key = self.config.api_key
        if not self.api_key:
            raise ValueError("Sarvam API key is required")
        self.endpoint = validate_http_url("https://api.sarvam.ai/text-to-speech")

    def synthesize(self, text: str) -> np.ndarray:
        headers = {"api-subscription-key": self.api_key, "Content-Type": "application/json"}

        payload = {
            "inputs": [text],
            "target_language_code": "hi-IN",
            "speaker": getattr(self.config, "model", "priya") or "priya",
            "model": "bulbul:v3",
            "speech_sample_rate": self.sample_rate,
            "enable_preprocessing": True,
        }

        try:
            endpoint = validate_http_url(self.endpoint)
            response = requests.post(endpoint, headers=headers, json=payload, timeout=15, allow_redirects=False)
            raise_for_redirect_or_status(response)
            resp_json = response.json()

            audios = resp_json.get("audios", [])
            if not audios:
                raise ValueError("No audio returned from Sarvam")

            audio_bytes = base64.b64decode(audios[0])
            samples, self.sample_rate = decode_pcm16_wav_with_rate(audio_bytes)
            return samples

        except Exception as e:
            log_http_error("Sarvam TTS failed", e)
            raise
