import base64
from collections.abc import Iterator

import numpy as np
import requests
from loguru import logger

from vsh.core.config import ProviderConfig
from vsh.providers._url import (
    log_http_error,
    raise_for_redirect_or_status,
    redact_url_text,
    validate_http_url,
)
from vsh.providers.audio_format import decode_audio_to_pcm16_with_rate, encode_pcm_wav


class HttpSTTProvider:
    """Send speech to an HTTP transcription provider."""

    def __init__(self, config: ProviderConfig):
        self.config = config
        if not self.config.endpoint:
            raise ValueError("HTTP STT endpoint is not configured")
        validate_http_url(self.config.endpoint)

        self.api_key = self.config.api_key
        self.format = getattr(self.config, "format", "openai_whisper")
        self.model = getattr(self.config, "model", "whisper-1")

    def transcribe_stream(self, audio_stream: Iterator[bytes], on_phrase=None, rate: int = 16000) -> str:
        pcm_bytes = b"".join(audio_stream)
        if not pcm_bytes:
            return ""

        wav_data = encode_pcm_wav(pcm_bytes, rate)
        endpoint = validate_http_url(self.config.endpoint)

        logger.debug(
            f"Sending {len(wav_data)} bytes of WAV audio to {redact_url_text(endpoint)} using format {self.format}"
        )

        headers = {}
        if self.api_key:
            if self.format == "sarvam":
                headers["api-subscription-key"] = self.api_key
            else:
                headers["Authorization"] = f"Bearer {self.api_key}"

        try:
            if self.format in ("openai_whisper", "sarvam"):
                files = {"file": ("audio.wav", wav_data, "audio/wav")}
                data = {"model": self.model} if self.model else {}
                if self.format == "openai_whisper":
                    data.update(
                        {
                            "temperature": "0.0",
                            "prompt": "Terminal voice command.",
                        }
                    )
                    language = getattr(self.config, "language", "")
                    if language:
                        data["language"] = language
                response = requests.post(
                    endpoint, headers=headers, files=files, data=data, timeout=15, allow_redirects=False
                )
            else:
                headers["Content-Type"] = "application/json"
                payload = {"audio": base64.b64encode(wav_data).decode("utf-8"), "model": self.model}
                response = requests.post(endpoint, headers=headers, json=payload, timeout=15, allow_redirects=False)

            raise_for_redirect_or_status(response)
            resp_json = response.json()

            if not isinstance(resp_json, dict) or ("text" not in resp_json and "transcript" not in resp_json):
                logger.warning(f"Unexpected STT response format: {resp_json}")
                return ""
            res = resp_json.get("text")
            if res is None or res == "":
                res = resp_json.get("transcript")
            if res is None or res == "":
                return ""
            if not isinstance(res, str):
                logger.warning(f"Unexpected STT response format: {resp_json}")
                return ""
            if not res.strip():
                return ""

            if on_phrase:
                on_phrase(res)
            return res

        except (requests.exceptions.RequestException, ValueError) as e:
            log_http_error("HTTP STT request failed", e)
            return ""


class HttpTTSProvider:
    """Request speech from an HTTP provider."""

    def __init__(self, config: ProviderConfig):
        self.config = config
        if not self.config.endpoint:
            raise ValueError("HTTP TTS endpoint is not configured")
        validate_http_url(self.config.endpoint)

        self.api_key = self.config.api_key
        self.format = getattr(self.config, "format", "openai_tts")
        self.model = getattr(self.config, "model", "tts-1")
        self.sample_rate = 44100

    def synthesize(self, text: str) -> np.ndarray:
        endpoint = validate_http_url(self.config.endpoint)
        logger.debug(f"Synthesizing text via HTTP TTS ({self.format}) at {redact_url_text(endpoint)}")

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            if self.format == "elevenlabs":
                headers["xi-api-key"] = self.api_key
            else:
                headers["Authorization"] = f"Bearer {self.api_key}"

        if self.format == "openai_tts":
            payload = {
                "input": text,
                "model": self.model or "tts-1",
                "voice": getattr(self.config, "voice", "") or "alloy",
                "response_format": "wav",
            }
        elif self.format == "elevenlabs":
            payload = {"text": text}
            if self.model:
                payload["model_id"] = self.model
        else:
            payload = {
                "input": text,
                "text": text,
                "model": self.model,
                "response_format": "wav",
            }

        try:
            response = requests.post(endpoint, headers=headers, json=payload, timeout=15, allow_redirects=False)
            raise_for_redirect_or_status(response)
            audio_bytes = response.content

            samples, self.sample_rate = decode_audio_to_pcm16_with_rate(audio_bytes)
            return samples
        except Exception as e:
            log_http_error("HTTP TTS request failed", e)
            raise
