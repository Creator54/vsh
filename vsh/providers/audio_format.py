import io
import wave

import numpy as np


def encode_pcm_wav(pcm: bytes, rate: int) -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(pcm)
    return output.getvalue()


def decode_pcm16(data: bytes) -> np.ndarray:
    if len(data) % 2 != 0:
        raise ValueError(f"PCM16 byte length must be even, got {len(data)}")
    return np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0


def decode_pcm16_wav(data: bytes) -> np.ndarray:
    return decode_pcm16_wav_with_rate(data)[0]


def decode_pcm16_wav_with_rate(data: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(data), "rb") as stream:
        if stream.getcomptype() != "NONE":
            raise ValueError(f"Unsupported WAV compression: {stream.getcomptype()}")
        if stream.getsampwidth() != 2:
            raise ValueError(f"Unsupported WAV sample width: {stream.getsampwidth()} bytes")
        channels = stream.getnchannels()
        if channels < 1:
            raise ValueError(f"Invalid WAV channel count: {channels}")
        samples = decode_pcm16(stream.readframes(stream.getnframes()))
        if channels > 1:
            if len(samples) % channels != 0:
                raise ValueError("Truncated multi-channel WAV frame data")
            samples = samples.reshape(-1, channels).mean(axis=1).astype(np.float32)
        return samples, stream.getframerate()


def decode_audio_to_pcm16(data: bytes) -> np.ndarray:
    """Decode audio bytes to float32 normalized PCM, parsing WAV headers or falling back to raw PCM16."""
    return decode_audio_to_pcm16_with_rate(data)[0]


def decode_audio_to_pcm16_with_rate(data: bytes, raw_rate: int = 44100) -> tuple[np.ndarray, int]:
    """Decode audio and retain a WAV sample rate, or use raw_rate for headerless PCM."""
    if data[:4] in (b"RIFF", b"RIFX"):
        return decode_pcm16_wav_with_rate(data)
    if data[:4] in (b"OggS", b"fLaC") or data[:3] == b"ID3":
        raise ValueError("Unsupported encoded audio container (expected WAV or raw PCM16)")
    stripped = data.lstrip()
    if stripped.startswith((b"{", b"[", b"<")) and b"\x00" not in data[:64]:
        raise ValueError("Unexpected text response instead of audio")
    return decode_pcm16(data), raw_rate


def resample(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if source_rate <= 0 or target_rate <= 0:
        raise ValueError("Sample rates must be positive")
    if len(audio) == 0:
        return np.empty(0, dtype=np.float32)
    if source_rate == target_rate:
        return np.asarray(audio, dtype=np.float32)
    duration = len(audio) / source_rate
    target_length = int(duration * target_rate)
    if target_length == 0:
        return np.empty(0, dtype=np.float32)
    source = np.linspace(0, duration, len(audio))
    target = np.linspace(0, duration, target_length)
    res: np.ndarray = np.interp(target, source, audio).astype(np.float32)
    return res
