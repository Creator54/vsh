import io
import wave

import numpy as np
import pytest

from vsh.providers.audio_format import (
    decode_audio_to_pcm16,
    decode_audio_to_pcm16_with_rate,
    decode_pcm16,
    decode_pcm16_wav,
    decode_pcm16_wav_with_rate,
    encode_pcm_wav,
    resample,
)


def test_pcm_wav_round_trip_is_sample_exact():
    samples = np.array([-32768, -123, 0, 456, 32767], dtype=np.int16)

    encoded = encode_pcm_wav(samples.tobytes(), 16000)

    with wave.open(io.BytesIO(encoded), "rb") as stream:
        assert stream.getnchannels() == 1
        assert stream.getsampwidth() == 2
        assert stream.getframerate() == 16000
    np.testing.assert_array_equal(decode_pcm16_wav(encoded), decode_pcm16(samples.tobytes()))


def test_decode_audio_to_pcm16_handles_wav_and_raw_fallback():
    samples = np.array([-1000, 0, 1000], dtype=np.int16)
    wav_bytes = encode_pcm_wav(samples.tobytes(), 16000)
    raw_bytes = samples.tobytes()

    np.testing.assert_array_equal(decode_audio_to_pcm16(wav_bytes), decode_pcm16(raw_bytes))
    np.testing.assert_array_equal(decode_audio_to_pcm16(raw_bytes), decode_pcm16(raw_bytes))


def test_resample_matches_the_existing_linear_interpolation():
    audio = np.array([-1.0, -0.25, 0.5, 1.0], dtype=np.float32)
    duration = len(audio) / 16000
    expected = np.interp(
        np.linspace(0, duration, int(duration * 44100)),
        np.linspace(0, duration, len(audio)),
        audio,
    ).astype(np.float32)

    np.testing.assert_array_equal(resample(audio, 16000, 44100), expected)


def test_decode_pcm16_rejects_odd_byte_length():
    with pytest.raises(ValueError, match="even"):
        decode_pcm16(b"\x00\x01\x02")


def test_decode_pcm16_wav_validates_width_and_downmixes_stereo():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as stream:
        stream.setnchannels(2)
        stream.setsampwidth(2)
        stream.setframerate(22050)
        stereo = np.array([1000, 3000, -2000, 0], dtype=np.int16)
        stream.writeframes(stereo.tobytes())

    samples, rate = decode_pcm16_wav_with_rate(buf.getvalue())
    assert rate == 22050
    expected = np.array([2000 / 32768.0, -1000 / 32768.0], dtype=np.float32)
    np.testing.assert_allclose(samples, expected)

    bad_width = io.BytesIO()
    with wave.open(bad_width, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(1)
        stream.setframerate(16000)
        stream.writeframes(b"\x80\x81")
    with pytest.raises(ValueError, match="sample width"):
        decode_pcm16_wav_with_rate(bad_width.getvalue())


def test_decode_audio_to_pcm16_rejects_bad_riff_containers_and_text_errors():
    bad_wav = io.BytesIO()
    with wave.open(bad_wav, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(1)
        stream.setframerate(16000)
        stream.writeframes(b"\x80\x81")

    with pytest.raises(ValueError, match="sample width"):
        decode_audio_to_pcm16_with_rate(bad_wav.getvalue())

    with pytest.raises(ValueError, match="text response"):
        decode_audio_to_pcm16_with_rate(b'{"error": "bad"}')

    with pytest.raises(ValueError, match="container"):
        decode_audio_to_pcm16_with_rate(b"ID3\x04\x00\x00")


def test_resample_guards_empty_and_invalid_rates():
    empty = resample(np.empty(0, dtype=np.float32), 16000, 44100)
    assert empty.dtype == np.float32
    assert len(empty) == 0

    with pytest.raises(ValueError, match="positive"):
        resample(np.array([0.5], dtype=np.float32), 0, 16000)
    with pytest.raises(ValueError, match="positive"):
        resample(np.array([0.5], dtype=np.float32), 16000, -1)
