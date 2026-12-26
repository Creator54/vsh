import itertools
from collections.abc import Iterator

from loguru import logger

_MAX_CHUNK_BYTES = 16 * 1024
_STREAM_TIMEOUT_SECONDS = 15.0


class GcpSTTProvider:
    """Google Cloud Speech-to-Text provider."""

    def __init__(self, language_code="en-US"):
        try:
            from google.cloud import speech

            self.speech = speech
            self.client = speech.SpeechClient()
        except ImportError as e:
            raise ImportError("google-cloud-speech is not installed. Please install it to use GCP STT.") from e
        except Exception as e:
            logger.error(f"Failed to initialize GCP Speech client (check GOOGLE_APPLICATION_CREDENTIALS): {e}")
            raise

        self.language_code = language_code

    def transcribe_stream(self, audio_stream: Iterator[bytes], on_phrase=None, rate: int = 16000) -> str:
        stream = iter(audio_stream)
        first_chunk = b""
        for chunk in stream:
            if chunk:
                first_chunk = chunk
                break
        if not first_chunk:
            return ""

        def request_generator():
            for chunk in itertools.chain((first_chunk,), stream):
                if not chunk:
                    continue
                for offset in range(0, len(chunk), _MAX_CHUNK_BYTES):
                    yield self.speech.StreamingRecognizeRequest(audio_content=chunk[offset : offset + _MAX_CHUNK_BYTES])

        config = self.speech.RecognitionConfig(
            encoding=self.speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=rate,
            language_code=self.language_code,
        )

        streaming_config = self.speech.StreamingRecognitionConfig(config=config, interim_results=True)

        try:
            responses = self.client.streaming_recognize(
                config=streaming_config,
                requests=request_generator(),
                timeout=_STREAM_TIMEOUT_SECONDS,
            )
        except Exception as e:
            logger.error(f"GCP STT streaming request failed to start: {e}")
            return ""

        final_transcripts = []
        try:
            for response in responses:
                if not response.results:
                    continue

                result = response.results[0]
                if not result.alternatives:
                    continue

                transcript = result.alternatives[0].transcript

                if result.is_final:
                    logger.debug(f"GCP STT final: {transcript}")
                    cleaned = transcript.strip()
                    if cleaned:
                        final_transcripts.append(cleaned)
                        if on_phrase:
                            on_phrase(cleaned)

        except Exception as e:
            logger.error(f"Error during GCP STT streaming: {e}")

        return " ".join(final_transcripts)
