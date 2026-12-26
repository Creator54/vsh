import base64
import fcntl
import multiprocessing
import os
import sys
import tempfile
import threading
import unittest
import warnings
from io import BytesIO
from pathlib import Path
from types import ModuleType
from unittest.mock import MagicMock, patch

import numpy as np
import requests

from vsh.core.config import ProviderConfig, VshConfig
from vsh.providers import resolve_stt, resolve_tts
from vsh.providers.audio_format import decode_pcm16_wav, encode_pcm_wav
from vsh.providers.http_audio import HttpSTTProvider, HttpTTSProvider
from vsh.providers.polly import AwsPollyTTSProvider
from vsh.providers.sarvam import SarvamSTTProvider, SarvamTTSProvider
from vsh.providers.supertonic import SupertonicTTSProvider


def _wait_for_vosk_model(model_path: str, results):
    from vsh.providers.vosk import VoskSTTProvider

    provider = VoskSTTProvider.__new__(VoskSTTProvider)
    provider.model_name = Path(model_path).name
    lock_path = Path(model_path).with_name(f".{Path(model_path).name}.lock")
    with lock_path.open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            results.put("waiting")
        else:
            fcntl.flock(lock, fcntl.LOCK_UN)
            results.put("not-waiting")
    try:
        provider._ensure_model(model_path, None)
        results.put("ok")
    except Exception as error:
        results.put(type(error).__name__)


class TestProviders(unittest.TestCase):
    @patch("vsh.providers.logger.error")
    def test_resolve_stt_can_surface_initialization_error(self, log_error):
        config = VshConfig()
        config.stt.provider = "sarvam"

        with self.assertRaisesRegex(ValueError, "Sarvam API key is required"):
            resolve_stt(config, raise_errors=True)

        log_error.assert_not_called()

    def test_none_disables_tts(self):
        config = VshConfig()
        config.tts.provider = "none"

        self.assertIsNone(resolve_tts(config))

    def test_resolve_tts_wires_supertonic_voice_from_model(self):
        config = VshConfig()
        config.tts.provider = "supertonic"
        config.tts.model = "M2"
        provider = resolve_tts(config)
        self.assertIsInstance(provider, SupertonicTTSProvider)
        self.assertEqual(provider.voice, "M2")

        config.tts.model = ""
        default_provider = resolve_tts(config)
        self.assertEqual(default_provider.voice, "F1")

        with self.assertRaises(ValueError):
            SupertonicTTSProvider(voice="../evil")

    @patch("supertonic.TTS")
    def test_supertonic_tts_synthesis(self, mock_tts_class):
        mock_engine = MagicMock()
        mock_engine.sample_rate = 44100
        mock_engine.get_voice_style.return_value = MagicMock()
        mock_wav = MagicMock()
        mock_wav.flatten.return_value = np.zeros(1000)
        mock_engine.synthesize.return_value = (mock_wav, 1.0)
        mock_tts_class.return_value = mock_engine

        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory) / "model"
            model_dir.mkdir()
            loader = ModuleType("supertonic.loader")
            loader.get_cache_dir = lambda: model_dir
            loader.has_all_onnx_modules = lambda _path: True
            loader.download_model = MagicMock()
            with patch.dict(sys.modules, {"supertonic.loader": loader}):
                tts = SupertonicTTSProvider()
                self.assertIsNone(tts.engine)
                result = tts.synthesize(text="test. check.")
        self.assertIsNotNone(result)
        self.assertIsInstance(result, np.ndarray)

    @patch("supertonic.TTS")
    def test_parallel_supertonic_initialization_downloads_once(self, mock_tts_class):
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory) / "model"
            model_dir.mkdir()
            complete = model_dir / "complete"
            download_started = threading.Event()
            finish_download = threading.Event()
            downloads = []

            def download(_path):
                downloads.append(1)
                download_started.set()
                assert finish_download.wait(timeout=2)
                complete.touch()

            loader = ModuleType("supertonic.loader")
            loader.get_cache_dir = lambda: model_dir
            loader.has_all_onnx_modules = lambda _path: complete.exists()
            loader.download_model = download
            engine = MagicMock(sample_rate=44100)
            engine.get_voice_style.return_value = object()
            wav = MagicMock()
            wav.flatten.return_value = np.zeros(1)
            engine.synthesize.return_value = (wav, 1.0)
            mock_tts_class.return_value = engine
            providers = (SupertonicTTSProvider(), SupertonicTTSProvider())
            threads = [threading.Thread(target=provider.synthesize, args=("hello",)) for provider in providers]

            with patch.dict(sys.modules, {"supertonic.loader": loader}):
                threads[0].start()
                self.assertTrue(download_started.wait(timeout=1))
                threads[1].start()
                finish_download.set()
                for thread in threads:
                    thread.join(timeout=2)

            self.assertEqual(downloads, [1])
            self.assertTrue(all(not thread.is_alive() for thread in threads))

    @patch("supertonic.TTS")
    def test_supertonic_waits_for_download_finalization_after_files_appear(self, mock_tts_class):
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory) / "model"
            model_dir.mkdir()
            complete = model_dir / "complete"
            files_visible = threading.Event()
            finish_download = threading.Event()
            engine_started = threading.Event()

            def download(_path):
                complete.touch()
                files_visible.set()
                assert finish_download.wait(timeout=2)

            loader = ModuleType("supertonic.loader")
            loader.get_cache_dir = lambda: model_dir
            loader.has_all_onnx_modules = lambda _path: complete.exists()
            loader.download_model = download
            engine = MagicMock(sample_rate=44100)
            engine.get_voice_style.return_value = object()
            wav = MagicMock()
            wav.flatten.return_value = np.zeros(1)
            engine.synthesize.return_value = (wav, 1.0)
            mock_tts_class.side_effect = lambda **_kwargs: engine_started.set() or engine
            providers = (SupertonicTTSProvider(), SupertonicTTSProvider())
            threads = [threading.Thread(target=provider.synthesize, args=("hello",)) for provider in providers]

            with patch.dict(sys.modules, {"supertonic.loader": loader}):
                threads[0].start()
                self.assertTrue(files_visible.wait(timeout=1))
                threads[1].start()
                started_early = engine_started.wait(timeout=0.1)
                finish_download.set()
                for thread in threads:
                    thread.join(timeout=2)

            self.assertFalse(started_early)
            self.assertTrue(all(not thread.is_alive() for thread in threads))
            self.assertEqual(mock_tts_class.call_count, 2)

    @patch("supertonic.TTS")
    def test_failed_supertonic_download_releases_install_lock(self, mock_tts_class):
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory) / "model"
            model_dir.mkdir()
            complete = model_dir / "complete"
            attempts = []

            def download(_path):
                attempts.append(1)
                if len(attempts) == 1:
                    raise RuntimeError("download failed")
                complete.touch()

            loader = ModuleType("supertonic.loader")
            loader.get_cache_dir = lambda: model_dir
            loader.has_all_onnx_modules = lambda _path: complete.exists()
            loader.download_model = download
            engine = MagicMock(sample_rate=44100)
            engine.get_voice_style.return_value = object()
            wav = MagicMock()
            wav.flatten.return_value = np.zeros(1)
            engine.synthesize.return_value = (wav, 1.0)
            mock_tts_class.return_value = engine

            with patch.dict(sys.modules, {"supertonic.loader": loader}):
                with self.assertRaisesRegex(RuntimeError, "download failed"):
                    SupertonicTTSProvider().synthesize("hello")
                result = SupertonicTTSProvider().synthesize("hello")

            self.assertEqual(attempts, [1, 1])
            self.assertIsInstance(result, np.ndarray)

    @patch("requests.post")
    def test_http_stt_sends_the_same_pcm_as_wav(self, post):
        response = MagicMock()
        response.json.return_value = {"text": "pwd"}
        post.return_value = response
        provider = HttpSTTProvider(
            ProviderConfig(endpoint="https://speech.example", format="openai_whisper", model="whisper")
        )
        pcm = np.array([-1000, 0, 1000], dtype=np.int16).tobytes()

        result = provider.transcribe_stream([pcm[:2], pcm[2:]], rate=16000)

        self.assertEqual(result, "pwd")
        wav = post.call_args.kwargs["files"]["file"][1]
        np.testing.assert_array_equal(decode_pcm16_wav(wav), np.frombuffer(pcm, dtype=np.int16) / 32768.0)
        self.assertEqual(post.call_args.kwargs["timeout"], 15)
        self.assertFalse(post.call_args.kwargs["allow_redirects"])
        self.assertNotIn("language", post.call_args.kwargs["data"])

    @patch("requests.post")
    def test_http_stt_sarvam_format_and_url_validation(self, post):
        with self.assertRaises(ValueError):
            HttpSTTProvider(ProviderConfig(endpoint="file:///etc/passwd"))

        post.return_value = MagicMock(status_code=200)
        post.return_value.json.return_value = {"transcript": "ls"}
        provider = HttpSTTProvider(ProviderConfig(endpoint="https://speech.example", api_key="k", format="sarvam"))
        self.assertEqual(provider.transcribe_stream([b"\x01\x00"]), "ls")
        self.assertEqual(post.call_args.kwargs["headers"]["api-subscription-key"], "k")
        self.assertNotIn("Authorization", post.call_args.kwargs["headers"])
        self.assertFalse(post.call_args.kwargs["allow_redirects"])

    @patch("requests.post")
    def test_http_stt_rejects_non_transcript_json(self, post):
        provider = HttpSTTProvider(ProviderConfig(endpoint="https://speech.example"))
        callback = MagicMock()

        for payload in ([], {"error": "failed"}, {"text": 123}):
            post.return_value.json.return_value = payload
            self.assertEqual(provider.transcribe_stream([b"\0\0"], on_phrase=callback), "")

        callback.assert_not_called()

    @patch("requests.post")
    def test_http_stt_accepts_empty_transcript_as_silence(self, post):
        post.return_value.json.return_value = {"text": ""}
        provider = HttpSTTProvider(ProviderConfig(endpoint="https://speech.example"))

        with patch("vsh.providers.http_audio.logger.warning") as warning:
            self.assertEqual(provider.transcribe_stream([b"\0\0"]), "")

        warning.assert_not_called()

    @patch("requests.post")
    def test_sarvam_stt_rejects_non_string_transcript(self, post):
        post.return_value.json.return_value = {"transcript": 123}
        callback = MagicMock()
        provider = SarvamSTTProvider(ProviderConfig(api_key="secret"))

        result = provider.transcribe_stream([b"\0\0"], on_phrase=callback)

        self.assertEqual(result, "")
        callback.assert_not_called()

    @patch("requests.post")
    def test_sarvam_stt_accepts_empty_transcript_as_silence(self, post):
        post.return_value.json.return_value = {"transcript": ""}
        provider = SarvamSTTProvider(ProviderConfig(api_key="secret"))

        with patch("vsh.providers.sarvam.logger.warning") as warning:
            self.assertEqual(provider.transcribe_stream([b"\0\0"]), "")

        warning.assert_not_called()

    @patch("requests.post")
    def test_sarvam_stt_accepts_rate_and_skips_empty_stream(self, post):
        post.return_value = MagicMock(status_code=200)
        post.return_value.json.return_value = {"transcript": "ls"}
        provider = SarvamSTTProvider(ProviderConfig(api_key="secret"))

        self.assertEqual(provider.transcribe_stream([], rate=24000), "")
        post.assert_not_called()

        self.assertEqual(provider.transcribe_stream([b"\x01\x00"], rate=24000), "ls")
        wav = post.call_args.kwargs["files"]["file"][1]
        import wave

        with wave.open(BytesIO(wav), "rb") as stream:
            self.assertEqual(stream.getframerate(), 24000)
        self.assertFalse(post.call_args.kwargs["allow_redirects"])

    @patch("requests.post")
    def test_sarvam_rejects_redirects_and_truncates_error_response(self, post):
        post.return_value = MagicMock(status_code=302)
        stt = SarvamSTTProvider(ProviderConfig(api_key="secret"))
        self.assertEqual(stt.transcribe_stream([b"\x01\x00"]), "")

        err_resp = MagicMock(text="X" * 500)
        err = requests.HTTPError("boom", response=err_resp)
        post.return_value = MagicMock(status_code=400)
        post.return_value.raise_for_status.side_effect = err
        tts = SarvamTTSProvider(ProviderConfig(api_key="secret"))
        with patch("vsh.providers.sarvam.logger.error") as log_err, self.assertRaises(requests.HTTPError):
            tts.synthesize("hello")
        logged = " ".join(str(call.args[0]) for call in log_err.call_args_list)
        self.assertIn("X" * 200, logged)
        self.assertNotIn("X" * 201, logged)

    @patch("requests.post")
    def test_http_tts_decodes_wav_samples(self, post):
        pcm = np.array([-32768, 0, 32767], dtype=np.int16)
        response = MagicMock(content=encode_pcm_wav(pcm.tobytes(), 24000))
        post.return_value = response
        provider = HttpTTSProvider(ProviderConfig(endpoint="https://speech.example", format="openai_tts"))

        result = provider.synthesize("hello")

        np.testing.assert_array_equal(result, pcm.astype(np.float32) / 32768.0)
        self.assertEqual(provider.sample_rate, 24000)
        self.assertEqual(post.call_args.kwargs["timeout"], 15)
        self.assertFalse(post.call_args.kwargs["allow_redirects"])
        self.assertEqual(post.call_args.kwargs["json"]["voice"], "alloy")
        self.assertEqual(post.call_args.kwargs["json"]["model"], "tts-1")

    @patch("requests.post")
    def test_http_tts_elevenlabs_and_error_raising(self, post):
        with self.assertRaises(ValueError):
            HttpTTSProvider(ProviderConfig(endpoint="ftp://speech.example"))

        pcm = np.array([-100, 100], dtype=np.int16)
        post.return_value = MagicMock(status_code=200, content=encode_pcm_wav(pcm.tobytes(), 22050))
        el = HttpTTSProvider(
            ProviderConfig(
                endpoint="https://api.elevenlabs.io/v1/text-to-speech/v1", api_key="el-key", format="elevenlabs"
            )
        )
        el.synthesize("hi")
        self.assertEqual(post.call_args.kwargs["headers"]["xi-api-key"], "el-key")
        self.assertNotIn("Authorization", post.call_args.kwargs["headers"])
        self.assertEqual(post.call_args.kwargs["json"], {"text": "hi"})

        post.return_value = MagicMock(status_code=302)
        with self.assertRaises(requests.HTTPError):
            el.synthesize("hi")

        post.side_effect = requests.ConnectionError("https://speech.example?key=secret failed")
        with patch("vsh.providers.http_audio.logger.error") as log_err, self.assertRaises(requests.ConnectionError):
            el.synthesize("hi")
        self.assertNotIn("secret", str(log_err.call_args))

    def test_polly_uses_native_pcm_rate(self):
        pcm = np.array([-1000, 0, 1000], dtype=np.int16)
        stream = MagicMock()
        stream.read.return_value = pcm.tobytes()
        provider = AwsPollyTTSProvider.__new__(AwsPollyTTSProvider)
        provider.voice = "Matthew"
        provider.sample_rate = 16000
        provider.client = MagicMock()
        provider.client.synthesize_speech.return_value = {"AudioStream": stream}

        result = provider.synthesize("hello")

        np.testing.assert_array_equal(result, pcm.astype(np.float32) / 32768.0)
        self.assertEqual(provider.sample_rate, 16000)
        stream.close.assert_called_once_with()

    def test_polly_raises_on_missing_stream_or_client_error(self):
        provider = AwsPollyTTSProvider.__new__(AwsPollyTTSProvider)
        provider.voice = "Matthew"
        provider.sample_rate = 16000
        provider.client = MagicMock()
        provider.client.synthesize_speech.return_value = {}

        with self.assertRaisesRegex(ValueError, "No AudioStream"):
            provider.synthesize("hello")

        provider.client.synthesize_speech.side_effect = RuntimeError("polly down")
        with self.assertRaisesRegex(RuntimeError, "polly down"):
            provider.synthesize("hello")

    @patch("requests.post")
    def test_sarvam_uses_native_wav_rate(self, post):
        pcm = np.array([-1000, 0, 1000], dtype=np.int16)
        response = MagicMock()
        response.json.return_value = {"audios": [base64.b64encode(encode_pcm_wav(pcm.tobytes(), 24000)).decode()]}
        post.return_value = response
        provider = SarvamTTSProvider(ProviderConfig(api_key="secret", model="priya"))

        result = provider.synthesize("hello")

        np.testing.assert_array_equal(result, pcm.astype(np.float32) / 32768.0)
        self.assertEqual(provider.sample_rate, 24000)
        self.assertEqual(post.call_args.kwargs["json"]["speech_sample_rate"], 24000)

    def test_vosk_provider_requires_configured_model_name(self):
        from vsh.providers.vosk import VoskSTTProvider

        with self.assertRaises(ValueError) as ctx:
            VoskSTTProvider(model_name="", model_url="")
        self.assertIn("No Vosk model name configured", str(ctx.exception))

    def test_vosk_provider_requires_url_when_model_path_missing(self):
        from vsh.providers.vosk import VoskSTTProvider

        with tempfile.TemporaryDirectory() as home, patch("pathlib.Path.home", return_value=Path(home)):
            with self.assertRaises(ValueError) as ctx:
                VoskSTTProvider(model_name="nonexistent-model", model_url="")
        self.assertIn("no download URL is configured", str(ctx.exception))

    @patch("vsh.providers.vosk.Model")
    def test_vosk_provider_loads_existing_local_model(self, mock_model_cls):
        from vsh.providers.vosk import VoskSTTProvider

        with (
            tempfile.TemporaryDirectory() as home,
            patch.dict(os.environ, {"XDG_DATA_HOME": ""}),
            patch("pathlib.Path.home", return_value=Path(home)),
        ):
            (Path(home) / ".local/share/vsh/models/installed-model").mkdir(parents=True)
            provider = VoskSTTProvider(model_name="installed-model")
            self.assertEqual(provider.model_name, "installed-model")
            mock_model_cls.assert_called_once()

    @patch("vsh.providers.vosk.Model")
    def test_vosk_provider_honors_xdg_data_home(self, mock_model_cls):
        from vsh.providers.vosk import VoskSTTProvider

        with tempfile.TemporaryDirectory() as data_home, patch.dict(os.environ, {"XDG_DATA_HOME": data_home}):
            model_path = Path(data_home) / "vsh/models/installed-model"
            model_path.mkdir(parents=True)

            VoskSTTProvider(model_name="installed-model")

        mock_model_cls.assert_called_once_with(str(model_path))

    @patch("vsh.providers.vosk.Model")
    def test_existing_vosk_model_cleans_stale_install_staging(self, _mock_model_cls):
        from vsh.providers.vosk import VoskSTTProvider

        with tempfile.TemporaryDirectory() as home, patch("pathlib.Path.home", return_value=Path(home)):
            parent = Path(home) / ".local/share/vsh/models"
            (parent / "installed-model").mkdir(parents=True)
            staging = parent / ".installed-model.installing"
            staging.mkdir()
            (staging / "model.zip").write_bytes(b"stale")

            VoskSTTProvider(model_name="installed-model")

            self.assertFalse(staging.exists())

    def test_vosk_download_uses_verified_tls(self):
        from vsh.providers.vosk import VoskSTTProvider

        response = MagicMock()
        response.headers = {}
        response.read.return_value = b""
        response.__enter__.return_value = response
        provider = VoskSTTProvider.__new__(VoskSTTProvider)
        provider.model_name = "model"

        with tempfile.TemporaryDirectory() as temp_dir:

            def unpack(_archive, destination):
                (Path(destination) / "model").mkdir()

            with (
                patch("urllib.request.urlopen", return_value=response) as urlopen,
                patch("shutil.unpack_archive", side_effect=unpack),
            ):
                provider._ensure_model(f"{temp_dir}/model", "https://example.test/model.zip")

        self.assertNotIn("context", urlopen.call_args.kwargs)
        self.assertEqual(urlopen.call_args.kwargs["timeout"], 30)

    def test_parallel_vosk_initialization_waits_and_reuses_completed_model(self):
        context = multiprocessing.get_context("spawn")
        with tempfile.TemporaryDirectory() as temp_dir:
            parent = Path(temp_dir)
            model_path = parent / "model"
            lock_path = parent / ".model.lock"
            results = context.Queue()

            with lock_path.open("a+") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                process = context.Process(target=_wait_for_vosk_model, args=(str(model_path), results))
                process.start()
                self.assertEqual(results.get(timeout=5), "waiting")
                model_path.mkdir()
                (model_path / "ready").write_text("ok")
                fcntl.flock(lock, fcntl.LOCK_UN)

            process.join(2)
            self.assertEqual(process.exitcode, 0)
            self.assertEqual(results.get(timeout=1), "ok")
            self.assertEqual((model_path / "ready").read_text(), "ok")

    def test_failed_vosk_install_is_not_published_and_can_retry(self):
        from vsh.providers.vosk import VoskSTTProvider

        provider = VoskSTTProvider.__new__(VoskSTTProvider)
        provider.model_name = "model"
        response = MagicMock(headers={})
        response.read.return_value = b""
        response.__enter__.return_value = response

        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "model"

            def fail_after_partial_extract(_archive, destination):
                (Path(destination) / "model").mkdir()
                raise ValueError("broken archive")

            with (
                patch("urllib.request.urlopen", return_value=response),
                patch("shutil.unpack_archive", side_effect=fail_after_partial_extract),
                self.assertRaisesRegex(ValueError, "broken archive"),
            ):
                provider._ensure_model(model_path, "https://example.test/model.zip")

            self.assertFalse(model_path.exists())
            self.assertFalse((Path(temp_dir) / ".model.installing").exists())

            def unpack(_archive, destination):
                staged = Path(destination) / "model"
                staged.mkdir()
                (staged / "ready").write_text("ok")

            with (
                patch("urllib.request.urlopen", return_value=response),
                patch("shutil.unpack_archive", side_effect=unpack),
            ):
                provider._ensure_model(model_path, "https://example.test/model.zip")

            self.assertEqual((model_path / "ready").read_text(), "ok")

    def test_vosk_rejects_path_traversal_symlinks_and_bad_download_urls(self):
        import importlib

        import vsh.providers.vosk as vosk_mod
        from vsh.providers.vosk import VoskSTTProvider

        before_filters = list(warnings.filters)
        importlib.reload(vosk_mod)
        self.assertEqual(warnings.filters, before_filters)

        for bad_name in ("../escape", "a/b", "a\\b", ".", ".."):
            with self.assertRaisesRegex(ValueError, "Invalid Vosk model name"):
                VoskSTTProvider(model_name=bad_name)

        provider = VoskSTTProvider.__new__(VoskSTTProvider)
        provider.model_name = "model"

        with tempfile.TemporaryDirectory() as temp_dir:
            link_path = Path(temp_dir) / "model"
            link_path.symlink_to(Path(temp_dir) / "missing-target")
            with self.assertRaisesRegex(ValueError, "symlinked"):
                provider._ensure_model(link_path, "https://example.test/model.zip")

            with self.assertRaisesRegex(ValueError, "URL scheme"):
                provider._ensure_model(Path(temp_dir) / "ok-model", "file:///tmp/model.zip")

            oversized = MagicMock(headers={"Content-Length": str(3 * 1024 * 1024 * 1024)})
            oversized.__enter__.return_value = oversized
            with patch("urllib.request.urlopen", return_value=oversized):
                with self.assertRaisesRegex(ValueError, "exceeds limit"):
                    provider._ensure_model(Path(temp_dir) / "big-model", "https://example.test/big.zip")

            streamed_too_big = MagicMock(headers={})
            streamed_too_big.read.side_effect = [b"x" * 16, b""]
            streamed_too_big.__enter__.return_value = streamed_too_big
            with (
                patch("vsh.providers.vosk._MAX_MODEL_BYTES", 8),
                patch("urllib.request.urlopen", return_value=streamed_too_big),
            ):
                with self.assertRaisesRegex(ValueError, "exceeds limit"):
                    provider._ensure_model(Path(temp_dir) / "stream-big", "https://example.test/big.zip")

    def test_gcp_stt_chunks_audio_sets_timeout_and_skips_empty_stream(self):
        from vsh.providers.gcp_stt import GcpSTTProvider

        fake_speech = MagicMock()
        fake_speech.StreamingRecognizeRequest.side_effect = lambda **kw: kw
        mock_client = MagicMock()
        fake_speech.SpeechClient.return_value = mock_client

        with patch.dict(
            sys.modules, {"google.cloud": MagicMock(speech=fake_speech), "google.cloud.speech": fake_speech}
        ):
            provider = GcpSTTProvider()

        self.assertEqual(provider.transcribe_stream(iter([b"", b""])), "")
        mock_client.streaming_recognize.assert_not_called()

        captured_chunks = []

        def fake_streaming_recognize(*, config, requests, timeout):
            self.assertEqual(timeout, 15.0)
            captured_chunks.extend(req["audio_content"] for req in requests)
            alt = MagicMock(transcript="hello world")
            res = MagicMock(is_final=True, alternatives=[alt])
            return [MagicMock(results=[res])]

        mock_client.streaming_recognize.side_effect = fake_streaming_recognize
        big_audio = b"a" * 40000
        transcript = provider.transcribe_stream(iter([b"", big_audio]), rate=16000)

        self.assertEqual(transcript, "hello world")
        self.assertEqual(b"".join(captured_chunks), big_audio)
        self.assertTrue(all(len(c) <= 16384 for c in captured_chunks))


if __name__ == "__main__":
    unittest.main()
