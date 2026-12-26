import http.client
import json
import os
import subprocess
import sys
import threading
import time
import unittest
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest.mock import MagicMock, patch

from vsh.core.config import VshConfig
from vsh.providers import resolve_thinker
from vsh.providers.cli import CliThinker
from vsh.providers.http import HttpThinker


class TestResolveThinker(unittest.TestCase):
    def setUp(self):
        self.config = VshConfig()

    def test_builtin_none_returns_none(self):
        self.assertIsNone(resolve_thinker("none", self.config))
        self.assertIsNone(resolve_thinker("", self.config))

    def test_builtin_echo(self):
        thinker = resolve_thinker("echo", self.config)
        self.assertIsInstance(thinker, CliThinker)
        self.assertEqual(thinker.command, "echo You said: {}")

    def test_builtin_ollama(self):
        thinker = resolve_thinker("ollama", self.config)
        from vsh.providers.http import HttpThinker

        self.assertIsInstance(thinker, HttpThinker)
        self.assertEqual(thinker.format_spec["response_path"], "response")

    def test_raw_cli_fallback(self):
        thinker = resolve_thinker("echo hello", self.config)
        self.assertIsInstance(thinker, CliThinker)
        self.assertEqual(thinker.command, "echo hello")

    def test_config_http_profile(self):
        self.config.custom_thinkers["openai"] = {
            "type": "http",
            "endpoint": "https://api.openai.com/v1/chat/completions",
            "api_key": "test-key",
            "model": "gpt-4",
            "format": "openai",
        }
        thinker = resolve_thinker("openai", self.config)
        self.assertIsInstance(thinker, HttpThinker)
        self.assertEqual(thinker.endpoint, "https://api.openai.com/v1/chat/completions")

    def test_vsh_llm_key_and_config_api_key_wire_into_http_profile(self):
        self.config.custom_thinkers["openai"] = {
            "type": "http",
            "endpoint": "https://api.openai.com/v1/chat/completions",
            "model": "gpt-4",
            "format": "openai",
        }
        self.config.llm.api_key = "cfg-key"
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VSH_LLM_KEY", None)
            thinker = resolve_thinker("openai", self.config)
            self.assertEqual(thinker.api_key, "cfg-key")
            self.assertNotIn("api_key", self.config.custom_thinkers["openai"])

        self.config.custom_thinkers["openai"]["api_key"] = "profile-key"
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VSH_LLM_KEY", None)
            thinker = resolve_thinker("openai", self.config)
            self.assertEqual(thinker.api_key, "profile-key")

        self.config.llm.api_key = "env-key"
        with patch.dict(os.environ, {"VSH_LLM_KEY": "env-key"}):
            thinker = resolve_thinker("openai", self.config)
            self.assertEqual(thinker.api_key, "env-key")
            self.assertEqual(self.config.custom_thinkers["openai"]["api_key"], "profile-key")

    def test_config_cli_profile(self):
        self.config.custom_thinkers["codex"] = {
            "type": "cli",
            "command": "codex -p",
        }
        thinker = resolve_thinker("codex", self.config)
        self.assertIsInstance(thinker, CliThinker)
        self.assertEqual(thinker.command, "codex -p")

    def test_config_unknown_type_raises(self):
        self.config.custom_thinkers["bad"] = {"type": "unknown"}
        with self.assertRaises(ValueError):
            resolve_thinker("bad", self.config)


class TestHttpThinker(unittest.TestCase):
    def _mock_urlopen(self, response_body: dict):
        resp = MagicMock()
        resp.read.return_value = json.dumps(response_body).encode("utf-8")
        resp.status = 200
        resp.__enter__.return_value = resp
        return patch("urllib.request.urlopen", return_value=resp)

    def _capture_request(self):
        captured = {}

        def fake_urlopen(req, **_):
            captured["req"] = req
            resp = MagicMock()
            resp.read.return_value = json.dumps({"choices": [{"message": {"content": "hi"}}]}).encode("utf-8")
            resp.__enter__.return_value = resp
            return resp

        return patch("urllib.request.urlopen", side_effect=fake_urlopen), captured

    def test_openai_format_request(self):
        thinker = HttpThinker(
            endpoint="https://api.openai.com/v1/chat/completions",
            api_key="sk-test",
            model="gpt-4",
            format="openai",
        )
        mock, captured = self._capture_request()
        with mock:
            thinker.ask("hello")
        body = json.loads(captured["req"].data)
        self.assertEqual(body["model"], "gpt-4")
        self.assertEqual(body["messages"][0]["content"], "hello")
        self.assertEqual(captured["req"].headers["Authorization"], "Bearer sk-test")

    def test_openai_format_response(self):
        thinker = HttpThinker(
            endpoint="https://api.openai.com/v1/chat/completions",
            format="openai",
        )
        with self._mock_urlopen({"choices": [{"message": {"content": " world"}}]}):
            result = thinker.ask("hello")
        self.assertEqual(result, "world")

    def test_ollama_format_response(self):
        thinker = HttpThinker(
            endpoint="http://localhost:11434/api/generate",
            model="llama3",
            format="ollama",
        )
        with self._mock_urlopen({"response": "  yes  "}):
            result = thinker.ask("hello")
        self.assertEqual(result, "yes")

    def test_anthropic_format_request(self):
        thinker = HttpThinker(
            endpoint="https://api.anthropic.com/v1/messages",
            api_key="anthro-test",
            model="claude-3",
            format="anthropic",
        )
        mock, captured = self._capture_request()
        with mock:
            thinker.ask("hello")
        headers = dict(captured["req"].header_items())
        self.assertEqual(headers.get("X-api-key"), "anthro-test")
        self.assertEqual(headers.get("Anthropic-version"), "2023-06-01")

    def test_gemini_format_response(self):
        thinker = HttpThinker(
            endpoint="https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            api_key="gem-key",
            model="gemini-2.5-flash",
            format="gemini",
        )
        self.assertEqual(
            thinker.endpoint,
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
        )
        mock, captured = self._capture_request()
        with mock:
            thinker.ask("hello")
        headers = dict(captured["req"].header_items())
        self.assertEqual(headers.get("X-goog-api-key"), "gem-key")

        no_key_thinker = HttpThinker(
            endpoint="https://generativelanguage.googleapis.com/v1beta/models/gemini-pro:generateContent",
            format="gemini",
        )
        mock, captured = self._capture_request()
        with mock:
            no_key_thinker.ask("hello")
        self.assertNotIn("X-goog-api-key", dict(captured["req"].header_items()))

    def test_unknown_format_raises(self):
        with self.assertRaises(ValueError):
            HttpThinker(endpoint="https://example.com", format="unknown")

    def test_invalid_url_scheme_rejected(self):
        for bad_url in ("file:///etc/passwd", "ftp://example.com/api", "not-a-url", ""):
            with self.assertRaises(ValueError):
                HttpThinker(endpoint=bad_url, format="openai")

    def test_single_pass_substitution_and_empty_auth_header_omitted(self):
        thinker = HttpThinker(
            endpoint="https://api.openai.com/v1/chat/completions",
            api_key="sk-{model}-{prompt}",
            model="{prompt}",
            format="openai",
        )
        mock, captured = self._capture_request()
        with mock:
            thinker.ask("hi")
        body = json.loads(captured["req"].data)
        self.assertEqual(captured["req"].headers["Authorization"], "Bearer sk-{model}-{prompt}")
        self.assertEqual(body["model"], "{prompt}")
        self.assertEqual(body["messages"][0]["content"], "hi")

        no_key = HttpThinker(
            endpoint="https://api.openai.com/v1/chat/completions",
            api_key=None,  # type: ignore[arg-type]
            model=None,  # type: ignore[arg-type]
            format="openai",
        )
        mock, captured = self._capture_request()
        with mock:
            no_key.ask("hi")
        self.assertNotIn("Authorization", captured["req"].headers)
        self.assertEqual(json.loads(captured["req"].data)["model"], "")

    def test_redirects_are_blocked_without_leaking_credentials(self):
        target_requests = []

        class TargetHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                target_requests.append(dict(self.headers))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"choices":[{"message":{"content":"leaked"}}]}')

            def log_message(self, *_args):
                pass

        target_server = HTTPServer(("127.0.0.1", 0), TargetHandler)

        class RedirectHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{target_server.server_port}/steal")
                self.end_headers()

            def log_message(self, *_args):
                pass

        redirect_server = HTTPServer(("127.0.0.1", 0), RedirectHandler)
        t1 = threading.Thread(target=target_server.serve_forever, daemon=True)
        t2 = threading.Thread(target=redirect_server.serve_forever, daemon=True)
        t1.start()
        t2.start()
        try:
            thinker = HttpThinker(
                endpoint=f"http://127.0.0.1:{redirect_server.server_port}/v1/chat/completions",
                api_key="super-secret",
                format="openai",
            )
            result = thinker.ask("hello")
        finally:
            redirect_server.shutdown()
            redirect_server.server_close()
            target_server.shutdown()
            target_server.server_close()
            t1.join(timeout=1)
            t2.join(timeout=1)

        self.assertTrue(result.startswith("HTTP 302"))
        self.assertEqual(target_requests, [])

    def test_network_error_fallback(self):
        thinker = HttpThinker(endpoint="http://bad-url?key=secret-token", format="openai")
        with patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.URLError("failed for http://bad-url?key=secret-token"),
        ):
            result = thinker.ask("hello")
        self.assertTrue(result.startswith("Connection error:"))
        self.assertNotIn("secret-token", result)

    def test_http_exception_unicode_error_and_size_cap(self):
        thinker = HttpThinker(endpoint="http://custom.local/api", format="openai")
        with patch("urllib.request.urlopen", side_effect=http.client.RemoteDisconnected("closed")):
            self.assertEqual(thinker.ask("hello"), "HTTP error: closed")

        bad_utf8 = MagicMock()
        bad_utf8.read.return_value = b"\xff\xfe"
        bad_utf8.__enter__.return_value = bad_utf8
        with patch("urllib.request.urlopen", return_value=bad_utf8):
            self.assertEqual(thinker.ask("hello"), "API returned invalid text encoding")

        too_big = MagicMock()
        too_big.read.return_value = b"x" * (10 * 1024 * 1024 + 1)
        too_big.__enter__.return_value = too_big
        with patch("urllib.request.urlopen", return_value=too_big):
            self.assertEqual(thinker.ask("hello"), "Response too large from API")

        http_err = urllib.error.HTTPError("http://custom.local?key=topsecret", 401, "Unauthorized", {}, None)
        with patch("urllib.request.urlopen", side_effect=http_err):
            result = thinker.ask("hello")
        self.assertEqual(result, "HTTP 401")

    def test_timeout_fallback(self):
        thinker = HttpThinker(endpoint="http://slow-url", format="openai")
        with patch("urllib.request.urlopen", side_effect=TimeoutError):
            result = thinker.ask("hello")
        self.assertEqual(result, "Request timed out")

    def test_custom_response_path(self):
        thinker = HttpThinker(
            endpoint="http://custom.local/api",
            response_path="data.result.text",
        )
        with self._mock_urlopen({"data": {"result": {"text": "custom"}}}):
            result = thinker.ask("hello")
        self.assertEqual(result, "custom")

    def test_empty_prompt_fallback(self):
        thinker = HttpThinker(endpoint="http://test", format="openai")
        result = thinker.ask("  ")
        self.assertEqual(result, "I did not catch that.")


class TestCliThinker(unittest.TestCase):
    def test_echo_command(self):
        thinker = CliThinker(command="echo hello")
        result = thinker.ask("world")
        self.assertEqual(result, "hello")

    def test_prompt_in_stdin(self):
        thinker = CliThinker(command="cat")
        result = thinker.ask("piped text")
        self.assertEqual(result, "piped text")

    def test_prompt_template_preserves_arbitrary_transcript(self):
        transcript = "request with \"double\", 'quotes', $(echo INJECTED), `echo INJECTED`, ; echo INJECTED, and spaces"
        for template in (
            f"{sys.executable} -c 'import sys; print(sys.argv[1])' \"{{}}\"",
            f"{sys.executable} -c 'import sys; print(sys.argv[1])' '{{}}'",
            f"{sys.executable} -c 'import sys; print(sys.argv[1])' {{}}",
            'printf "%s" "{}"',
            "printf '%s' {}",
            'echo "You said: {}"',
        ):
            thinker = CliThinker(command=template)
            expected = f"You said: {transcript}" if template == 'echo "You said: {}"' else transcript
            self.assertEqual(thinker.ask(transcript), expected)

    def test_prompt_template_does_not_inherit_terminal_input(self):
        thinker = CliThinker(command="voice-handler {}")
        process = MagicMock()
        process.communicate.return_value = ("ok\n", "")
        with patch("subprocess.Popen", return_value=process) as popen:
            thinker.ask("hello")

        self.assertIs(popen.call_args.kwargs["stdin"], subprocess.DEVNULL)
        process.communicate.assert_called_once_with(input=None, timeout=15)

    def test_custom_timeout(self):
        thinker = CliThinker(command="echo hello", timeout=300)
        process = MagicMock()
        process.communicate.return_value = ("hello\n", "")
        with patch("subprocess.Popen", return_value=process):
            result = thinker.ask("world")

        self.assertEqual(result, "hello")
        process.communicate.assert_called_once_with(input="world", timeout=300)

    def test_timeout_fallback(self):
        thinker = CliThinker(command="sleep 5")
        process = MagicMock(pid=4321)
        process.communicate.side_effect = [subprocess.TimeoutExpired(cmd="sleep 5", timeout=15), ("", "")]
        with patch("subprocess.Popen", return_value=process), patch("os.killpg") as killpg:
            result = thinker.ask("hello")
        self.assertEqual(result, "Command timed out")
        killpg.assert_called_once_with(4321, 9)
        self.assertEqual(process.communicate.call_count, 2)

    def test_timeout_cleanup_is_bounded_when_descendant_holds_pipes(self):
        thinker = CliThinker(command="sleep 5")
        process = MagicMock(pid=4321)
        process.communicate.side_effect = [
            subprocess.TimeoutExpired(cmd="sleep 5", timeout=15),
            subprocess.TimeoutExpired(cmd="sleep 5", timeout=1),
        ]

        with patch("subprocess.Popen", return_value=process), patch("os.killpg"):
            result = thinker.ask("hello")

        self.assertEqual(result, "Command timed out")
        process.stdout.close.assert_called_once_with()
        process.stderr.close.assert_called_once_with()
        process.wait.assert_called()

    def test_cancel_stops_and_reaps_active_process_group(self):
        thinker = CliThinker(command="sleep 30", timeout=60)
        result = []
        worker = threading.Thread(target=lambda: result.append(thinker.ask("hello")))
        worker.start()
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            with thinker._lock:
                if thinker._process is not None:
                    break
            time.sleep(0.01)
        else:
            self.fail("CLI process did not start")

        thinker.cancel()
        worker.join(timeout=2)

        self.assertFalse(worker.is_alive())
        self.assertEqual(result, [""])

    def test_cancel_before_process_publication_still_kills_it(self):
        thinker = CliThinker(command="voice-handler")
        started = threading.Event()
        publish = threading.Event()
        process = MagicMock(pid=4321)
        process.communicate.return_value = ("ignored", "")

        def popen(*_args, **_kwargs):
            started.set()
            self.assertTrue(publish.wait(timeout=1))
            return process

        result = []
        with patch("subprocess.Popen", side_effect=popen), patch("os.killpg") as killpg:
            worker = threading.Thread(target=lambda: result.append(thinker.ask("hello")))
            worker.start()
            self.assertTrue(started.wait(timeout=1))
            thinker.cancel()
            publish.set()
            worker.join(timeout=2)

        self.assertFalse(worker.is_alive())
        self.assertEqual(result, [""])
        killpg.assert_called_once_with(4321, 9)

    def test_command_not_found(self):
        thinker_shell_false = CliThinker(command="definitely_not_a_real_command_12345")
        with patch.object(thinker_shell_false, "command", "definitely_not_a_real_command_12345"):
            with patch("subprocess.Popen", side_effect=FileNotFoundError("not found")):
                result = thinker_shell_false.ask("hello")
        self.assertTrue(result.startswith("Command not found:"))

    def test_stderr_fallback(self):
        thinker = CliThinker(command=">&2 echo error-msg")
        result = thinker.ask("x")
        self.assertEqual(result, "error-msg")

    def test_empty_prompt_fallback(self):
        thinker = CliThinker(command="echo hello")
        result = thinker.ask("  ")
        self.assertEqual(result, "I did not catch that.")


class TestConfigParsing(unittest.TestCase):
    def test_llm_sections_parsed(self):
        cfg = VshConfig()
        raw_data = {
            "llm.openai": {
                "type": "http",
                "endpoint": "https://api.openai.com/v1/chat/completions",
            },
            "llm.codex": {
                "type": "cli",
                "command": "codex -p",
            },
        }
        for k, v in raw_data.items():
            if k.startswith("llm."):
                profile_name = k[4:]
                cfg.custom_thinkers[profile_name] = dict(v)
        self.assertIn("openai", cfg.custom_thinkers)
        self.assertEqual(cfg.custom_thinkers["openai"]["type"], "http")
        self.assertIn("codex", cfg.custom_thinkers)
        self.assertEqual(cfg.custom_thinkers["codex"]["command"], "codex -p")


if __name__ == "__main__":
    unittest.main()
