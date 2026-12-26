import copy
import http.client
import json
import re
import urllib.error
import urllib.request
from typing import Any
from urllib.parse import quote

from vsh.providers._url import redact_url_text, validate_http_url

_MAX_RESPONSE_BYTES = 10 * 1024 * 1024
_DEFAULT_URLOPEN = urllib.request.urlopen


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(req.full_url, code, f"Redirect blocked: {msg}", headers, fp)


_OPENER = urllib.request.build_opener(_NoRedirectHandler)


def _open_url(req: urllib.request.Request, timeout: float = 15):
    if (
        urllib.request.urlopen is not _DEFAULT_URLOPEN
        or getattr(urllib.request.urlopen, "__module__", "") != "urllib.request"
    ):
        return urllib.request.urlopen(req, timeout=timeout)
    return _OPENER.open(req, timeout=timeout)


class HttpThinker:
    """Send prompts to OpenAI, Ollama, Anthropic, or Gemini-compatible servers."""

    FORMATS: dict[str, dict[str, Any]] = {
        "openai": {
            "headers": {
                "Content-Type": "application/json",
                "Authorization": "Bearer {api_key}",
            },
            "body": {
                "model": "{model}",
                "messages": [{"role": "user", "content": "{prompt}"}],
            },
            "response_path": "choices.0.message.content",
        },
        "ollama": {
            "headers": {"Content-Type": "application/json"},
            "body": {
                "model": "{model}",
                "prompt": "{prompt}",
                "stream": False,
            },
            "response_path": "response",
        },
        "anthropic": {
            "headers": {
                "Content-Type": "application/json",
                "x-api-key": "{api_key}",
                "anthropic-version": "2023-06-01",
            },
            "body": {
                "model": "{model}",
                "messages": [{"role": "user", "content": "{prompt}"}],
                "max_tokens": 1024,
            },
            "response_path": "content.0.text",
        },
        "gemini": {
            "headers": {
                "Content-Type": "application/json",
                "x-goog-api-key": "{api_key}",
            },
            "body": {
                "contents": [{"role": "user", "parts": [{"text": "{prompt}"}]}],
            },
            "response_path": "candidates.0.content.parts.0.text",
        },
    }

    def __init__(
        self,
        endpoint: str,
        api_key: str = "",
        model: str = "",
        format: str = "openai",
        response_path: str = "",
        **kwargs,
    ):
        if format not in self.FORMATS:
            raise ValueError(f"Unsupported HTTP thinker format: {format!r}")
        self.api_key = api_key or ""
        self.model = model or ""
        if "{model}" in endpoint:
            if not self.model:
                raise ValueError("Model is required when endpoint contains '{model}'")
            endpoint = endpoint.replace("{model}", quote(self.model, safe=""))
        self.endpoint = validate_http_url(endpoint)
        self.format_spec: dict[str, Any] = copy.deepcopy(self.FORMATS[format])
        if response_path:
            self.format_spec["response_path"] = response_path

    def _substitute(self, obj, prompt: str):
        """Recursively substitute {api_key}, {model}, {prompt} in one pass."""
        replacements = {
            "{api_key}": self.api_key,
            "{model}": self.model,
            "{prompt}": prompt,
        }
        pattern = re.compile("|".join(re.escape(k) for k in replacements))

        def replace(value):
            if isinstance(value, str):
                return pattern.sub(lambda match: replacements[match.group(0)], value)
            if isinstance(value, dict):
                return {k: replace(v) for k, v in value.items()}
            if isinstance(value, list):
                return [replace(item) for item in value]
            return value

        return replace(obj)

    def _extract(self, data: Any, path: str):
        """Extract value from nested dict using dot-path (e.g. choices.0.message.content)."""
        current = data
        for part in path.split("."):
            if isinstance(current, dict):
                current = current.get(part)
            elif isinstance(current, list):
                try:
                    current = current[int(part)]
                except (ValueError, IndexError):
                    return None
            else:
                return None
            if current is None:
                return None
        return current

    def ask(self, prompt: str) -> str:
        if not prompt.strip():
            return "I did not catch that."

        raw_headers = {
            k: v for k, v in self.format_spec["headers"].items() if self.api_key or "{api_key}" not in str(v)
        }
        headers = self._substitute(raw_headers, prompt)
        body = self._substitute(self.format_spec["body"], prompt)
        payload = json.dumps(body).encode("utf-8")

        try:
            endpoint = validate_http_url(self.endpoint)
            req = urllib.request.Request(
                endpoint,
                data=payload,
                headers=headers,
                method="POST",
            )
            with _open_url(req, timeout=15) as resp:
                raw = resp.read(_MAX_RESPONSE_BYTES + 1)
                if len(raw) > _MAX_RESPONSE_BYTES:
                    return "Response too large from API"
                data = json.loads(raw.decode("utf-8"))
                text = self._extract(data, str(self.format_spec["response_path"]))
                if text is None:
                    return "Empty response from API"
                return str(text).strip()
        except urllib.error.HTTPError as e:
            try:
                body_bytes = e.read(200) if e.fp is not None else b""
            finally:
                e.close()
            body_text = redact_url_text(body_bytes.decode("utf-8", errors="replace"))
            return f"HTTP {e.code}: {body_text}" if body_text else f"HTTP {e.code}"
        except urllib.error.URLError as e:
            return f"Connection error: {redact_url_text(str(e.reason))}"
        except TimeoutError:
            return "Request timed out"
        except http.client.HTTPException as e:
            return f"HTTP error: {redact_url_text(str(e))}"
        except json.JSONDecodeError:
            return "API returned invalid JSON"
        except UnicodeDecodeError:
            return "API returned invalid text encoding"
        except ValueError as e:
            return f"Invalid request: {redact_url_text(str(e))}"
