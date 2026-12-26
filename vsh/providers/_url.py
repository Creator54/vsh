import re
from urllib.parse import urlsplit

_URL_QUERY_RE = re.compile(r"(https?://[^\s?#]+)\?[^\s#\"'<>)]+")


def validate_http_url(url: str, *, allow_http: bool = True) -> str:
    """Validate that a URL uses an allowed HTTP(S) scheme and includes a host."""
    if not url or any(ch.isspace() or ord(ch) < 32 for ch in url):
        raise ValueError("Invalid URL")
    parsed = urlsplit(url)
    allowed = ("http", "https") if allow_http else ("https",)
    if parsed.scheme.lower() not in allowed or not parsed.hostname:
        raise ValueError(f"Unsupported or invalid URL scheme: {parsed.scheme or '(none)'}")
    return url


def redact_url_text(text: str) -> str:
    """Redact query strings from HTTP(S) URLs in logs and error strings."""
    return _URL_QUERY_RE.sub(r"\1?<redacted>", text)


def raise_for_redirect_or_status(response) -> None:
    """Reject 3xx redirects alongside HTTP 4xx/5xx error statuses."""
    import requests

    status = getattr(response, "status_code", None)
    if isinstance(status, int) and 300 <= status < 400:
        raise requests.HTTPError(f"Unexpected redirect ({status})", response=response)
    response.raise_for_status()


def log_http_error(prefix: str, error: Exception) -> None:
    """Log an HTTP error with redacted URL queries and bounded response body."""
    from loguru import logger

    logger.error(f"{prefix}: {redact_url_text(str(error))}")
    response = getattr(error, "response", None)
    if response is not None:
        text = getattr(response, "text", None)
        if text:
            logger.error(f"Response: {str(text)[:200]}")
