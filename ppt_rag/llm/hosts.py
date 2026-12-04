"""Host allowlist and secret redaction for every outbound client (spec 3, 10.3)."""
from __future__ import annotations

import os
from urllib.parse import urlparse

NVIDIA_HOST = "integrate.api.nvidia.com"
ALLOWED = {
    "nvidia-api": {NVIDIA_HOST, "localhost", "127.0.0.1"},
    "claude-reads": {NVIDIA_HOST, "localhost", "127.0.0.1"},
    "local-only": {"localhost", "127.0.0.1"},
}


class HostNotAllowed(Exception):
    pass


def check_host(url: str, mode: str) -> str:
    if mode not in ALLOWED:
        raise HostNotAllowed(f"unknown MODE {mode!r}")
    host = urlparse(url).hostname or ""
    if host not in ALLOWED[mode]:
        raise HostNotAllowed(f"host {host!r} not allowed in MODE={mode}")
    return host


def redact(text: str) -> str:
    """Remove the NVIDIA_API_KEY value from any log or error string."""
    key = os.environ.get("NVIDIA_API_KEY", "")
    if key and len(key) >= 8:
        text = text.replace(key, "[REDACTED]")
    return text
