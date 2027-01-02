"""Распознавание исчерпанной квоты OpenCode Go в ограниченном теле ответа."""

import gzip
import io
import socket
import time
import zlib

from .errors import FramingError
from .http_wire import ResponseHead, framing_for_response
from .pool_lease_client import decode_json

_LIMIT = 65536
QUOTA_EXHAUSTED = "QUOTA_EXHAUSTED"


def classify_quota_429(status: int, body: bytes) -> str | None:
    if status != 429 or len(body) > _LIMIT:
        return None
    try:
        data = decode_json(body)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, dict):
        return None
    error, metadata = data.get("error"), data.get("metadata")
    if not isinstance(error, dict) or error.get("type") != "GoUsageLimitError":
        return None
    if metadata is not None and (not isinstance(metadata, dict) or metadata.get("product", "go") != "go"):
        return None
    return QUOTA_EXHAUSTED


def read_quota(up: socket.socket, head: ResponseHead, initial: bytes, timeout: float) -> tuple[bytes, bytes | None]:
    payload, wire = bytearray(), bytearray()
    framing = framing_for_response("POST", head.status, head.headers, payload.extend)
    end = time.monotonic() + timeout
    chunk = initial
    try:
        while True:
            if len(wire) + len(chunk) > _LIMIT:
                return bytes(wire) + chunk, None
            wire.extend(chunk)
            consumed = framing.feed(chunk)
            if framing.complete:
                return bytes(wire[: len(wire) - len(chunk) + consumed]), bytes(payload)
            remaining = end - time.monotonic()
            if remaining <= 0:
                break
            up.settimeout(remaining)
            chunk = up.recv(min(16384, _LIMIT + 1 - len(wire)))
            if not chunk:
                return bytes(wire), bytes(payload) if framing.on_eof() else None
    except (FramingError, OSError):
        pass
    return bytes(wire), None


def quota_reason(body: bytes | None, encoding: str) -> str | None:
    if body is None:
        return None
    if encoding == "gzip":
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(body)) as stream:
                body = stream.read(_LIMIT + 1)
        except (OSError, EOFError, zlib.error):
            return None
    return classify_quota_429(429, body)
