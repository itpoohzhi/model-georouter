"""Жизненный цикл аренды и однократный повтор для OpenCode Go."""

from __future__ import annotations

import gzip
import io
import math
import re
import socket
import time
import zlib
from collections.abc import Callable
from datetime import UTC, datetime
from hashlib import sha256
from typing import TYPE_CHECKING
from uuid import uuid4

from .config import AdapterConfig
from .errors import FramingError, PoolKeyUnavailableError
from .http_wire import RequestHead, ResponseHead, connection_tokens, framing_for_response, header_values
from .pool_credentials import PoolKeyFailure, Secret
from .pool_lease_client import LeaseClientError, LeaseGrant, OutcomeReceipt, PoolLeaseClient, decode_json
from .retry_budget import EgressDeadline

if TYPE_CHECKING:
    from .bridge_server import _Handler

_LIMIT = 65536
_QUOTA = "QUOTA_EXHAUSTED"
_SESSION = "x-opencode-session"
_SESSION_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,63}")
_INFERENCE = re.compile(
    r"/inference/go/(?:openai/v1/(?:responses|chat/completions)|anthropic/v1/messages|"
    r"google/v1beta/models/[^/:]+:(?:generateContent|streamGenerateContent))"
)
POOL_CREDENTIAL_HEADERS = frozenset({
    "authorization", "proxy-authorization", "x-api-key", "anthropic-api-key", "api-key",
    "x-goog-api-key", "x-auth-token", "x-access-token", "cookie",
})  # fmt: skip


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
    return _QUOTA


def _session_hop(req: RequestHead) -> bool:
    return _SESSION in connection_tokens(req.headers) or any(
        token.strip().lower() == _SESSION
        for value in header_values(req.headers, "proxy-connection")
        for token in value.split(",")
    )


def derive_session_id(req: RequestHead) -> str:
    values = header_values(req.headers, _SESSION)
    if len(values) == 1 and _SESSION_ID.fullmatch(values[0]) and not _session_hop(req):
        return f"georouter:{sha256(values[0].encode('ascii')).hexdigest()[:16]}"
    return f"georouter-req:{uuid4().hex[:16]}"


def _file_session(handler: _Handler, req: RequestHead, cfg: AdapterConfig) -> None:
    if _session_hop(req):
        metric = "hop_by_hop"
    elif header_values(req.headers, _SESSION):
        metric = "client_passed"
    elif cfg.session_header_enabled and cfg.session_header_value:
        handler._pool_session = cfg.session_header_value
        metric = "injected"
    else:
        metric = "disabled"
    handler._bridge.metrics.incr(f"pool_session_header_{metric}")


def prepare_request(
    handler: _Handler,
    req: RequestHead,
    cfg: AdapterConfig,
    query: str,
    read_file: Callable[[str], tuple[Secret | None, PoolKeyFailure | None]],
) -> None:
    metrics = handler._bridge.metrics
    lease_mode = cfg.pool_max_switches == 1
    if not lease_mode:
        _file_session(handler, req, cfg)
    if query:
        metrics.incr("pool_key_unavailable_invalid_request")
        raise PoolKeyUnavailableError("invalid_request")
    if lease_mode:
        handler._rotation = PoolRotation(cfg, derive_session_id(req))
        handler.retry_allowed, handler.license_retries_left = False, 0
        if _session_hop(req):
            req.headers[:] = [(k, v) for k, v in req.headers if k.lower() != _SESSION]
    else:
        secret, failure = read_file(cfg.key_file)
        if failure is not None:
            metrics.incr(f"pool_key_unavailable_{failure.reason}")
            raise PoolKeyUnavailableError(failure.reason)
        assert secret is not None
        handler._pool_secret = secret.value
        metrics.incr("pool_key_ok")
    req.headers[:] = [(k, v) for k, v in req.headers if k.lower() not in POOL_CREDENTIAL_HEADERS]


def _read_quota(up: socket.socket, head: ResponseHead, initial: bytes, timeout: float) -> tuple[bytes, bytes | None]:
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


def _quota_reason(body: bytes | None, encoding: str) -> str | None:
    if body is None:
        return None
    if encoding == "gzip":
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(body)) as stream:
                body = stream.read(_LIMIT + 1)
        except (OSError, EOFError, zlib.error):
            return None
    return classify_quota_429(429, body)


def _grant_active(grant: LeaseGrant) -> bool:
    return grant.expires_at > datetime.now(UTC)


class PoolRotation:
    def __init__(self, cfg: AdapterConfig, session_id: str):
        self._cfg, self._session_id = cfg, session_id
        self._client = PoolLeaseClient(cfg.pool_socket)
        self._grant: LeaseGrant | None = None
        self._quota_response: tuple[ResponseHead, bytes] | None = None

    @property
    def secret(self) -> str:
        if self._grant is None or not _grant_active(self._grant):
            self._grant = None
            raise PoolKeyUnavailableError("lease_expired")
        return self._grant.secret.value

    def acquire(self, model: str | None, deadline: EgressDeadline) -> None:
        if not model:
            raise PoolKeyUnavailableError("model_required")
        remaining = deadline.remaining()
        ttl_s = max(60, min(3600, math.ceil(remaining) + 30))
        try:
            self._grant = self._client.acquire_lease(
                self._cfg.pool_vendor_id, model, self._session_id, uuid4().hex, timeout_s=remaining, ttl_s=ttl_s
            )
        except LeaseClientError:
            raise PoolKeyUnavailableError("lease_unavailable") from None
        _ = self.secret

    def settle(self, reason: str = "", *, timeout_s: float | None = None) -> OutcomeReceipt | None:
        grant, self._grant = self._grant, None
        if grant is None or (timeout_s is not None and timeout_s <= 0):
            return None
        timeout = min(1.0, timeout_s) if timeout_s is not None else 1.0
        scope, target = ("ACCOUNT", "@lease-account") if reason else ("TRANSIENT", grant.egress_profile_id)
        now = datetime.now(UTC)
        try:
            return self._client.report_outcome(
                grant, healthy=False, scope=scope, target=target, reason=reason, observed_at=now, timeout_s=timeout
            )
        except LeaseClientError:
            return None

    def _still_enabled(self, handler: _Handler) -> bool:
        live = handler._bridge.config_manager.get().adapters.get("opencode-pool")
        return live is not None and (live.pool_socket, live.pool_vendor_id, live.pool_max_switches) == (
            self._cfg.pool_socket,
            self._cfg.pool_vendor_id,
            1,
        )

    def run(self, handler: _Handler, pool: str, deadline: EgressDeadline, probe: str) -> None:
        self._deadline = deadline
        handler._attempt(pool, "", deadline, allow_fallback=False, probe=probe)
        original = self._quota_response
        if original is None:
            return
        assert self._grant is not None
        tried_slot = self._grant.slot_id
        receipt = self.settle(_QUOTA, timeout_s=deadline.remaining())
        if receipt and receipt.accepted and receipt.lease_state == "RELEASED" and self._retry(handler, tried_slot):
            return
        handler._send_transformed_response(*original, preserve_framing=True)

    def _retry(self, handler: _Handler, tried_slot: str) -> bool:
        if self._deadline.expired() or not self._still_enabled(handler):
            return False
        try:
            self.acquire(handler.model, self._deadline)
            assert self._grant is not None
            if self._grant.slot_id == tried_slot or not self._still_enabled(handler) or self._deadline.expired():
                return False
            self._quota_response = None
            _ = self.secret
            handler.replayed = True
            handler._bridge.metrics.incr("replays")
            handler._attempt(handler.pool_name, "", self._deadline, allow_fallback=False)
        except Exception:
            if handler.committed:
                raise
            return False
        if self._quota_response is not None:
            self.settle(_QUOTA, timeout_s=self._deadline.remaining())
            return False
        return True

    def intercept(self, handler: _Handler, up: socket.socket, head: ResponseHead, rest: bytes) -> bool:
        _, snapshot, _, req, route, _, _, inspector = handler._ctx
        if head.status != 429 or handler.committed or req.method != "POST" or not inspector.size:
            return False
        content_type = (head.get("content-type") or "").lower().split(";", 1)[0].strip()
        if not _INFERENCE.fullmatch(route.path) or content_type == "text/event-stream":
            return False
        encoding = ",".join(header_values(head.headers, "content-encoding")).strip().lower() or "identity"
        if encoding not in {"identity", "gzip"}:
            return False
        timeout = min(snapshot.server.body_timeout, self._deadline.remaining())
        wire, payload = _read_quota(up, head, rest, timeout)
        handler._attempt_ok = True  # Ответ сервиса получен: 429 не штрафует egress.
        if _quota_reason(payload, encoding) == _QUOTA:
            self._quota_response = head, wire
        else:
            handler._relay(up, head, framing_for_response(req.method, head.status, head.headers), wire, False)
        return True
