"""Жизненный цикл аренды и однократный повтор для OpenCode Go."""

from __future__ import annotations

import math
import re
import socket
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from hashlib import sha256
from typing import TYPE_CHECKING
from uuid import uuid4

from .config import AdapterConfig
from .errors import PoolKeyUnavailableError
from .http_wire import RequestHead, ResponseHead, connection_tokens, framing_for_response, header_values
from .pool_credentials import PoolKeyFailure, Secret
from .pool_lease_client import LeaseClientError, LeaseGrant, OutcomeReceipt, PoolLeaseClient
from .pool_quota import QUOTA_EXHAUSTED, quota_reason, read_quota
from .retry_budget import EgressDeadline

if TYPE_CHECKING:
    from .bridge_server import _Handler

_TERMINAL_STATES = {"RELEASED", "EXPIRED", "REVOKED"}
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


def _session_hop(req: RequestHead) -> bool:
    return _SESSION in connection_tokens(req.headers) or any(
        token.strip().lower() == _SESSION
        for value in header_values(req.headers, "proxy-connection")
        for token in value.split(",")
    )


def derive_session_id(req: RequestHead, injected_session: str = "") -> str:
    values = header_values(req.headers, _SESSION)
    session = values[0] if len(values) == 1 and not _session_hop(req) else injected_session
    if _SESSION_ID.fullmatch(session):
        return f"georouter:{sha256(session.encode('ascii')).hexdigest()[:16]}"
    return f"georouter-req:{uuid4().hex[:16]}"


def _file_session(handler: _Handler, req: RequestHead, cfg: AdapterConfig) -> None:
    if _session_hop(req):
        metric = "hop_by_hop"
        if cfg.pool_max_switches == 1:
            req.headers[:] = [(k, v) for k, v in req.headers if k.lower() != _SESSION]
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
    _file_session(handler, req, cfg)
    if query:
        metrics.incr("pool_key_unavailable_invalid_request")
        raise PoolKeyUnavailableError("invalid_request")
    if lease_mode:
        handler._rotation = PoolRotation(cfg, derive_session_id(req, handler._pool_session), metrics.incr)
        handler.retry_allowed, handler.license_retries_left = False, 0
    else:
        secret, failure = read_file(cfg.key_file)
        if failure is not None:
            metrics.incr(f"pool_key_unavailable_{failure.reason}")
            raise PoolKeyUnavailableError(failure.reason)
        assert secret is not None
        handler._pool_secret = secret.value
        metrics.incr("pool_key_ok")
    req.headers[:] = [(k, v) for k, v in req.headers if k.lower() not in POOL_CREDENTIAL_HEADERS]


@dataclass(frozen=True, slots=True)
class _PendingOutcome:
    request_id: str
    reason: str
    observed_at: datetime


class PoolRotation:
    def __init__(self, cfg: AdapterConfig, session_id: str, incr_metric: Callable[[str], None]):
        self._cfg, self._session_id = cfg, session_id
        self._incr_metric = incr_metric
        self._client = PoolLeaseClient(cfg.pool_socket)
        self._grant: LeaseGrant | None = None
        self._pending: _PendingOutcome | None = None
        self._quota_response: tuple[ResponseHead, bytes] | None = None

    @property
    def secret(self) -> str:
        if self._grant is None or self._grant.expires_at <= datetime.now(UTC):
            raise PoolKeyUnavailableError("lease_expired")
        return self._grant.secret.value

    def secret_for_send(self, handler: _Handler) -> str:
        if handler.replayed:
            handler._bridge.config_manager.reload_if_changed()
            if not self._still_enabled(handler):
                raise PoolKeyUnavailableError("lease_disabled")
        return self.secret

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

    def _report(self, reason: str, timeout_s: float) -> OutcomeReceipt | None:
        grant = self._grant
        if grant is None:
            return None
        if self._pending is None:
            self._pending = _PendingOutcome(uuid4().hex, reason, datetime.now(UTC))
        pending = self._pending
        if timeout_s <= 0:
            return None
        scope, target = ("ACCOUNT", "@lease-account") if pending.reason else ("TRANSIENT", grant.egress_profile_id)
        try:
            receipt = self._client.report_outcome(
                grant,
                healthy=False,
                scope=scope,
                target=target,
                reason=pending.reason,
                observed_at=pending.observed_at,
                timeout_s=min(1.0, timeout_s),
                request_id=pending.request_id,
            )
        except LeaseClientError:
            return None
        if receipt is not None and receipt.lease_state in _TERMINAL_STATES:
            self._grant, self._pending = None, None
        return receipt

    def settle(self) -> None:
        # Финальная попытка ограничена отдельно от дедлайна отправки запроса.
        self._report("", 1.0)
        if self._grant is not None:
            self._incr_metric("pool_lease_settle_unconfirmed")
            self._grant, self._pending = None, None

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
        receipt = self._report(QUOTA_EXHAUSTED, deadline.remaining())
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
        except PoolKeyUnavailableError:
            if handler.committed:
                raise
            self._report("", self._deadline.remaining())
            return False
        except Exception:
            if handler.committed:
                raise
            return False
        if self._quota_response is not None:
            self._report(QUOTA_EXHAUSTED, self._deadline.remaining())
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
        wire, payload = read_quota(up, head, rest, timeout)
        handler._attempt_ok = True  # Ответ сервиса получен: 429 не штрафует egress.
        if quota_reason(payload, encoding) == QUOTA_EXHAUSTED:
            self._quota_response = head, wire
        else:
            handler._relay(up, head, framing_for_response(req.method, head.status, head.headers), wire, False)
        return True
