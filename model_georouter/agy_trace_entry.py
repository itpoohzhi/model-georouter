from __future__ import annotations

# Routing-neutral correlation tracing for the georouter hop (W10, CLM-08).
#
# Offers header-list helpers for the stdlib bridge server and a minimal ASGI wrapper.
# Stdlib-only. Performs no I/O, never logs, and never touches routing, auth headers or bodies.
# Hops are joined strictly by correlation id, never by timestamp.
import os
import re
import time
from collections.abc import Awaitable, Callable, Mapping, MutableMapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

CORRELATION_HEADER = "X-Correlation-Id"
FLAG_GEOROUTER_TRACE_V2 = "GEOROUTER_TRACE_V2_ENABLED"
HOP_GEOROUTER = "georouter"
TRACE_SCHEMA = "agy-georouter-trace/2"
REASON_DECLARED_NOT_REACHED = "declared_not_reached"


HopStatus = Literal["observed", "not_reached", "missing"]
STATUS_OBSERVED: Final[HopStatus] = "observed"
STATUS_NOT_REACHED: Final[HopStatus] = "not_reached"
STATUS_MISSING: Final[HopStatus] = "missing"


Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
ASGIApp = Callable[[Scope, Receive, Send], Awaitable[None]]

_CORRELATION_HEADER_LOWER = CORRELATION_HEADER.lower()
_CORRELATION_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_CREDENTIALS_RE = re.compile(r"[^\s:@]*:\S*@")
_SENSITIVE_RE = re.compile(
    r"bearer\s|basic\s|authorization|cookie|passw(?:or)?d|secret|token|api[-_]?key",
    re.IGNORECASE,
)
_TRUTHY = frozenset({"1", "true", "yes", "on"})
_NS_PER_MS = 1_000_000


def is_georouter_trace_v2_enabled(env: Mapping[str, str] | None = None) -> bool:
    """Return True only when the trace flag is explicitly truthy (default: False)."""
    source = os.environ if env is None else env
    return source.get(FLAG_GEOROUTER_TRACE_V2, "").strip().lower() in _TRUTHY


def validate_correlation_id(raw: object) -> str | None:
    """Return the id without surrounding spaces/tabs, or None when it is not acceptable."""
    if not isinstance(raw, str):
        return None
    candidate = raw.strip(" \t")
    # fullmatch, because a bare `$` would accept a trailing newline.
    return candidate if _CORRELATION_ID_RE.fullmatch(candidate) else None


def _is_correlation_name(name: object) -> bool:
    return isinstance(name, str) and name.lower() == _CORRELATION_HEADER_LOWER


def extract_correlation_id(headers: Sequence[tuple[str, str]] | Mapping[str, str] | None) -> str | None:
    """Look the header up case-insensitively; absent, invalid or ambiguous values yield None."""
    if not headers:
        return None
    pairs = headers.items() if isinstance(headers, Mapping) else headers
    found = [validate_correlation_id(value) for name, value in pairs if _is_correlation_name(name)]
    return found[0] if len(found) == 1 else None


def propagate_correlation_header(headers: list[tuple[str, str]], correlation_id: str | None) -> list[tuple[str, str]]:
    """Return a new header list carrying one canonical correlation header.

    An invalid or absent id yields an unchanged copy. Other headers keep their order and values.
    """
    valid_id = validate_correlation_id(correlation_id)
    if valid_id is None:
        return list(headers)
    kept = [pair for pair in headers if not _is_correlation_name(pair[0])]
    return [*kept, (CORRELATION_HEADER, valid_id)]


def _redact(label: str | None) -> str | None:
    """Redact sensitive patterns and `user:pass@` style credentials from a free-form label."""
    if label is None:
        return None
    if _SENSITIVE_RE.search(label):
        return "redacted"
    return _CREDENTIALS_RE.sub("***@", label)


@dataclass(frozen=True)
class GeorouterHopRecord:
    """Immutable outcome of a single georouter hop."""

    correlation_id: str | None
    hop: str = HOP_GEOROUTER
    status: HopStatus = STATUS_OBSERVED
    http_status: int | None = None
    ttft_ms: float | None = None
    dur_ms: float | None = None
    model: str | None = None
    pool: str | None = None
    not_reached_reason: str | None = None
    schema: str = TRACE_SCHEMA


class GeorouterTraceContext:
    """Monotonic timer for one request; the clock starts at construction."""

    def __init__(
        self,
        correlation_id: str | None,
        *,
        clock_ns: Callable[[], int] = time.monotonic_ns,
        model: str | None = None,
        pool: str | None = None,
    ) -> None:
        self.correlation_id = validate_correlation_id(correlation_id)
        self.model = _redact(model)
        self.pool = _redact(pool)
        self._clock_ns = clock_ns
        self._first_byte_ns: int | None = None
        self._start_ns = clock_ns()

    def mark_first_byte(self) -> None:
        """Remember when the first byte occurred; later calls are ignored."""
        if self._first_byte_ns is None:
            self._first_byte_ns = self._clock_ns()

    def finish(self, *, http_status: int | None = None, not_reached_reason: str | None = None) -> GeorouterHopRecord:
        """Build the hop record for the current state of the timer."""
        if not_reached_reason is not None:
            return GeorouterHopRecord(
                correlation_id=self.correlation_id,
                status=STATUS_NOT_REACHED,
                http_status=http_status,
                model=self.model,
                pool=self.pool,
                not_reached_reason=_redact(not_reached_reason),
            )
        return GeorouterHopRecord(
            correlation_id=self.correlation_id,
            status=STATUS_MISSING if self.correlation_id is None else STATUS_OBSERVED,
            http_status=http_status,
            ttft_ms=self._elapsed_ms(self._first_byte_ns),
            dur_ms=self._elapsed_ms(self._clock_ns()),
            model=self.model,
            pool=self.pool,
        )

    def _elapsed_ms(self, moment_ns: int | None) -> float | None:
        return None if moment_ns is None else (moment_ns - self._start_ns) / _NS_PER_MS


def _is_joinable(record: GeorouterHopRecord, expected: Mapping[str, None]) -> bool:
    """Only georouter evidence carrying an expected id may take part in a join."""
    if record.correlation_id is None or record.correlation_id not in expected:
        return False
    return record.schema == TRACE_SCHEMA and record.hop == HOP_GEOROUTER and record.status != STATUS_MISSING


def _absent_record(correlation_id: str, not_reached_ids: frozenset[str]) -> GeorouterHopRecord:
    if correlation_id in not_reached_ids:
        return GeorouterHopRecord(
            correlation_id=correlation_id,
            status=STATUS_NOT_REACHED,
            not_reached_reason=REASON_DECLARED_NOT_REACHED,
        )
    return GeorouterHopRecord(correlation_id=correlation_id, status=STATUS_MISSING)


def audit_georouter_joins(
    expected_ids: Sequence[str],
    records: Sequence[GeorouterHopRecord],
    *,
    not_reached_ids: frozenset[str] = frozenset(),
) -> tuple[dict[str, GeorouterHopRecord], int]:
    """Join records by exact id and count the unmatched or conflicting ones.

    The first observed record for an id wins. An observed record supersedes a not_reached one,
    and the conflict is still counted. Exact duplicates are neither joined twice nor counted.
    """
    expected = dict.fromkeys(expected_ids)
    accepted: dict[str, GeorouterHopRecord] = {}
    seen: set[GeorouterHopRecord] = set()
    rejected = 0
    for record in records:
        cid = record.correlation_id
        if cid is None or not _is_joinable(record, expected):
            rejected += 1
            continue
        if record in seen:
            continue
        seen.add(record)
        current = accepted.setdefault(cid, record)
        if current == record:
            continue
        rejected += 1
        if current.status != STATUS_OBSERVED and record.status == STATUS_OBSERVED:
            accepted[cid] = record
    joined = {cid: accepted.get(cid) or _absent_record(cid, not_reached_ids) for cid in expected}
    return joined, rejected


def join_georouter_hops(
    expected_ids: Sequence[str],
    records: Sequence[GeorouterHopRecord],
    *,
    not_reached_ids: frozenset[str] = frozenset(),
) -> dict[str, GeorouterHopRecord]:
    """Return exactly one record per expected id: observed, not_reached or missing."""
    joined, _ = audit_georouter_joins(expected_ids, records, not_reached_ids=not_reached_ids)
    return joined


def _scope_correlation_id(scope: Scope) -> str | None:
    """Read the correlation id from ASGI byte headers, decoding only the matching header."""
    wanted = _CORRELATION_HEADER_LOWER.encode("ascii")
    raw_headers = scope.get("headers") or ()
    return extract_correlation_id(
        [(CORRELATION_HEADER, value.decode("latin-1")) for name, value in raw_headers if name.lower() == wanted]
    )


class AgyTraceASGIMiddleware:
    """Observe HTTP exchanges of an ASGI app without altering them."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        enabled: bool | None = None,
        sink: Callable[[GeorouterHopRecord], None] | None = None,
        clock_ns: Callable[[], int] = time.monotonic_ns,
    ) -> None:
        self.app = app
        self.enabled = is_georouter_trace_v2_enabled() if enabled is None else enabled
        self.sink = sink
        self.sink_errors: int = 0
        self._clock_ns = clock_ns

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not self.enabled or scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        await self._traced_call(scope, receive, send)

    async def _traced_call(self, scope: Scope, receive: Receive, send: Send) -> None:
        context = GeorouterTraceContext(_scope_correlation_id(scope), clock_ns=self._clock_ns)
        http_status: int | None = None

        async def traced_send(message: Message) -> None:
            nonlocal http_status
            # Forward first: only messages that were actually sent count as evidence.
            await send(message)
            if message.get("type") == "http.response.start":
                http_status = message.get("status")
            elif message.get("type") == "http.response.body" and message.get("body"):
                context.mark_first_byte()

        try:
            await self.app(scope, receive, traced_send)
        finally:
            self._emit(context.finish(http_status=http_status))

    def _emit(self, record: GeorouterHopRecord) -> None:
        if self.sink is None:
            return
        # Tracing is best-effort: a broken sink must never break the proxied response.
        try:
            self.sink(record)
        except Exception:  # noqa: BLE001 - best-effort sink must never break proxied response
            self.sink_errors += 1
