"""Tests for the routing-neutral georouter correlation tracing (W10)."""

from __future__ import annotations

import ast
import asyncio
import sys
from pathlib import Path

import pytest

from model_georouter import agy_trace_entry as trace

MS = 1_000_000


class FakeClock:
    """Deterministic monotonic clock."""

    def __init__(self) -> None:
        self.now_ns = 7 * MS

    def __call__(self) -> int:
        return self.now_ns

    def advance_ms(self, value: int) -> None:
        self.now_ns += value * MS


def observed(correlation_id: str | None, **fields: object) -> trace.GeorouterHopRecord:
    return trace.GeorouterHopRecord(correlation_id=correlation_id, **fields)


def http_scope(*headers: tuple[bytes, bytes]) -> dict:
    return {"type": "http", "path": "/v1/messages", "headers": list(headers)}


def scripted_app(clock: FakeClock, script: list[tuple[int, dict]]):
    async def app(scope, receive, send) -> None:
        for delay_ms, message in script:
            clock.advance_ms(delay_ms)
            await send(message)

    return app


def drive(app, scope: dict) -> list[dict]:
    sent: list[dict] = []

    async def receive() -> dict:
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict) -> None:
        sent.append(message)

    asyncio.run(app(scope, receive, send))
    return sent


@pytest.mark.parametrize("value", ["", "0", "false", "off", "no", "garbage"])
def test_flag_is_off_for_non_truthy_values(value: str) -> None:
    assert trace.is_georouter_trace_v2_enabled({trace.FLAG_GEOROUTER_TRACE_V2: value}) is False


@pytest.mark.parametrize("value", ["1", "true", "YES", " on "])
def test_flag_is_on_for_truthy_values(value: str) -> None:
    assert trace.is_georouter_trace_v2_enabled({trace.FLAG_GEOROUTER_TRACE_V2: value}) is True


def test_flag_default_off_is_pure_passthrough(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(trace.FLAG_GEOROUTER_TRACE_V2, raising=False)
    calls: list[tuple] = []
    records: list[trace.GeorouterHopRecord] = []

    async def app(*args) -> None:
        calls.append(args)

    async def receive() -> dict:
        return {}

    async def send(message: dict) -> None:
        raise AssertionError("nothing should be sent")

    scope = http_scope((b"x-correlation-id", b"id-1"), (b"authorization", b"secret"))
    before = list(scope["headers"])
    middleware = trace.AgyTraceASGIMiddleware(app, sink=records.append)
    asyncio.run(middleware(scope, receive, send))

    assert trace.is_georouter_trace_v2_enabled() is False and middleware.enabled is False
    assert len(calls) == 1 and calls[0][0] is scope and calls[0][1] is receive and calls[0][2] is send
    assert scope["headers"] == before and records == []


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("abc-1._Z", "abc-1._Z"), (" \tid-1\t ", "id-1"), ("a" * 64, "a" * 64)],
)
def test_valid_correlation_ids(raw: str, expected: str) -> None:
    assert trace.validate_correlation_id(raw) == expected
    assert trace.extract_correlation_id([("x-CORRELATION-id", raw)]) == expected
    assert trace.extract_correlation_id({"x-correlation-id": raw}) == expected


@pytest.mark.parametrize(
    "raw",
    ["", "   ", "a b", "a" * 65, "id\n", "\rid", "id\r\nX-Evil: 1", "id/1", None, 123, b"id-1"],
)
def test_invalid_correlation_ids(raw: object) -> None:
    assert trace.validate_correlation_id(raw) is None
    assert trace.extract_correlation_id([("X-Correlation-Id", raw)]) is None


def test_extract_never_invents_an_id() -> None:
    assert trace.extract_correlation_id(None) is None
    assert trace.extract_correlation_id([]) is None
    assert trace.extract_correlation_id([("X-Correlation-Id-2", "id-1"), ("Date", "today")]) is None
    assert trace.extract_correlation_id([("X-Correlation-Id", "a"), ("x-correlation-id", "b")]) is None
    assert trace.extract_correlation_id([("X-Correlation-Id", "id-1"), ("x-correlation-id", "id-1")]) is None


def test_propagation_canonicalizes_and_preserves_other_headers() -> None:
    headers = [
        ("Host", "upstream.example"),
        ("x-correlation-id", "old-1"),
        ("Authorization", "Bearer token"),
        ("X-CORRELATION-ID", "old-2"),
        ("X-Route", "de"),
    ]
    snapshot = list(headers)
    result = trace.propagate_correlation_header(headers, "new-1")

    assert headers == snapshot and result is not headers
    assert [pair for pair in result if pair[0] != trace.CORRELATION_HEADER] == [snapshot[0], snapshot[2], snapshot[4]]
    assert [pair for pair in result if pair[0].lower() == "x-correlation-id"] == [("X-Correlation-Id", "new-1")]


@pytest.mark.parametrize("bad_id", [None, "", "id\r\nX-Evil: 1"])
def test_propagation_leaves_headers_untouched_without_valid_id(bad_id: str | None) -> None:
    headers = [("Host", "h"), ("x-correlation-id", "old")]
    result = trace.propagate_correlation_header(headers, bad_id)
    assert result == headers and result is not headers


def test_monotonic_timing_with_idempotent_first_byte() -> None:
    clock = FakeClock()
    context = trace.GeorouterTraceContext("id-1", clock_ns=clock, model="m", pool="p")
    clock.advance_ms(12)
    context.mark_first_byte()
    clock.advance_ms(30)
    context.mark_first_byte()
    record = context.finish(http_status=200)

    assert record == observed("id-1", http_status=200, ttft_ms=12.0, dur_ms=42.0, model="m", pool="p")
    assert record.hop == "georouter"
    assert record.schema == "agy-georouter-trace/2"


def test_ttft_is_none_when_first_byte_never_occurred() -> None:
    clock = FakeClock()
    context = trace.GeorouterTraceContext("id-1", clock_ns=clock)
    clock.advance_ms(5)
    record = context.finish(http_status=502)
    assert (record.ttft_ms, record.dur_ms) == (None, 5.0)


def test_finish_distinguishes_statuses() -> None:
    clock = FakeClock()
    context = trace.GeorouterTraceContext("id-1", clock_ns=clock)
    anonymous = trace.GeorouterTraceContext(None, clock_ns=clock)
    context.mark_first_byte()
    clock.advance_ms(3)
    skipped = context.finish(not_reached_reason="config_guard")
    missing = anonymous.finish(http_status=200)

    assert context.finish().status == "observed"
    assert (skipped.status, skipped.ttft_ms, skipped.dur_ms) == ("not_reached", None, None)
    assert skipped.not_reached_reason == "config_guard"
    assert (missing.status, missing.correlation_id, missing.dur_ms) == ("missing", None, 3.0)


def test_proxy_credentials_never_reach_the_record() -> None:
    proxy = "socks5://user:pa@ss@proxy.example:1080"
    context = trace.GeorouterTraceContext("id-1", model="sonnet@20250101", pool=proxy)
    record = context.finish(not_reached_reason=f"refused by {proxy}")
    assert "user" not in repr(record)
    assert "pa@ss" not in repr(record)
    assert record.model == "sonnet@20250101"
    for bad in ("Bearer SECRET-X", "Cookie: sid=SECRET-Y", "token=SECRET-Z"):
        redacted = trace.GeorouterTraceContext("id-1", model=bad, pool=bad).finish(not_reached_reason=bad)
        assert (redacted.model, redacted.pool, redacted.not_reached_reason) == ("redacted",) * 3


def test_join_separates_observed_not_reached_and_missing() -> None:
    record = observed("a", dur_ms=1.0)
    joined = trace.join_georouter_hops(["a", "b", "c"], [record], not_reached_ids=frozenset({"b"}))
    assert joined["a"] is record
    assert {cid: hop.status for cid, hop in joined.items()} == {"a": "observed", "b": "not_reached", "c": "missing"}


def test_identical_timestamps_never_produce_false_joins() -> None:
    clock = FakeClock()
    ids = [None, None, "unknown-1", "unknown-2"]
    contexts = [trace.GeorouterTraceContext(cid, clock_ns=clock) for cid in ids]
    clock.advance_ms(10)
    records = [context.finish(http_status=200) for context in contexts]
    joined, rejected = trace.audit_georouter_joins(["a", "b"], records)

    assert {record.dur_ms for record in records} == {10.0}
    assert [hop.status for hop in joined.values()] == ["missing", "missing"]
    assert rejected == 4


def test_conflicting_duplicate_does_not_overwrite_first_observed() -> None:
    first = observed("a", http_status=200, dur_ms=1.0)
    conflict = observed("a", http_status=500, dur_ms=2.0)
    skipped = observed("a", status="not_reached", not_reached_reason="guard")

    joined, rejected = trace.audit_georouter_joins(["a"], [first, conflict, skipped])
    assert joined["a"] is first
    assert rejected == 2

    joined, rejected = trace.audit_georouter_joins(["a"], [skipped, first])
    assert joined["a"] is first
    assert rejected == 1
    assert trace.audit_georouter_joins(["a"], [first, conflict, conflict]) == ({"a": first}, 1)
    assert trace.audit_georouter_joins(["a"], [skipped, first, skipped]) == ({"a": first}, 1)


def test_asgi_middleware_observes_without_altering_response() -> None:
    clock = FakeClock()
    records: list[trace.GeorouterHopRecord] = []
    script = [
        (5, {"type": "http.response.start", "status": 201, "headers": [(b"x-a", b"1")]}),
        (5, {"type": "http.response.body", "body": b"", "more_body": True}),
        (10, {"type": "http.response.body", "body": b"hello", "more_body": True}),
        (30, {"type": "http.response.body", "body": b" world", "more_body": False}),
    ]
    app = scripted_app(clock, script)
    middleware = trace.AgyTraceASGIMiddleware(app, enabled=True, sink=records.append, clock_ns=clock)
    scope = http_scope((b"X-Correlation-Id", b"id-1"))
    sent = drive(middleware, scope)

    assert sent == [message for _, message in script]
    assert scope == http_scope((b"X-Correlation-Id", b"id-1"))
    assert records == [observed("id-1", http_status=201, ttft_ms=20.0, dur_ms=50.0)]


def test_asgi_middleware_emits_and_reraises_on_app_failure() -> None:
    records: list[trace.GeorouterHopRecord] = []

    async def app(scope, receive, send) -> None:
        raise RuntimeError("boom")

    middleware = trace.AgyTraceASGIMiddleware(app, enabled=True, sink=records.append, clock_ns=FakeClock())
    with pytest.raises(RuntimeError, match="boom"):
        drive(middleware, http_scope())
    assert records == [observed(None, status="missing", dur_ms=0.0)]


def test_asgi_broken_sink_does_not_break_response() -> None:
    def sink(record: trace.GeorouterHopRecord) -> None:
        raise ValueError("sink down")

    clock = FakeClock()
    script = [(1, {"type": "http.response.start", "status": 200, "headers": []})]
    middleware = trace.AgyTraceASGIMiddleware(scripted_app(clock, script), enabled=True, sink=sink, clock_ns=clock)
    assert drive(middleware, http_scope()) == [script[0][1]]
    assert middleware.sink_errors == 1


def test_asgi_non_http_scope_is_not_traced() -> None:
    records: list[trace.GeorouterHopRecord] = []
    app = scripted_app(FakeClock(), [])
    middleware = trace.AgyTraceASGIMiddleware(app, enabled=True, sink=records.append)
    assert drive(middleware, {"type": "lifespan"}) == []
    assert records == []


def test_module_imports_stdlib_only() -> None:
    tree = ast.parse(Path(trace.__file__).read_text(encoding="utf-8"))
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            roots.add((node.module or "").split(".")[0])
    assert roots <= set(sys.stdlib_module_names)
    assert "logging" not in roots


def test_c2_schema_future_and_exports() -> None:
    import model_georouter

    for mod in (model_georouter, trace):
        assert mod.__file__ is not None
        assert Path(mod.__file__).read_text(encoding="utf-8").splitlines()[0] == "from __future__ import annotations"
    assert "__version__" not in model_georouter.__all__ and model_georouter.__version__ == "1.0.0"
    joined, rejected = trace.audit_georouter_joins(["a"], [observed("a", schema="agy-georouter-trace/1")])
    assert (joined["a"].status, rejected) == ("missing", 1)
