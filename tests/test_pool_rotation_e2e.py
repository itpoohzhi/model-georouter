"""Сквозные проверки lease-режима OpenCode Go на локальных сокетах."""

from __future__ import annotations

import gzip
import json
import logging
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from model_georouter import bridge_server, pool_rotation, retry_budget
from model_georouter.config import ConfigManager
from model_georouter.http_wire import RequestHead, ResponseHead
from model_georouter.pool_lease_client import LeaseClientError, LeaseErrorReason, PoolLeaseClient
from model_georouter.pool_quota import classify_quota_429
from model_georouter.pool_rotation import derive_session_id
from tests.helpers import HttpUpstream, chunk, http_request, parse_response, request_bytes, respond
from tests.test_pool_go_route import STALE_HEADERS, write_key
from tests.test_pool_lease_client import (
    FakeLeaseServer,
    grant_result,
    lease_path,
    receipt_result,
    rpc_error,
    rpc_result,
)
from tests.test_pool_rotation_config import lease_config

__all__ = ["lease_path"]

PATH = "/pool-go/v1/chat/completions"
BODY = b'{"model":"test-model","messages":[{"role":"user","content":"hi"}]}'
QUOTA = b'{"error":{"type":"GoUsageLimitError"},"metadata":{"product":"go"}}'
TOKEN_A, TOKEN_B, FILE_TOKEN = "fixture-lease-credential-A", "fixture-lease-credential-B", "fixture-file-credential"
RAW_SESSION = "fixture-opencode-session"


class LeaseScenario:
    def __init__(self) -> None:
        self.lock = Lock()
        self.acquires = Counter()
        self.reports = []
        self.second_slot = "B"
        self.acquire_error = False
        self.account_reply = lambda request: rpc_result(request, receipt_result())

    def __call__(self, request):
        params = request["params"]
        if request["method"] == "acquire_lease":
            with self.lock:
                session = params["session_id"]
                self.acquires[session] += 1
                attempt = self.acquires[session]
            if self.acquire_error or (attempt > 1 and not self.second_slot):
                return rpc_error(request)
            slot, token = ("A", TOKEN_A) if attempt == 1 else (self.second_slot, TOKEN_B)
            return rpc_result(request, grant_result(params, slot, token, f"{session}-{attempt}"))
        self.reports.append(params)
        if params["scope"] == "ACCOUNT":
            return self.account_reply(request)
        return rpc_result(request, receipt_result())


@pytest.fixture
def scenario(lease_path, track):
    lease = LeaseScenario()
    return lease, track(FakeLeaseServer(lease_path, lease))


def _request(port, *, path=PATH, body=BODY, headers=None, method="POST"):
    return http_request(port, method, path, body, {**STALE_HEADERS, **(headers or {})})


def _rotation_bridge(start_bridge, upstream, server, *, failover: bool = False):
    raw = lease_config(server.path, port=upstream.port)
    raw["server"]["breaker_failure_threshold"] = 1
    if failover:
        raw["pools"]["alternative"] = {"type": "direct"}
        raw["geo_fallback_pool"] = "alternative"
        raw["failover"] = {"enabled": True, "rps_peak": 10.0, "sla_p99_seconds": 1.0}
    bridge = start_bridge(raw)
    if failover:
        bridge.prime_replay_tokens()
    return bridge


def _assert_reports(lease, *expected) -> None:
    assert [(report["scope"], report["target"], report["reason"]) for report in lease.reports] == [
        ("ACCOUNT", "@lease-account", "QUOTA_EXHAUSTED") if scope == "ACCOUNT" else ("TRANSIENT", "egress-test", "")
        for scope in expected
    ]
    assert all(report["healthy"] is False and report["revision"] == 1 for report in lease.reports)
    assert len({report["lease_id"] for report in lease.reports}) == len(lease.reports)


@pytest.mark.parametrize("encoding", ["identity", "gzip"])
def test_quota_switches_slot_and_replays_same_request(scenario, track, start_bridge, caplog, encoding) -> None:
    lease, server = scenario
    caplog.set_level(logging.INFO, logger=bridge_server.LOGGER.name)

    def upstream_reply(conn, req):
        if req.headers["authorization"] == f"Bearer {TOKEN_A}":
            body = gzip.compress(QUOTA) if encoding == "gzip" else QUOTA
            respond(conn, 429, body, {"Content-Encoding": encoding})
        else:
            respond(conn, 200, b"slot B")

    upstream = track(HttpUpstream(upstream_reply))
    bridge = _rotation_bridge(start_bridge, upstream, server)
    response = _request(bridge.port, headers={"X-OpenCode-Session": RAW_SESSION})
    assert (response.status, response.body) == (200, b"slot B")
    first, second = upstream.requests
    assert first.body == second.body == BODY and first.path == second.path
    assert [req.headers["authorization"] for req in (first, second)] == [f"Bearer {TOKEN_A}", f"Bearer {TOKEN_B}"]
    assert all(
        req.headers["x-opencode-session"] == RAW_SESSION and "x-api-key" not in req.headers for req in (first, second)
    )
    assert [rpc["method"] for rpc in server.requests] == ["acquire_lease", "report_outcome"] * 2
    a, _, b, _ = [rpc["params"] for rpc in server.requests]
    session = f"georouter:{sha256(RAW_SESSION.encode()).hexdigest()[:16]}"
    assert a["session_id"] == b["session_id"] == session and a["operation_id"] != b["operation_id"]
    _assert_reports(lease, "ACCOUNT", "TRANSIENT")
    assert RAW_SESSION not in str(server.requests)
    for private in (TOKEN_A, TOKEN_B, RAW_SESSION, "STALE-CLIENT-KEY"):
        assert private not in caplog.text
    assert bridge_server._breaker("opencode-ai", "direct").oldest_opened_at() is None
    assert bridge.slots_idle()


@pytest.mark.parametrize(
    ("status", "body", "headers"),
    [
        (429, b'{"error":{"type":"RateLimitError"}}', {}),
        (402, QUOTA, {}),
        (403, QUOTA, {}),
        (429, b"", {"Retry-After": "14"}),
        (429, b'{"error":{"message":"GoUsageLimitError"}}', {}),
        (429, QUOTA.replace(b'"go"', b'"zen"'), {}),
        (429, QUOTA + b"\xff", {}),
        (429, QUOTA + b" " * 65536, {}),
        (429, gzip.compress(QUOTA + b" " * 65536), {"Content-Encoding": "gzip"}),
        (429, gzip.compress(QUOTA)[:-5], {"Content-Encoding": "gzip"}),
        (429, b"data: " + QUOTA + b"\n\n", {}),
        (429, QUOTA, {"Content-Type": "text/event-stream; charset=utf-8"}),
    ],
    ids=[
        "generic",
        "402",
        "403",
        "retry-after",
        "substring",
        "product",
        "utf8",
        "large",
        "gzip-large",
        "gzip-broken",
        "sse-body",
        "sse-type",
    ],
)
def test_non_quota_response_relayed_without_replay(scenario, track, start_bridge, status, body, headers) -> None:
    lease, server = scenario
    upstream = track(HttpUpstream(lambda conn, _req: respond(conn, status, body, headers)))
    bridge = _rotation_bridge(start_bridge, upstream, server)
    response = _request(bridge.port)
    assert (response.status, response.body) == (status, body)
    assert all(response.headers[name.lower()] == value for name, value in headers.items())
    assert len(upstream.requests) == 1 and len(server.requests) == 2
    _assert_reports(lease, "TRANSIENT")


@pytest.mark.parametrize("failure", ["duplicate", "no-slot", "rejected", "timeout", "active", "second-quota", "eof"])
def test_failed_switch_returns_original_chunked_response(scenario, track, start_bridge, failure) -> None:
    lease, server = scenario
    if failure in {"duplicate", "no-slot"}:
        lease.second_slot = "A" if failure == "duplicate" else ""
    unconfirmed = failure in {"rejected", "timeout", "active"}
    if failure in {"rejected", "active"}:
        lease.account_reply = lambda req: rpc_result(req, receipt_result(failure != "rejected", "ACTIVE"))
    stop = Event()
    if failure == "timeout":
        lease.account_reply = lambda _req: stop.wait(2) and None
    wire = chunk(QUOTA[:20]) + chunk(QUOTA[20:]) + b"0\r\nX-Test: done\r\n\r\n"

    def upstream_reply(conn, req):
        if req.headers["authorization"] == f"Bearer {TOKEN_A}":
            conn.sendall(b"HTTP/1.1 429 X\r\nTransfer-Encoding: chunked\r\nRetry-After: 17\r\n\r\n" + wire)
        elif failure == "second-quota":
            respond(conn, 429, QUOTA + b" ")

    upstream = track(HttpUpstream(upstream_reply))
    bridge = _rotation_bridge(start_bridge, upstream, server, failover=True)
    try:
        response = _request(bridge.port)
    finally:
        stop.set()
    assert response.status == 429 and response.body_raw == wire and response.headers["retry-after"] == "17"
    assert len(upstream.requests) == (2 if failure in {"second-quota", "eof"} else 1)
    assert sum(lease.acquires.values()) == (1 if unconfirmed else 2)
    if unconfirmed:
        first, final = lease.reports
        assert first == final and final["reason"] == "QUOTA_EXHAUSTED"
        assert bridge.server.metrics.snapshot()["pool_lease_settle_unconfirmed"] == 1
        return
    tail = {"duplicate": ("TRANSIENT",), "eof": ("TRANSIENT",), "second-quota": ("ACCOUNT",)}
    _assert_reports(lease, "ACCOUNT", *tail.get(failure, ()))


def test_nonquota_second_response_relayed_without_geo_or_license_replay(scenario, track, start_bridge) -> None:
    lease, server = scenario

    def upstream_reply(conn, req):
        if req.headers["authorization"] == f"Bearer {TOKEN_A}":
            respond(conn, 429, QUOTA)
        else:
            respond(conn, 403, b'{"error":"Your location is not supported"}')

    upstream = track(HttpUpstream(upstream_reply))
    bridge = _rotation_bridge(start_bridge, upstream, server, failover=True)
    response = _request(bridge.port)
    assert response.status == 403 and len(upstream.requests) == 2
    _assert_reports(lease, "ACCOUNT", "TRANSIENT")


@pytest.mark.parametrize("reason", ["down", "remote-error", "no-model", "query"])
def test_initial_preflight_fails_closed(scenario, track, start_bridge, tmp_path, reason) -> None:
    lease, server = scenario
    key = tmp_path / "key"
    write_key(key, FILE_TOKEN)
    upstream = track(HttpUpstream(lambda conn, _req: respond(conn)))
    path = server.path.with_name("missing.sock") if reason == "down" else server.path
    lease.acquire_error = reason == "remote-error"
    bridge = start_bridge(lease_config(path, key, port=upstream.port))
    response = _request(
        bridge.port, body=b"{}" if reason == "no-model" else BODY, path=PATH + ("?key=x" if reason == "query" else "")
    )
    assert response.status == 503 and response.json["error"]["type"] == "pool_key_unavailable"
    assert not upstream.requests and not lease.reports
    assert len(server.requests) == (1 if reason == "remote-error" else 0)


def _broker_result(method, params, timeout_s):
    return grant_result(params, token=TOKEN_A) if method == "acquire_lease" else receipt_result()


@pytest.fixture
def local_request(monkeypatch, tmp_path):
    key = tmp_path / "key"
    write_key(key, FILE_TOKEN)
    raw = lease_config("/unused.sock", key)
    raw["server"].update(breaker_failure_threshold=1, max_inflight_per_backend=1, total_egress_deadline=90)
    handler_cls, server_cls = bridge_server._Handler, bridge_server.BridgeServer
    monkeypatch.setattr(server_cls, "server_bind", lambda self: None)
    monkeypatch.setattr(server_cls, "server_activate", lambda self: None)
    upstream = Mock()
    monkeypatch.setattr(handler_cls, "_connect_upstream", Mock(return_value=upstream))
    read_head = Mock(return_value=(ResponseHead("HTTP/1.1", 200, "OK", [("Content-Length", "0")]), b""))
    monkeypatch.setattr(bridge_server, "read_upstream_head_watched", read_head)
    rpc = Mock(side_effect=_broker_result)
    monkeypatch.setattr(PoolLeaseClient, "_rpc", rpc)
    with server_cls(ConfigManager.from_dict(raw)) as server:
        with monkeypatch.context() as setup:
            setup.setattr(handler_cls, "handle", lambda self: None)
            handler = handler_cls(Mock(), ("127.0.0.1", 0), server)
        yield handler, upstream, rpc, raw


def _serve_local(handler, path=PATH, *, headers=None):
    client = handler.request
    client.sendall.reset_mock()
    client.recv.return_value = request_bytes("POST", path, BODY, {**STALE_HEADERS, **(headers or {})})
    handler.handle()
    return parse_response(b"".join(call.args[0] for call in client.sendall.call_args_list))


@pytest.mark.parametrize("reason", ["route_unavailable", "bridge_overloaded"])
def test_route_rejection_has_no_lease_rpcs(local_request, reason) -> None:
    handler, upstream, rpc, _ = local_request
    breaker = bridge_server._breaker("opencode-ai", "direct", handler._bridge.config_manager.get().server)
    now = int(time.monotonic())
    if reason == "route_unavailable":
        breaker.record_failure(now)
        response = _serve_local(handler)
    else:
        opened_at = now - breaker.cooldown_ticks
        breaker.record_failure(opened_at)
        with handler._bridge.admission.admit("direct", PATH):
            response = _serve_local(handler)
        assert breaker.half_open_inflight == 0
        assert breaker.oldest_opened_at() == opened_at
    assert response.status == 503 and response.json["error"]["type"] == reason
    rpc.assert_not_called()
    upstream.sendall.assert_not_called()


def test_lease_acquired_with_admission_ticket_and_deadline_ttl(local_request) -> None:
    handler, _, rpc, _ = local_request
    admission = handler._bridge.admission

    def check_ticket(method, params, timeout_s):
        if method == "acquire_lease":
            ticket = admission.current()
            assert ticket.pool == "direct" and ticket.path == PATH
            assert admission.inflight_for(ticket.egress_key) == 1
            assert timeout_s == pytest.approx(ticket.deadline.remaining(), abs=0.1)
            assert timeout_s > 60 and params["ttl_s"] >= timeout_s + 30
        return _broker_result(method, params, timeout_s)

    rpc.side_effect = check_ticket
    assert _serve_local(handler).status == 200
    assert [call.args[0] for call in rpc.call_args_list] == ["acquire_lease", "report_outcome"]


@pytest.mark.parametrize("file_key", [True, False])
def test_reused_handler_drops_lease_before_next_request(local_request, file_key) -> None:
    handler, upstream, rpc, raw = local_request
    assert _serve_local(handler).status == 200
    assert handler._rotation is None
    assert f"Authorization: Bearer {TOKEN_A}\r\n".encode() in upstream.sendall.call_args_list[0].args[0]
    raw["adapters"]["opencode-pool"]["pool_max_switches"] = 0
    handler._bridge.config_manager = ConfigManager.from_dict(raw)
    path, auth = (
        (PATH, f"Bearer {FILE_TOKEN}") if file_key else ("/go/v1/chat/completions", STALE_HEADERS["Authorization"])
    )
    rpc.reset_mock()
    upstream.sendall.reset_mock()
    assert _serve_local(handler, path).status == 200
    assert handler._rotation is None
    assert f"Authorization: {auth}\r\n".encode() in upstream.sendall.call_args_list[0].args[0]
    rpc.assert_not_called()


def _quota_head(body):
    return ResponseHead("HTTP/1.1", 429, "Quota", [("Content-Length", str(len(body)))]), body


@pytest.mark.parametrize(("attempt", "expire_at"), [(1, "acquire"), (1, "connect"), (2, "acquire"), (2, "connect")])
def test_grant_expiry_fails_closed(local_request, monkeypatch, attempt, expire_at) -> None:
    handler, upstream, rpc, _ = local_request
    clock = Mock(wraps=datetime)
    monkeypatch.setattr(pool_rotation, "datetime", clock)
    bridge_server.read_upstream_head_watched.return_value = _quota_head(QUOTA)
    grants = []

    def broker(method, params, timeout_s):
        if method == "report_outcome":
            return receipt_result()
        slot = str(len(grants) + 1)
        result = grant_result(params, slot, lease_id=slot)
        grants.append(datetime.fromisoformat(result["descriptor"]["expires_at"]))
        if len(grants) == attempt and expire_at == "acquire":
            clock.now.return_value = grants[-1]
        return result

    def connect(*args):
        if len(grants) == attempt and expire_at == "connect":
            clock.now.return_value = grants[-1]
        return upstream

    rpc.side_effect = broker
    bridge_server._Handler._connect_upstream.side_effect = connect
    response = _serve_local(handler)
    assert upstream.sendall.call_count == 2 * (attempt - 1)
    if attempt == 1:
        assert response.status == 503 and response.json["error"]["type"] == "pool_key_unavailable"
    else:
        assert response.status == 429 and response.body_raw == QUOTA
    assert [call.args[1]["scope"] for call in rpc.call_args_list if call.args[0] == "report_outcome"] == ["ACCOUNT"] * (
        attempt - 1
    ) + ["TRANSIENT"]


@pytest.mark.parametrize("attempt", [1, 2])
@pytest.mark.parametrize(("remaining", "timed_out"), [(0.0, False), (0.125, True), (0.125, False)])
def test_quota_reporting_respects_remaining_deadline(local_request, monkeypatch, attempt, remaining, timed_out) -> None:
    handler, _, rpc, _ = local_request
    clock = SimpleNamespace(now=time.monotonic())
    monkeypatch.setattr(retry_budget, "time", SimpleNamespace(monotonic=lambda: clock.now))
    reads = bridge_server.read_upstream_head_watched
    timeouts = []

    def upstream_reply(*args):
        if reads.call_count == attempt:
            clock.now = handler._bridge.admission.current().deadline.absolute_deadline - remaining
        return _quota_head(QUOTA if reads.call_count == 1 else QUOTA + b" ")

    def broker(method, params, timeout_s):
        if method == "report_outcome":
            timeouts.append(timeout_s)
            if reads.call_count == attempt:
                clock.now += timeout_s
                if timed_out:
                    raise LeaseClientError(LeaseErrorReason.TIMEOUT)
        return grant_result(params, str(reads.call_count)) if method == "acquire_lease" else receipt_result()

    reads.side_effect, rpc.side_effect = upstream_reply, broker
    response = _serve_local(handler)
    assert response.status == 429 and response.body_raw == QUOTA
    assert reads.call_count == attempt
    assert [call.args[0] for call in rpc.call_args_list].count("acquire_lease") == attempt
    quota_timeouts = ([remaining] if remaining else []) + ([1.0] if not remaining or timed_out else [])
    assert timeouts == [1.0] * (attempt - 1) + quota_timeouts


def test_sse_error_after_downstream_commit_does_not_replay(scenario, track, start_bridge) -> None:
    lease, server = scenario
    events = b'data: {"token":"text"}\n\nevent: error\ndata: ' + QUOTA + b"\n\n"

    def upstream_reply(conn, _req):
        conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
        conn.sendall(chunk(events) + b"0\r\n\r\n")

    upstream = track(HttpUpstream(upstream_reply))
    response = _request(_rotation_bridge(start_bridge, upstream, server).port)
    assert (response.status, response.body) == (200, events)
    assert len(upstream.requests) == 1 and len(server.requests) == 2
    _assert_reports(lease, "TRANSIENT")


def test_incomplete_429_is_relayed_without_replay(scenario, track, start_bridge) -> None:
    lease, server = scenario

    def truncated(conn, _req):
        conn.sendall(f"HTTP/1.1 429 X\r\nContent-Length: {len(QUOTA) + 1}\r\n\r\n".encode() + QUOTA)

    upstream = track(HttpUpstream(truncated))
    response = _request(_rotation_bridge(start_bridge, upstream, server).port)
    assert (response.status, response.body) == (429, QUOTA)
    assert len(upstream.requests) == 1
    _assert_reports(lease, "TRANSIENT")


def test_hot_kill_switch_cancels_retry_and_restores_file_mode(scenario, track, start_bridge, tmp_path) -> None:
    lease, server = scenario
    key, cfg_path = tmp_path / "key", tmp_path / "config.json"
    write_key(key, FILE_TOKEN)
    upstream = track(HttpUpstream(lambda conn, _req: respond(conn, 429, QUOTA)))
    raw = lease_config(server.path, key, port=upstream.port)
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    bridge = start_bridge(raw)
    bridge.server.config_manager = ConfigManager(cfg_path, poll_interval=0)

    def disable(request):
        raw["adapters"]["opencode-pool"]["pool_max_switches"] = 0
        cfg_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
        return rpc_result(request, receipt_result())

    lease.account_reply = disable
    assert _request(bridge.port).status == 429
    assert _request(bridge.port).status == 429
    assert _request(bridge.port, path="/go/v1/chat/completions").status == 429
    assert [req.headers["authorization"] for req in upstream.requests] == [
        f"Bearer {TOKEN_A}",
        f"Bearer {FILE_TOKEN}",
        STALE_HEADERS["Authorization"],
    ]
    assert len(server.requests) == 2
    _assert_reports(lease, "ACCOUNT")


def test_concurrent_quota_requests_are_bounded_and_settled(scenario, track, start_bridge, caplog) -> None:
    lease, server = scenario
    caplog.set_level(logging.INFO, logger=bridge_server.LOGGER.name)

    def upstream_reply(conn, req):
        if req.headers["authorization"] == f"Bearer {TOKEN_A}":
            respond(conn, 429, QUOTA)
        else:
            respond(conn, 200, b"ok")

    upstream = track(HttpUpstream(upstream_reply))
    bridge = _rotation_bridge(start_bridge, upstream, server)
    with ThreadPoolExecutor(max_workers=6) as executor:
        results = list(executor.map(lambda _: _request(bridge.port).status, range(6)))
    assert results == [200] * 6 and len(upstream.requests) == 12
    assert len(lease.acquires) == 6 and set(lease.acquires.values()) == {2}
    assert all(session.startswith("georouter-req:") for session in lease.acquires)
    assert Counter(report["scope"] for report in lease.reports) == {"ACCOUNT": 6, "TRANSIENT": 6}
    assert len({report["lease_id"] for report in lease.reports}) == 12
    assert TOKEN_A not in caplog.text and TOKEN_B not in caplog.text
    assert bridge.slots_idle()


@pytest.mark.parametrize(
    "headers",
    [
        [],
        [("X-OpenCode-Session", "a b")],
        [("x-opencode-session", "a"), ("X-OpenCode-Session", "b")],
        [("x-opencode-session", "a"), ("Connection", "X-OpenCode-Session")],
        [("x-opencode-session", "a"), ("Proxy-Connection", "X-OpenCode-Session")],
    ],
)
def test_opaque_session_for_missing_invalid_duplicate_or_hop_by_hop_header(headers) -> None:
    req = RequestHead("POST", PATH, "HTTP/1.1", headers)
    first, second = derive_session_id(req), derive_session_id(req)
    assert first.startswith("georouter-req:") and second.startswith("georouter-req:") and first != second


def test_exact_classifier_boundary() -> None:
    body = QUOTA.ljust(65536, b" ")
    assert classify_quota_429(429, body) == "QUOTA_EXHAUSTED"
    assert classify_quota_429(429, body + b" ") is None
    assert classify_quota_429(429, b'{"error":{"type":"GoUsageLimitError"},"metadata":null}') == "QUOTA_EXHAUSTED"
    assert classify_quota_429(429, b'{"error":{"type":"GoUsageLimitError"},"metadata":{"product":null}}') is None
    assert classify_quota_429(429, b'{"error":{"type":"GoUsageLimitError"},"metadata":"zen"}') is None
    assert classify_quota_429(429, b'{"error":{"type":"GoUsageLimitError"},"metadata":[]}') is None
    assert classify_quota_429(429, b'{"error":{"type":"GoUsageLimitError"},"other":NaN}') is None
