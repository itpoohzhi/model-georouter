"""Проверки обработчика и hot-reload без привязки TCP-порта."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from model_georouter import config_guard, egress_admission
from model_georouter.adapters import AdapterRoute, AdminAdapter
from model_georouter.bridge_server import BridgeServer, Metrics, _breaker, _Handler, _ReplayRequested
from model_georouter.config import ConfigManager
from model_georouter.geo_cache import GeoCache
from model_georouter.http_wire import ResponseHead, parse_request_head
from model_georouter.metadata_cache import MetadataCache
from model_georouter.model_router import RegionErrorClassifier
from model_georouter.retry_budget import EgressDeadline
from model_georouter.transport_failover import BreakerState
from tests.helpers import make_config


def _handler(*, enabled: bool = True, headers: str = "", tokens: bool = True, path: str = "/v1/chat/completions"):
    manager = ConfigManager.from_dict(
        make_config(
            1,
            failover=True,
            geo_fallback_pool="fallback",
            pools={"fallback": {"type": "http_connect", "proxies": ["http://127.0.0.1:9001"]}},
            server={"geo_fallback_on_any_403": enabled},
        )
    )
    if tokens:
        manager.retry_budget.mint_on_admitted_primary(5)
    snapshot = manager.get()
    handler = object.__new__(_Handler)
    handler.server = SimpleNamespace(metrics=Metrics(), config_manager=manager)
    runtime = SimpleNamespace(
        registry=SimpleNamespace(get=lambda _: None),
        classifier=RegionErrorClassifier(snapshot.server.geo_error_signatures),
    )
    req = parse_request_head(f"POST {path} HTTP/1.1\r\nHost: h\r\n{headers}\r\n".encode())
    handler._ctx = (None, snapshot, runtime, req, AdapterRoute("none", "up", path), "", None, None)
    handler.pool_name, handler.path, handler.model = "direct", path, "model"
    handler.retry_allowed = True
    handler._relay = lambda *_: None
    return handler


@pytest.mark.parametrize(
    ("body", "verified"), [(b"unknown forbidden", False), (b"not available in your country", True)]
)
def test_403_signal_distinguishes_verified_region(body, verified):
    handler = _handler()
    head = ResponseHead("HTTP/1.1", 403, "Forbidden", [("Content-Length", str(len(body)))])
    with pytest.raises(_ReplayRequested) as raised:
        handler._finish_upstream_response(None, head, body, "fallback")
    assert raised.value.verified_region is verified
    assert handler.server.config_manager.retry_budget.consumed_total == 1


@pytest.mark.parametrize("fence", ["default", "retry_allowed", "header", "endpoint", "budget", "breaker"])
def test_any_403_cannot_bypass_replay_fences(fence):
    handler = _handler(
        enabled=fence != "default",
        tokens=fence != "budget",
        headers="X-Georouter-No-Retry: 1\r\n" if fence == "header" else "",
        path="/v1/responses" if fence == "endpoint" else "/v1/chat/completions",
    )
    if fence == "retry_allowed":
        handler.retry_allowed = False
    if fence == "breaker":
        for _ in range(3):
            _breaker("up", "direct").record_failure()
    body = b"unknown forbidden"
    head = ResponseHead("HTTP/1.1", 403, "Forbidden", [("Content-Length", str(len(body)))])
    handler._finish_upstream_response(None, head, body, "fallback")
    assert handler.server.config_manager.retry_budget.consumed_total == 0


def test_non_403_replay_keeps_legacy_cache_signal():
    handler = _handler()
    head = ResponseHead("HTTP/1.1", 503, "Unavailable", [("Content-Length", "0")])
    with pytest.raises(_ReplayRequested) as raised:
        handler._finish_upstream_response(None, head, b"", "fallback")
    assert raised.value.verified_region is True
    assert _ReplayRequested().verified_region is True


@pytest.mark.parametrize(
    ("region", "enabled", "no_retry", "replays"),
    [
        (False, True, False, True),
        (True, True, False, True),
        (False, False, False, False),
        (False, True, True, False),
        (True, True, True, False),
    ],
)
def test_request_dispatch_caches_only_verified_403(monkeypatch, region, enabled, no_retry, replays):
    handler = _handler(enabled=enabled)
    manager = handler.server.config_manager
    server = object.__new__(BridgeServer)
    server.config_manager, server.metrics, server._runtime = manager, Metrics(), None
    server.admin, server.metadata_cache, server.geo_cache = AdminAdapter(), MetadataCache(), GeoCache()
    server.admission = egress_admission.EgressAdmission(config=config_guard.validate(manager.get()))
    handler.server, handler._context, handler.committed = server, None, False
    handler._sanitize_request_body = lambda *_: None
    handler._ttft, handler.started, handler.req_id = None, 0.0, "test"
    body = b'{"model":"model","messages":[]}'
    control = "X-Georouter-No-Retry: 1\r\n" if no_retry else ""
    head = f"POST /v1/chat/completions HTTP/1.1\r\nHost: h\r\nContent-Length: {len(body)}\r\n{control}\r\n"
    monkeypatch.setattr("model_georouter.bridge_server.read_head_block", lambda *_args, **_kw: (head.encode(), body))
    response_body = b"not available in your country" if region else b"unknown forbidden"
    response = ResponseHead("HTTP/1.1", 403, "Forbidden", [("Content-Length", str(len(response_body)))])
    attempts = []

    def attempt(pool, replay, _deadline, *_args, **_kw):
        attempts.append(pool)
        if pool == "direct":
            handler._finish_upstream_response(None, response, response_body, replay)

    handler._attempt = attempt
    handler._serve(None)
    assert attempts == (["direct", "fallback"] if replays else ["direct"])
    assert server.geo_cache.is_blocked("opencode-ai", "model") is (region and replays)
    assert len(server.geo_cache) == int(region and replays)


def test_reload_updates_connect_and_breaker_without_network(tmp_path):
    data = make_config(
        1,
        server={
            "connect_timeout": 20.0,
            "pre_send_retries": 8,
            "total_egress_deadline": 30.0,
            "setup_timeout_cap_s": 12.0,
            "max_attempts_per_op": 5,
            "breaker_failure_threshold": 1,
            "breaker_cooldown_ticks": 20,
        },
    )
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data))
    manager = ConfigManager(path)
    handler = _handler()
    seen = []
    handler.server.egress = SimpleNamespace(connect=lambda _pool, _target, settings, **_: seen.append(settings))
    snapshot = manager.get()
    handler._ctx = (None, snapshot, *handler._ctx[2:])
    handler._connect_upstream(
        snapshot.pools["direct"], snapshot.upstreams["opencode-ai"], EgressDeadline.from_timeout(30)
    )
    assert (seen[-1].connect_timeout, seen[-1].retries) == (12.0, 4)
    breaker = _breaker("up", "direct", snapshot.server)
    breaker.record_failure(now_tick=100)
    assert breaker.state_at(101) is BreakerState.OPEN
    data["server"].update(
        setup_timeout_cap_s=6.0, max_attempts_per_op=3, breaker_failure_threshold=4, breaker_cooldown_ticks=30
    )
    path.write_text(json.dumps(data))
    assert manager.reload_if_changed()
    snapshot = manager.get()
    handler._ctx = (None, snapshot, *handler._ctx[2:])
    handler._connect_upstream(
        snapshot.pools["direct"], snapshot.upstreams["opencode-ai"], EgressDeadline.from_timeout(30)
    )
    assert (seen[-1].connect_timeout, seen[-1].retries) == (6.0, 2)
    assert _breaker("up", "direct", snapshot.server) is breaker
    assert (breaker.failure_threshold, breaker.cooldown_ticks) == (4, 30)
    assert breaker.scope("origin") == (1, 100)
    assert breaker.state_at(121) is BreakerState.OPEN
