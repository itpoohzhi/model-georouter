"""Регрессии фолбэка 403 и лимитов установления соединения из снимка конфига."""

from __future__ import annotations

import json

import pytest

from model_georouter.bridge_server import LICENSE_403_RETRIES, _breaker
from model_georouter.config import ConfigManager, ServerConfig, parse_config
from model_georouter.errors import ConfigError
from model_georouter.proxy_health_fsm import ProxyHealthFSM, ProxyHealthPolicy
from model_georouter.proxy_pool import EgressSettings
from model_georouter.transport_failover import BreakerState, RouteCircuitBreaker
from tests.helpers import LOCALHOST, FakeConnectProxy, HttpUpstream, http_request, make_config, respond

PATH = "/v1/chat/completions"
BODY = b'{"model":"test-model","messages":[]}'


@pytest.mark.parametrize(
    ("enabled", "region", "no_retry", "expected"),
    [
        (True, False, False, 200),
        (True, True, False, 200),
        (False, False, False, 403),
        (True, False, True, 403),
        (True, True, True, 403),
    ],
)
def test_any_403_replay_preserves_cache_and_retry_fences(track, start_bridge, enabled, region, no_retry, expected):
    body = b"not available in your country" if region else b"unknown forbidden response"
    direct = track(HttpUpstream(lambda conn, _req: respond(conn, 403, body)))
    fallback = track(HttpUpstream(lambda conn, _req: respond(conn, 200, b"fallback")))
    proxy = track(FakeConnectProxy(target=("127.0.0.1", fallback.port)))
    bridge = start_bridge(
        make_config(
            direct.port,
            pools={"fallback": {"type": "http_connect", "proxies": [f"http://127.0.0.1:{proxy.port}"]}},
            geo_fallback_pool="fallback",
            failover=True,
            server={"geo_fallback_on_any_403": enabled},
        )
    )
    bridge.prime_replay_tokens(10)
    headers = {"X-Georouter-No-Retry": "1"} if no_retry else {}
    response = http_request(bridge.port, "POST", PATH, BODY, headers)
    assert response.status == expected
    assert response.body == (b"fallback" if expected == 200 else body)
    assert len(direct.requests) == 1
    assert len(fallback.requests) == len(proxy.connects) == int(expected == 200)
    assert bridge.server.geo_cache.is_blocked("opencode-ai", "test-model") is (region and expected == 200)
    if not region:
        assert len(bridge.server.geo_cache) == 0
    # Повторный неизвестный 403 снова идёт через direct, без отравления геокэша.
    if enabled and not region and not no_retry:
        assert http_request(bridge.port, "POST", PATH, BODY).status == 200
        assert len(direct.requests) == len(fallback.requests) == 2


@pytest.mark.parametrize(
    ("kind", "expected", "fallback_calls", "cached"),
    [
        ("license", 403, 0, False),
        ("geo", 200, 1, True),
        ("plain", 200, 1, False),
    ],
)
def test_cloudcode_license_403_skips_any_403_fallback(
    track, start_bridge, kind: str, expected: int, fallback_calls: int, cached: bool
) -> None:
    """Лицензионный 403 не реплеится и не пишется в геокэш; гео/посторонний 403 — прежний фолбэк."""
    bodies = {
        "license": b'{"error":{"code":403,"status":"PERMISSION_DENIED","message":"You do not have a valid license #3501"}}',
        "geo": b"not available in your country",
        "plain": b"unknown forbidden response",
    }
    direct = track(HttpUpstream(lambda conn, _req: respond(conn, 403, bodies[kind])))
    fallback = track(HttpUpstream(lambda conn, _req: respond(conn, 200, b"fallback")))
    proxy = track(FakeConnectProxy(target=("127.0.0.1", fallback.port)))
    bridge = start_bridge(
        make_config(
            direct.port,
            pools={"fallback": {"type": "http_connect", "proxies": [f"http://127.0.0.1:{proxy.port}"]}},
            rules=[{"match_prefix": ["test-model"], "pool": "direct"}],
            upstreams={"cloudcode-pa": {"host": LOCALHOST, "port": direct.port, "use_tls": False}},
            geo_fallback_pool="fallback",
            failover=True,
            server={"geo_fallback_on_any_403": True, "total_egress_deadline": 60.0, "headers_timeout": 60.0},
        )
    )
    bridge.prime_replay_tokens(10)
    response = http_request(bridge.port, "POST", "/cloudcode/v1internal:streamGenerateContent", BODY)
    assert response.status == expected
    assert response.body == (b"fallback" if expected == 200 else bodies[kind])
    metrics = bridge.server.metrics.snapshot()
    assert "softened_403_license" not in metrics
    assert len(fallback.requests) == fallback_calls
    assert bridge.server.geo_cache.is_blocked("cloudcode-pa", "test-model") is cached
    expected_license = (LICENSE_403_RETRIES + 1) if kind == "license" else 0
    assert metrics.get("classified_403_license", 0) == expected_license
    if kind == "license":
        assert len(direct.requests) == LICENSE_403_RETRIES + 1
        assert metrics.get("retried_403_license", 0) == LICENSE_403_RETRIES
        assert len(bridge.server.geo_cache) == 0


LICENSE_BODY = b'{"error":{"code":403,"status":"PERMISSION_DENIED","message":"You do not have a valid license #3501"}}'


@pytest.mark.parametrize(
    ("fails", "expected_status", "expected_body", "retries"),
    [
        (2, 200, b"ok", 2),
        (LICENSE_403_RETRIES, 200, b"ok", LICENSE_403_RETRIES),
        (LICENSE_403_RETRIES + 2, 403, LICENSE_BODY, LICENSE_403_RETRIES),
    ],
)
def test_cloudcode_license_403_is_retried_on_generation_path(
    track, start_bridge, fails, expected_status, expected_body, retries
) -> None:
    """Всплеск лицензионного 403 на генерации гасится повтором того же запроса на том же пуле."""
    calls = {"n": 0}

    def handler(conn, _req):
        calls["n"] += 1
        if calls["n"] <= fails:
            respond(conn, 403, LICENSE_BODY)
        else:
            respond(conn, 200, b"ok")

    direct = track(HttpUpstream(handler))
    fallback = track(HttpUpstream(lambda conn, _req: respond(conn, 200, b"fallback")))
    proxy = track(FakeConnectProxy(target=("127.0.0.1", fallback.port)))
    bridge = start_bridge(
        make_config(
            direct.port,
            pools={"fallback": {"type": "http_connect", "proxies": [f"http://127.0.0.1:{proxy.port}"]}},
            rules=[{"match_prefix": ["test-model"], "pool": "direct"}],
            upstreams={"cloudcode-pa": {"host": LOCALHOST, "port": direct.port, "use_tls": False}},
            geo_fallback_pool="fallback",
            failover=True,
            server={"geo_fallback_on_any_403": True, "total_egress_deadline": 60.0, "headers_timeout": 60.0},
        )
    )
    bridge.prime_replay_tokens(10)
    response = http_request(bridge.port, "POST", "/cloudcode/v1internal:streamGenerateContent", BODY)
    metrics = bridge.server.metrics.snapshot()
    assert response.status == expected_status
    assert response.body == expected_body
    assert len(fallback.requests) == 0
    assert len(bridge.server.geo_cache) == 0
    assert "softened_403_license" not in metrics
    assert metrics.get("retried_403_license", 0) == retries
    assert metrics.get("classified_403_license", 0) == min(fails, LICENSE_403_RETRIES + 1)
    assert len(direct.requests) == min(fails + 1, LICENSE_403_RETRIES + 1)


def test_cloudcode_license_403_not_retried_on_non_generation_path(track, start_bridge) -> None:
    """loadCodeAssist не генеративный путь: повтора нет, 403 уходит клиенту сразу."""
    direct = track(HttpUpstream(lambda conn, _req: respond(conn, 403, LICENSE_BODY)))
    bridge = start_bridge(
        make_config(
            direct.port,
            upstreams={"cloudcode-pa": {"host": LOCALHOST, "port": direct.port, "use_tls": False}},
            rules=[{"match_prefix": ["test-model"], "pool": "direct"}],
        )
    )
    response = http_request(bridge.port, "POST", "/cloudcode/v1internal:loadCodeAssist", BODY)
    assert response.status == 403
    assert bridge.server.metrics.snapshot().get("retried_403_license", 0) == 0


def test_cloudcode_license_403_on_load_code_assist_passes_through(track, start_bridge) -> None:
    """Лицензионный 403 на loadCodeAssist уходит клиенту как есть, без fallback и без геокэша."""
    body = b'{"error":{"code":403,"status":"PERMISSION_DENIED","message":"You do not have a valid license"}}'
    direct = track(HttpUpstream(lambda conn, _req: respond(conn, 403, body)))
    fallback = track(HttpUpstream(lambda conn, _req: respond(conn, 200, b"fallback")))
    proxy = track(FakeConnectProxy(target=("127.0.0.1", fallback.port)))
    bridge = start_bridge(
        make_config(
            direct.port,
            pools={"fallback": {"type": "http_connect", "proxies": [f"http://127.0.0.1:{proxy.port}"]}},
            rules=[{"match_prefix": ["test-model"], "pool": "direct"}],
            upstreams={"cloudcode-pa": {"host": LOCALHOST, "port": direct.port, "use_tls": False}},
            geo_fallback_pool="fallback",
            failover=True,
            server={"geo_fallback_on_any_403": True},
        )
    )
    bridge.prime_replay_tokens(10)
    response = http_request(bridge.port, "POST", "/cloudcode/v1internal:loadCodeAssist", BODY)
    assert response.status == 403
    assert len(fallback.requests) == 0
    assert len(bridge.server.geo_cache) == 0
    assert bridge.server.metrics.snapshot().get("classified_403_license") == 1


def test_default_configurable_limits():
    cfg = parse_config(make_config(1)).server
    assert (cfg.setup_timeout_cap_s, cfg.max_attempts_per_op) == (2.5, 2)
    assert (cfg.breaker_failure_threshold, cfg.breaker_cooldown_ticks) == (3, 10)
    assert cfg.geo_fallback_on_any_403 is False


@pytest.mark.parametrize("field", ["max_attempts_per_op", "breaker_failure_threshold", "breaker_cooldown_ticks"])
@pytest.mark.parametrize("value", [0, -1, True, 1.5, "2"])
def test_integer_limits_reject_invalid_values(field, value):
    with pytest.raises(ConfigError, match=field):
        parse_config(make_config(1, server={field: value}))


@pytest.mark.parametrize("value", [0, -1, True, "12", float("inf"), float("nan")])
def test_setup_cap_rejects_invalid_values(value):
    with pytest.raises(ConfigError, match="setup_timeout_cap_s"):
        parse_config(make_config(1, server={"setup_timeout_cap_s": value}))


@pytest.mark.parametrize("value", [0, 1, "true", None])
def test_any_403_requires_boolean(value):
    with pytest.raises(ConfigError, match="geo_fallback_on_any_403"):
        parse_config(make_config(1, server={"geo_fallback_on_any_403": value}))


def test_connect_uses_configured_limits_and_reload(track, start_bridge, monkeypatch, tmp_path):
    upstream = track(HttpUpstream(lambda conn, _req: respond(conn, 200, b"ok")))
    data = make_config(
        upstream.port,
        server={
            "connect_timeout": 20.0,
            "total_egress_deadline": 30.0,
            "pre_send_retries": 8,
            "setup_timeout_cap_s": 12.0,
            "max_attempts_per_op": 5,
        },
    )
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data))
    manager = ConfigManager(path)
    bridge = start_bridge(data)
    bridge.server.config_manager = manager
    connect = bridge.server.egress.connect
    seen: list[EgressSettings] = []

    def capture(pool, target, settings, **kwargs):
        seen.append(settings)
        return connect(pool, target, settings, **kwargs)

    monkeypatch.setattr(bridge.server.egress, "connect", capture)
    assert http_request(bridge.port, "POST", PATH, BODY).status == 200
    assert (seen[-1].connect_timeout, seen[-1].retries) == (12.0, 4)
    data["server"].update(setup_timeout_cap_s=6.0, max_attempts_per_op=3)
    path.write_text(json.dumps(data))
    assert manager.reload_if_changed()
    assert http_request(bridge.port, "POST", PATH, BODY).status == 200
    assert (seen[-1].connect_timeout, seen[-1].retries) == (6.0, 2)


def test_proxy_fsm_uses_snapshot_limits_without_resetting_health():
    fsm = ProxyHealthFSM(ProxyHealthPolicy())
    fsm.record_failure("proxy", 30.0)
    penalty = fsm.penalty_until("proxy")
    settings = EgressSettings.from_server(
        ServerConfig(
            "127.0.0.1", 0, connect_timeout=20.0, setup_timeout_cap_s=12.0, max_attempts_per_op=5, pre_send_retries=8
        )
    )
    assert fsm.bounded_timeouts(settings, 2) == (12.0, 4)
    assert fsm.penalty_until("proxy") == penalty
    assert fsm.bounded_timeouts(settings, 1) == (20.0, 8)


def test_breaker_config_reload_keeps_open_scopes(track, start_bridge, tmp_path):
    upstream = track(HttpUpstream(lambda conn, _req: respond(conn, 500, b"failed")))
    data = make_config(upstream.port, server={"breaker_failure_threshold": 2, "breaker_cooldown_ticks": 20})
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data))
    manager = ConfigManager(path)
    bridge = start_bridge(data)
    bridge.server.config_manager = manager
    for _ in range(2):
        assert http_request(bridge.port, "POST", PATH, BODY).status == 500
    breaker = _breaker("opencode-ai", "direct")
    assert (breaker.failure_threshold, breaker.cooldown_ticks) == (2, 20)
    assert breaker.state_at(breaker.oldest_opened_at()) is BreakerState.OPEN
    scopes = {scope: breaker.scope(scope) for scope in ("origin", "node", "credential_scope")}
    data["server"].update(breaker_failure_threshold=4, breaker_cooldown_ticks=30)
    path.write_text(json.dumps(data))
    assert manager.reload_if_changed()
    assert http_request(bridge.port, "POST", PATH, BODY).status == 503
    assert _breaker("opencode-ai", "direct") is breaker
    assert (breaker.failure_threshold, breaker.cooldown_ticks) == (4, 30)
    assert {scope: breaker.scope(scope) for scope in scopes} == scopes
    assert len(upstream.requests) == 2


def test_breaker_reload_applies_floor_and_preserves_probe():
    cfg = ServerConfig("127.0.0.1", 0, breaker_failure_threshold=1)
    breaker = _breaker("probe", cfg=cfg)
    breaker.record_failure(now_tick=0)
    assert breaker.try_acquire(now_tick=10)
    new = ServerConfig("127.0.0.1", 0, breaker_failure_threshold=99, breaker_cooldown_ticks=1)
    assert _breaker("probe", cfg=new) is breaker
    assert (breaker.failure_threshold, breaker.cooldown_ticks) == (5, 10)
    assert breaker.scope("origin") == (1, 0)
    assert breaker.half_open_inflight == 1
    assert not breaker.try_acquire(now_tick=10)


@pytest.mark.parametrize(("threshold", "cooldown"), [(0, 10), (3, -1)])
def test_breaker_update_rejects_invalid_limits(threshold, cooldown):
    breaker = RouteCircuitBreaker("route")
    with pytest.raises(ValueError):
        breaker.update_limits(threshold, cooldown)
    assert (breaker.failure_threshold, breaker.cooldown_ticks) == (3, 10)
