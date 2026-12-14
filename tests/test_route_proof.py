"""Проверки локального доказательства маршрута и безопасного отпечатка конфигурации."""

from __future__ import annotations

import json
import re
import time
from dataclasses import replace
from typing import cast
from unittest.mock import patch
from urllib.parse import urlencode

import pytest

from model_georouter import bridge_server
from model_georouter.route_proof import compute_route_generation
from tests.helpers import HttpUpstream, http_request, make_config


def _unexpected_upstream(*_args: object) -> None:
    """Отклонить случайное обращение к upstream."""
    raise AssertionError("route proof must not contact upstream")


def _payload(response) -> dict[str, object]:
    """Декодировать JSON-ответ локального сервера."""
    return cast(dict[str, object], json.loads(response.body))


def _proxy_config(port: int) -> dict:
    """Подготовить правило с прокси, содержащим секретные реквизиты."""
    config = make_config(
        port,
        pools={"route-us-pm": {"type": "http_connect", "proxies": ["http://user:pass@127.0.0.1:9"]}},
    )
    config["rules"] = [{"match_prefix": ["claude-"], "pool": "route-us-pm"}]
    return config


def test_route_proof_direct(track, start_bridge) -> None:
    upstream = track(HttpUpstream(_unexpected_upstream))
    bridge = start_bridge(make_config(cast(int, upstream.port)))

    response = http_request(bridge.port, "GET", "/route-proof?path=/zen/go/v1/usage")
    payload = _payload(response)

    assert response.status == 200
    assert response.headers["cache-control"] == "no-store"
    assert payload["verified"] is True
    assert payload["pool_name"] == "direct"
    assert payload["direct_fallback"] is False
    assert payload["region_fallback"] is False
    assert payload["reason"] == "ok"
    assert payload["adapter"] == "cordis"
    assert payload["upstream"] == "cordis-ai"
    assert re.fullmatch(r"[0-9a-f]{12}", cast(str, payload["route_generation"]))
    assert upstream.requests == []


def test_route_proof_model_rule(track, start_bridge) -> None:
    upstream = track(HttpUpstream(_unexpected_upstream))
    bridge = start_bridge(_proxy_config(cast(int, upstream.port)))

    response = http_request(
        bridge.port,
        "GET",
        "/route-proof?path=/go/v1/chat/completions&model=claude-haiku-5-5",
    )
    payload = _payload(response)

    assert response.status == 200
    assert payload["pool_name"] == "route-us-pm"
    assert payload["verified"] is True
    assert payload["reason"] == "ok"
    assert b"user:pass" not in response.body
    assert b"127.0.0.1:9" not in response.body
    assert upstream.requests == []


def test_route_proof_methods(track, start_bridge) -> None:
    upstream = track(HttpUpstream(_unexpected_upstream))
    bridge = start_bridge(make_config(cast(int, upstream.port)))

    response = http_request(bridge.port, "HEAD", "/route-proof?path=/zen/go/v1/usage")
    assert response.status == 200
    assert response.body == b""
    assert response.headers["cache-control"] == "no-store"

    response = http_request(bridge.port, "POST", "/route-proof")
    assert response.status == 405
    assert response.headers["allow"] == "GET, HEAD"
    assert upstream.requests == []


@pytest.mark.parametrize(
    "query, status, reason",
    [
        ("", 400, "invalid_path"),
        ("path=bad", 400, "invalid_path"),
        ("path=", 400, "invalid_path"),
        (urlencode({"path": "/zen/go/v1/a b"}), 400, "invalid_path"),
        (urlencode({"path": "/zen/go/v1/a\x00b"}), 400, "invalid_path"),
        (urlencode({"path": "/zen/go/v1/a\x7fb"}), 400, "invalid_path"),
        ("path=/../health", 400, "invalid_path"),
        ("path=/unknown/route", 404, "route_not_found"),
    ],
)
def test_route_proof_invalid_route(track, start_bridge, query: str, status: int, reason: str) -> None:
    upstream = track(HttpUpstream(_unexpected_upstream))
    bridge = start_bridge(make_config(cast(int, upstream.port)))
    target = "/route-proof" + (f"?{query}" if query else "")

    response = http_request(bridge.port, "GET", target)
    payload = _payload(response)

    assert response.status == status
    assert response.headers["cache-control"] == "no-store"
    assert payload == {
        "verified": False,
        "pool_name": "",
        "route_generation": compute_route_generation(bridge.server.config_manager.get()),
        "direct_fallback": False,
        "region_fallback": False,
        "reason": reason,
    }
    assert upstream.requests == []


def test_route_proof_geo_fallback(track, start_bridge) -> None:
    upstream = track(HttpUpstream(_unexpected_upstream))
    config = make_config(
        cast(int, upstream.port),
        pools={"route-us-pm": {"type": "http_connect", "proxies": ["http://127.0.0.1:9"]}},
    )
    config["geo_fallback_pool"] = "route-us-pm"
    bridge = start_bridge(config)
    bridge.server.geo_cache.mark_blocked("cordis-ai", "glm-5")
    entries = len(bridge.server.geo_cache)

    response = http_request(bridge.port, "GET", "/route-proof?path=/zen/go/v1/usage&model=glm-5")
    payload = _payload(response)

    assert response.status == 200
    assert payload["region_fallback"] is True
    assert payload["verified"] is False
    assert payload["reason"] == "fallback_active"
    assert len(bridge.server.geo_cache) == entries
    assert upstream.requests == []


def test_route_proof_open_breaker(track, start_bridge) -> None:
    upstream = track(HttpUpstream(_unexpected_upstream))
    bridge = start_bridge(make_config(cast(int, upstream.port)))
    snapshot = bridge.server.config_manager.get()
    breaker = bridge_server._breaker("cordis-ai", "direct", snapshot.server)
    now = int(time.monotonic())
    for _ in range(breaker.failure_threshold):
        breaker.record_failure(now)
    before = breaker.scope("origin")

    response = http_request(bridge.port, "GET", "/route-proof?path=/zen/go/v1/usage")
    payload = _payload(response)

    assert response.status == 200
    assert payload["verified"] is False
    assert payload["reason"] == "circuit_breaker_open"
    assert breaker.scope("origin") == before
    assert breaker.half_open_inflight == 0
    assert upstream.requests == []


def test_route_proof_all_proxies_penalized(track, start_bridge) -> None:
    upstream = track(HttpUpstream(_unexpected_upstream))
    bridge = start_bridge(_proxy_config(cast(int, upstream.port)))
    manager = bridge.server.proxy_manager
    pool = bridge.server.config_manager.get().pools["route-us-pm"]
    stats = {"route-us-pm": {"type": "http_connect", "proxies_total": 1, "proxies_penalized": 1}}

    with patch.object(type(manager), "stats", return_value=stats) as read_stats:
        response = http_request(
            bridge.port,
            "GET",
            "/route-proof?path=/go/v1/chat/completions&model=claude-haiku-5-5",
        )
        read_stats.assert_called_once_with([pool])

    payload = _payload(response)
    assert response.status == 200
    assert payload["pool_name"] == "route-us-pm"
    assert payload["verified"] is False
    assert payload["reason"] == "no_healthy_proxies"
    assert upstream.requests == []


def test_route_generation_ignores_proxy_credentials_and_mapping_order(track, start_bridge) -> None:
    upstream = track(HttpUpstream(_unexpected_upstream))
    bridge = start_bridge(_proxy_config(cast(int, upstream.port)))
    snapshot = bridge.server.config_manager.get()
    generation = compute_route_generation(snapshot)
    pool = snapshot.pools["route-us-pm"]
    pools = dict(snapshot.pools)
    pools[pool.name] = replace(pool, proxies=("http://another:secret@192.0.2.1:9999",))
    changed = replace(
        snapshot,
        adapters=dict(reversed(list(snapshot.adapters.items()))),
        pools=dict(reversed(list(pools.items()))),
    )

    assert re.fullmatch(r"[0-9a-f]{12}", generation)
    assert compute_route_generation(changed) == generation

    pools[pool.name] = replace(pool, proxies=pool.proxies * 2)
    assert compute_route_generation(replace(snapshot, pools=pools)) != generation
    assert compute_route_generation(replace(snapshot, default_pool=pool.name)) != generation
    assert upstream.requests == []
