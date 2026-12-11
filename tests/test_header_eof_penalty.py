"""Штраф EOF заголовков меняет выбор следующего запроса, сохраняя запрет replay."""

from __future__ import annotations

import pytest

from model_georouter.errors import AllProxiesPenalizedError
from model_georouter.proxy_health_fsm import ProxyNodeState
from tests.helpers import FakeConnectProxy, HttpUpstream, http_request, make_config, respond

PATH = "/v1/chat/completions"
BODY = b'{"model":"test-model","messages":[]}'
NO_RETRY = {"X-Georouter-No-Retry": "1"}


def _bridge(track, start_bridge, pool_name, *, single=False, failover=False):
    bad = track(HttpUpstream(lambda _conn, _req: None))
    good = track(HttpUpstream(lambda conn, _req: respond(conn, 200, b"ok")))
    proxies = [track(FakeConnectProxy(target=("127.0.0.1", up.port))) for up in (bad, good)]
    urls = [f"http://127.0.0.1:{proxy.port}" for proxy in proxies]
    pools = {
        pool_name: {"type": "http_connect", "strategy": "first_available", "proxies": urls[:1] if single else urls},
        "fallback": {"type": "http_connect", "proxies": urls[1:]},
    }
    bridge = start_bridge(
        make_config(
            good.port,
            pools=pools,
            rules=[{"match_prefix": ["test-model"], "pool": pool_name}],
            failover=failover,
            geo_fallback_pool="fallback" if failover else "",
        )
    )
    return bridge, bad, good, proxies


@pytest.mark.parametrize("pool_name", ["route-de", "route-ai-group", "route-sg"])
def test_header_eof_penalizes_multi_proxy_and_next_request_rotates(track, start_bridge, pool_name):
    bridge, bad, good, proxies = _bridge(track, start_bridge, pool_name, failover=True)
    bridge.prime_replay_tokens()
    manager = bridge.server.proxy_manager
    pool = bridge.server.config_manager.get().pools[pool_name]
    first, second = manager.endpoints(pool)
    response = http_request(bridge.port, "POST", PATH, BODY, NO_RETRY)
    assert response.status == 502 and b"header_eof" in response.body
    assert len(bad.requests) == 1 and not good.requests
    assert [len(proxy.connects) for proxy in proxies] == [1, 0]
    assert bridge.server.config_manager.retry_budget.consumed_total == 0
    assert manager.is_penalized(first) and not manager.is_penalized(second)
    assert manager.select(pool) == second
    response = http_request(bridge.port, "POST", PATH, BODY, NO_RETRY)
    assert response.status == 200 and response.body == b"ok"
    assert [len(proxy.connects) for proxy in proxies] == [1, 1]


def test_header_eof_last_healthy_proxy_keeps_half_open_probe(track, start_bridge):
    bridge, _, _, _ = _bridge(track, start_bridge, "multi")
    manager = bridge.server.proxy_manager
    snapshot = bridge.server.config_manager.get()
    pool = snapshot.pools["multi"]
    first, second = manager.endpoints(pool)
    manager.penalize(second, snapshot.server.proxy_fail_penalty_seconds)
    assert http_request(bridge.port, "POST", PATH, BODY, NO_RETRY).status == 502
    assert manager.is_penalized(first) and manager.is_penalized(second)
    manager.ensure_available(pool)
    probe = manager.select(pool, allow_keep_alive=True)
    assert probe in (first, second)
    assert manager._fsm._records[probe.raw].state is ProxyNodeState.HALF_OPEN
    assert manager._fsm._records[probe.raw].probe_inflight
    manager.record_success(probe)
    assert manager.select(pool) == probe and not manager.is_penalized(probe)


@pytest.mark.parametrize("failover,no_retry", [(False, False), (True, False), (True, True)])
def test_header_eof_single_proxy_preserves_legacy(track, start_bridge, failover, no_retry):
    bridge, bad, good, proxies = _bridge(track, start_bridge, "single", single=True, failover=failover)
    bridge.prime_replay_tokens()
    response = http_request(bridge.port, "POST", PATH, BODY, NO_RETRY if no_retry else {})
    penalized = failover and not no_retry
    assert response.status == (200 if penalized else 502)
    assert len(bad.requests) == 1 and len(good.requests) == int(penalized)
    assert [len(proxy.connects) for proxy in proxies] == [1, int(penalized)]
    manager = bridge.server.proxy_manager
    pool = bridge.server.config_manager.get().pools["single"]
    assert manager.is_penalized(manager.endpoints(pool)[0]) is penalized
    if penalized:
        with pytest.raises(AllProxiesPenalizedError):
            manager.ensure_available(pool)
