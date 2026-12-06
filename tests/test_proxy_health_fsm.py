"""Unit tests for ProxyHealthFSM & ProxyPoolManager opt-in policy (Wave 6)."""

from __future__ import annotations

import random

import pytest

from model_georouter.config import PoolConfig
from model_georouter.errors import AllProxiesPenalizedError, EgressTimeoutError
from model_georouter.proxy_health_fsm import ProxyHealthFSM, ProxyHealthPolicy, ProxyNodeState
from model_georouter.proxy_pool import EgressSettings, ProxyEndpoint, ProxyPoolManager


def test_exponential_backoff_and_half_open_single_probe() -> None:
    now = [100.0]
    fsm = ProxyHealthFSM(ProxyHealthPolicy(enabled=True), clock=lambda: now[0], rng=random.Random(7))
    ep1 = ProxyEndpoint("http", "127.0.0.1", 8001, "", "", "http://127.0.0.1:8001")
    ep2 = ProxyEndpoint("http", "127.0.0.1", 8002, "", "", "http://127.0.0.1:8002")

    u1 = fsm.record_failure(ep1.raw, 2.0, pool_size=2)
    assert 101.8 <= u1 <= 102.2
    now[0] = 103.0
    u2 = fsm.record_failure(ep1.raw, 2.0, pool_size=2)
    assert 106.6 <= u2 <= 107.4  # 2 * 2^1 = 4s +/-10%
    fsm.record_failure(ep2.raw, 2.0, pool_size=2)

    # All penalized -> keep-last-alive grants strictly ONE concurrent HALF_OPEN probe
    first, ka1 = fsm.available_endpoints([ep1, ep2], set(), allow_keep_alive=True)
    assert ka1 is True and first == [ep2]
    assert fsm._records[ep2.raw].state is ProxyNodeState.HALF_OPEN

    second, ka2 = fsm.available_endpoints([ep1, ep2], set(), allow_keep_alive=True)
    assert ka2 is True and second == [ep1]
    third, ka3 = fsm.available_endpoints([ep1, ep2], set(), allow_keep_alive=True)
    assert third == [] and ka3 is False

    fsm.release_probe(ep2.raw, True)
    assert fsm.is_penalized(ep2.raw) is False


def test_one_proxy_pool_preserves_legacy_fast_fail_even_with_policy() -> None:
    now = [10.0]
    mgr = ProxyPoolManager(clock=lambda: now[0], health_policy=ProxyHealthPolicy(enabled=True))
    pool = PoolConfig(
        name="single", type="http_connect", strategy="first_available", proxies=("http://127.0.0.1:9001",)
    )
    ep = mgr.endpoints(pool)[0]
    mgr.penalize(ep, 30.0)
    with pytest.raises(AllProxiesPenalizedError):
        mgr.ensure_available(pool)


def test_has_available_is_read_only_for_penalized_multi_pool() -> None:
    now = [10.0]
    mgr = ProxyPoolManager(clock=lambda: now[0], health_policy=ProxyHealthPolicy(enabled=True))
    pool = PoolConfig(
        name="multi",
        type="http_connect",
        strategy="first_available",
        proxies=("http://127.0.0.1:9001", "http://127.0.0.1:9002", "http://127.0.0.1:9003"),
    )
    for ep in mgr.endpoints(pool):
        mgr.penalize(ep, 30.0)

    for _ in range(10):
        mgr.ensure_available(pool)

    assert mgr._fsm is not None
    assert sum(rec.probe_inflight for rec in mgr._fsm._records.values()) == 0

    picked = mgr.select(pool, allow_keep_alive=True)
    assert picked is not None
    assert sum(rec.probe_inflight for rec in mgr._fsm._records.values()) == 1


def test_connect_deadline_releases_half_open_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [10.0]
    mgr = ProxyPoolManager(clock=lambda: now[0], health_policy=ProxyHealthPolicy(enabled=True))
    pool = PoolConfig(
        name="multi",
        type="http_connect",
        strategy="first_available",
        proxies=("http://127.0.0.1:9001", "http://127.0.0.1:9002"),
    )
    for ep in mgr.endpoints(pool):
        mgr.penalize(ep, 30.0)

    ticks = iter([0.0, 1000.0])
    monkeypatch.setattr("model_georouter.proxy_pool.time.monotonic", lambda: next(ticks, 1000.0))

    with pytest.raises(EgressTimeoutError):
        mgr.connect(pool, "example.com", 443, EgressSettings(5.0, 10.0, 1, 30.0))

    assert mgr._fsm is not None
    assert sum(rec.probe_inflight for rec in mgr._fsm._records.values()) == 0


def test_has_available_single_proxy_keeps_fast_fail() -> None:
    now = [10.0]
    fsm = ProxyHealthFSM(ProxyHealthPolicy(enabled=True), clock=lambda: now[0])
    ep = ProxyEndpoint("http", "127.0.0.1", 9001, "", "", "http://127.0.0.1:9001")
    assert fsm.has_available([ep]) is True

    fsm.record_failure(ep.raw, 30.0, pool_size=1)
    assert fsm.has_available([ep]) is False


def test_three_proxy_pool_retries_all_healthy_proxies_before_failing(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [10.0]
    mgr = ProxyPoolManager(clock=lambda: now[0], health_policy=ProxyHealthPolicy(enabled=True))
    pool = PoolConfig(
        name="route-ai-group",
        type="http_connect",
        strategy="first_available",
        proxies=("http://127.0.0.1:9001", "http://127.0.0.1:9002", "http://127.0.0.1:9003"),
    )
    tried_ports: list[int] = []

    def fake_open(_pool: PoolConfig, endpoint: ProxyEndpoint | None, _host: str, _port: int, _deadline: float):
        assert endpoint is not None
        tried_ports.append(endpoint.port)
        if endpoint.port in (9001, 9002):
            raise OSError("connection refused")

        class _DummySock:
            def settimeout(self, _v: object) -> None:
                pass

        return _DummySock()

    monkeypatch.setattr(mgr, "_open", fake_open)
    sock = mgr.connect(pool, "example.com", 443, EgressSettings(3.0, 30.0, 2, 30.0))
    assert sock is not None
    assert tried_ports == [9001, 9002, 9003]
