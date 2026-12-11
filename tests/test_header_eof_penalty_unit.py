"""Путь HeadError(eof) через обработчик и FSM без TCP bind."""

from __future__ import annotations

import random
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from model_georouter.adapters import AdapterRoute
from model_georouter.bridge_server import _Handler
from model_georouter.config import ConfigManager
from model_georouter.error_handler import ErrorHandler, UpstreamHeadError
from model_georouter.http_wire import parse_request_head
from model_georouter.proxy_health_fsm import ProxyHealthPolicy, ProxyNodeState
from model_georouter.proxy_pool import ProxyPoolManager
from model_georouter.retry_budget import EgressDeadline, RetryBudgetSpec, bridge_replay_allowed
from tests.helpers import make_config


def _config(size, failover, pool_name):
    urls = [f"http://127.0.0.1:{9001 + index}" for index in range(size)]
    return ConfigManager.from_dict(
        make_config(
            1,
            pools={pool_name: {"type": "http_connect", "strategy": "first_available", "proxies": urls}},
            failover=failover,
            geo_fallback_pool="direct" if failover else "",
        )
    )


def _handler(monkeypatch, *, size=2, no_retry=True, failover=True, pool_name="multi"):
    config = _config(size, failover, pool_name)
    snapshot = config.get()
    manager = ProxyPoolManager(clock=lambda: 100.0, rng=random.Random(7), health_policy=ProxyHealthPolicy())
    handler = object.__new__(_Handler)
    handler.server = SimpleNamespace(
        config_manager=config,
        proxy_manager=manager,
        retry_budget=RetryBudgetSpec(),
        error_handler=ErrorHandler(),
        slots=SimpleNamespace(acquire=lambda *_: SimpleNamespace(release=lambda: None)),
        admission=SimpleNamespace(f08_v2_budget=None, current=lambda _: SimpleNamespace(header_deadline_s=5.0)),
    )
    control = "X-Georouter-No-Retry: 1\r\n" if no_retry else ""
    req = parse_request_head(f"POST /v1/chat/completions HTTP/1.1\r\nHost: h\r\n{control}\r\n".encode())
    route = AdapterRoute("none", "opencode-ai", "/v1/chat/completions")
    handler._ctx = (
        None,
        snapshot,
        None,
        req,
        route,
        "",
        snapshot.upstreams[route.upstream],
        SimpleNamespace(stream=False),
    )
    handler.committed, handler.req_id = False, "eof-test"
    handler.path, handler.model = route.path, "test-model"
    handler.retry_allowed = bridge_replay_allowed(dict(req.headers))
    handler._send_upstream_request = Mock()
    monkeypatch.setattr(
        "model_georouter.bridge_server.read_upstream_head_watched",
        lambda _client, up, timeout, deadline, reader: reader(up, timeout, deadline),
    )
    _wire_connect(handler, manager)
    return handler, manager, snapshot.pools[pool_name]


def _wire_connect(handler, manager):
    def connect(pool, *_args):
        endpoint = manager.select(pool, allow_keep_alive=True)
        handler._last_proxy_endpoint = endpoint
        handler.proxy_endpoint = endpoint.label
        manager.record_success(endpoint)
        return Mock(recv=Mock(return_value=b""))

    handler._connect_upstream = connect


def _fail(handler, pool):
    with pytest.raises(UpstreamHeadError) as raised:
        handler._attempt(pool.name, "direct", EgressDeadline.from_timeout(5.0))
    assert raised.value.detail_code == "header_eof"
    assert handler._send_upstream_request.call_count == 1


@pytest.mark.parametrize("pool_name", ["route-de", "route-ai-group", "route-sg"])
def test_header_eof_penalty_rotates_next_request_without_replay(monkeypatch, pool_name):
    handler, manager, pool = _handler(monkeypatch, pool_name=pool_name)
    handler.server.config_manager.retry_budget.mint_on_admitted_primary(5)
    first, second = manager.endpoints(pool)
    _fail(handler, pool)
    assert manager.is_penalized(first) and not manager.is_penalized(second)
    assert manager.select(pool) == second
    assert handler.server.config_manager.retry_budget.consumed_total == 0
    policy = manager._fsm.policy
    base = handler._ctx[1].server.proxy_fail_penalty_seconds
    cooldown = manager._fsm.penalty_until(first.raw) - 100.0
    assert min(policy.max_cooldown_s, base) * policy.jitter_low <= cooldown
    assert cooldown <= min(policy.max_cooldown_s, base) * policy.jitter_high


def test_header_eof_last_healthy_becomes_half_open(monkeypatch):
    handler, manager, pool = _handler(monkeypatch)
    first, second = manager.endpoints(pool)
    manager.penalize(second, handler._ctx[1].server.proxy_fail_penalty_seconds)
    _fail(handler, pool)
    assert manager.is_penalized(first) and manager.is_penalized(second)
    manager.ensure_available(pool)
    probe = manager.select(pool, allow_keep_alive=True)
    assert probe in (first, second)
    assert manager._fsm._records[probe.raw].state is ProxyNodeState.HALF_OPEN
    assert manager._fsm._records[probe.raw].probe_inflight
    manager.record_success(probe)
    assert manager.select(pool) == probe


@pytest.mark.parametrize(
    "failover,no_retry,penalized", [(False, False, False), (True, True, False), (True, False, True)]
)
def test_header_eof_single_proxy_preserves_penalty_policy(monkeypatch, failover, no_retry, penalized):
    handler, manager, pool = _handler(monkeypatch, size=1, failover=failover, no_retry=no_retry)
    _fail(handler, pool)
    assert manager.is_penalized(manager.endpoints(pool)[0]) is penalized
