"""Регрессии на границах отправки запроса и завершения аренды."""

import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from threading import Event
from unittest.mock import Mock

import pytest

from model_georouter import bridge_server
from model_georouter.config import ConfigManager
from model_georouter.http_wire import ResponseHead
from model_georouter.pool_lease_client import LeaseClientError, LeaseErrorReason, PoolLeaseClient
from tests.test_pool_lease_client import grant_result, receipt_result
from tests.test_pool_rotation_e2e import QUOTA, RAW_SESSION, _quota_head, _serve_local, local_request

__all__ = ["local_request"]


@pytest.fixture
def local_replay(local_request):
    _, _, rpc, _ = local_request
    bridge_server.read_upstream_head_watched.side_effect = [
        _quota_head(QUOTA),
        (ResponseHead("HTTP/1.1", 200, "OK", [("Content-Length", "0")]), b""),
    ]
    slots = iter(("A", "B"))

    def broker(method, params, _timeout_s):
        if method == "report_outcome":
            return receipt_result()
        slot = next(slots)
        return grant_result(params, slot, lease_id=slot)

    rpc.side_effect = broker
    return local_request


def test_kill_switch_during_replay_connection_blocks_second_send(local_replay, tmp_path) -> None:
    handler, first, rpc, raw = local_replay
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps(raw), encoding="utf-8")
    handler._bridge.config_manager = ConfigManager(cfg_path, clock=lambda: 0.0)
    connecting, resume = Event(), Event()
    second = Mock()

    def connect(*_args):
        if not handler.replayed:
            return first
        connecting.set()
        assert resume.wait(5)
        return second

    handler._connect_upstream.side_effect = connect
    with ThreadPoolExecutor(max_workers=1) as executor:
        request = executor.submit(_serve_local, handler)
        try:
            assert connecting.wait(5)
            raw["adapters"]["opencode-pool"]["pool_max_switches"] = 0
            cfg_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
        finally:
            resume.set()
        response = request.result(timeout=5)

    assert (response.status, response.body) == (429, QUOTA)
    assert first.sendall.call_count == 2
    second.sendall.assert_not_called()
    second.close.assert_called_once()
    assert [call.args[0] for call in rpc.call_args_list] == ["acquire_lease", "report_outcome"] * 2
    reports = [call.args[1] for call in rpc.call_args_list[1::2]]
    assert [(r["lease_id"], r["scope"], r["reason"]) for r in reports] == [
        ("A", "ACCOUNT", "QUOTA_EXHAUSTED"),
        ("B", "TRANSIENT", ""),
    ]


@pytest.mark.parametrize("case", ["injected", "client_passed", "Connection", "Proxy-Connection"])
def test_session_header_policy_shared_by_both_lease_attempts(local_replay, case) -> None:
    handler, upstream, rpc, raw = local_replay
    injected = "fixture-configured-session"
    raw["adapters"]["opencode-pool"].update(session_header_enabled=True, session_header_value=injected)
    handler._bridge.config_manager = ConfigManager.from_dict(raw)
    headers = {} if case == "injected" else {"X-OpenCode-Session": RAW_SESSION}
    if case in {"Connection", "Proxy-Connection"}:
        headers[case] = "X-OpenCode-Session"
    expected = {"injected": injected, "client_passed": RAW_SESSION}.get(case)
    assert _serve_local(handler, headers=headers).status == 200

    heads = [call.args[0] for call in upstream.sendall.call_args_list[::2]]
    sessions = [
        [
            line.split(b":", 1)[1].strip()
            for line in head.splitlines()
            if line.lower().startswith(b"x-opencode-session:")
        ]
        for head in heads
    ]
    assert sessions == [[expected.encode()] if expected else []] * 2
    first, replay = [call.args[1]["session_id"] for call in rpc.call_args_list if call.args[0] == "acquire_lease"]
    assert first == replay
    if expected:
        assert first == f"georouter:{sha256(expected.encode()).hexdigest()[:16]}"
    else:
        assert first.startswith("georouter-req:")

    metric = case if expected else "hop_by_hop"
    counters = handler._bridge.metrics.snapshot()
    assert {name: count for name, count in counters.items() if name.startswith("pool_session_header_")} == {
        f"pool_session_header_{metric}": 1
    }


def _reporting_broker(*outcomes):
    results = iter(outcomes)

    def broker(method, params, _timeout_s):
        if method == "acquire_lease":
            return grant_result(params)
        result = next(results)
        if isinstance(result, LeaseClientError):
            raise result
        return result

    return broker


@pytest.mark.parametrize("failure", ["rejected", "active", "timeout"])
@pytest.mark.parametrize("final_state", ["ACTIVE", "RELEASED"])
def test_pending_quota_report_retried_with_same_grant(local_replay, monkeypatch, failure, final_state) -> None:
    handler, upstream, rpc, _ = local_replay
    initial = (
        LeaseClientError(LeaseErrorReason.TIMEOUT)
        if failure == "timeout"
        else receipt_result(failure == "active", "ACTIVE")
    )
    grants, rotations = [], []
    report = PoolLeaseClient.report_outcome

    def record_grant(client, grant, **outcome):
        if not grants:
            rotations.append(handler._rotation)
        assert rotations[0]._grant is grant
        assert handler.committed == bool(grants)
        grants.append(grant)
        return report(client, grant, **outcome)

    rpc.side_effect = _reporting_broker(initial, receipt_result(True, final_state))
    monkeypatch.setattr(PoolLeaseClient, "report_outcome", record_grant)
    response = _serve_local(handler)
    assert (response.status, response.body) == (429, QUOTA)
    assert upstream.sendall.call_count == 2
    assert [call.args[0] for call in rpc.call_args_list] == ["acquire_lease", "report_outcome", "report_outcome"]
    initial_report, cleanup = [call.args[1] for call in rpc.call_args_list[1:]]
    assert initial_report == cleanup and cleanup["request_id"] and cleanup["reason"] == "QUOTA_EXHAUSTED"
    assert grants[0] is grants[1]
    assert rotations[0]._grant is None and rotations[0]._pending is None
    assert handler._bridge.metrics.snapshot().get("pool_lease_settle_unconfirmed", 0) == (final_state == "ACTIVE")


@pytest.mark.parametrize("state", ["RELEASED", "EXPIRED", "REVOKED"])
def test_rejected_terminal_report_clears_grant_without_replay(local_replay, state) -> None:
    handler, upstream, rpc, _ = local_replay
    rpc.side_effect = _reporting_broker(receipt_result(False, state))
    response = _serve_local(handler)
    assert (response.status, response.body) == (429, QUOTA)
    assert upstream.sendall.call_count == 2
    assert [call.args[0] for call in rpc.call_args_list] == ["acquire_lease", "report_outcome"]
    assert "pool_lease_settle_unconfirmed" not in handler._bridge.metrics.snapshot()
