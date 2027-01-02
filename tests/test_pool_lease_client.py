"""Проверки протокола и защиты локального сокета аренды."""

from __future__ import annotations

import json
import os
import struct
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from socketserver import StreamRequestHandler, ThreadingUnixStreamServer
from tempfile import TemporaryDirectory
from threading import Event, Thread
from unittest.mock import Mock

import pytest

from model_georouter import pool_lease_client as lease_api
from model_georouter.pool_credentials import Secret
from model_georouter.pool_lease_client import MAX_FRAME, LeaseClientError, LeaseErrorReason, PoolLeaseClient

VENDOR, MODEL, SESSION = "opencode-go", "test-model", "georouter:test-session"
MOCK_TOKEN = "test-only-lease-credential"


class _LeaseHandler(StreamRequestHandler):
    def handle(self) -> None:
        self.request.settimeout(2)
        raw = self.rfile.readline(MAX_FRAME + 1)
        if not raw:
            return
        request = json.loads(raw)
        self.server.requests.append(request)
        frame = self.server.reply(request)
        if frame is not None:
            try:
                self.wfile.write(frame)
            except (BrokenPipeError, ConnectionResetError):
                pass


class FakeLeaseServer(ThreadingUnixStreamServer):
    daemon_threads = True

    def __init__(self, path: Path, reply):
        self.path, self.reply, self.requests = path, reply, []
        super().__init__(str(path), _LeaseHandler)
        path.chmod(0o600)
        self.thread = Thread(target=self.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.shutdown()
        self.server_close()
        self.thread.join()
        self.path.unlink(missing_ok=True)


@pytest.fixture
def lease_path():
    # Короткий абсолютный путь нужен для ограничения sockaddr_un на macOS.
    with TemporaryDirectory(prefix=".l-", dir=Path.cwd()) as directory:
        yield Path(directory) / "lease.sock"


def rpc_result(request: dict, result: dict) -> bytes:
    return json.dumps({"jsonrpc": "2.0", "id": request["id"], "result": result}).encode() + b"\n"


def rpc_error(request: dict) -> bytes:
    return json.dumps({"jsonrpc": "2.0", "id": request["id"], "error": {"message": MOCK_TOKEN}}).encode() + b"\n"


def grant_result(params: dict, slot: str = "A", token: str = MOCK_TOKEN, lease_id: str = "lease-A") -> dict:
    descriptor = {field: params[field] for field in ("vendor_id", "model_id", "session_id")}
    descriptor.update(
        lease_id=lease_id,
        slot_id=slot,
        expires_at=(datetime.now(UTC) + timedelta(minutes=1)).isoformat(),
        revision=1,
        state="ACTIVE",
    )
    return {"descriptor": descriptor, "egress_profile_id": "egress-test", "credential": {"secret_value": token}}


def receipt_result(accepted: bool = True, state: str = "RELEASED") -> dict:
    return {"receipt_id": "receipt-test", "accepted": accepted, "new_revision": 2, "lease_state": state}


def _success(request: dict) -> bytes:
    result = grant_result(request["params"]) if request["method"] == "acquire_lease" else receipt_result()
    return rpc_result(request, result)


def _acquire(path: Path, *, timeout_s: float = 1.0):
    return PoolLeaseClient(str(path)).acquire_lease(VENDOR, MODEL, SESSION, "test-operation", timeout_s=timeout_s)


def test_linux_peer_uid_is_unsigned(monkeypatch) -> None:
    monkeypatch.setattr(lease_api.sys, "platform", "linux")
    monkeypatch.setattr(lease_api.socket, "SO_PEERCRED", 17, raising=False)
    conn = Mock()
    conn.getsockopt.return_value = struct.pack("i2I", 123, 2**31 + 1, 1000)
    assert lease_api._peer_uid(conn) == 2**31 + 1
    conn.getsockopt.assert_called_once_with(lease_api.socket.SOL_SOCKET, 17, struct.calcsize("i2I"))


@pytest.mark.parametrize("offset", [0, 1])
def test_read_frame_stops_at_first_newline(offset) -> None:
    frame = b'{"jsonrpc":"2.0","id":"test","result":{}}\n'
    wire = frame + b"trailing bytes"
    split = len(frame) - 1 + offset
    conn = Mock()
    conn.recv.side_effect = [wire[:split], wire[split:]]
    assert lease_api._read_frame(conn, time.monotonic() + 1) == frame


@pytest.mark.parametrize("ttl_s", [True, 0, -1, 60.0])
def test_acquire_rejects_nonpositive_or_noninteger_ttl(monkeypatch, ttl_s) -> None:
    rpc = Mock()
    monkeypatch.setattr(PoolLeaseClient, "_rpc", rpc)
    with pytest.raises(ValueError, match="ttl_s"):
        PoolLeaseClient("/missing.sock").acquire_lease(VENDOR, MODEL, SESSION, "test-operation", ttl_s=ttl_s)
    rpc.assert_not_called()


def test_acquire_and_report(lease_path, track) -> None:
    server = track(FakeLeaseServer(lease_path, _success))
    grant = _acquire(lease_path)
    assert grant.vendor_id == VENDOR and grant.model_id == MODEL and grant.session_id == SESSION
    assert isinstance(grant.secret, Secret) and grant.secret.value == MOCK_TOKEN
    assert all(MOCK_TOKEN not in representation for representation in (repr(grant), str(grant), str(grant.secret)))
    now = datetime.now(UTC)
    receipt = PoolLeaseClient(str(lease_path)).report_outcome(
        grant, healthy=False, scope="ACCOUNT", target="@lease-account", reason="QUOTA_EXHAUSTED", observed_at=now
    )
    assert receipt.accepted and receipt.new_revision == 2 and receipt.lease_state == "RELEASED"
    acquire, report = server.requests
    assert isinstance(acquire["id"], str) and acquire["id"] != report["id"]
    assert acquire["params"]["operation_id"] == "test-operation"
    assert acquire["params"]["ttl_s"] == 60
    assert report["params"] == {
        "request_id": report["params"]["request_id"],
        "lease_id": grant.lease_id,
        "session_id": SESSION,
        "revision": 1,
        "healthy": False,
        "scope": "ACCOUNT",
        "target": "@lease-account",
        "reason": "QUOTA_EXHAUSTED",
        "observed_at": now.isoformat(),
    }


@pytest.mark.parametrize("kind", ["missing", "regular", "parent-mode", "socket-mode", "socket-link", "ancestor-link"])
def test_unsafe_socket_rejected(lease_path, track, kind) -> None:
    path = lease_path
    if kind == "regular":
        path.touch(mode=0o600)
    elif kind != "missing":
        server = track(FakeLeaseServer(path, _success))
        if kind == "parent-mode":
            path.parent.chmod(0o750)
        elif kind == "socket-mode":
            path.chmod(0o660)
        elif kind == "socket-link":
            path = path.with_name("link.sock")
            path.symlink_to(lease_path)
        else:
            link = path.parent / "link"
            link.symlink_to(path.parent.parent, target_is_directory=True)
            path = link / path.parent.name / path.name
    with pytest.raises(LeaseClientError) as failed:
        _acquire(path)
    expected = LeaseErrorReason.UNAVAILABLE if kind == "missing" else LeaseErrorReason.UNSAFE_SOCKET
    assert failed.value.reason == expected
    if kind not in {"missing", "regular"}:
        assert not server.requests


def test_peer_uid_mismatch(lease_path, track, monkeypatch) -> None:
    server = track(FakeLeaseServer(lease_path, _success))
    monkeypatch.setattr(lease_api, "_peer_uid", lambda _conn: os.geteuid() + 1)
    with pytest.raises(LeaseClientError) as failed:
        _acquire(lease_path)
    assert failed.value.reason == LeaseErrorReason.PEER_MISMATCH
    assert not server.requests


def test_socket_revalidated_after_connect(lease_path, track, monkeypatch) -> None:
    server = track(FakeLeaseServer(lease_path, _success))
    real_identity, checks = lease_api._socket_identity, []

    def change_inode(path):
        device, inode = real_identity(path)
        checks.append(inode)
        return device, inode + len(checks)

    monkeypatch.setattr(lease_api, "_socket_identity", change_inode)
    with pytest.raises(LeaseClientError) as failed:
        _acquire(lease_path)
    assert failed.value.reason == LeaseErrorReason.UNSAFE_SOCKET
    assert len(checks) == 2 and not server.requests


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("revision", True),
        ("state", "RELEASED"),
        ("expires_at", "2000-01-01T00:00:00Z"),
        ("expires_at", "2099-01-01T00:00:00+01:00"),
        ("expires_at", "2099-01-01T00:00:00"),
        ("vendor_id", "wrong"),
        ("model_id", "wrong"),
        ("session_id", "wrong"),
        ("secret_value", "with space"),
        ("secret_value", "nonascii-é"),
        ("secret_value", "a" * 8193),
    ],
    ids=[
        "bool",
        "inactive",
        "expired",
        "non-utc",
        "naive",
        "vendor",
        "model",
        "session",
        "space",
        "ascii",
        "token-limit",
    ],
)
def test_invalid_grant(lease_path, track, field, invalid) -> None:
    def reply(request):
        result = grant_result(request["params"])
        data = result["credential"] if field == "secret_value" else result["descriptor"]
        data[field] = invalid
        return rpc_result(request, result)

    track(FakeLeaseServer(lease_path, reply))
    with pytest.raises(LeaseClientError) as failed:
        _acquire(lease_path)
    assert failed.value.reason == LeaseErrorReason.INVALID_RESPONSE
    assert MOCK_TOKEN not in repr(failed.value) + str(failed.value)


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (lambda req: _success({**req, "id": "mismatched-id"}), LeaseErrorReason.INVALID_RESPONSE),
        (lambda req: rpc_result(req, []), LeaseErrorReason.INVALID_RESPONSE),
        (lambda _req: b" " * MAX_FRAME + b"\n", LeaseErrorReason.INVALID_FRAME),
        (lambda req: _success(req).rstrip(b"\n"), LeaseErrorReason.INVALID_FRAME),
        (lambda _req: MOCK_TOKEN.encode() + b"\n", LeaseErrorReason.INVALID_FRAME),
        (rpc_error, LeaseErrorReason.RPC_ERROR),
    ],
    ids=["wrong-id", "result-type", "oversized", "missing-newline", "invalid-json", "rpc-error"],
)
def test_bad_rpc_frames_do_not_disclose_payload(lease_path, track, reply, expected) -> None:
    track(FakeLeaseServer(lease_path, reply))
    with pytest.raises(LeaseClientError) as failed:
        _acquire(lease_path)
    assert failed.value.reason == expected
    assert MOCK_TOKEN not in repr(failed.value) + str(failed.value)


def test_rpc_timeout_clamped_by_request_budget(lease_path, track) -> None:
    stop = Event()
    track(FakeLeaseServer(lease_path, lambda req: stop.wait(2) and _success(req) or None))
    start = time.monotonic()
    try:
        with pytest.raises(LeaseClientError) as failed:
            _acquire(lease_path, timeout_s=0.1)
        assert failed.value.reason == LeaseErrorReason.TIMEOUT
        assert time.monotonic() - start < 0.8
    finally:
        stop.set()
