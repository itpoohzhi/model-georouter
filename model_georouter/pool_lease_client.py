"""Ограниченный JSON-RPC клиент локального сервиса аренды ключей."""

from __future__ import annotations

import json
import math
import os
import re
import socket
import stat
import struct
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from pathlib import Path
from typing import TypedDict, Unpack
from uuid import uuid4

from .pool_credentials import POOL_KEY_LIMIT, Secret

MAX_FRAME = 16384
_TOKEN = re.compile(r"[\x21-\x7e]+")
_AcquireOptions = TypedDict("_AcquireOptions", {"timeout_s": float, "ttl_s": int}, total=False)


@dataclass(frozen=True, slots=True)
class LeaseGrant:
    lease_id: str
    slot_id: str
    vendor_id: str
    model_id: str
    session_id: str
    revision: int
    expires_at: datetime
    egress_profile_id: str
    secret: Secret


@dataclass(frozen=True, slots=True)
class OutcomeReceipt:
    receipt_id: str
    accepted: bool
    new_revision: int
    lease_state: str


class LeaseErrorReason(StrEnum):
    UNSAFE_SOCKET = "unsafe_socket"
    PEER_MISMATCH = "peer_mismatch"
    UNAVAILABLE = "unavailable"
    TIMEOUT = "timeout"
    INVALID_FRAME = "invalid_frame"
    INVALID_RESPONSE = "invalid_response"
    RPC_ERROR = "rpc_error"


@dataclass(frozen=True)
class LeaseClientError(Exception):
    reason: LeaseErrorReason

    def __post_init__(self) -> None:
        if not isinstance(self.reason, LeaseErrorReason):
            raise TypeError("invalid lease client error reason")


class _Outcome(TypedDict):
    healthy: bool
    scope: str
    target: str
    reason: str
    observed_at: datetime


def _reject_constant(_: str) -> None:
    raise ValueError("invalid JSON constant")


def decode_json(raw: bytes) -> object:
    return json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)


def _socket_identity(path: Path) -> tuple[int, int]:
    if not path.is_absolute() or ".." in path.parts:
        raise LeaseClientError(LeaseErrorReason.UNSAFE_SOCKET)
    uid = os.geteuid()
    for parent in reversed(path.parents):
        info = parent.lstat()
        if not stat.S_ISDIR(info.st_mode):
            raise LeaseClientError(LeaseErrorReason.UNSAFE_SOCKET)
        if parent == path.parent and (stat.S_IMODE(info.st_mode) != 0o700 or info.st_uid != uid):
            raise LeaseClientError(LeaseErrorReason.UNSAFE_SOCKET)
    info = path.lstat()
    if not stat.S_ISSOCK(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600 or info.st_uid != uid:
        raise LeaseClientError(LeaseErrorReason.UNSAFE_SOCKET)
    return info.st_dev, info.st_ino


def _peer_uid(conn: socket.socket) -> int:
    if sys.platform == "darwin":
        raw = conn.getsockopt(0, 0x001, 76)  # LOCAL_PEERCRED, struct xucred
        if len(raw) >= 8:
            version, uid = struct.unpack_from("=II", raw)
            if version == 0:
                return uid
    elif hasattr(socket, "SO_PEERCRED"):
        size = struct.calcsize("i2I")
        raw = conn.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, size)
        if len(raw) == size:
            return struct.unpack("i2I", raw)[1]
    raise LeaseClientError(LeaseErrorReason.PEER_MISMATCH)


def _set_timeout(conn: socket.socket, deadline: float) -> None:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise LeaseClientError(LeaseErrorReason.TIMEOUT)
    conn.settimeout(remaining)


def _read_frame(conn: socket.socket, deadline: float) -> bytes:
    frame = bytearray()
    while len(frame) < MAX_FRAME:
        _set_timeout(conn, deadline)
        if not (chunk := conn.recv(MAX_FRAME - len(frame))):
            break
        newline = chunk.find(b"\n")
        if newline >= 0:
            return bytes(frame) + chunk[: newline + 1]
        frame.extend(chunk)
    raise LeaseClientError(LeaseErrorReason.INVALID_FRAME)


def _result(frame: bytes, rpc_id: str) -> dict:
    try:
        data = decode_json(frame)
    except (ValueError, RecursionError):
        raise LeaseClientError(LeaseErrorReason.INVALID_FRAME) from None
    if not isinstance(data, dict) or data.get("jsonrpc") != "2.0" or data.get("id") != rpc_id:
        raise LeaseClientError(LeaseErrorReason.INVALID_RESPONSE)
    if "error" in data:
        raise LeaseClientError(LeaseErrorReason.RPC_ERROR)
    result = data.get("result")
    if not isinstance(result, dict):
        raise LeaseClientError(LeaseErrorReason.INVALID_RESPONSE)
    return result


def _text(data: dict, key: str) -> str:
    value = data.get(key)
    if not isinstance(value, str) or not value:
        raise LeaseClientError(LeaseErrorReason.INVALID_RESPONSE)
    return value


def _revision(data: dict, key: str) -> int:
    revision = data.get(key)
    if type(revision) is not int or revision < 0:
        raise LeaseClientError(LeaseErrorReason.INVALID_RESPONSE)
    return revision


def _expiration(descriptor: dict) -> datetime:
    try:
        expires = datetime.fromisoformat(_text(descriptor, "expires_at"))
    except ValueError:
        raise LeaseClientError(LeaseErrorReason.INVALID_RESPONSE) from None
    if expires.utcoffset() != timedelta(0) or expires <= datetime.now(UTC):
        raise LeaseClientError(LeaseErrorReason.INVALID_RESPONSE)
    return expires


def _grant(result: dict, params: dict) -> LeaseGrant:
    descriptor, credential = result.get("descriptor"), result.get("credential")
    if not isinstance(descriptor, dict) or not isinstance(credential, dict) or descriptor.get("state") != "ACTIVE":
        raise LeaseClientError(LeaseErrorReason.INVALID_RESPONSE)
    if any(descriptor.get(key) != params[key] for key in ("vendor_id", "model_id", "session_id")):
        raise LeaseClientError(LeaseErrorReason.INVALID_RESPONSE)
    token = _text(credential, "secret_value")
    if len(token) > POOL_KEY_LIMIT or not _TOKEN.fullmatch(token):
        raise LeaseClientError(LeaseErrorReason.INVALID_RESPONSE)
    return LeaseGrant(
        _text(descriptor, "lease_id"),
        _text(descriptor, "slot_id"),
        params["vendor_id"],
        params["model_id"],
        params["session_id"],
        _revision(descriptor, "revision"),
        _expiration(descriptor),
        _text(result, "egress_profile_id"),
        Secret(token),
    )


class PoolLeaseClient:
    def __init__(self, path: str):
        self._path = Path(path)

    def _rpc(self, method: str, params: dict, timeout_s: float) -> dict:
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise LeaseClientError(LeaseErrorReason.TIMEOUT)
        deadline = time.monotonic() + min(timeout_s, 1.0)
        rpc_id = uuid4().hex
        request = json.dumps({"jsonrpc": "2.0", "id": rpc_id, "method": method, "params": params}).encode() + b"\n"
        if len(request) > MAX_FRAME:
            raise LeaseClientError(LeaseErrorReason.INVALID_FRAME)
        try:
            before = _socket_identity(self._path)
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
                _set_timeout(conn, deadline)
                conn.connect(str(self._path))
                if _peer_uid(conn) != os.geteuid():
                    raise LeaseClientError(LeaseErrorReason.PEER_MISMATCH)
                if _socket_identity(self._path) != before:
                    raise LeaseClientError(LeaseErrorReason.UNSAFE_SOCKET)
                _set_timeout(conn, deadline)
                conn.sendall(request)
                frame = _read_frame(conn, deadline)
        except TimeoutError:
            raise LeaseClientError(LeaseErrorReason.TIMEOUT) from None
        except (OSError, ValueError):
            raise LeaseClientError(LeaseErrorReason.UNAVAILABLE) from None
        return _result(frame, rpc_id)

    def acquire_lease(
        self, vendor_id: str, model_id: str, session_id: str, operation_id: str, **options: Unpack[_AcquireOptions]
    ) -> LeaseGrant:
        if options.keys() - {"timeout_s", "ttl_s"}:
            raise TypeError("unexpected acquire_lease keyword argument")
        ttl_s = options.get("ttl_s", 60)
        if type(ttl_s) is not int or ttl_s <= 0:
            raise ValueError("ttl_s must be a positive integer")
        params = {
            "request_id": uuid4().hex,
            "vendor_id": vendor_id,
            "model_id": model_id,
            "session_id": session_id,
            "client": "model-georouter",
            "operation_id": operation_id,
            "ttl_s": ttl_s,
        }
        return _grant(self._rpc("acquire_lease", params, options.get("timeout_s", 1.0)), params)

    def report_outcome(
        self, grant: LeaseGrant, *, timeout_s: float = 1.0, request_id: str | None = None, **outcome: Unpack[_Outcome]
    ) -> OutcomeReceipt:
        params = {
            "request_id": uuid4().hex if request_id is None else request_id,
            "lease_id": grant.lease_id,
            "session_id": grant.session_id,
            "revision": grant.revision,
            **outcome,
            "observed_at": outcome["observed_at"].isoformat(),
        }
        result = self._rpc("report_outcome", params, timeout_s)
        accepted, state = result.get("accepted"), _text(result, "lease_state")
        if type(accepted) is not bool or state not in {"ACTIVE", "RELEASED", "EXPIRED", "REVOKED"}:
            raise LeaseClientError(LeaseErrorReason.INVALID_RESPONSE)
        return OutcomeReceipt(_text(result, "receipt_id"), accepted, _revision(result, "new_revision"), state)
