"""Матрица исходящей головы pool-сессии, изоляция снимков и отсутствие секретов в диагностике."""

from __future__ import annotations

import json
import logging
import socket
from pathlib import Path
from typing import Any

import pytest

from model_georouter import bridge_server
from model_georouter.bridge_server import BridgeServer, build_upstream_request
from model_georouter.config import ConfigManager
from tests.helpers import BridgeHarness, HttpUpstream, RawResponse, http_request, parse_response, respond
from tests.test_pool_go_route import pool_config, write_key

POOL_PREFIX = "/pool-go/v1"
SESSION_NAME = "x-opencode-session"
SESSION_VALUE = "SYNTHETIC-SESSION-A"
SESSION_KEY = "SYNTHETIC-POOL-KEY-A"
CLIENT_VALUE = "SYNTHETIC-CLIENT-SESSION"
COUNTERS = (
    "pool_session_header_hop_by_hop",
    "pool_session_header_client_passed",
    "pool_session_header_injected",
    "pool_session_header_disabled",
)


@pytest.fixture
def pool_key(tmp_path: Path) -> Path:
    """Синтетический приватный ключ пула."""
    path = tmp_path / "pool.key"
    write_key(path, SESSION_KEY)
    return path


def _config(
    upstream_port: int, key_file: Path | str, *, enabled: bool = True, value: str = SESSION_VALUE
) -> dict[str, Any]:
    config = pool_config(upstream_port, key_file)
    config["adapters"]["opencode-pool"].update(session_header_enabled=enabled, session_header_value=value)
    return config


def _session_fields(raw: bytes) -> list[tuple[bytes, bytes]]:
    """Вернуть все пары x-opencode-session без нормализации регистра и значения."""
    head = raw.partition(b"\r\n\r\n")[0]
    return [
        line.split(b":", 1)
        for line in head.split(b"\r\n")[1:]
        if b":" in line and line.split(b":", 1)[0].strip().lower() == b"x-opencode-session"
    ]


def _assert_only_counter(snapshot: dict[str, int], expected: str) -> None:
    """Проверить взаимоисключающий счётчик логического pool-запроса."""
    for name in COUNTERS:
        assert snapshot.get(name, 0) == int(name == f"pool_session_header_{expected}"), snapshot


def _assert_hop_headers_removed(raw: bytes) -> None:
    """Connection и Proxy-Connection не передаются, заявленные hop-by-hop поля удалены."""
    lines = [line for line in raw.partition(b"\r\n\r\n")[0].split(b"\r\n")[1:] if b":" in line]
    names = [key.strip().lower() for key, _ in (line.split(b":", 1) for line in lines)]
    assert names.count(b"connection") == 1
    assert [line for line in raw.partition(b"\r\n\r\n")[0].split(b"\r\n") if line.lower() == b"connection: close"] == [
        b"Connection: close"
    ]
    assert b"proxy-connection" not in names
    assert b"keep-alive" not in names
    assert b"x-hop-remove" not in names
    assert b"te" not in names
    assert b"trailer" not in names
    assert b"upgrade" not in names
    assert b"transfer-encoding" not in names
    assert b"x-keep" in names


def _request_head(lines: list[tuple[str, str]], *, path: str = f"{POOL_PREFIX}/chat/completions") -> bytes:
    """Собрать сырой запрос, сохраняя регистр, порядок и повторяющиеся пары."""
    head = [f"POST {path} HTTP/1.1", "Host: client.invalid", "X-Keep: kept"]
    head.extend(f"{key}:{value}" for key, value in lines)
    head.extend(["Content-Length: 2", "", "{}"])
    return "\r\n".join(head).encode("latin-1")


def _serve_once(bridge: BridgeHarness, request: bytes) -> RawResponse:
    """Отправить один сырой запрос и дождаться полного ответа."""
    with socket.create_connection(("127.0.0.1", bridge.port), timeout=5) as sock:
        sock.sendall(request)
        chunks: list[bytes] = []
        while True:
            data = sock.recv(65536)
            if not data:
                break
            chunks.append(data)
    return parse_response(b"".join(chunks))


def _assert_session_values(raw: bytes, expected: tuple[str, ...]) -> None:
    """Сравнить значения всех session-полей в исходном регистре и порядке."""
    assert [value.strip() for _, value in _session_fields(raw)] == [value.encode("latin-1") for value in expected]


# ─────────────────────────── матрица исходящей головы ───────────────────────────


@pytest.mark.parametrize(
    ("client_name", "client_values", "hop_by_hop", "expected_fields", "expected_counter"),
    [
        pytest.param(None, (), False, (SESSION_VALUE,), "injected", id="absent-not-hop"),
        pytest.param(SESSION_NAME, (CLIENT_VALUE,), False, (CLIENT_VALUE,), "client_passed", id="value-not-hop"),
        pytest.param(SESSION_NAME, ("",), False, ("",), "client_passed", id="empty-not-hop"),
        pytest.param(
            SESSION_NAME,
            (CLIENT_VALUE, "SYNTHETIC-CLIENT-SESSION-B"),
            False,
            (CLIENT_VALUE, "SYNTHETIC-CLIENT-SESSION-B"),
            "client_passed",
            id="duplicate-not-hop",
        ),
        pytest.param(None, (), True, (), "hop_by_hop", id="absent-hop"),
        pytest.param(SESSION_NAME, (CLIENT_VALUE,), True, (), "hop_by_hop", id="value-hop"),
        pytest.param(SESSION_NAME, ("",), True, (), "hop_by_hop", id="empty-hop"),
        pytest.param(SESSION_NAME, (CLIENT_VALUE, ""), True, (), "hop_by_hop", id="duplicate-hop"),
    ],
)
def test_raw_upstream_session_matrix(
    track,
    pool_key: Path,
    monkeypatch: pytest.MonkeyPatch,
    client_name: str | None,
    client_values: tuple[str, ...],
    hop_by_hop: bool,
    expected_fields: tuple[str, ...],
    expected_counter: str,
) -> None:
    """Кросс-матрица сырой головы: наличие поля и строгий приоритет счётчика."""
    upstream = track(
        HttpUpstream(lambda conn, _req: respond(conn, 200, b'{"ok": true}', {"Content-Type": "application/json"}))
    )
    bridge = track(BridgeHarness(_config(upstream.port, pool_key)))
    lines: list[tuple[str, str]] = [
        ("Connection", "keep-alive, x-hop-remove"),
        ("Keep-Alive", "timeout=5"),
        ("X-Hop-Remove", "synthetic"),
        ("TE", "trailers"),
        ("Trailer", "X-Trailer"),
        ("Upgrade", "synthetic"),
    ]
    if client_name is not None:
        lines.extend((client_name, value) for value in client_values)
    if hop_by_hop:
        lines.insert(0, ("Connection", "keep-alive, x-opencode-session"))
        lines.insert(1, ("Connection", "x-hop-remove, te, trailer, upgrade, transfer-encoding"))
    sessions: list[str] = []

    def spy(req, path, query, upstream_cfg, body_length, pool_secret="", pool_session=""):
        sessions.append(pool_session)
        return build_upstream_request(req, path, query, upstream_cfg, body_length, pool_secret, pool_session)

    monkeypatch.setattr(bridge_server, "build_upstream_request", spy)
    response = _serve_once(bridge, _request_head(lines))

    assert response.status == 200, response.raw
    expected_session = SESSION_VALUE if expected_counter == "injected" else ""
    assert sessions == [expected_session]
    assert len(upstream.requests) == 1
    raw = upstream.requests[0].raw_head
    _assert_session_values(raw, expected_fields)
    _assert_hop_headers_removed(raw)
    _assert_only_counter(bridge.server.metrics.snapshot(), expected_counter)


@pytest.mark.parametrize(
    ("connection_headers", "expected_counter", "expected_fields"),
    [
        pytest.param(
            [("X-OpEnCoDe-SeSsIoN", CLIENT_VALUE), ("Connection", " X-OPENCODE-SESSION ")],
            "hop_by_hop",
            (),
            id="mixed-case-name",
        ),
        pytest.param(
            [(SESSION_NAME, CLIENT_VALUE), ("Connection", "keep-alive"), ("Connection", "x-opencode-session")],
            "hop_by_hop",
            (),
            id="multiple-connection-lines",
        ),
        pytest.param(
            [(SESSION_NAME, CLIENT_VALUE), ("Connection", "keep-alive, x-opencode-session, x-hop-remove")],
            "hop_by_hop",
            (),
            id="multiple-tokens-one-line",
        ),
        pytest.param(
            [(SESSION_NAME, CLIENT_VALUE), ("Connection", "keep-alive, X-OPENCODE-SESSION")],
            "hop_by_hop",
            (),
            id="session-token-not-first",
        ),
        pytest.param(
            [
                (SESSION_NAME, CLIENT_VALUE),
                ("Connection", "keep-alive, x-hop-remove"),
                ("Proxy-Connection", "keep-alive, X-OpEnCoDe-SeSsIoN"),
            ],
            "hop_by_hop",
            (CLIENT_VALUE,),
            id="proxy-connection",
        ),
        pytest.param(
            [("X-OpEnCoDe-SeSsIoN", ""), ("Connection", "keep-alive")],
            "client_passed",
            ("",),
            id="mixed-case-empty-passed-through",
        ),
    ],
)
def test_raw_upstream_session_connection_variants(
    track,
    pool_key: Path,
    connection_headers: list[tuple[str, str]],
    expected_counter: str,
    expected_fields: tuple[str, ...],
) -> None:
    """Регистр, повторные Connection, несколько токенов и Proxy-Connection."""
    upstream = track(HttpUpstream(lambda conn, _req: respond(conn, 200, b"{}", {"Content-Type": "application/json"})))
    bridge = track(BridgeHarness(_config(upstream.port, pool_key)))
    lines = [("Connection", "keep-alive"), ("Keep-Alive", "timeout=5"), *connection_headers]
    if any("x-hop-remove" in value.lower() for name, value in lines if name.lower() == "connection"):
        lines.append(("X-Hop-Remove", "synthetic"))

    response = _serve_once(bridge, _request_head(lines))

    assert response.status == 200, response.raw
    raw = upstream.requests[0].raw_head
    _assert_session_values(raw, expected_fields)
    _assert_hop_headers_removed(raw)
    _assert_only_counter(bridge.server.metrics.snapshot(), expected_counter)


@pytest.mark.parametrize(
    ("lines", "expected"),
    [
        pytest.param(
            [
                ("Connection", "keep-alive, x-hop-remove"),
                ("X-Hop-Remove", "synthetic"),
                ("X-Keep-Exact", "  Synthetic   Value  "),
                (SESSION_NAME, CLIENT_VALUE),
            ],
            b"x-opencode-session: SYNTHETIC-CLIENT-SESSION",
            id="nonempty",
        ),
        pytest.param([(SESSION_NAME, "")], b"x-opencode-session: ", id="empty"),
        pytest.param(
            [
                (SESSION_NAME, "  Synthetic  Duplicate  "),
                ("x-opencode-session", ""),
                (SESSION_NAME, " SECOND "),
            ],
            b"x-opencode-session: Synthetic  Duplicate\r\nx-opencode-session: \r\nx-opencode-session: SECOND",
            id="duplicate",
        ),
        pytest.param(
            [("X-OpEnCoDe-SeSsIoN", "  KEEP-THIS-CASE  ")],
            b"X-OpEnCoDe-SeSsIoN: KEEP-THIS-CASE",
            id="mixed-case",
        ),
    ],
)
def test_client_session_is_forwarded_byte_for_byte(track, pool_key: Path, lines, expected: bytes) -> None:
    """Существующий цикл переносит пары клиента без переписывания значения и дубликатов."""
    upstream = track(HttpUpstream(lambda conn, _req: respond(conn, 200, b"{}", {"Content-Type": "application/json"})))
    bridge = track(BridgeHarness(_config(upstream.port, pool_key)))

    response = _serve_once(bridge, _request_head(lines))

    assert response.status == 200, response.raw
    raw = upstream.requests[0].raw_head
    assert expected in raw
    assert len(_session_fields(raw)) == len(expected.split(b"\r\n"))
    assert SESSION_VALUE.encode() not in raw
    _assert_only_counter(bridge.server.metrics.snapshot(), "client_passed")


def test_pool_session_disabled_by_default(track, pool_key: Path) -> None:
    """Без session_header_* подстановка выключена по умолчанию."""
    upstream = track(HttpUpstream(lambda conn, _req: respond(conn, 200, b"{}")))
    bridge = track(BridgeHarness(pool_config(upstream.port, pool_key)))

    assert _serve_once(bridge, _request_head([])).status == 200
    assert len(upstream.requests) == 1
    _assert_session_values(upstream.requests[0].raw_head, ())
    _assert_only_counter(bridge.server.metrics.snapshot(), "disabled")


def test_pool_session_hot_reload(track, tmp_path: Path, pool_key: Path) -> None:
    """Без рестарта выключить подстановку и включить с новым значением."""
    upstream = track(HttpUpstream(lambda conn, _req: respond(conn, 200, b"{}")))
    config_path = tmp_path / "config.json"
    config = _config(upstream.port, pool_key)
    config_path.write_text(json.dumps(config), encoding="utf-8")
    server = BridgeServer(ConfigManager(path=config_path, poll_interval=0.0))
    thread = server.start_background()

    class ServerCloser:
        def close(self) -> None:
            server.stop()
            thread.join(1.0)

    track(ServerCloser())
    port = server.server_address[1]
    for index, (enabled, value, expected, counter) in enumerate(
        [
            (True, SESSION_VALUE, (SESSION_VALUE,), "injected"),
            (False, SESSION_VALUE, (), "disabled"),
            (True, "SYNTHETIC-SESSION-B", ("SYNTHETIC-SESSION-B",), "injected"),
        ]
    ):
        before = server.metrics.snapshot()
        if index:
            config["adapters"]["opencode-pool"].update(session_header_enabled=enabled, session_header_value=value)
            config_path.write_text(json.dumps(config), encoding="utf-8")
            assert server.config_manager.reload_if_changed() is True
        response = http_request(port, "POST", f"{POOL_PREFIX}/chat/completions", b"{}")
        assert response.status == 200
        assert len(upstream.requests) == index + 1
        raw = upstream.requests[-1].raw_head
        _assert_session_values(raw, expected)
        if index:
            assert SESSION_VALUE.encode() not in raw
        after = server.metrics.snapshot()
        _assert_only_counter({name: after.get(name, 0) - before.get(name, 0) for name in COUNTERS}, counter)


@pytest.mark.parametrize("path", ["/go/v1/chat/completions", "/v1/chat/completions", "/zen/v1/x"])
def test_non_pool_session_header_golden(track, pool_key: Path, path: str) -> None:
    """Включение pool-сессии не меняет сырую голову и счётчики не-pool маршрутов."""
    upstream = track(HttpUpstream(lambda conn, _req: respond(conn, 200, b"{}")))
    baseline = track(BridgeHarness(pool_config(upstream.port, pool_key)))
    enabled = track(BridgeHarness(_config(upstream.port, pool_key, enabled=True, value=SESSION_VALUE)))
    heads: list[bytes] = []
    statuses: list[int] = []
    for bridge in (baseline, enabled):
        response = http_request(bridge.port, "POST", path, b"{}", {"Authorization": "Bearer CLIENT-KEY"})
        statuses.append(response.status)
        heads.append(upstream.requests[-1].raw_head)
        assert not _session_fields(heads[-1])
        snapshot = bridge.server.metrics.snapshot()
        assert all(value == 0 for name, value in snapshot.items() if name.startswith("pool_session_header_")), snapshot

    assert statuses == [200, 200]
    assert heads[0] == heads[1]


def test_pool_session_sentinels_absent_from_diagnostics(
    track, pool_key: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Сессия и ключ не попадают в логи, admin-ответы, имена метрик и тело ответа."""
    caplog.set_level(logging.DEBUG)
    upstream = track(HttpUpstream(lambda conn, _req: respond(conn, 200, b'{"ok": true}')))
    bridge = track(BridgeHarness(_config(upstream.port, pool_key)))
    response = _serve_once(bridge, _request_head([]))
    assert response.status == 200
    _assert_session_values(upstream.requests[0].raw_head, (SESSION_VALUE,))
    assert upstream.requests[0].headers["authorization"] == f"Bearer {SESSION_KEY}"
    health = http_request(bridge.port, "GET", "/health")
    metrics = http_request(bridge.port, "GET", "/metrics")
    assert health.status == metrics.status == 200
    surfaces = [
        caplog.text,
        health.raw.decode("utf-8", "replace"),
        metrics.raw.decode("utf-8", "replace"),
        "\n".join(bridge.server.metrics.snapshot()),
        response.body.decode("utf-8", "replace"),
    ]
    for surface in surfaces:
        for sentinel in (SESSION_VALUE, SESSION_KEY):
            assert sentinel not in surface
