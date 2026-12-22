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
from model_georouter.config import ConfigManager, UpstreamConfig, parse_config
from model_georouter.http_wire import connection_tokens, parse_request_head
from model_georouter.route_proof import compute_route_generation
from tests.helpers import (
    BridgeHarness,
    FakeConnectProxy,
    HttpUpstream,
    RawResponse,
    http_request,
    parse_response,
    respond,
)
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
    upstream_port: int, key_file: Path | str, *, enabled: bool = True, value: str = SESSION_VALUE, **extra: Any
) -> dict[str, Any]:
    config = pool_config(upstream_port, key_file, **extra)
    config["adapters"]["opencode-pool"].update(session_header_enabled=enabled, session_header_value=value)
    return config


def _session_fields(raw: bytes) -> list[list[bytes]]:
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


class _FileConfigBridgeHarness(BridgeHarness):
    """Мост с файловым менеджером и штатным закрытием тестового помощника."""

    def __init__(self, path: Path) -> None:
        self.server = BridgeServer(ConfigManager(path=path, poll_interval=0.0))
        self.thread = self.server.start_background()
        self.port = self.server.server_address[1]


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
            [("Proxy-Connection", "keep-alive, x-opencode-session")],
            "hop_by_hop",
            (),
            id="proxy-connection-absent-session",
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
def test_client_session_raw_lines_preserve_case_order_and_normalized_values(
    track, pool_key: Path, lines, expected: bytes
) -> None:
    """Существующий цикл переносит пары клиента без переписывания значения и дубликатов."""
    upstream = track(HttpUpstream(lambda conn, _req: respond(conn, 200, b"{}", {"Content-Type": "application/json"})))
    bridge = track(BridgeHarness(_config(upstream.port, pool_key)))

    response = _serve_once(bridge, _request_head(lines))

    assert response.status == 200, response.raw
    raw = upstream.requests[0].raw_head
    session_lines = [
        line
        for line in raw.partition(b"\r\n\r\n")[0].split(b"\r\n")[1:]
        if line.partition(b":")[0].lower() == b"x-opencode-session"
    ]
    assert session_lines == expected.split(b"\r\n")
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
            (True, "SYNTHETIC-SESSION-B", ("SYNTHETIC-SESSION-B",), "injected"),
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


@pytest.mark.parametrize("change", ["invalid-value", "flag-typo", "value-typo"])
def test_pool_session_reload_atomicity(track, tmp_path: Path, pool_key: Path, caplog, change: str) -> None:
    """Reload сохраняет весь прежний снимок при ошибке, опечатка флага выключает фичу."""
    upstream = track(HttpUpstream(lambda conn, _req: respond(conn, 200, b"{}")))
    config = _config(upstream.port, pool_key)
    config["server"]["body_timeout"] = 31
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    manager = ConfigManager(path=config_path, poll_interval=0.0)
    server = BridgeServer(manager)
    thread = server.start_background()

    class ServerCloser:
        def close(self) -> None:
            server.stop()
            thread.join(1.0)

    track(ServerCloser())
    assert http_request(server.server_address[1], "POST", f"{POOL_PREFIX}/chat/completions", b"{}").status == 200
    _assert_session_values(upstream.requests[-1].raw_head, (SESSION_VALUE,))
    before_snapshot = manager.get()
    config["server"]["body_timeout"] = 47
    adapter = config["adapters"]["opencode-pool"]
    sentinel = "SYNTHETIC-REJECTED-SESSION"
    if change == "invalid-value":
        adapter["session_header_value"] = sentinel + "\n"
    elif change == "flag-typo":
        adapter["session_header_enabeld"] = adapter.pop("session_header_enabled")
    else:
        adapter["session_header_vaule"] = adapter.pop("session_header_value")
    config_path.write_text(json.dumps(config), encoding="utf-8")
    accepted = change == "flag-typo"
    assert manager.reload_if_changed() is accepted
    assert manager.get().server.body_timeout == (47 if accepted else 31)
    if not accepted:
        assert manager.get() is before_snapshot
        assert manager.last_error is not None
    before = server.metrics.snapshot()
    assert http_request(server.server_address[1], "POST", f"{POOL_PREFIX}/chat/completions", b"{}").status == 200
    _assert_session_values(upstream.requests[-1].raw_head, () if accepted else (SESSION_VALUE,))
    after = server.metrics.snapshot()
    _assert_only_counter(
        {name: after.get(name, 0) - before.get(name, 0) for name in COUNTERS},
        "disabled" if accepted else "injected",
    )
    assert sentinel not in caplog.text
    assert sentinel not in (manager.last_error or "")


@pytest.mark.parametrize("enabled, value", [(False, ""), (False, "SYNTHETIC-SESSION-B"), (True, "SYNTHETIC-SESSION-B")])
def test_pool_session_route_generation(pool_key: Path, enabled: bool, value: str) -> None:
    """Поля подстановки не меняют отпечаток маршрутизации."""
    before = parse_config(_config(12345, pool_key))
    after = parse_config(_config(12345, pool_key, enabled=enabled, value=value))
    assert compute_route_generation(before) == compute_route_generation(after)


@pytest.mark.parametrize("failure", ["missing-key", "query"])
@pytest.mark.parametrize("enabled, counter", [(False, "disabled"), (True, "injected")])
def test_pool_session_preflight_counter(track, pool_key: Path, failure: str, enabled: bool, counter: str) -> None:
    """Отказ preflight учитывает ровно одну классификацию запроса без клиентской сессии."""
    upstream = track(HttpUpstream(lambda conn, _req: respond(conn, 200, b"{}")))
    bridge = track(BridgeHarness(_config(upstream.port, pool_key, enabled=enabled)))
    if failure == "missing-key":
        pool_key.unlink()
    path = f"{POOL_PREFIX}/chat/completions" + ("?test=1" if failure == "query" else "")
    before = bridge.server.metrics.snapshot()
    response = _serve_once(bridge, _request_head([], path=path))
    assert response.status == 503
    after = bridge.server.metrics.snapshot()
    _assert_only_counter({name: after.get(name, 0) - before.get(name, 0) for name in COUNTERS}, counter)
    assert not upstream.requests


@pytest.mark.parametrize("path", ["/go/v1/chat/completions", "/v1/chat/completions", "/zen/v1/x", "/cloudcode/v1/x"])
def test_non_pool_session_header_golden(track, pool_key: Path, path: str) -> None:
    """Включение pool-сессии не меняет сырую голову и счётчики не-pool маршрутов."""
    upstream = track(HttpUpstream(lambda conn, _req: respond(conn, 200, b"{}")))
    proxy = track(FakeConnectProxy())
    baseline_config = pool_config(upstream.port, pool_key)
    enabled_config = _config(upstream.port, pool_key, enabled=True, value=SESSION_VALUE)
    for config in (baseline_config, enabled_config):
        config["upstreams"]["cloudcode-pa"] = {"host": "127.0.0.1", "port": upstream.port, "use_tls": False}
        config["pools"].setdefault("route-de", {"type": "http_connect", "proxies": [f"http://127.0.0.1:{proxy.port}"]})
    baseline = track(BridgeHarness(baseline_config))
    enabled = track(BridgeHarness(enabled_config))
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
    track, tmp_path: Path, pool_key: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Сессия и ключ не попадают в логи, admin-ответы, имена метрик и тело ответа."""
    caplog.set_level(logging.DEBUG)
    upstream = track(HttpUpstream(lambda conn, _req: respond(conn, 200, b'{"ok": true}')))
    config = _config(upstream.port, pool_key)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    bridge = track(_FileConfigBridgeHarness(config_path))
    calls = []

    def forbidden_lookup(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("Pool не должен обращаться к metadata-cache")

    monkeypatch.setattr(bridge.server.metadata_cache, "lookup_or_acquire", forbidden_lookup)
    config["adapters"]["opencode-pool"]["session_header_value"] = SESSION_VALUE + "\n" + SESSION_KEY
    config_path.write_text(json.dumps(config), encoding="utf-8")
    assert bridge.server.config_manager.reload_if_changed() is False
    assert bridge.server.config_manager.last_error
    response = _serve_once(bridge, _request_head([]))
    assert response.status == 200
    assert calls == []
    _assert_session_values(upstream.requests[0].raw_head, (SESSION_VALUE,))
    assert upstream.requests[0].headers["authorization"] == f"Bearer {SESSION_KEY}"
    health = http_request(bridge.port, "GET", "/health")
    metrics = http_request(bridge.port, "GET", "/metrics")
    assert health.status == metrics.status == 200
    surfaces = [
        caplog.text,
        bridge.server.config_manager.last_error or "",
        response.raw.decode("utf-8", "replace"),
        health.raw.decode("utf-8", "replace"),
        metrics.raw.decode("utf-8", "replace"),
        "\n".join(bridge.server.metrics.snapshot()),
        response.body.decode("utf-8", "replace"),
    ]
    for surface in surfaces:
        for sentinel in (SESSION_VALUE, SESSION_KEY):
            assert sentinel not in surface


def test_pool_session_500_replay_and_trace_boundaries(track, pool_key: Path, monkeypatch, caplog) -> None:
    """При upstream 500 replay-facts не содержат секретов, запрет evaluator исключает повтор."""
    caplog.set_level(logging.INFO, logger=bridge_server.LOGGER.name)
    upstream = track(HttpUpstream(lambda conn, _req: respond(conn, 500, b'{"error": "synthetic failure"}')))
    fallback = track(HttpUpstream(lambda conn, _req: respond(conn, 200, b"fallback")))
    proxy = track(FakeConnectProxy(target=("127.0.0.1", fallback.port)))
    facts_calls: list[dict[str, object]] = []
    consume_calls = []

    def replay_spy(facts):
        facts_calls.append(facts)
        return {"replay_allowed": False}

    def consume_spy(*args, **kwargs):
        consume_calls.append((args, kwargs))
        return False

    monkeypatch.setattr(bridge_server, "evaluate_replay_for_endpoint", replay_spy)
    monkeypatch.setattr(bridge_server, "consume_live_retry", consume_spy)
    bridge = track(
        BridgeHarness(
            _config(
                upstream.port,
                pool_key,
                enabled=True,
                value=SESSION_VALUE,
                failover=True,
                pools={"route-nl": {"type": "http_connect", "proxies": [f"http://127.0.0.1:{proxy.port}"]}},
                geo_fallback_pool="route-nl",
            )
        )
    )
    bridge.prime_replay_tokens()
    assert bridge.server.config_manager.get().failover.enabled
    before = bridge.server.metrics.snapshot()
    response = _serve_once(bridge, _request_head([]))
    after = bridge.server.metrics.snapshot()
    assert response.status == 500
    assert len(upstream.requests) == 1
    _assert_session_values(upstream.requests[0].raw_head, (SESSION_VALUE,))
    assert upstream.requests[0].headers["authorization"] == f"Bearer {SESSION_KEY}"
    assert proxy.connects == [] and fallback.requests == []
    assert len(facts_calls) == 1
    assert facts_calls[0]["endpoint"] == f"{POOL_PREFIX}/chat/completions"
    assert facts_calls[0]["status_code"] == 500
    assert consume_calls == []
    assert after.get("replays", 0) == before.get("replays", 0)
    _assert_only_counter({name: after.get(name, 0) - before.get(name, 0) for name in COUNTERS}, "injected")
    request_logs = [
        record.getMessage()
        for record in caplog.records
        if record.name == bridge_server.LOGGER.name
        and record.getMessage().startswith(f"request method=POST path={POOL_PREFIX}/chat/completions ")
    ]
    assert len(request_logs) == 1
    assert "status=500" in request_logs[0]
    # Поиск trace/telemetry/span в model_georouter: отдельного trace-хранилища нет;
    # _log_request пишет в LOGGER, файловый обработчик сохраняет те же записи.
    # Помимо лога проверяем метрики и доступные диагностические admin-ответы.
    surfaces = [*request_logs, caplog.text, response.raw.decode("utf-8", "replace"), json.dumps(after)]
    for path in ("/health", "/metrics", "/route-proof"):
        diagnostic = http_request(bridge.port, "GET", path)
        surfaces.append(diagnostic.raw.decode("utf-8", "replace"))
    surfaces.extend(json.dumps(facts, default=str) for facts in facts_calls)
    for surface in surfaces:
        assert SESSION_VALUE not in surface
        assert SESSION_KEY not in surface


def test_pool_session_snapshot_survives_reload_during_request(
    track, tmp_path: Path, pool_key: Path, monkeypatch
) -> None:
    """Reload перед сборкой головы влияет только на следующий логический запрос."""
    upstream = track(HttpUpstream(lambda conn, _req: respond(conn, 200, b"{}")))
    config = _config(upstream.port, pool_key)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    bridge = track(_FileConfigBridgeHarness(config_path))
    reloaded = []

    def reload_before_build(*args, **kwargs):
        if not reloaded:
            config["adapters"]["opencode-pool"]["session_header_value"] = "SYNTHETIC-SESSION-B"
            config_path.write_text(json.dumps(config), encoding="utf-8")
            assert bridge.server.config_manager.reload_if_changed() is True
            reloaded.append(True)
        return build_upstream_request(*args, **kwargs)

    monkeypatch.setattr(bridge_server, "build_upstream_request", reload_before_build)
    for value in (SESSION_VALUE, "SYNTHETIC-SESSION-B"):
        before = bridge.server.metrics.snapshot()
        assert _serve_once(bridge, _request_head([])).status == 200
        _assert_session_values(upstream.requests[-1].raw_head, (value,))
        after = bridge.server.metrics.snapshot()
        _assert_only_counter({name: after.get(name, 0) - before.get(name, 0) for name in COUNTERS}, "injected")
    assert reloaded == [True]
    assert len(upstream.requests) == 2


def test_non_pool_upstream_request_literal_golden() -> None:
    """Фиксированная не-pool голова побайтно сохраняет унаследованный формат провода."""
    req = parse_request_head(
        b"POST /zen/v1/chat/completions HTTP/1.1\r\n"
        b"Host: client.invalid\r\nAuthorization: Bearer SYNTHETIC-CLIENT\r\n"
        b"User-Agent: synthetic\r\nAccept-Encoding: gzip\r\n"
        b"Connection: keep-alive, x-remove\r\nX-Remove: gone\r\n"
        b"X-Keep: first\r\nX-Keep: second\r\nContent-Length: 2\r\n\r\n"
    )
    upstream = UpstreamConfig("upstream.invalid", 8080, False, "/zen/v1")
    assert build_upstream_request(req, "/chat/completions", "", upstream, 2) == (
        b"POST /zen/v1/chat/completions HTTP/1.1\r\nHost: upstream.invalid:8080\r\n"
        b"Authorization: Bearer SYNTHETIC-CLIENT\r\nX-Keep: first\r\nX-Keep: second\r\n"
        b"User-Agent: OpenCode\r\nAccept-Encoding: identity\r\nConnection: close\r\nContent-Length: 2\r\n\r\n"
    )


def test_proxy_connection_tokens_preserve_legacy_hop_field() -> None:
    """унаследовано, фичей не меняется"""
    req = parse_request_head(
        b"POST /zen/v1/chat/completions HTTP/1.1\r\nConnection: close\r\n"
        b"Proxy-Connection: x-hop-remove\r\nX-Hop-Remove: kept\r\n\r\n"
    )
    assert connection_tokens(req.headers) == {"close"}
    raw = build_upstream_request(req, "/chat/completions", "", UpstreamConfig("upstream.invalid", 80, False), 2)
    assert b"X-Hop-Remove: kept" in raw.split(b"\r\n")
