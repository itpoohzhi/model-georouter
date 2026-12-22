"""Интеграционные тесты pool-маршрута `/pool-go/v1/*`: подстановка ключа, fail-closed, регрессии."""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path
from typing import Any

import pytest

from model_georouter.adapters import AdapterRegistry
from model_georouter.adapters.opencode import EXACT_PATHS, PREFIX_PATHS, OpenCodeAdapter
from model_georouter.config import ConfigError, parse_config
from tests.helpers import BridgeHarness, HttpUpstream, http_request, make_config, respond

POOL_PREFIX = "/pool-go/v1"
STALE_HEADERS = {
    "Authorization": "Bearer STALE-CLIENT-KEY",
    "Proxy-Authorization": "Bearer STALE-PROXY",
    "X-Api-Key": "STALE-X-API",
    "Anthropic-Api-Key": "STALE-ANTHROPIC",
    "Api-Key": "STALE-API",
    "X-Goog-Api-Key": "STALE-GOOG",
    "X-Auth-Token": "STALE-AUTH-TOKEN",
    "X-Access-Token": "STALE-ACCESS",
    "Cookie": "session=stale",
}
_REMOVED_CREDENTIAL_HEADERS = (
    "x-api-key",
    "anthropic-api-key",
    "api-key",
    "x-goog-api-key",
    "x-auth-token",
    "x-access-token",
    "cookie",
    "proxy-authorization",
)


def write_key(path: Path, value: str, mode: int = 0o600) -> None:
    path.write_text(value, encoding="utf-8")
    path.chmod(mode)


def pool_config(upstream_port: int, key_file: Path | str, **extra: Any) -> dict[str, Any]:
    config = make_config(upstream_port, **extra)
    config["adapters"] = {
        "opencode-pool": {"prefixes": [POOL_PREFIX], "upstream": "opencode-ai", "key_file": str(key_file)}
    }
    return config


@pytest.fixture
def pool_key(tmp_path: Path) -> Path:
    path = tmp_path / "pool.key"
    write_key(path, "POOL-KEY-A")
    return path


def make_upstream(resources: list) -> HttpUpstream:
    upstream = HttpUpstream(lambda conn, req: respond(conn, 200, b'{"ok": true}', {"Content-Type": "application/json"}))
    resources.append(upstream)
    return upstream


def make_bridge(resources: list, config: dict[str, Any]) -> BridgeHarness:
    harness = BridgeHarness(config)
    resources.append(harness)
    return harness


# ─────────────────────────── R1: игнор входящего credential ───────────────────────────


def test_pool_route_ignores_incoming_credentials(resources: list, pool_key: Path) -> None:
    """Upstream видит ровно один Authorization из файла; входящие credential-заголовки удалены."""
    upstream = make_upstream(resources)
    bridge = make_bridge(resources, pool_config(upstream.port, pool_key))
    response = http_request(
        bridge.port, "POST", f"{POOL_PREFIX}/chat/completions", b'{"model": "x"}', dict(STALE_HEADERS)
    )
    assert response.status == 200, response.raw
    assert len(upstream.requests) == 1
    seen = upstream.requests[0]
    assert seen.headers.get("authorization") == "Bearer POOL-KEY-A"
    for header in _REMOVED_CREDENTIAL_HEADERS:
        assert header not in seen.headers, (header, seen.headers)
    assert "STALE" not in json.dumps({k: v for k, v in seen.headers.items()})


# ─────────────────────────── R2: ротация без перезапуска клиента ──────────────────────


def test_pool_route_rotation_without_restart(resources: list, tmp_path: Path, pool_key: Path) -> None:
    """Атомарная замена файла: следующий запрос уходит с новым ключом, клиент не перезапускается."""
    upstream = make_upstream(resources)
    bridge = make_bridge(resources, pool_config(upstream.port, pool_key))
    first = http_request(bridge.port, "POST", f"{POOL_PREFIX}/chat/completions", b"{}", dict(STALE_HEADERS))
    assert first.status == 200
    replacement = tmp_path / "pool.key.new"
    write_key(replacement, "POOL-KEY-B")
    os.replace(replacement, pool_key)
    second = http_request(bridge.port, "POST", f"{POOL_PREFIX}/chat/completions", b"{}", dict(STALE_HEADERS))
    assert second.status == 200
    keys = [req.headers.get("authorization") for req in upstream.requests]
    assert keys == ["Bearer POOL-KEY-A", "Bearer POOL-KEY-B"]


# ─────────────────────────── R3: fail-closed без upstream ─────────────────────────────


@pytest.mark.parametrize(
    ("setup", "metric"),
    [
        (lambda key: key.unlink(), "pool_key_unavailable_open_failed"),
        (lambda key: write_key(key, "   "), "pool_key_unavailable_empty"),
        (lambda key: write_key(key, "POOL-KEY", mode=0o644), "pool_key_unavailable_not_private"),
        (lambda key: write_key(key, "x" * 8193), "pool_key_unavailable_too_large"),
        (lambda key: write_key(key, "ab cd"), "pool_key_unavailable_invalid_format"),
    ],
    ids=["missing", "empty", "not_private", "too_large", "invalid_format"],
)
def test_pool_route_fail_closed(resources: list, pool_key: Path, setup, metric: str) -> None:
    """Любой отказ источника: локальный 503, 0 обращений к upstream, 0 fallback на входящий ключ."""
    setup(pool_key)
    upstream = make_upstream(resources)
    bridge = make_bridge(resources, pool_config(upstream.port, pool_key))
    response = http_request(bridge.port, "POST", f"{POOL_PREFIX}/chat/completions", b"{}", dict(STALE_HEADERS))
    assert response.status == 503, response.raw
    error = response.json["error"]
    assert error["type"] == "pool_key_unavailable" and error["retryable"] is True
    assert "STALE" not in response.body.decode("utf-8", "replace")
    assert upstream.requests == []
    assert bridge.server.metrics.snapshot().get(metric) == 1


def test_pool_route_rejects_nonempty_query(resources: list, pool_key: Path) -> None:
    """Непустой query pool-маршрута закрывает канал credential-параметров: локальный 503."""
    upstream = make_upstream(resources)
    bridge = make_bridge(resources, pool_config(upstream.port, pool_key))
    response = http_request(bridge.port, "GET", f"{POOL_PREFIX}/models?api_key=STALE-QUERY")
    assert response.status == 503, response.raw
    assert response.json["error"]["type"] == "pool_key_unavailable"
    assert upstream.requests == []


# ─────────────────────────── R4: эквивалентность путей ────────────────────────────────


def test_pool_path_equivalence_table() -> None:
    """`/pool-go/v1/X` даёт тот же upstream-путь, что `/go/v1/X`, по всем путям таблиц."""
    from model_georouter.adapters.opencode import OpenCodePoolAdapter

    pool = OpenCodePoolAdapter((POOL_PREFIX,), "opencode-ai")
    base = OpenCodeAdapter(("/v1", "/go/v1"), "opencode-ai")
    cases = [p for p in EXACT_PATHS if p.startswith("/go/v1")]
    cases += [p for p, _ in PREFIX_PATHS if p.startswith("/go/v1/")]
    assert cases, "нет путей /go/v1 для проверки"
    for path in cases:
        pool_path = "/pool-go" + path[len("/go") :]
        assert pool.normalize(pool_path) == base.normalize(path), (pool_path, path)


def test_pool_route_upstream_request_equivalent_to_go(resources: list, pool_key: Path) -> None:
    """Upstream-запрос `/pool-go/v1/X` эквивалентен `/go/v1/X`: путь, User-Agent, тело.

    Отличается только Authorization (ключ пула); ровно один Authorization в wire-запросе.
    """
    upstream = make_upstream(resources)
    bridge = make_bridge(resources, pool_config(upstream.port, pool_key))
    legacy = http_request(
        bridge.port, "POST", "/go/v1/chat/completions", b'{"model": "x"}', {"Authorization": "Bearer CLIENT-KEY"}
    )
    pooled = http_request(
        bridge.port, "POST", f"{POOL_PREFIX}/chat/completions", b'{"model": "x"}', dict(STALE_HEADERS)
    )
    assert legacy.status == 200 and pooled.status == 200, (legacy.raw, pooled.raw)
    legacy_req, pool_req = upstream.requests[0], upstream.requests[1]
    assert legacy_req.path == pool_req.path and legacy_req.path.endswith("/chat/completions")
    # Заголовки идентичны, кроме Authorization (ключ пула вместо клиентского).
    same_keys = set(legacy_req.headers) == set(pool_req.headers)
    assert same_keys, (legacy_req.headers, pool_req.headers)
    for key in pool_req.headers:
        if key != "authorization":
            assert pool_req.headers[key] == legacy_req.headers[key], key
    assert pool_req.body == legacy_req.body
    assert pool_req.headers.get("authorization") == "Bearer POOL-KEY-A"
    raw = pool_req.raw_head.lower()
    assert raw.count(b"authorization:") == 1, pool_req.raw_head
    assert raw.count(b"proxy-authorization:") == 0, pool_req.raw_head


def test_pool_route_resolves_to_opencode_upstream(pool_key: Path) -> None:
    config = parse_config(pool_config(9, pool_key))
    route = AdapterRegistry.from_config(config).resolve(f"{POOL_PREFIX}/chat/completions")
    assert route is not None
    assert route.upstream == "opencode-ai" and route.adapter == "opencode-pool"


# ─────────────────────────── R5: opt-in, 404 без адаптера ──────────────────────────────


def test_pool_route_absent_by_default(resources: list) -> None:
    """Без opencode-pool в конфиге: локальный 404, upstream не вызывается; /go/v1 работает как раньше."""
    upstream = make_upstream(resources)
    bridge = make_bridge(resources, make_config(upstream.port))
    response = http_request(bridge.port, "POST", f"{POOL_PREFIX}/chat/completions", b"{}")
    assert response.status == 404, response.raw
    assert upstream.requests == []
    legacy = http_request(bridge.port, "POST", "/go/v1/chat/completions", b"{}", {"Authorization": "Bearer CLIENT-KEY"})
    assert legacy.status == 200
    assert upstream.requests[0].headers.get("authorization") == "Bearer CLIENT-KEY"


def test_config_rejects_key_file_on_builtin_adapter(pool_key: Path) -> None:
    """`key_file` разрешён только opencode-pool; встроенным адаптерам запрещён."""
    config = make_config(9)
    config["adapters"] = {"opencode": {"key_file": str(pool_key)}}
    with pytest.raises(ConfigError):
        parse_config(config)


def test_config_requires_exact_prefix_and_upstream(pool_key: Path) -> None:
    """opencode-pool требует ровно /pool-go/v1 и opencode-ai."""
    bad_prefix = make_config(9)
    bad_prefix["adapters"] = {
        "opencode-pool": {"prefixes": ["/go/v1"], "upstream": "opencode-ai", "key_file": str(pool_key)}
    }
    with pytest.raises(ConfigError):
        parse_config(bad_prefix)
    bad_upstream = make_config(9)
    bad_upstream["adapters"] = {
        "opencode-pool": {"prefixes": [POOL_PREFIX], "upstream": "cordis-ai", "key_file": str(pool_key)}
    }
    with pytest.raises(ConfigError):
        parse_config(bad_upstream)
    missing_key = make_config(9)
    missing_key["adapters"] = {"opencode-pool": {"prefixes": [POOL_PREFIX], "upstream": "opencode-ai"}}
    with pytest.raises(ConfigError):
        parse_config(missing_key)


def test_config_rejects_relative_and_dev_key_file(tmp_path: Path) -> None:
    config = make_config(9)
    config["adapters"] = {
        "opencode-pool": {"prefixes": [POOL_PREFIX], "upstream": "opencode-ai", "key_file": "relative.key"}
    }
    with pytest.raises(ConfigError):
        parse_config(config)
    config["adapters"] = {
        "opencode-pool": {"prefixes": [POOL_PREFIX], "upstream": "opencode-ai", "key_file": "/dev/zero"}
    }
    with pytest.raises(ConfigError):
        parse_config(config)


# ─────────────────────────── R6: секрет не утекает ────────────────────────────────────


def test_pool_route_secret_never_logged(resources: list, pool_key: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Ключ отсутствует в логах, теле 503, /health и /metrics."""
    upstream = make_upstream(resources)
    bridge = make_bridge(resources, pool_config(upstream.port, pool_key))
    with caplog.at_level(logging.DEBUG, logger="model_georouter"):
        http_request(bridge.port, "POST", f"{POOL_PREFIX}/chat/completions", b"{}", dict(STALE_HEADERS))
        pool_key.unlink()
        failed = http_request(bridge.port, "POST", f"{POOL_PREFIX}/chat/completions", b"{}", dict(STALE_HEADERS))
        assert failed.status == 503
    health = http_request(bridge.port, "GET", "/health")
    metrics = http_request(bridge.port, "GET", "/metrics")
    collected = caplog.text + failed.body.decode("utf-8", "replace") + health.raw.decode("utf-8", "replace")
    collected += metrics.raw.decode("utf-8", "replace")
    assert "POOL-KEY-A" not in collected
    assert "STALE-CLIENT-KEY" not in collected


# ─────────────────────────── R7: регрессии штатных маршрутов ──────────────────────────


def test_legacy_routes_unchanged_with_pool_enabled(resources: list, pool_key: Path) -> None:
    """Включённый pool-маршрут не меняет /go/v1, /v1 и /zen/v1: клиентский Authorization проходит."""
    upstream = make_upstream(resources)
    bridge = make_bridge(resources, pool_config(upstream.port, pool_key))
    for path in ("/go/v1/chat/completions", "/v1/chat/completions", "/zen/v1/x"):
        response = http_request(bridge.port, "POST", path, b"{}", {"Authorization": "Bearer CLIENT-KEY"})
        assert response.status == 200, (path, response.status, response.raw)
        assert upstream.requests[-1].headers.get("authorization") == "Bearer CLIENT-KEY"


def test_pool_route_reads_key_once_per_request(
    resources: list, pool_key: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Повторные попытки соединения внутри одного запроса не перечитывают файл: один read_secret.

    Реальный retry pool-маршрута — pre-send connect-ретраи внутри пула (первый прокси
    отклоняет CONNECT 503, второй принимает). Replay/failover на `/pool-go/v1` политикой
    запрещён (`endpoint_not_stateless`) — тот же паритет, что у `/go/v1`; поэтому единственный
    достижимый multi-attempt путь покрыт здесь, а ключ читается ровно один раз в preflight.
    """
    from model_georouter import bridge_server
    from tests.helpers import FakeConnectProxy

    upstream = make_upstream(resources)
    bad_proxy = FakeConnectProxy(status=503)
    resources.append(bad_proxy)
    good_proxy = FakeConnectProxy(target=("127.0.0.1", upstream.port))
    resources.append(good_proxy)
    config = make_config(
        upstream.port,
        pools={
            "pool-go": {
                "type": "http_connect",
                "proxies": [f"http://127.0.0.1:{bad_proxy.port}", f"http://127.0.0.1:{good_proxy.port}"],
            }
        },
        server={"connect_timeout": 2.0, "pre_send_retries": 2, "total_egress_deadline": 10.0},
    )
    config["adapters"] = {
        "opencode-pool": {
            "prefixes": [POOL_PREFIX],
            "upstream": "opencode-ai",
            "pool": "pool-go",
            "key_file": str(pool_key),
        }
    }
    bridge = make_bridge(resources, config)
    calls = {"n": 0}
    real_read = bridge_server.read_secret

    def counting_read(path: str):
        calls["n"] += 1
        return real_read(path)

    monkeypatch.setattr(bridge_server, "read_secret", counting_read)
    response = http_request(bridge.port, "POST", f"{POOL_PREFIX}/chat/completions", b"{}", dict(STALE_HEADERS))
    assert response.status == 200, response.raw
    assert len(bad_proxy.connects) == 1, "connect-retry не был спровоцирован"
    assert len(good_proxy.connects) == 1
    assert calls["n"] == 1, "read_secret вызван более одного раза"
    assert upstream.requests[0].headers.get("authorization") == "Bearer POOL-KEY-A"


def test_pool_route_expands_home_in_key_file(resources: list, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`~` в key_file раскрывается один раз при парсинге: рантайм получает абсолютный путь."""
    (tmp_path / "opencode").mkdir()
    key = tmp_path / "opencode" / "pool.key"
    write_key(key, "HOME-POOL-KEY")
    monkeypatch.setenv("HOME", str(tmp_path))
    upstream = make_upstream(resources)
    bridge = make_bridge(resources, pool_config(upstream.port, "~/opencode/pool.key"))
    response = http_request(bridge.port, "POST", f"{POOL_PREFIX}/chat/completions", b"{}", dict(STALE_HEADERS))
    assert response.status == 200, response.raw
    assert upstream.requests[0].headers.get("authorization") == "Bearer HOME-POOL-KEY"


def test_pool_route_kill_switch_via_hot_reload(resources: list, tmp_path: Path, pool_key: Path) -> None:
    """Kill-switch: удаление opencode-pool из конфиг-файла + hot-reload -> 404 без рестарта; /go/v1 жив."""
    from model_georouter.bridge_server import BridgeServer
    from model_georouter.config import ConfigManager

    upstream = make_upstream(resources)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(pool_config(upstream.port, pool_key)), encoding="utf-8")
    server = BridgeServer(ConfigManager(path=config_path, poll_interval=0.0))
    thread = server.start_background()

    class _ServerCloser:
        def close(self) -> None:
            server.stop()
            thread.join(1.0)

    resources.append(_ServerCloser())
    port = server.server_address[1]
    active = http_request(port, "POST", f"{POOL_PREFIX}/chat/completions", b"{}", dict(STALE_HEADERS))
    assert active.status == 200, active.raw
    config_path.write_text(json.dumps(make_config(upstream.port)), encoding="utf-8")
    assert server.config_manager.reload_if_changed() is True
    off = http_request(port, "POST", f"{POOL_PREFIX}/chat/completions", b"{}", dict(STALE_HEADERS))
    assert off.status == 404, off.raw
    assert len(upstream.requests) == 1, "после kill-switch не должно быть новых upstream-запросов"
    legacy = http_request(port, "POST", "/go/v1/chat/completions", b"{}", {"Authorization": "Bearer CLIENT-KEY"})
    assert legacy.status == 200, legacy.raw
    assert upstream.requests[-1].headers.get("authorization") == "Bearer CLIENT-KEY"


# ─────────────────────────── R8: конкурентность при ротации ───────────────────────────


def test_pool_route_concurrent_rotation(resources: list, tmp_path: Path, pool_key: Path) -> None:
    """Параллельные запросы при ротации: только 200 с валидным ключом или 503; без 502 и обрывов.

    Исключения рабочих потоков фиксируются: тест требует полноту (16/16 исходов)
    и отсутствие ошибок транспорта у клиента.
    """
    upstream = make_upstream(resources)
    bridge = make_bridge(resources, pool_config(upstream.port, pool_key))
    outcomes: list[str] = []
    lock = threading.Lock()

    def one() -> None:
        try:
            response = http_request(bridge.port, "POST", f"{POOL_PREFIX}/chat/completions", b"{}", dict(STALE_HEADERS))
            result = str(response.status)
        except Exception as exc:  # noqa: BLE001 — исход фиксируем, а не глотаем
            result = f"error:{type(exc).__name__}"
        with lock:
            outcomes.append(result)

    stop_rotating = threading.Event()
    rotation_errors: list[str] = []
    rotations = {"n": 0}

    def rotator() -> None:
        i = 0
        try:
            while not stop_rotating.is_set():
                replacement = tmp_path / f"pool.key.{i}"
                write_key(replacement, "POOL-KEY-B" if i % 2 else "POOL-KEY-A")
                os.replace(replacement, pool_key)
                rotations["n"] += 1
                i += 1
        except Exception as exc:  # noqa: BLE001 — фиксируем, а не глотаем
            rotation_errors.append(f"{type(exc).__name__}: {exc}")

    rotate_thread = threading.Thread(target=rotator)
    rotate_thread.start()
    try:
        threads = [threading.Thread(target=one) for _ in range(16)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        stop_rotating.set()
        rotate_thread.join()
    assert not rotation_errors, rotation_errors[:5]
    assert rotations["n"] > 0, "ротация не выполнялась — тест не провоцировал гонку"
    assert len(outcomes) == 16, outcomes
    assert not [o for o in outcomes if o.startswith("error:")], outcomes
    statuses = sorted(set(outcomes))
    assert set(statuses) <= {"200", "503"}, statuses
    assert "200" in statuses, statuses
    for request in upstream.requests:
        assert request.headers.get("authorization") in ("Bearer POOL-KEY-A", "Bearer POOL-KEY-B")
