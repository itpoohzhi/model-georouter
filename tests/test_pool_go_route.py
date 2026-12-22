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
from model_georouter.adapters.opencode import EXACT_PATHS, PREFIX_PATHS, OpenCodeAdapter, OpenCodePoolAdapter
from model_georouter.config import ConfigError, parse_config
from tests.helpers import BridgeHarness, HttpUpstream, http_request, make_config, respond

POOL_PREFIX = "/pool-go/v1"
STALE_HEADERS = {
    "Authorization": "Bearer STALE-CLIENT-KEY",
    "X-Api-Key": "STALE-X-API",
    "Anthropic-Api-Key": "STALE-ANTHROPIC",
    "Api-Key": "STALE-API",
    "X-Auth-Token": "STALE-AUTH-TOKEN",
    "X-Access-Token": "STALE-ACCESS",
    "Cookie": "session=stale",
}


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
    for header in ("x-api-key", "anthropic-api-key", "api-key", "x-auth-token", "x-access-token", "cookie"):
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
    pool = OpenCodePoolAdapter((POOL_PREFIX,), "opencode-ai")
    base = OpenCodeAdapter(("/v1", "/go/v1"), "opencode-ai")
    cases = [p for p in EXACT_PATHS if p.startswith("/go/v1")]
    cases += [p for p, _ in PREFIX_PATHS if p.startswith("/go/v1/")]
    assert cases, "нет путей /go/v1 для проверки"
    for path in cases:
        pool_path = "/pool-go" + path[len("/go") :]
        assert pool.normalize(pool_path) == base.normalize(path), (pool_path, path)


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
    """Retry/replay внутри одного запроса не перечитывают файл: один read_secret на HTTP-запрос."""
    from model_georouter import bridge_server

    upstream = make_upstream(resources)
    bridge = make_bridge(resources, pool_config(upstream.port, pool_key))
    calls = {"n": 0}
    real_read = bridge_server.read_secret

    def counting_read(path: str):
        calls["n"] += 1
        return real_read(path)

    monkeypatch.setattr(bridge_server, "read_secret", counting_read)
    response = http_request(bridge.port, "POST", f"{POOL_PREFIX}/chat/completions", b"{}", dict(STALE_HEADERS))
    assert response.status == 200
    assert calls["n"] == 1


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


# ─────────────────────────── R8: конкурентность при ротации ───────────────────────────


def test_pool_route_concurrent_rotation(resources: list, tmp_path: Path, pool_key: Path) -> None:
    """Параллельные запросы при ротации: только 200 с валидным ключом или 503; без 502 и обрывов."""
    upstream = make_upstream(resources)
    bridge = make_bridge(resources, pool_config(upstream.port, pool_key))
    statuses: list[int] = []
    lock = threading.Lock()

    def one() -> None:
        response = http_request(bridge.port, "POST", f"{POOL_PREFIX}/chat/completions", b"{}", dict(STALE_HEADERS))
        with lock:
            statuses.append(response.status)

    stop_rotating = threading.Event()

    def rotator() -> None:
        i = 0
        while not stop_rotating.is_set():
            replacement = tmp_path / f"pool.key.{i}"
            write_key(replacement, "POOL-KEY-B" if i % 2 else "POOL-KEY-A")
            os.replace(replacement, pool_key)
            i += 1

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
    assert set(statuses) <= {200, 503}, sorted(set(statuses))
    assert 200 in statuses
    for request in upstream.requests:
        assert request.headers.get("authorization") in ("Bearer POOL-KEY-A", "Bearer POOL-KEY-B")
