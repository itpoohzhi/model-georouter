from __future__ import annotations

import dataclasses
import json
import logging
import os

import pytest

from model_georouter.config import AdapterConfig, ConfigManager, load_config_file, parse_config
from model_georouter.errors import ConfigError

MINIMAL = {"server": {"listen": "127.0.0.1", "port": 10830}, "pools": {}, "rules": []}

SESSION_SENTINEL = "SyntheticSessionSentinel"
SESSION_KEY_FILE = "/synthetic/session-matrix.key"
SESSION_ADAPTER = {"prefixes": ["/pool-go/v1"], "upstream": "opencode-ai"}
SESSION_VALID_CASES = [
    pytest.param({}, False, "", id="both-absent"),
    pytest.param({"session_header_enabled": False}, False, "", id="value-absent"),
    pytest.param({"session_header_value": ""}, False, "", id="flag-absent-empty"),
    pytest.param({"session_header_value": SESSION_SENTINEL}, False, SESSION_SENTINEL, id="flag-absent-value"),
    pytest.param({"session_header_enabled": False, "session_header_value": ""}, False, "", id="disabled-empty"),
    *[
        pytest.param(
            {"session_header_enabled": enabled, "session_header_value": value},
            enabled,
            value,
            id=f"{enabled}-{label}",
        )
        for enabled in (False, True)
        for label, value in (("stored", SESSION_SENTINEL), ("one", "A"), ("64", "A" * 64), ("symbols", "a._:-"))
    ],
    pytest.param(
        {"session_header_enabeld": True, "session_header_value": SESSION_SENTINEL},
        False,
        SESSION_SENTINEL,
        id="flag-typo",
    ),
]
SESSION_INVALID_CASES = [
    *[
        pytest.param(
            {"session_header_enabled": value, "session_header_value": SESSION_SENTINEL},
            "session_header_enabled",
            SESSION_SENTINEL,
            id=f"flag-type-{label}",
        )
        for label, value in (("integer", 1), ("string", "true"), ("null", None), ("list", [SESSION_SENTINEL]))
    ],
    *[
        pytest.param(
            {"session_header_value": value},
            "session_header_value",
            sentinel,
            id=f"value-type-{label}",
        )
        for label, value, sentinel in (
            ("number", 987654321, "987654321"),
            ("null", None, "null"),
            ("list", [SESSION_SENTINEL], SESSION_SENTINEL),
        )
    ],
    *[
        pytest.param(
            {"session_header_enabled": enabled, "session_header_value": value},
            "session_header_value",
            value,
            id=f"{enabled}-invalid-{label}",
        )
        for enabled in (False, True)
        for label, value in (
            ("newline", SESSION_SENTINEL + "\n"),
            ("crlf", SESSION_SENTINEL + "\r\n"),
            ("leading-space", " " + SESSION_SENTINEL),
            ("trailing-space", SESSION_SENTINEL + " "),
            ("unicode-space", SESSION_SENTINEL + "\u00a0"),
            ("65", "S" * 65),
            ("dot", "."),
            ("hyphen", "-"),
        )
    ],
    pytest.param({"session_header_enabled": True}, "session_header_value", SESSION_SENTINEL, id="missing-value"),
    pytest.param(
        {"session_header_enabled": True, "session_header_value": ""},
        "session_header_value",
        SESSION_SENTINEL,
        id="empty-value",
    ),
    pytest.param(
        {"session_header_enabled": True, "session_header_vaule": SESSION_SENTINEL},
        "session_header_value",
        SESSION_SENTINEL,
        id="value-typo",
    ),
]
SESSION_FOREIGN_CASES = [
    pytest.param(fields, id=label)
    for label, fields in (
        ("flag-default", {"session_header_enabled": False}),
        ("value-default", {"session_header_value": ""}),
        ("both-default", {"session_header_enabled": False, "session_header_value": ""}),
        ("flag-enabled", {"session_header_enabled": True}),
        ("value-set", {"session_header_value": SESSION_SENTINEL}),
        ("both-set", {"session_header_enabled": True, "session_header_value": SESSION_SENTINEL}),
    )
]


@pytest.mark.parametrize("fields, enabled, value", SESSION_VALID_CASES)
def test_session_header_config_valid(fields, enabled, value):
    adapter = parse_config(
        minimal(adapters={"opencode-pool": {**SESSION_ADAPTER, "key_file": SESSION_KEY_FILE, **fields}})
    ).adapters["opencode-pool"]
    assert isinstance(adapter, AdapterConfig)
    assert adapter.session_header_enabled is enabled
    assert adapter.session_header_value == value


@pytest.mark.parametrize("fields, fragment, sentinel", SESSION_INVALID_CASES)
def test_session_header_config_invalid(fields, fragment, sentinel):
    with pytest.raises(ConfigError, match=fragment) as exc_info:
        parse_config(minimal(adapters={"opencode-pool": {**SESSION_ADAPTER, "key_file": SESSION_KEY_FILE, **fields}}))
    assert sentinel not in str(exc_info.value).partition(": ")[2]
    if SESSION_SENTINEL in str(fields):
        assert SESSION_SENTINEL not in str(exc_info.value)


@pytest.mark.parametrize("fields", SESSION_FOREIGN_CASES)
def test_session_header_config_foreign_adapter(fields):
    with pytest.raises(ConfigError, match="session_header") as exc_info:
        parse_config(minimal(adapters={"opencode": fields}))
    assert SESSION_SENTINEL not in str(exc_info.value)


@pytest.mark.parametrize("key_fields", [{}, {"key_file": ""}], ids=["absent", "empty"])
def test_session_header_config_requires_key_file(key_fields):
    fields = {"session_header_enabled": True, "session_header_value": SESSION_SENTINEL, **key_fields}
    with pytest.raises(ConfigError, match="key_file") as exc_info:
        parse_config(minimal(adapters={"opencode-pool": {**SESSION_ADAPTER, **fields}}))
    assert SESSION_SENTINEL not in str(exc_info.value)


def minimal(**overrides) -> dict:
    data = json.loads(json.dumps(MINIMAL))
    data.update(overrides)
    return data


def test_minimal_config_gets_spec_defaults():
    cfg = parse_config(MINIMAL)
    server = cfg.server
    assert (server.connect_timeout, server.total_egress_deadline) == (12.0, 20.0)
    assert (server.headers_timeout, server.inactivity_timeout, server.body_timeout) == (120.0, 300.0, 30.0)
    assert server.pre_send_retries == 1
    assert server.body_buffer_max_bytes == 16777216
    assert (server.direct_slots, server.proxy_slots) == (16, 16)
    assert server.proxy_fail_penalty_seconds == 30
    assert (server.retry_sleep_seconds, server.retry_backoff_factor, server.retry_max_sleep_seconds) == (0.5, 2.0, 3.0)
    assert server.geo_cache_ttl_seconds == 86400
    assert "RegionError" in server.geo_error_signatures
    assert cfg.default_pool == "direct"
    assert cfg.pools["direct"].type == "direct"  # direct добавляется автоматически
    assert cfg.geo_fallback_pool == ""  # route-de не объявлен — replay отключён


def test_default_adapters_and_upstreams():
    cfg = parse_config(MINIMAL)
    assert cfg.adapters["opencode"].prefixes == ("/v1", "/go/v1")
    assert cfg.adapters["cordis"].prefixes == ("/zen/v1", "/zen/go/v1")
    assert cfg.adapters["generic"].prefixes == ("/messages", "/chat/completions")
    assert cfg.adapters["opencode"].upstream in cfg.upstreams


# Новые адаптеры из конфига (SG-пул вендоров): имя свободное, upstream и prefixes обязательны.
SG_CONFIG = {
    "upstreams": {"vendor-ai": {"host": "api.vendor.example", "base_path": "/v1"}},
    "pools": {"route-sg": {"type": "http_connect", "proxies": ["http://u:p@127.0.0.1:3128"]}},
    "adapters": {"sg-vendor": {"prefixes": ["/sg-vendor"], "upstream": "vendor-ai", "pool": "route-sg"}},
}


def test_custom_adapter_from_config_is_accepted():
    cfg = parse_config(minimal(**SG_CONFIG))
    adapter = cfg.adapters["sg-vendor"]
    assert adapter == AdapterConfig(("/sg-vendor",), "vendor-ai", "route-sg")
    assert cfg.upstreams["vendor-ai"].base_path == "/v1"


def test_custom_adapter_pool_is_optional_and_builtin_defaults_survive():
    cfg = parse_config(
        minimal(
            upstreams={"vendor-ai": {"host": "api.vendor.example"}},
            adapters={"sg-vendor": {"prefixes": ["/sg-vendor"], "upstream": "vendor-ai"}},
        )
    )
    assert cfg.adapters["sg-vendor"].pool == ""
    assert cfg.adapters["cloudcode"].pool == "route-de"  # встроенные адаптеры не задеты
    assert cfg.adapters["opencode"].prefixes == ("/v1", "/go/v1")


@pytest.mark.parametrize(
    "adapter, fragment",
    [
        ({"prefixes": ["/sg-vendor"]}, "new adapter requires 'upstream'"),
        ({"upstream": "self-ai"}, "new adapter requires 'prefixes'"),
        ({"upstream": "self-ai", "prefixes": []}, "prefixes"),
        ({"upstream": "self-ai", "prefixes": ["sg-vendor"]}, "prefix"),
        ({"upstream": "self-ai", "prefixes": ["/sg-vendor/"]}, "prefix"),
        ({"upstream": "self-ai", "prefixes": ["/sg-vendor"], "pool": "ghost"}, "unknown pool"),
    ],
)
def test_custom_adapter_requires_valid_fields(adapter, fragment):
    data = minimal(
        upstreams={"self-ai": {"host": "api.example.com"}},
        pools={"route-sg": {"type": "http_connect", "proxies": ["http://127.0.0.1:3128"]}},
        adapters={"sg-vendor": adapter},
    )
    with pytest.raises(ConfigError) as info:
        parse_config(data)
    assert fragment in str(info.value)


def test_explicit_values_override_defaults():
    data = minimal()
    data["server"].update(direct_slots=2, proxy_slots=3, connect_timeout=1.5, geo_error_signatures=["blocked-x"])
    data["pools"] = {"route-de": {"type": "http_connect", "proxies": ["http://u:p@127.0.0.1:3128"]}}
    cfg = parse_config(data)
    assert (cfg.server.direct_slots, cfg.server.proxy_slots, cfg.server.connect_timeout) == (2, 3, 1.5)
    assert cfg.server.geo_error_signatures == ("blocked-x",)
    assert cfg.geo_fallback_pool == "route-de"  # дефолт схемы, раз пул объявлен
    assert cfg.pools["route-de"].strategy == "first_available"
    assert cfg.pools["route-de"].remote_dns is True


@pytest.mark.parametrize(
    "mutate, fragment",
    [
        (lambda d: d.pop("server"), "server"),
        (lambda d: d.pop("pools"), "pools"),
        (lambda d: d.pop("rules"), "rules"),
        (lambda d: d["server"].update(listen="0.0.0.0"), "listen"),
        (lambda d: d["server"].pop("port"), "port"),
        (lambda d: d["server"].update(port="10830"), "port"),
        (lambda d: d["server"].update(port=True), "port"),
        (lambda d: d["server"].update(port=70000), "port"),
        (lambda d: d["server"].update(connect_timeout=0), "connect_timeout"),
        (lambda d: d["server"].update(headers_timeout="x"), "headers_timeout"),
        (lambda d: d["server"].update(direct_slots=0), "direct_slots"),
        (lambda d: d["server"].update(pre_send_retries=-1), "pre_send_retries"),
        (lambda d: d["server"].update(pre_send_retries=51), "pre_send_retries"),
        (lambda d: d["server"].update(retry_sleep_seconds=10**400), "retry_sleep_seconds"),
        (lambda d: d["server"].update(connect_timeout=10**400), "connect_timeout"),
        (lambda d: d["server"].update(retry_sleep_seconds=-0.1), "retry_sleep_seconds"),
        (lambda d: d["server"].update(retry_backoff_factor=0), "retry_backoff_factor"),
        (lambda d: d["server"].update(retry_max_sleep_seconds="3"), "retry_max_sleep_seconds"),
        (lambda d: d["server"].update(retry_sleep_seconds=float("inf")), "retry_sleep_seconds"),
        (lambda d: d["server"].update(retry_sleep_seconds=float("nan")), "retry_sleep_seconds"),
        (lambda d: d["server"].update(retry_sleep_seconds=30.5), "retry_sleep_seconds"),
        (lambda d: d["server"].update(retry_backoff_factor=float("inf")), "retry_backoff_factor"),
        (lambda d: d["server"].update(retry_backoff_factor=float("nan")), "retry_backoff_factor"),
        (lambda d: d["server"].update(retry_backoff_factor=-1.5), "retry_backoff_factor"),
        (lambda d: d["server"].update(retry_backoff_factor=10.5), "retry_backoff_factor"),
        (lambda d: d["server"].update(retry_max_sleep_seconds=float("-inf")), "retry_max_sleep_seconds"),
        (lambda d: d["server"].update(retry_max_sleep_seconds=float("nan")), "retry_max_sleep_seconds"),
        (lambda d: d["server"].update(retry_max_sleep_seconds=-1), "retry_max_sleep_seconds"),
        (lambda d: d["server"].update(retry_max_sleep_seconds=61), "retry_max_sleep_seconds"),
        (lambda d: d["server"].update(connect_timeout=float("inf")), "connect_timeout"),
        (lambda d: d["server"].update(connect_timeout=float("nan")), "connect_timeout"),
        (lambda d: d["server"].update(geo_error_signatures="RegionError"), "geo_error_signatures"),
        (lambda d: d["server"].update(geo_error_signatures=[""]), "geo_error_signatures"),
        (lambda d: d.update(pools={"p": {"type": "vpn"}}), "type"),
        (lambda d: d.update(pools={"p": {}}), "type"),
        (lambda d: d.update(pools={"p": {"type": "direct", "strategy": "round_robin"}}), "strategy"),
        (lambda d: d.update(pools={"p": {"type": "http_connect"}}), "proxies"),
        (lambda d: d.update(pools={"p": {"type": "socks5", "proxies": ["http://h:1"]}}), "scheme"),
        (lambda d: d.update(pools={"p": {"type": "http_connect", "proxies": ["socks5://h:1"]}}), "scheme"),
        (lambda d: d.update(pools={"p": {"type": "http_connect", "proxies": ["ftp://h:1"]}}), "proxy URL"),
        (lambda d: d.update(rules=[{"pool": "nope", "match_prefix": ["a"]}]), "unknown pool"),
        (lambda d: d.update(rules=[{"match_prefix": ["a"]}]), "pool"),
        (lambda d: d.update(rules=[{"pool": "direct"}]), "match_prefix"),
        (lambda d: d.update(rules=[{"pool": "direct", "match_regex": "("}]), "regular expression"),
        (lambda d: d.update(default_pool="ghost"), "default_pool"),
        (lambda d: d.update(geo_fallback_pool="ghost"), "geo_fallback_pool"),
        (lambda d: d.update(adapters={"opencode": {"upstream": "ghost"}}), "upstream"),
        (lambda d: d.update(adapters={"mystery": {}}), "new adapter requires"),
        (lambda d: d.update(adapters={"mystery": {"prefixes": ["/m"]}}), "new adapter requires"),
        (lambda d: d.update(adapters={"mystery": {"upstream": "ghost", "prefixes": ["/m"]}}), "unknown upstream"),
        (lambda d: d.update(adapters={"opencode": {"prefixes": ["v1"]}}), "prefix"),
        (lambda d: d.update(adapters={"cloudcode": {"pool": "ghost"}}), "pool"),
        (lambda d: d.update(upstreams={"x": {"port": 1}}), "host"),
    ],
)
def test_invalid_configs_are_rejected(mutate, fragment):
    data = minimal()
    mutate(data)
    with pytest.raises(ConfigError) as info:
        parse_config(data)
    assert fragment in str(info.value)


@pytest.mark.parametrize(
    "key, value",
    [
        ("retry_sleep_seconds", 0),
        ("retry_sleep_seconds", 30),
        ("retry_backoff_factor", 10),
        ("retry_max_sleep_seconds", 0),
        ("retry_max_sleep_seconds", 60.0),
    ],
)
def test_retry_settings_accept_boundaries(key, value):  # F-007: границы включительно
    data = minimal()
    data["server"][key] = value
    assert getattr(parse_config(data).server, key) == value


def test_pre_send_retries_accepts_ceiling():  # F-002 (cycle 2): потолок включительно
    data = minimal()
    data["server"]["pre_send_retries"] = 50
    assert parse_config(data).server.pre_send_retries == 50


@pytest.mark.parametrize("prefixes", [["a-", "b/"], "a-"])
def test_rule_prefixes_alias_maps_to_match_prefix(prefixes):  # F-001 (cycle 2)
    rule = parse_config(minimal(rules=[{"pool": "direct", "prefixes": prefixes}])).rules[0]
    assert rule.match_prefix == (tuple(prefixes) if isinstance(prefixes, list) else (prefixes,))


def test_canonical_match_prefix_wins_over_prefixes_alias():  # F-001 (cycle 2)
    rule = parse_config(minimal(rules=[{"pool": "direct", "match_prefix": ["x-"], "prefixes": ["y-"]}])).rules[0]
    assert rule.match_prefix == ("x-",)


def test_non_object_config_rejected():
    with pytest.raises(ConfigError):
        parse_config([])


def test_snapshot_is_immutable():
    cfg = parse_config(MINIMAL)
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.server.port = 1  # type: ignore[misc]
    with pytest.raises(TypeError):
        cfg.pools["x"] = None  # type: ignore[index]


def test_load_config_file_invalid_json(tmp_path):
    path = tmp_path / "config.json"
    path.write_text("{not json")
    with pytest.raises(ConfigError, match="invalid JSON"):
        load_config_file(path)


# ───────────────────────────── hot-reload ─────────────────────────────


def write_config(path, data, bump):
    path.write_text(json.dumps(data))
    stamp = 1_700_000_000 + bump
    os.utime(path, (stamp, stamp))


def test_hot_reload_swaps_snapshot_atomically(tmp_path):
    path = tmp_path / "config.json"
    data = minimal()
    write_config(path, data, 1)
    manager = ConfigManager(path, poll_interval=0)
    held = manager.get()  # активный запрос держит «свой» снимок
    assert held.server.direct_slots == 16
    assert manager.reload_if_changed() is False  # файл не менялся

    data["server"]["direct_slots"] = 4
    write_config(path, data, 2)
    fresh = manager.get()
    assert fresh is not held
    assert fresh.server.direct_slots == 4
    assert held.server.direct_slots == 16  # прежний снимок не мутирован
    assert manager.get() is fresh  # без изменений снимок тот же


def test_invalid_reload_keeps_previous_snapshot_and_logs(tmp_path, caplog):
    path = tmp_path / "config.json"
    write_config(path, minimal(), 1)
    manager = ConfigManager(path, poll_interval=0)
    good = manager.get()

    with caplog.at_level(logging.ERROR, logger="model_georouter.config"):
        path.write_text("{broken")
        os.utime(path, (1_700_000_100, 1_700_000_100))
        assert manager.get() is good
        assert "keeping previous snapshot" in caplog.text
    assert manager.last_error is not None

    bad = minimal()
    bad["server"]["port"] = "nope"
    write_config(path, bad, 3)
    assert manager.get() is good  # валидный по JSON, но невалидный по схеме

    ok = minimal()
    ok["server"]["proxy_slots"] = 7
    write_config(path, ok, 4)
    recovered = manager.get()
    assert recovered is not good and recovered.server.proxy_slots == 7
    assert manager.last_error is None


def test_invalid_file_is_not_re_logged_until_it_changes(tmp_path, caplog):
    path = tmp_path / "config.json"
    write_config(path, minimal(), 1)
    manager = ConfigManager(path, poll_interval=0)
    path.write_text("{broken")
    os.utime(path, (1_700_000_100, 1_700_000_100))
    with caplog.at_level(logging.ERROR, logger="model_georouter.config"):
        manager.get()
        manager.get()
        manager.get()
    assert caplog.text.count("config reload rejected") == 1


def test_missing_file_after_start_keeps_snapshot(tmp_path):
    path = tmp_path / "config.json"
    write_config(path, minimal(), 1)
    manager = ConfigManager(path, poll_interval=0)
    snapshot = manager.get()
    path.unlink()
    assert manager.get() is snapshot
    assert "unavailable" in manager.last_error


def test_poll_interval_throttles_stat_checks(tmp_path):
    path = tmp_path / "config.json"
    data = minimal()
    write_config(path, data, 1)
    now = [0.0]
    manager = ConfigManager(path, poll_interval=10.0, clock=lambda: now[0])
    first = manager.get()
    data["server"]["direct_slots"] = 3
    write_config(path, data, 2)
    now[0] = 5.0
    assert manager.get() is first
    now[0] = 11.0
    assert manager.get().server.direct_slots == 3


def test_invalid_initial_file_raises(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"server": {}}))
    with pytest.raises(ConfigError):
        ConfigManager(path)
