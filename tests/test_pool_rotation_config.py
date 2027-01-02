"""Проверки opt-in конфигурации аренды и горячего отключения."""

import json
from pathlib import Path

import pytest

from model_georouter.config import ConfigError, ConfigManager, parse_config
from tests.test_pool_go_route import pool_config


def lease_config(socket_path: str | Path, key_file: str | Path = "/missing.key", *, port: int = 1, switches: int = 1):
    raw = pool_config(port, key_file)
    raw["adapters"]["opencode-pool"].update(
        pool_socket=str(socket_path), pool_vendor_id="opencode-go", pool_max_switches=switches
    )
    return raw


def _adapter(raw):
    return parse_config(raw).adapters["opencode-pool"]


def test_lease_defaults() -> None:
    cfg = _adapter(pool_config(1, "/missing.key"))
    assert (cfg.pool_socket, cfg.pool_vendor_id, cfg.pool_max_switches) == ("", "", 0)


@pytest.mark.parametrize("switches", [0, 1])
def test_lease_socket_need_not_exist_on_load(tmp_path: Path, switches: int) -> None:
    path = tmp_path / "absent.sock"
    cfg = _adapter(lease_config(path, switches=switches))
    assert (cfg.pool_socket, cfg.pool_vendor_id, cfg.pool_max_switches) == (str(path), "opencode-go", switches)


@pytest.mark.parametrize("value", [False, True, 0.0, 1.0, -1, 2, "1", None])
def test_invalid_switch_limit(value) -> None:
    raw = lease_config("/lease.sock")
    raw["adapters"]["opencode-pool"]["pool_max_switches"] = value
    with pytest.raises(ConfigError, match="pool_max_switches"):
        _adapter(raw)


@pytest.mark.parametrize(("field", "value"), [("pool_socket", ""), ("pool_vendor_id", ""), ("pool_max_switches", 0)])
def test_explicit_lease_fields_rejected_on_other_adapters(field, value) -> None:
    raw = pool_config(1, "/missing.key")
    raw["adapters"]["opencode"] = {field: value}
    with pytest.raises(ConfigError, match="only for adapter 'opencode-pool'"):
        _adapter(raw)


@pytest.mark.parametrize("field", ["pool_socket", "pool_vendor_id", "key_file"])
def test_fields_required_in_lease_mode(field: str) -> None:
    raw = lease_config("/lease.sock")
    del raw["adapters"]["opencode-pool"][field]
    with pytest.raises(ConfigError, match=field):
        _adapter(raw)


def test_pilot_vendor_allowlist() -> None:
    raw = lease_config("/lease.sock", switches=0)
    raw["adapters"]["opencode-pool"]["pool_vendor_id"] = "another-vendor"
    with pytest.raises(ConfigError, match="pool_vendor_id"):
        _adapter(raw)


@pytest.mark.parametrize(
    "path",
    [
        "relative.sock",
        "/",
        "//",
        "/dev/lease.sock",
        "/DEV/lease.sock",
        "/Dev/lease.sock",
        "//dev/lease.sock",
        "/tmp/a/../lease.sock",
        "/tmp/a\x00.sock",
        "~name\x00/lease.sock",
        "/tmp/GoogleDrive-ABC/lease.sock",
        "/tmp/iCloud/lease.sock",
        "/tmp/MobileDocuments/lease.sock",
        "/tmp/Dropbox/lease.sock",
        "/tmp/OneDrive/lease.sock",
        "/tmp/YandexDisk/lease.sock",
        "/tmp/CloudStorage/lease.sock",
        "/tmp/CloudDocs/lease.sock",
    ],
)
def test_invalid_socket_paths(path: str) -> None:
    with pytest.raises(ConfigError, match="pool_socket"):
        _adapter(lease_config(path, switches=0))


def test_socket_tilde_expansion(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    assert _adapter(lease_config("~/lease.sock")).pool_socket == str(tmp_path / "lease.sock")
    with pytest.raises(ConfigError, match="expansion failed"):
        _adapter(lease_config("~unavailable-model-georouter-test-user/lease.sock"))


def test_socket_kill_switch_hot_reload(tmp_path: Path) -> None:
    path, socket_path = tmp_path / "config.json", tmp_path / "lease.sock"
    raw = lease_config(socket_path)
    path.write_text(json.dumps(raw), encoding="utf-8")
    manager = ConfigManager(path, poll_interval=0)
    assert manager.get().adapters["opencode-pool"].pool_max_switches == 1
    raw["adapters"]["opencode-pool"]["pool_max_switches"] = 0
    path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    cfg = manager.get().adapters["opencode-pool"]
    assert cfg.pool_max_switches == 0
    assert cfg.pool_socket == str(socket_path)
