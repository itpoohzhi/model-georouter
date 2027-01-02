"""Слой 5: валидация JSON-конфигурации (по config-schema.json) и атомарный hot-reload."""

# Цикл с proxy_pool замыкается только импортом типов под TYPE_CHECKING, не в рантайме.
# pyright: reportImportCycles=false

from __future__ import annotations

import json
import math
import re
import threading
import time
from _thread import LockType
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import cast

from .egress_policy_helpers import DEFAULT_MAX_ATTEMPTS_PER_OP, DEFAULT_SETUP_CAP_S
from .errors import ConfigError
from .logging_utils import get_logger
from .proxy_pool import parse_proxy_url
from .retry_budget import MAX_RETRY_RATIO, MAX_TOTAL_ATTEMPTS, RetryBudgetSpec, TokenBucketRetryBudget

__all__ = [
    "FORBIDDEN_ROUTE_DE_PORTS",
    "AdapterConfig",
    "BridgeConfig",
    "ConfigError",
    "ConfigManager",
    "FailoverConfig",
    "PoolConfig",
    "RuleConfig",
    "ServerConfig",
    "UpstreamConfig",
    "default_config_path",
    "default_log_dir",
    "load_config_file",
    "parse_config",
    "validate_session_header_fields",
]

LOGGER = get_logger("model_georouter.config")

LOOPBACK = "127.0.0.1"
FORBIDDEN_ROUTE_DE_PORTS: frozenset[int] = frozenset({10810, 10820})
POOL_TYPES = ("direct", "http_connect", "socks5")
STRATEGIES = ("first_available", "random")
PROXY_SCHEMES = {"http_connect": {"http"}, "socks5": {"socks5", "socks5h"}}
DEFAULT_GEO_SIGNATURES = (
    "RegionError",
    "not available in your region",
    "not available in your country",
    "country not supported",
    "location not supported",
    "geoblocked",
)
CONFIG_HOME = "~/.config/model-georouter"
LEGACY_CONFIG_HOME = "~/.config/universal-ai-bridge"
# Допустимое значение `x-opencode-session`; применяется только через `fullmatch`.
_SESSION_HEADER_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,63}")


def _resolve_default(relative: str) -> str:
    """`model-georouter` главнее; legacy `universal-ai-bridge` — только если нового пути нет, а старый уже существует."""
    current, legacy = f"{CONFIG_HOME}/{relative}", f"{LEGACY_CONFIG_HOME}/{relative}"
    if not Path(current).expanduser().exists() and Path(legacy).expanduser().exists():
        return legacy
    return current


def default_config_path() -> Path:
    """Путь `config.json` по умолчанию (с `~`): `model-georouter` → legacy `universal-ai-bridge`."""
    return Path(_resolve_default("config.json"))


def default_log_dir() -> str:
    """Каталог логов по умолчанию (с `~`): `model-georouter/logs` → legacy `universal-ai-bridge/logs`."""
    return _resolve_default("logs")


@dataclass(frozen=True)
class ServerConfig:
    listen: str
    port: int
    direct_slots: int = 16
    proxy_slots: int = 16
    max_connections: int = 256
    ingress_wait_timeout: float = 5.0  # deprecated/ignored: лимит соединений отказывает сразу; ключ только валидируется
    connect_timeout: float = 12.0
    total_egress_deadline: float = 20.0
    headers_timeout: float = 120.0
    inactivity_timeout: float = 300.0
    body_timeout: float = 30.0
    body_buffer_max_bytes: int = 16777216
    pre_send_retries: int = 1
    single_pool_max_retries: int = RetryBudgetSpec().single_pool_max_retries
    geo_cache_ttl_seconds: int = 86400
    proxy_fail_penalty_seconds: int = 30
    penalize_header_timeout_without_alternative: bool = True
    retry_sleep_seconds: float = 0.5
    retry_backoff_factor: float = 2.0
    retry_max_sleep_seconds: float = 3.0
    log_dir: str = field(default_factory=default_log_dir)
    geo_error_signatures: tuple[str, ...] = DEFAULT_GEO_SIGNATURES
    geo_cache_file: str = ""
    max_inflight_per_backend: object = None
    max_inflight_long_header: object = None
    f08_policy: object = None
    f08_v2_risk_ack: object = None
    client_timeout_s: object = None
    hedged_connect_enabled: bool = False
    admission_wait_s: float = 0.0
    setup_timeout_cap_s: float = DEFAULT_SETUP_CAP_S
    max_attempts_per_op: int = DEFAULT_MAX_ATTEMPTS_PER_OP
    breaker_failure_threshold: int = 3
    breaker_cooldown_ticks: int = 10
    geo_fallback_on_any_403: bool = False


@dataclass(frozen=True)
class UpstreamConfig:
    host: str
    port: int = 443
    use_tls: bool = True
    base_path: str = ""


@dataclass(frozen=True)
class AdapterConfig:
    prefixes: tuple[str, ...]
    upstream: str
    pool: str = ""
    key_file: str = ""
    session_header_enabled: bool = False
    session_header_value: str = field(default="", repr=False)
    pool_socket: str = ""
    pool_vendor_id: str = ""
    pool_max_switches: int = 0


@dataclass(frozen=True)
class PoolConfig:
    name: str
    type: str
    strategy: str = "first_available"
    remote_dns: bool = True
    proxies: tuple[str, ...] = ()
    egress_id: object = None


@dataclass(frozen=True)
class RuleConfig:
    pool: str
    match_prefix: tuple[str, ...] = ()
    match_regex: str | None = None
    description: str = ""


@dataclass(frozen=True)
class FailoverConfig:
    """Failover-бюджет: `capacity = rps_peak * sla_p99_seconds`; без sizing — disabled (fail-closed)."""

    max_total_attempts: int = MAX_TOTAL_ATTEMPTS
    retry_ratio: float = MAX_RETRY_RATIO
    rps_peak: float | None = None
    sla_p99_seconds: float | None = None

    @property
    def capacity(self) -> float:
        """Ёмкость token-bucket за окно SLA; `0.0` без полного sizing."""
        return 0.0 if self.rps_peak is None or self.sla_p99_seconds is None else self.rps_peak * self.sla_p99_seconds

    @property
    def enabled(self) -> bool:
        """Failover активен только при полном sizing и положительной ёмкости."""
        return self.capacity > 0.0


@dataclass(frozen=True, eq=False)
class BridgeConfig:
    """Неизменяемый снимок конфигурации; активный запрос держит ссылку на «свой» снимок."""

    server: ServerConfig
    upstreams: Mapping[str, UpstreamConfig]
    adapters: Mapping[str, AdapterConfig]
    pools: Mapping[str, PoolConfig]
    rules: tuple[RuleConfig, ...]
    default_pool: str = "direct"
    geo_fallback_pool: str = ""
    failover: FailoverConfig = field(default_factory=FailoverConfig)


DEFAULT_UPSTREAMS = {
    "opencode-ai": UpstreamConfig("opencode.ai", 443, True),
    "cordis-ai": UpstreamConfig("opencode.ai", 443, True),
    "openrouter-ai": UpstreamConfig("openrouter.ai", 443, True, "/api"),
    "cloudcode-pa": UpstreamConfig("daily-cloudcode-pa.googleapis.com", 443, True),
}
DEFAULT_ADAPTERS = {
    "opencode": AdapterConfig(("/v1", "/go/v1"), "opencode-ai"),
    "cordis": AdapterConfig(("/zen/v1", "/zen/go/v1"), "cordis-ai"),
    "generic": AdapterConfig(("/messages", "/chat/completions"), "openrouter-ai"),
    "cloudcode": AdapterConfig(("/cloudcode",), "cloudcode-pa", "route-de"),
}
_SERVER_DEFAULTS = ServerConfig(listen=LOOPBACK, port=10830)


# ───────────────────────────── валидаторы ─────────────────────────────


def _mapping(value: object, path: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise ConfigError(f"{path}: expected object, got {type(value).__name__}")
    return cast(Mapping[str, object], value)


def _integer(
    section: Mapping[str, object], key: str, default: int, path: str, minimum: int = 0, maximum: int | None = None
) -> int:
    value = section.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"{path}.{key}: expected integer, got {type(value).__name__}")
    if value < minimum or (maximum is not None and value > maximum):
        raise ConfigError(f"{path}.{key}: {value} is out of range")
    return value


def _finite_number(section: Mapping[str, object], key: str, default: float, path: str, maximum: float | None) -> float:
    value = section.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ConfigError(f"{path}.{key}: expected number, got {type(value).__name__}")
    if maximum is not None and value > maximum:
        raise ConfigError(f"{path}.{key}: must not exceed {maximum:g}")
    try:
        number = float(value)  # огромный int (10**400) не влезает во float
    except OverflowError:
        raise ConfigError(f"{path}.{key}: value is too large") from None
    if not math.isfinite(number):
        raise ConfigError(f"{path}.{key}: must be finite")
    return number


def _positive_number(
    section: Mapping[str, object], key: str, default: float, path: str, maximum: float | None = None
) -> float:
    if (value := _finite_number(section, key, default, path, maximum)) <= 0:
        raise ConfigError(f"{path}.{key}: must be positive")
    return value


def _non_negative_number(
    section: Mapping[str, object], key: str, default: float, path: str, maximum: float | None = None
) -> float:
    if (value := _finite_number(section, key, default, path, maximum)) < 0:
        raise ConfigError(f"{path}.{key}: must be non-negative")
    return value


def _string(section: Mapping[str, object], key: str, default: str, path: str) -> str:
    value = section.get(key, default)
    if not isinstance(value, str):
        raise ConfigError(f"{path}.{key}: expected string, got {type(value).__name__}")
    return value


def _boolean(section: Mapping[str, object], key: str, default: bool, path: str) -> bool:
    value = section.get(key, default)
    if not isinstance(value, bool):
        raise ConfigError(f"{path}.{key}: expected boolean, got {type(value).__name__}")
    return value


def _string_list(section: Mapping[str, object], key: str, default: tuple[str, ...], path: str) -> tuple[str, ...]:
    value = section.get(key, list(default))
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in cast(list[object], value)):
        raise ConfigError(f"{path}.{key}: expected list of non-empty strings")
    return tuple(cast(list[str], value))


def _pick(section: Mapping[str, object], *names: str) -> object:
    """Первое присутствующее значение по списку синонимов ключа."""
    return next((section[name] for name in names if name in section), None)


def _size(value: object) -> float | None:
    """Положительное конечное число sizing-параметра, иначе `None` (fail-closed)."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    number = float(value)
    return number if math.isfinite(number) and number > 0 else None


def _parse_failover(root: Mapping[str, object]) -> FailoverConfig:
    """Жёсткие потолки attempts/ratio → `ConfigError`; неполный sizing лишь выключает failover."""
    merged: dict[str, object] = dict(root)
    for key in ("server", "failover", "retry_budget"):
        if isinstance(section := root.get(key), Mapping):
            merged.update(cast(Mapping[str, object], section))
    attempts = _pick(merged, "max_total_attempts", "A_max")
    attempts = MAX_TOTAL_ATTEMPTS if attempts is None else attempts
    if isinstance(attempts, bool) or not isinstance(attempts, int) or not 1 <= attempts <= MAX_TOTAL_ATTEMPTS:
        raise ConfigError(
            f"failover.max_total_attempts: expected integer in [1, {MAX_TOTAL_ATTEMPTS}], got {attempts!r}"
        )
    raw_ratio = _pick(merged, "retry_ratio", "retry_budget_pct")
    raw_ratio = MAX_RETRY_RATIO if raw_ratio is None else raw_ratio
    if isinstance(raw_ratio, bool) or not isinstance(raw_ratio, int | float) or not math.isfinite(float(raw_ratio)):
        raise ConfigError(f"failover.retry_ratio: expected finite number, got {raw_ratio!r}")
    percent = "retry_budget_pct" in merged and "retry_ratio" not in merged
    ratio = float(raw_ratio) / 100.0 if percent else float(raw_ratio)
    if not 0.0 <= ratio <= MAX_RETRY_RATIO:
        raise ConfigError(f"failover.retry_ratio: must be within [0, {MAX_RETRY_RATIO}], got {raw_ratio!r}")
    rps, sla = (
        _size(_pick(merged, "rps_peak", "RPS_peak")),
        _size(_pick(merged, "sla_p99_seconds", "SLA_p99_s", "sla_p99_s")),
    )
    complete = rps is not None and sla is not None
    return FailoverConfig(attempts, ratio, rps if complete else None, sla if complete else None)


def _parse_server(section: Mapping[str, object]) -> ServerConfig:
    path, d = "server", _SERVER_DEFAULTS
    for required in ("listen", "port"):
        if required not in section:
            raise ConfigError(f"{path}: missing required key {required!r}")
    listen = _string(section, "listen", d.listen, path)
    if listen not in (LOOPBACK, "::1"):
        raise ConfigError(f"{path}.listen: must be {LOOPBACK!r} or '::1' (loopback only)")
    signatures = _string_list(section, "geo_error_signatures", d.geo_error_signatures, path)
    penalize = _boolean(
        section, "penalize_header_timeout_without_alternative", d.penalize_header_timeout_without_alternative, path
    )
    return ServerConfig(
        listen=listen,
        port=_integer(section, "port", d.port, path, 0, 65535),
        direct_slots=_integer(section, "direct_slots", d.direct_slots, path, 1),
        proxy_slots=_integer(section, "proxy_slots", d.proxy_slots, path, 1),
        max_connections=_integer(section, "max_connections", d.max_connections, path, 1),
        ingress_wait_timeout=_positive_number(section, "ingress_wait_timeout", d.ingress_wait_timeout, path),
        connect_timeout=_positive_number(section, "connect_timeout", d.connect_timeout, path),
        total_egress_deadline=_positive_number(section, "total_egress_deadline", d.total_egress_deadline, path),
        headers_timeout=_positive_number(section, "headers_timeout", d.headers_timeout, path),
        inactivity_timeout=_positive_number(section, "inactivity_timeout", d.inactivity_timeout, path),
        body_timeout=_positive_number(section, "body_timeout", d.body_timeout, path),
        body_buffer_max_bytes=_integer(section, "body_buffer_max_bytes", d.body_buffer_max_bytes, path, 1),
        pre_send_retries=_integer(section, "pre_send_retries", d.pre_send_retries, path, 0, 50),
        single_pool_max_retries=_integer(section, "single_pool_max_retries", d.single_pool_max_retries, path, 0, 0),
        geo_cache_ttl_seconds=_integer(section, "geo_cache_ttl_seconds", d.geo_cache_ttl_seconds, path, 1),
        proxy_fail_penalty_seconds=_integer(section, "proxy_fail_penalty_seconds", d.proxy_fail_penalty_seconds, path),
        penalize_header_timeout_without_alternative=penalize,
        retry_sleep_seconds=_non_negative_number(section, "retry_sleep_seconds", d.retry_sleep_seconds, path, 30.0),
        retry_backoff_factor=_positive_number(section, "retry_backoff_factor", d.retry_backoff_factor, path, 10.0),
        retry_max_sleep_seconds=_non_negative_number(
            section, "retry_max_sleep_seconds", d.retry_max_sleep_seconds, path, 60.0
        ),
        log_dir=_string(section, "log_dir", default_log_dir(), path),
        geo_error_signatures=signatures,
        geo_cache_file=_string(section, "geo_cache_file", d.geo_cache_file, path),
        max_inflight_per_backend=section.get("max_inflight_per_backend"),
        max_inflight_long_header=section.get("max_inflight_long_header"),
        f08_policy=section.get("f08_policy"),
        f08_v2_risk_ack=section.get("f08_v2_risk_ack"),
        client_timeout_s=section.get("client_timeout_s"),
        hedged_connect_enabled=_boolean(section, "hedged_connect_enabled", d.hedged_connect_enabled, path),
        admission_wait_s=_non_negative_number(section, "admission_wait_s", d.admission_wait_s, path),
        setup_timeout_cap_s=_positive_number(section, "setup_timeout_cap_s", d.setup_timeout_cap_s, path),
        max_attempts_per_op=_integer(section, "max_attempts_per_op", d.max_attempts_per_op, path, 1),
        breaker_failure_threshold=_integer(section, "breaker_failure_threshold", d.breaker_failure_threshold, path, 1),
        breaker_cooldown_ticks=_integer(section, "breaker_cooldown_ticks", d.breaker_cooldown_ticks, path, 1),
        geo_fallback_on_any_403=_boolean(section, "geo_fallback_on_any_403", d.geo_fallback_on_any_403, path),
    )


def _parse_upstreams(raw: object) -> dict[str, UpstreamConfig]:
    upstreams = dict(DEFAULT_UPSTREAMS)
    for name, value in _mapping(raw, "upstreams").items():
        path = f"upstreams.{name}"
        section = _mapping(value, path)
        host = section.get("host")
        if not isinstance(host, str) or not host:
            raise ConfigError(f"{path}: missing required key 'host'")
        base_path = _string(section, "base_path", "", path)
        if base_path and not base_path.startswith("/"):
            raise ConfigError(f"{path}.base_path: must start with '/'")
        upstreams[name] = UpstreamConfig(
            host,
            _integer(section, "port", 443, path, 1, 65535),
            _boolean(section, "use_tls", True, path),
            base_path.rstrip("/"),
        )
    return upstreams


def _expand_pool_key_file(key_file: str, path: str) -> str:
    """`~`-экспансия один раз при парсинге; нераскрываемый `~user`/HOME — ConfigError, не RuntimeError."""
    try:
        return str(Path(key_file).expanduser())
    except RuntimeError:
        raise ConfigError(f"{path}.key_file: '~' expansion failed (unknown user or HOME undefined)") from None


def _validate_pool_key_file(name: str, key_file: str, path: str) -> None:
    """Инварианты `key_file`: только `opencode-pool`, абсолютный путь после `~`-экспансии, не `/dev/*`."""
    if name == "opencode-pool":
        if not key_file:
            raise ConfigError(f"{path}.key_file: required for adapter 'opencode-pool'")
    elif key_file:
        raise ConfigError(f"{path}.key_file: allowed only for adapter 'opencode-pool'")
    if key_file:
        expanded = Path(_expand_pool_key_file(key_file, path))
        if not expanded.is_absolute() or expanded == Path(expanded.root):
            raise ConfigError(f"{path}.key_file: must be an absolute path after '~' expansion")
        if str(expanded).startswith("/dev/"):
            raise ConfigError(f"{path}.key_file: device paths are not allowed")


def validate_session_header_fields(
    name: str, enabled: object, value: object, key_file: str, path: str, *, present: bool = False
) -> tuple[bool, str]:
    """Единственные правила `session_header_*`; значение в текст ошибки не попадает.

    `present` — поля явно заданы в секции: вне `opencode-pool` это ошибка даже с дефолтными значениями.
    """
    if name != "opencode-pool" and (present or enabled or value):
        raise ConfigError(
            f"{path}.session_header_enabled/session_header_value: allowed only for adapter 'opencode-pool'"
        )
    if not isinstance(enabled, bool):
        raise ConfigError(f"{path}.session_header_enabled: expected boolean, got {type(enabled).__name__}")
    if not isinstance(value, str):
        raise ConfigError(f"{path}.session_header_value: expected string, got {type(value).__name__}")
    if value and not _SESSION_HEADER_RE.fullmatch(value):
        raise ConfigError(f"{path}.session_header_value: invalid format")
    if enabled and not value:
        raise ConfigError(f"{path}.session_header_value: required when session_header_enabled is true")
    if enabled and not key_file:
        raise ConfigError(f"{path}.key_file: required when session_header_enabled is true")
    return enabled, value


_POOL_LEASE_FIELDS = {"pool_socket", "pool_vendor_id", "pool_max_switches"}
_SYNC_DIR_MARKERS = (
    "googledrive",
    "icloud",
    "mobiledocuments",
    "dropbox",
    "onedrive",
    "yandexdisk",
    "cloudstorage",
    "clouddocs",
)


def _expand_pool_socket(value: str, path: str) -> str:
    if "\x00" in value:
        raise ConfigError(f"{path}.pool_socket: NUL is not allowed")
    try:
        expanded = Path(value).expanduser()
    except RuntimeError:
        raise ConfigError(f"{path}.pool_socket: '~' expansion failed") from None
    components = expanded.parts[1:]
    if not expanded.is_absolute() or not components or ".." in components:
        raise ConfigError(f"{path}.pool_socket: expected an absolute socket path without traversal")
    if components[0].lower() == "dev" or any(
        marker in part.lower() for part in components for marker in _SYNC_DIR_MARKERS
    ):
        raise ConfigError(f"{path}.pool_socket: device and synchronized paths are not allowed")
    return str(expanded)


def _parse_pool_lease(name: str, section: Mapping[str, object], path: str) -> tuple[str, str, int]:
    if name != "opencode-pool" and _POOL_LEASE_FIELDS.intersection(section):
        raise ConfigError(f"{path}: pool lease fields are allowed only for adapter 'opencode-pool'")
    switches = _integer(section, "pool_max_switches", 0, path, maximum=1)
    vendor = _string(section, "pool_vendor_id", "", path)
    sock = _string(section, "pool_socket", "", path)
    if vendor and vendor != "opencode-go":
        raise ConfigError(f"{path}.pool_vendor_id: expected 'opencode-go'")
    if switches and not (sock and vendor):
        raise ConfigError(f"{path}: pool_socket and pool_vendor_id are required for lease mode")
    return _expand_pool_socket(sock, path) if sock else "", vendor, switches


def _parse_adapters(
    raw: object, upstreams: Mapping[str, UpstreamConfig], pools: Mapping[str, PoolConfig] | None = None
) -> dict[str, AdapterConfig]:
    """Встроенные имена (`DEFAULT_ADAPTERS`) — как раньше; новое имя требует `upstream` и `prefixes`."""
    adapters = dict(DEFAULT_ADAPTERS)
    for name, value in _mapping(raw, "adapters").items():
        path = f"adapters.{name}"
        section = _mapping(value, path)
        default = DEFAULT_ADAPTERS.get(name)
        if default is None:
            for required in ("upstream", "prefixes"):
                if required not in section:
                    raise ConfigError(f"{path}: new adapter requires {required!r}")
            prefixes = _string_list(section, "prefixes", (), path)
            if not prefixes:
                raise ConfigError(f"{path}.prefixes: expected list of non-empty strings")
            default_pool, default_upstream = "", ""
        else:
            prefixes = _string_list(section, "prefixes", default.prefixes, path)
            default_pool, default_upstream = default.pool, default.upstream
        if any(not p.startswith("/") or (len(p) > 1 and p.endswith("/")) for p in prefixes):
            raise ConfigError(f"{path}.prefixes: each prefix must start with '/' and not end with '/'")
        pool = _string(section, "pool", default_pool, path)
        if "pool" in section and pool and pools is not None and pool not in pools:
            raise ConfigError(f"{path}.pool: unknown pool {pool!r}")
        key_file = _string(section, "key_file", "", path)
        if name == "opencode-pool":
            if prefixes != ("/pool-go/v1",):
                raise ConfigError(f"{path}.prefixes: adapter 'opencode-pool' requires exactly ['/pool-go/v1']")
            if _string(section, "upstream", default_upstream, path) != "opencode-ai":
                raise ConfigError(f"{path}.upstream: adapter 'opencode-pool' requires upstream 'opencode-ai'")
        _validate_pool_key_file(name, key_file, path)
        # `~` раскрывается один раз при парсинге: в рантайме путь уже абсолютный.
        key_file = _expand_pool_key_file(key_file, path) if key_file else ""
        session_enabled, session_value = validate_session_header_fields(
            name,
            section.get("session_header_enabled", False),
            section.get("session_header_value", ""),
            key_file,
            path,
            present="session_header_enabled" in section or "session_header_value" in section,
        )
        pool_socket, pool_vendor_id, pool_max_switches = _parse_pool_lease(name, section, path)
        adapters[name] = AdapterConfig(
            prefixes,
            _string(section, "upstream", default_upstream, path),
            pool=pool,
            key_file=key_file,
            session_header_enabled=session_enabled,
            session_header_value=session_value,
            pool_socket=pool_socket,
            pool_vendor_id=pool_vendor_id,
            pool_max_switches=pool_max_switches,
        )
    for name, adapter in adapters.items():
        if adapter.upstream not in upstreams:
            raise ConfigError(f"adapters.{name}.upstream: unknown upstream {adapter.upstream!r}")
    return adapters


def _validate_proxy(url: object, pool_type: str, path: str) -> str:
    if not isinstance(url, str) or not url:
        raise ConfigError(f"{path}: proxy URL must be a non-empty string")
    try:
        endpoint = parse_proxy_url(url)
    except ValueError as exc:
        raise ConfigError(f"{path}: invalid proxy URL ({exc})") from None
    if endpoint.scheme not in PROXY_SCHEMES[pool_type]:
        raise ConfigError(f"{path}: scheme {endpoint.scheme!r} does not match pool type {pool_type!r}")
    return url


def _parse_pools(raw: object) -> dict[str, PoolConfig]:
    pools: dict[str, PoolConfig] = {}
    for name, value in _mapping(raw, "pools").items():
        path = f"pools.{name}"
        section = _mapping(value, path)
        if "type" not in section:
            raise ConfigError(f"{path}: missing required key 'type'")
        pool_type = section["type"]
        if not isinstance(pool_type, str) or pool_type not in POOL_TYPES:
            raise ConfigError(f"{path}.type: expected one of {list(POOL_TYPES)}, got {pool_type!r}")
        strategy = section.get("strategy", "first_available")
        if not isinstance(strategy, str) or strategy not in STRATEGIES:
            raise ConfigError(f"{path}.strategy: expected one of {list(STRATEGIES)}, got {strategy!r}")
        proxies: tuple[str, ...] = ()
        if pool_type != "direct":
            listed = section.get("proxies")
            if not isinstance(listed, list) or not listed:
                raise ConfigError(f"{path}.proxies: non-empty list required for pool type {pool_type!r}")
            proxies = tuple(
                _validate_proxy(url, pool_type, f"{path}.proxies[{i}]")
                for i, url in enumerate(cast(list[object], listed))
            )
        pools[name] = PoolConfig(
            name, pool_type, strategy, _boolean(section, "remote_dns", True, path), proxies, section.get("egress_id")
        )
    _ = pools.setdefault("direct", PoolConfig("direct", "direct"))
    return pools


def _parse_rules(raw: object, pools: Mapping[str, PoolConfig]) -> tuple[RuleConfig, ...]:
    if not isinstance(raw, list):
        raise ConfigError(f"rules: expected array, got {type(raw).__name__}")
    rules: list[RuleConfig] = []
    for index, value in enumerate(cast(list[object], raw)):
        path = f"rules[{index}]"
        section = _mapping(value, path)
        if "pool" not in section:
            raise ConfigError(f"{path}: missing required key 'pool'")
        pool = _string(section, "pool", "", path)
        if pool not in pools:
            raise ConfigError(f"{path}.pool: unknown pool {pool!r}")
        prefixes = _string_list(section, "match_prefix", (), path)
        regex = section.get("match_regex")
        if regex is not None:
            if not isinstance(regex, str) or not regex:
                raise ConfigError(f"{path}.match_regex: expected non-empty string")
            try:
                _ = re.compile(regex)
            except re.error as exc:
                raise ConfigError(f"{path}.match_regex: invalid regular expression ({exc})") from None
        if not prefixes and regex is None:
            raise ConfigError(f"{path}: needs 'match_prefix' or 'match_regex'")
        rules.append(RuleConfig(pool, prefixes, regex, _string(section, "description", "", path)))
    return tuple(rules)


def _alias(section: dict[str, object], old: str, new: str) -> None:
    if old in section and new not in section:  # канонический ключ главнее алиаса
        section[new] = section[old]


def _normalize(data: object) -> object:
    """Привести устаревшие алиасы (`host`, `urls`, `prefix`/`prefixes`) и вложенные секции `slots`/`routing` к плоской схеме."""
    if not isinstance(data, Mapping):
        return data
    root = dict(_mapping(cast(object, data), "config"))
    routing = root.pop("routing", None)
    if isinstance(routing, Mapping):
        for key, value in _mapping(cast(object, routing), "routing").items():
            _ = root.setdefault(key, value)
    slots = root.pop("slots", None)
    if isinstance(root.get("server"), Mapping):
        server = dict(_mapping(root["server"], "server"))
        root["server"] = server
        if isinstance(slots, Mapping):
            for key, value in _mapping(cast(object, slots), "slots").items():
                _ = server.setdefault(key, value)
        for key in (
            "max_inflight_per_backend",
            "max_inflight_long_header",
            "f08_policy",
            "f08_v2_risk_ack",
            "client_timeout_s",
        ):
            if key in root:
                _ = server.setdefault(key, root[key])
        _alias(server, "host", "listen")
    if isinstance(root.get("pools"), Mapping):
        pools = dict(_mapping(root["pools"], "pools"))
        root["pools"] = pools
        for name, pool in pools.items():
            if isinstance(pool, Mapping):
                pool_copy = dict(_mapping(cast(object, pool), f"pools.{name}"))
                pools[name] = pool_copy
                _alias(pool_copy, "urls", "proxies")
    if isinstance(root.get("rules"), list):
        rules = list(cast(list[object], root["rules"]))
        root["rules"] = rules
        for index, rule in enumerate(rules):
            if isinstance(rule, Mapping):
                rule_copy = dict(_mapping(cast(object, rule), f"rules[{index}]"))
                rules[index] = rule_copy
                for alias in ("prefix", "prefixes"):
                    if isinstance(rule_copy.get(alias), str):
                        rule_copy[alias] = [rule_copy[alias]]
                    _alias(rule_copy, alias, "match_prefix")
    return root


def parse_config(data: object) -> BridgeConfig:
    """Провалидировать словарь конфигурации и собрать неизменяемый снимок."""
    root = _mapping(_normalize(data), "config")
    for required in ("server", "pools", "rules"):
        if required not in root:
            raise ConfigError(f"config: missing required key {required!r}")
    server = _parse_server(_mapping(root["server"], "server"))
    upstreams = _parse_upstreams(root.get("upstreams", {}))
    pools = _parse_pools(root["pools"])
    is_legacy = isinstance(data, Mapping) and ("slots" in data or "routing" in data or "adapters" in data)
    if (route_de := pools.get("route-de")) is not None and not is_legacy and "route-hy2" not in pools:
        for idx, url in enumerate(route_de.proxies):
            if (ep := parse_proxy_url(url)).port in FORBIDDEN_ROUTE_DE_PORTS:
                raise ConfigError(f"pools.route-de.proxies[{idx}]: forbidden proxy {ep.host}:{ep.port}")
    adapters = _parse_adapters(root.get("adapters", {}), upstreams, pools)
    rules = _parse_rules(root["rules"], pools)
    default_pool = _string(root, "default_pool", "direct", "config")
    if default_pool not in pools:
        raise ConfigError(f"default_pool: unknown pool {default_pool!r}")
    if "geo_fallback_pool" in root:
        fallback = _string(root, "geo_fallback_pool", "", "config")
        if fallback and fallback not in pools:
            raise ConfigError(f"geo_fallback_pool: unknown pool {fallback!r}")
    else:
        fallback = "route-de" if "route-de" in pools else ""
    return BridgeConfig(
        server=server,
        upstreams=MappingProxyType(upstreams),
        adapters=MappingProxyType(adapters),
        pools=MappingProxyType(pools),
        rules=rules,
        default_pool=default_pool,
        geo_fallback_pool=fallback,
        failover=_parse_failover(root),
    )


def load_config_file(path: str | Path) -> BridgeConfig:
    try:
        data = cast(object, json.loads(Path(path).expanduser().read_bytes()))
    except json.JSONDecodeError as exc:
        raise ConfigError(f"invalid JSON: {exc}") from None
    except UnicodeDecodeError as exc:
        raise ConfigError(f"config is not valid UTF-8: {exc}") from None
    return parse_config(data)


# ───────────────────────────── hot-reload ─────────────────────────────


class ConfigManager:
    """Хранит текущий снимок; перечитывает файл при смене `os.stat()` и не теряет рабочий снимок при ошибке."""

    _path: Path | None
    _poll_interval: float
    _clock: Callable[[], float]
    _lock: LockType
    _last_check: float
    _snapshot: BridgeConfig
    _budget: TokenBucketRetryBudget

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        initial: BridgeConfig | None = None,
        poll_interval: float = 1.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        if path is None and initial is None:
            raise ValueError("either path or initial config is required")
        self._path = Path(path).expanduser() if path is not None else None
        self._poll_interval = poll_interval
        self._clock = clock
        self._lock = threading.Lock()
        self._last_check = clock()
        self._last_error: str | None = None
        self._signature: tuple[int, int] | None = None
        if initial is not None:
            self._snapshot = initial
        else:
            assert self._path is not None
            self._signature = self._stat()
            self._snapshot = load_config_file(self._path)
        self._budget = TokenBucketRetryBudget(self._snapshot.failover.retry_ratio, self._snapshot.failover.capacity)

    @classmethod
    def from_dict(cls, data: object) -> ConfigManager:
        return cls(initial=parse_config(data))

    @property
    def path(self) -> Path | None:
        return self._path

    @property
    def last_error(self) -> str | None:
        return self._last_error

    @property
    def retry_budget(self) -> TokenBucketRetryBudget:
        """Failover-бюджет снимка; reload только ужимает его, токены не минтит."""
        return self._budget

    def _stat(self) -> tuple[int, int]:
        assert self._path is not None
        info = self._path.stat()
        return (info.st_mtime_ns, info.st_size)

    def get(self) -> BridgeConfig:
        """Текущий снимок; не чаще `poll_interval` проверяет файл на изменения."""
        if self._path is not None and self._clock() - self._last_check >= self._poll_interval:
            self._last_check = self._clock()
            _ = self.reload_if_changed()
        return self._snapshot

    def reload_if_changed(self) -> bool:
        """Перечитать файл, если изменился mtime/размер; невалидный файл — ошибка в лог, снимок прежний."""
        if self._path is None:
            return False
        with self._lock:
            try:
                signature = self._stat()
            except OSError as exc:
                self._last_error = f"config file is unavailable: {type(exc).__name__}"
                LOGGER.error("config reload skipped: %s", self._last_error)
                return False
            if signature == self._signature:
                return False
            self._signature = signature
            try:
                snapshot = load_config_file(self._path)
            except (ConfigError, OSError) as exc:
                self._last_error = str(exc)
                LOGGER.error("config reload rejected, keeping previous snapshot: %s", exc)
                return False
            self._snapshot = snapshot
            self._budget.reload_config(retry_ratio=snapshot.failover.retry_ratio, capacity=snapshot.failover.capacity)
            self._last_error = None
            LOGGER.info("config reloaded from %s", self._path)
            return True
