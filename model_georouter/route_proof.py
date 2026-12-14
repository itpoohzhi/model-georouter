"""Локальная проверка маршрута без запросов к upstream и захвата проб circuit breaker."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from urllib.parse import parse_qs

from .adapters import AdapterRegistry
from .adapters.base import clean_path
from .config import BridgeConfig
from .errors import BadRequestError
from .geo_cache import GeoCache
from .model_router import ModelRouter, model_from_path
from .proxy_pool import ProxyPoolManager as ProxyManager


def compute_route_generation(snapshot: BridgeConfig) -> str:
    """Вернуть короткий отпечаток безопасных полей маршрутизации без адресов и паролей прокси."""
    safe_config = {
        "default_pool": snapshot.default_pool,
        "geo_fallback_pool": snapshot.geo_fallback_pool,
        "failover": {"enabled": snapshot.failover.enabled},
        "rules": [
            {
                "match_prefix": list(rule.match_prefix),
                "match_regex": rule.match_regex,
                "pool": rule.pool,
            }
            for rule in snapshot.rules
        ],
        "adapters": {
            name: {
                "prefixes": list(adapter.prefixes),
                "upstream": adapter.upstream,
                "pool": adapter.pool,
            }
            for name, adapter in snapshot.adapters.items()
        },
        "pools": {
            name: {"name": pool.name, "type": pool.type, "proxies_total": len(pool.proxies)}
            for name, pool in snapshot.pools.items()
        },
    }
    encoded = json.dumps(safe_config, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:12]


def evaluate_route_proof(
    snapshot: BridgeConfig,
    registry: AdapterRegistry,
    router: ModelRouter,
    geo_cache: GeoCache,
    proxy_manager: ProxyManager,
    breaker_allows: Callable[[str, str], bool],
    config_error: str | None,
    query: str,
) -> tuple[int, dict[str, object]]:
    """Проверить выбранный маршрут, читая состояние без выполнения сетевых запросов."""
    generation = compute_route_generation(snapshot)
    qs = parse_qs(query, keep_blank_values=False)
    raw_path = (qs.get("path") or [""])[0].strip()
    model = (qs.get("model") or [""])[0].strip() or None

    def rejected(status: int, reason: str) -> tuple[int, dict[str, object]]:
        """Сформировать ответ для запроса без разрешённого маршрута."""
        return status, {
            "verified": False,
            "pool_name": "",
            "route_generation": generation,
            "direct_fallback": False,
            "region_fallback": False,
            "reason": reason,
        }

    if not raw_path.startswith("/") or any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in raw_path):
        return rejected(400, "invalid_path")
    try:
        cleaned_path = clean_path(raw_path)
    except BadRequestError:
        return rejected(400, "invalid_path")

    route = registry.resolve(cleaned_path)
    if route is None:
        return rejected(404, "route_not_found")

    decision = router.decide(
        model or model_from_path(cleaned_path),
        route.upstream,
        geo_cache,
        default_pool=route.pool or None,
    )
    region_fallback = decision.source == "geo_cache"
    direct_fallback = bool(
        route.pool
        and decision.pool == "direct"
        and snapshot.pools.get(route.pool) is not None
        and snapshot.pools[route.pool].type != "direct"
    )
    pool_cfg = snapshot.pools.get(decision.pool)
    verified = False
    if pool_cfg is None:
        reason = "pool_not_found"
    elif config_error:
        reason = "config_error"
    elif region_fallback or direct_fallback:
        reason = "fallback_active"
    elif not breaker_allows(route.upstream, decision.pool):
        reason = "circuit_breaker_open"
    elif pool_cfg.type != "direct":
        stats = proxy_manager.stats([pool_cfg]).get(decision.pool, {})
        total = stats.get("proxies_total", 0)
        penalized = stats.get("proxies_penalized", 0)
        verified = total > 0 and penalized < total
        reason = "ok" if verified else "no_healthy_proxies"
    else:
        verified = True
        reason = "ok"

    return 200, {
        "verified": verified,
        "pool_name": decision.pool,
        "route_generation": generation,
        "direct_fallback": direct_fallback,
        "region_fallback": region_fallback,
        "reason": reason,
        "adapter": route.adapter,
        "upstream": route.upstream,
        "decision_source": decision.source,
    }
