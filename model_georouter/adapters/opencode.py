"""OpenCode-адаптер: `/v1/*`, `/go/v1/*` → inference-пути opencode.ai."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .base import ClientAdapter, clean_path, prefix_match

if TYPE_CHECKING:
    from ..config import UpstreamConfig

_OPENCODE_TARGET_PREFIXES = ("/go/v1", "/zen/v1", "/zen/go/v1")
_OPENCODE_HOSTS = frozenset({"opencode.ai", "www.opencode.ai"})

EXACT_PATHS = {
    "/v1/responses": "/inference/openai/v1/responses",
    "/v1/chat/completions": "/inference/openai/v1/chat/completions",
    "/v1/messages": "/inference/anthropic/v1/messages",
    "/v1/models": "/inference/openai/v1/models",
    "/go/v1/responses": "/inference/go/openai/v1/responses",
    "/go/v1/chat/completions": "/inference/go/openai/v1/chat/completions",
    "/go/v1/messages": "/inference/go/anthropic/v1/messages",
    "/go/v1/models": "/inference/go/openai/v1/models",
}
PREFIX_PATHS = (
    ("/go/v1/v1beta/models/", "/inference/go/google/v1beta/models/"),
    ("/go/v1beta/models/", "/inference/go/google/v1beta/models/"),
    ("/v1/v1beta/models/", "/inference/google/v1beta/models/"),
    ("/v1beta/models/", "/inference/google/v1beta/models/"),
    ("/go/v1/models/", "/inference/go/google/v1beta/models/"),
    ("/v1/models/", "/inference/google/v1beta/models/"),
)


class OpenCodeAdapter(ClientAdapter):
    name = "opencode"

    def normalize(self, path: str) -> str:
        path = clean_path(path)
        if path in EXACT_PATHS:
            return EXACT_PATHS[path]
        for prefix, target in PREFIX_PATHS:
            if path.startswith(prefix):
                return target + path[len(prefix) :]
        return path


class OpenCodePoolAdapter(OpenCodeAdapter):
    """Pool-маршрут `/pool-go/v1/*`: трансляция в `/go/v1/*` с делегированием нормализации базовому классу.

    Ключ из `key_file` подставляется на каждый запрос слоем `bridge_server` (preflight);
    адаптер отвечает только за эквивалентность путей `/pool-go/v1/X` ≡ `/go/v1/X`.
    """

    name = "opencode-pool"
    pool_prefix = "/pool-go/v1"
    go_prefix = "/go/v1"

    def __init__(self, prefixes: tuple[str, ...], upstream: str, pool: str = "", key_file: str = ""):
        super().__init__(prefixes, upstream, pool=pool)
        self.key_file = key_file

    def normalize(self, path: str) -> str:
        cleaned = clean_path(path)
        if prefix_match(cleaned, self.pool_prefix) and cleaned != self.pool_prefix:
            return super().normalize(self.go_prefix + cleaned[len(self.pool_prefix) :])
        return super().normalize(cleaned)


def _canonical_upstream_path(base_path: str, path: str) -> str:
    segments = [seg for raw in (base_path, path) for seg in raw.split("?", 1)[0].split("/") if seg]
    return "/" + "/".join(segments)


def is_opencode_upstream_route(upstream: UpstreamConfig, path: str) -> bool:
    """Возвращает True для маршрутов opencode.ai, которым требуется User-Agent: OpenCode."""
    if upstream.host.lower() in _OPENCODE_HOSTS:
        return True
    canonical = _canonical_upstream_path(upstream.base_path, path)
    return any(prefix_match(canonical, prefix) for prefix in _OPENCODE_TARGET_PREFIXES)


__all__ = ["OpenCodeAdapter", "OpenCodePoolAdapter", "is_opencode_upstream_route"]
