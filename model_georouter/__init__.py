from __future__ import annotations

# Universal AI Smart Bridge: локальный L7-шлюз с маршрутизацией моделей по egress-пулам.
from collections.abc import Callable, Mapping, Sequence

from .agy_trace_entry import (
    AgyTraceASGIMiddleware,
    ASGIApp,
    GeorouterHopRecord,
    GeorouterTraceContext,
    extract_correlation_id,
    is_georouter_trace_v2_enabled,
    propagate_correlation_header,
)

__version__ = "1.0.0"
SERVICE_NAME = "model-georouter"
SERVICE_NAME_ALIASES = ("universal-ai-bridge",)

__all__ = [
    "SERVICE_NAME",
    "SERVICE_NAME_ALIASES",
    "AgyTraceASGIMiddleware",
    "GeorouterHopRecord",
    "GeorouterTraceContext",
    "build_agy_trace_middleware",
    "create_georouter_trace_context",
    "is_georouter_trace_v2_enabled",
    "wrap_georouter_headers",
]


def build_agy_trace_middleware(
    app: ASGIApp,
    *,
    sink: Callable[[GeorouterHopRecord], None] | None = None,
    env: Mapping[str, str] | None = None,
) -> AgyTraceASGIMiddleware:
    """Wrap ``app`` with the trace middleware; pure passthrough when the flag is OFF."""
    return AgyTraceASGIMiddleware(app, enabled=is_georouter_trace_v2_enabled(env), sink=sink)


def wrap_georouter_headers(
    headers: list[tuple[str, str]],
    correlation_id: str | None,
    *,
    env: Mapping[str, str] | None = None,
) -> list[tuple[str, str]]:
    """Propagate the correlation header when the flag is ON; otherwise return an unchanged copy."""
    if not is_georouter_trace_v2_enabled(env):
        return list(headers)
    return propagate_correlation_header(headers, correlation_id)


def create_georouter_trace_context(
    headers: Sequence[tuple[str, str]] | Mapping[str, str] | None,
    *,
    model: str | None = None,
    pool: str | None = None,
    env: Mapping[str, str] | None = None,
) -> GeorouterTraceContext | None:
    """Create a trace context from request headers; ``None`` (no timers) when the flag is OFF."""
    if not is_georouter_trace_v2_enabled(env):
        return None
    return GeorouterTraceContext(extract_correlation_id(headers), model=model, pool=pool)
