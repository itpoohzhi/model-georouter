"""Контрактные тесты single-chokepoint User-Agent для маршрутов opencode.ai."""

from __future__ import annotations

import pytest

from model_georouter.bridge_server import build_upstream_request
from model_georouter.config import DEFAULT_UPSTREAMS, UpstreamConfig
from model_georouter.http_wire import RequestHead


def _head(target: str, ua: str = "Python-urllib/3.13") -> RequestHead:
    return RequestHead(
        method="POST",
        target=target,
        version="HTTP/1.1",
        headers=[("User-Agent", ua), ("Content-Type", "application/json")],
    )


def _headers_from_wire(raw: bytes) -> list[tuple[str, str]]:
    lines = raw.decode("latin-1").split("\r\n")[1:]
    result: list[tuple[str, str]] = []
    for line in lines:
        if not line:
            break
        key, _, value = line.partition(":")
        result.append((key.strip().lower(), value.strip()))
    return result


@pytest.mark.parametrize(
    ("upstream", "path"),
    [
        (DEFAULT_UPSTREAMS["opencode-ai"], "/go/v1/chat/completions"),
        (DEFAULT_UPSTREAMS["opencode-ai"], "/inference/go/openai/v1/chat/completions"),
        (DEFAULT_UPSTREAMS["cordis-ai"], "/zen/v1/chat/completions"),
        (DEFAULT_UPSTREAMS["cordis-ai"], "/zen/go/v1/chat/completions"),
        (UpstreamConfig("WWW.OPENCODE.AI", 443, True, ""), "/inference/openai/v1/chat/completions"),
        (UpstreamConfig("127.0.0.1", 18080, False, ""), "/go/v1"),
        (UpstreamConfig("127.0.0.1", 18080, False, ""), "/go/v1/chat/completions"),
        (UpstreamConfig("127.0.0.1", 18080, False, ""), "/zen/v1"),
        (UpstreamConfig("127.0.0.1", 18080, False, ""), "/zen/v1/chat/completions"),
        (UpstreamConfig("127.0.0.1", 18080, False, ""), "/zen/go/v1"),
        (UpstreamConfig("127.0.0.1", 18080, False, ""), "/zen/go/v1/chat/completions"),
        (UpstreamConfig("127.0.0.1", 18080, False, "/go/v1"), "/chat/completions"),
        (UpstreamConfig("127.0.0.1", 18080, False, "/zen/v1"), "/chat/completions"),
        (UpstreamConfig("127.0.0.1", 18080, False, "/zen/go/v1"), "/chat/completions"),
        (UpstreamConfig("127.0.0.1", 18080, False, "/go/v1/"), "/chat/completions"),
    ],
    ids=[
        "opencode-ai-go",
        "opencode-ai-inference-go",
        "cordis-ai-zen",
        "cordis-ai-zen-go",
        "www-opencode-ai-upper",
        "local-exact-go",
        "local-prefix-go",
        "local-exact-zen",
        "local-prefix-zen",
        "local-exact-zen-go",
        "local-prefix-zen-go",
        "local-base-go",
        "local-base-zen",
        "local-base-zen-go",
        "local-base-go-trailing-slash",
    ],
)
def test_opencode_routes_rewrite_python_urllib_ua_to_opencode(upstream: UpstreamConfig, path: str) -> None:
    raw = build_upstream_request(_head(path), path, "", upstream, 2)
    headers = _headers_from_wire(raw)
    ua_values = [value for key, value in headers if key == "user-agent"]
    assert ua_values == ["OpenCode"], headers
    assert b"Python-urllib" not in raw


def test_opencode_pool_route_normalized_target_rewrites_ua() -> None:
    from model_georouter.adapters.opencode import OpenCodePoolAdapter

    adapter = OpenCodePoolAdapter(("/pool-go/v1",), "opencode-ai")
    normalized = adapter.normalize("/pool-go/v1/chat/completions")
    raw = build_upstream_request(
        _head("/pool-go/v1/chat/completions", "Python-urllib/3.13"),
        normalized,
        "",
        DEFAULT_UPSTREAMS["opencode-ai"],
        2,
        pool_secret="DUMMY-POOL-KEY",
    )
    headers = _headers_from_wire(raw)
    assert [v for k, v in headers if k == "user-agent"] == ["OpenCode"]
    assert b"Python-urllib" not in raw


@pytest.mark.parametrize(
    ("upstream", "path", "client_ua"),
    [
        (DEFAULT_UPSTREAMS["openrouter-ai"], "/v1/chat/completions", "Python-urllib/3.13"),
        (UpstreamConfig("api.openai.com", 443, True, ""), "/v1/chat/completions", "CustomAgent/2.0"),
        (UpstreamConfig("127.0.0.1", 18080, False, ""), "/go/v10/chat/completions", "Python-urllib/3.13"),
        (UpstreamConfig("127.0.0.1", 18080, False, ""), "/zen/v1beta/models", "Python-urllib/3.13"),
        (UpstreamConfig("127.0.0.1", 18080, False, ""), "/zen/go/v10/chat/completions", "Python-urllib/3.13"),
        (UpstreamConfig("api.example.com", 443, True, "/go/v10"), "/chat/completions", "CustomAgent/2.0"),
        (UpstreamConfig("api.example.com", 443, True, "/zen/v1beta"), "/models", "CustomAgent/2.0"),
        (UpstreamConfig("api.example.com", 443, True, "/zen/go/v10"), "/chat/completions", "CustomAgent/2.0"),
    ],
    ids=[
        "openrouter-ai",
        "openai-api",
        "local-adjacent-go-v10",
        "local-adjacent-zen-v1beta",
        "local-adjacent-zen-go-v10",
        "foreign-base-go-v10",
        "foreign-base-zen-v1beta",
        "foreign-base-zen-go-v10",
    ],
)
def test_non_opencode_upstreams_preserve_client_ua(upstream: UpstreamConfig, path: str, client_ua: str) -> None:
    raw = build_upstream_request(_head(path, client_ua), path, "", upstream, 2)
    headers = _headers_from_wire(raw)
    ua_values = [value for key, value in headers if key == "user-agent"]
    assert ua_values == [client_ua], headers
    assert "OpenCode" not in ua_values


def test_is_opencode_upstream_route_strips_query_and_checks_segment_boundaries() -> None:
    from model_georouter.adapters.opencode import is_opencode_upstream_route

    local = UpstreamConfig("127.0.0.1", 18080, False, "")
    assert is_opencode_upstream_route(local, "/go/v1?x=1&y=2") is True
    assert is_opencode_upstream_route(local, "/go/v10?x=1") is False
    assert is_opencode_upstream_route(UpstreamConfig("127.0.0.1", 18080, False, "/go/v1?ignored=1"), "/models") is True
