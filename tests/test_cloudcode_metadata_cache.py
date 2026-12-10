"""Кэш служебных метаданных CloudCode: снимает поток, который сам провоцирует 403."""

from __future__ import annotations

from model_georouter.metadata_cache import CLOUDCODE_META_PATH_TTLS, MetadataCache, MetadataQuery

AUTH = (("authorization", "Bearer t1"),)


def _query(path: str, method: str = "POST") -> MetadataQuery:
    return MetadataQuery("cloudcode", "daily-cloudcode-pa.googleapis.com:443", method, path, "", AUTH)


def test_cloudcode_metadata_paths_are_cacheable() -> None:
    cache = MetadataCache()
    for marker, _ in CLOUDCODE_META_PATH_TTLS:
        key = cache.build_key(_query(f"/cloudcode/{marker}"))
        assert key is not None, marker
        assert key[2] == "POST"


def test_generation_path_is_not_cached() -> None:
    cache = MetadataCache()
    assert cache.build_key(_query("/cloudcode/v1internal:streamGenerateContent")) is None


def test_ttl_short_for_quota_and_long_for_static() -> None:
    cache = MetadataCache()
    assert cache.ttl_for("/cloudcode/v1internal:retrieveUserQuotaSummary") == 15.0
    assert cache.ttl_for("/cloudcode/v1internal:loadCodeAssist") == 120.0
    assert cache.ttl_for("/cloudcode/v1internal:fetchUserInfo") == 300.0
    assert cache.ttl_for("/cloudcode/v1internal:streamGenerateContent") == cache.ttl_for("/unknown")


def test_positive_ttl_uses_path_value() -> None:
    cache = MetadataCache()
    key = cache.build_key(_query("/cloudcode/v1internal:retrieveUserQuotaSummary"))
    assert key is not None
    cache.complete(key, 200, (("content-type", "application/json"),), b"{}", ttl_s=cache.ttl_for(key[3]))
    entry = cache.lookup_or_acquire(_query("/cloudcode/v1internal:retrieveUserQuotaSummary")).entry
    assert entry is not None
    assert entry.expires_at <= cache._clock() + 15.0


def test_different_tokens_do_not_share_cache() -> None:
    cache = MetadataCache()
    one = cache.build_key(_query("/cloudcode/v1internal:loadCodeAssist"))
    second = MetadataQuery(
        "cloudcode",
        "daily-cloudcode-pa.googleapis.com:443",
        "POST",
        "/cloudcode/v1internal:loadCodeAssist",
        "",
        (("authorization", "Bearer t2"),),
    )
    assert one != cache.build_key(second)
