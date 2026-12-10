"""Проверки безопасного переноса ошибок без исходных секретов и цепочек."""

import json
import traceback
from dataclasses import FrozenInstanceError, asdict, fields

import pytest

from model_georouter.v2_security import SafeFailure, build_safe_failure, classify_head_error, raise_safe_error


class UnprintableError(Exception):
    """Запрещает случайное форматирование исходного исключения."""

    def __str__(self) -> str:
        raise AssertionError("Нельзя читать текст исходной ошибки")


def _source_error() -> BaseException:
    """Создаёт независимые маркеры для сообщения, причины и контекста."""
    exc = ValueError("CANARY_MESSAGE_" + "SECRET")
    exc.__cause__ = RuntimeError("CANARY_CAUSE_" + "SECRET")
    exc.__context__ = OSError("CANARY_CONTEXT_" + "SECRET")
    return exc


def _assert_no_secrets(text: str) -> None:
    """Проверяет отсутствие всех трёх секретных маркеров."""
    for location in ("MESSAGE", "CAUSE", "CONTEXT"):
        assert "CANARY_" + location + "_SECRET" not in text


@pytest.mark.parametrize("retryable", [True, False])
def test_safe_failure_contains_only_metadata(retryable: bool) -> None:
    exc = _source_error()
    failure = build_safe_failure(
        exc, code="upstream_error", request_id="request-1", endpoint_id="endpoint-1", retryable=retryable
    )
    assert failure == SafeFailure("upstream_error", "request-1", "endpoint-1", retryable, "")
    assert tuple(field.name for field in fields(failure)) == (
        "code",
        "request_id",
        "endpoint_id",
        "retryable",
        "detail_code",
    )
    assert not hasattr(failure, "__dict__")
    _assert_no_secrets(repr(failure) + json.dumps(asdict(failure)))
    with pytest.raises(FrozenInstanceError):
        failure.code = "changed"


@pytest.mark.parametrize("inside_except", [False, True])
@pytest.mark.parametrize("unprintable", [False, True])
def test_raise_safe_error_discards_exception_chain(inside_except: bool, unprintable: bool) -> None:
    exc = UnprintableError() if unprintable else _source_error()

    def raise_failure() -> None:
        raise_safe_error(
            exc,
            code="upstream_error",
            request_id="request-1",
            endpoint_id="endpoint-1",
            retryable=True,
            detail_code="header_eof",
        )

    with pytest.raises(RuntimeError) as caught:
        if inside_except:
            try:
                raise exc
            except (ValueError, UnprintableError):
                raise_failure()
        else:
            raise_failure()

    safe = caught.value
    assert safe is not exc
    assert safe.__cause__ is None
    assert safe.__context__ is None
    _assert_no_secrets(str(safe) + repr(safe.args) + "".join(traceback.format_exception(safe)))
    assert "upstream_error" in str(safe)


def test_build_safe_failure_never_formats_source() -> None:
    assert build_safe_failure(
        UnprintableError(), code="failure", request_id="r", endpoint_id="e", retryable=False, detail_code="header_eof"
    ) == SafeFailure("failure", "r", "e", False, "header_eof")


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("eof", ("header_eof", "upstream closed connection (eof)")),
        ("too_large", ("header_too_large", "upstream headers exceeded limit")),
        ("timeout", ("header_timeout", "upstream headers timed out")),
        ("unknown", ("header_error", "upstream header error")),
        ("", ("header_error", "upstream header error")),
    ],
)
def test_classify_head_error(kind: str, expected: tuple[str, str]) -> None:
    assert classify_head_error(kind) == expected
