"""Безопасные описания сбоев без текста и цепочки исходного исключения."""

from dataclasses import dataclass
from typing import NoReturn


@dataclass(frozen=True, slots=True)
class SafeFailure:
    """Содержит только явно переданные безопасные метаданные сбоя."""

    code: str
    request_id: str
    endpoint_id: str
    retryable: bool
    detail_code: str


def classify_head_error(kind: str) -> tuple[str, str]:
    """Преобразует вид ошибки заголовков в фиксированные код и описание."""
    if kind == "eof":
        return "header_eof", "upstream closed connection (eof)"
    if kind == "too_large":
        return "header_too_large", "upstream headers exceeded limit"
    if kind == "timeout":
        return "header_timeout", "upstream headers timed out"
    return "header_error", "upstream header error"


def build_safe_failure(
    exc: BaseException,
    *,
    code: str,
    request_id: str,
    endpoint_id: str,
    retryable: bool,
    detail_code: str = "",
) -> SafeFailure:
    """Строит описание из доверенных метаданных, не читая исходное исключение."""
    return SafeFailure(code, request_id, endpoint_id, retryable, detail_code)


def raise_safe_error(
    exc: BaseException,
    *,
    code: str,
    request_id: str,
    endpoint_id: str,
    retryable: bool,
    detail_code: str = "",
) -> NoReturn:
    """Поднимает RuntimeError без исходной причины, контекста и сообщения."""
    failure = build_safe_failure(
        exc,
        code=code,
        request_id=request_id,
        endpoint_id=endpoint_id,
        retryable=retryable,
        detail_code=detail_code,
    )
    try:
        raise RuntimeError(failure) from None
    except RuntimeError as safe:
        # Даже при from None активный внешний except сохраняется в __context__.
        safe.__cause__ = None
        safe.__context__ = None
        raise
