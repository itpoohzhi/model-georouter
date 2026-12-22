"""Слой 4: безопасное преобразование сетевых/прокси ошибок в JSON-ответы (никогда не 403)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field

from .errors import (
    AllProxiesPenalizedError,
    BadRequestError,
    BodyTooLargeError,
    ClientTimeoutError,
    EgressConnectError,
    EgressTimeoutError,
    NotFoundError,
    PoolKeyUnavailableError,
    SlotsExhaustedError,
    UpstreamProtocolError,
    UpstreamTimeoutError,
)
from .logging_utils import get_logger, mask_secrets
from .v2_security import SafeFailure, build_safe_failure

LOGGER = get_logger("model_georouter.error_handler")

REASONS = {
    200: "OK",
    400: "Bad Request",
    404: "Not Found",
    405: "Method Not Allowed",
    408: "Request Timeout",
    413: "Payload Too Large",
    500: "Internal Server Error",
    502: "Bad Gateway",
    503: "Service Unavailable",
    504: "Gateway Timeout",
}
RETRY_AFTER_SECONDS = 5


class UpstreamHeadError(UpstreamProtocolError):
    """Сбой чтения заголовков upstream с фиксированным безопасным `detail_code` (header_eof и т.п.)."""

    def __init__(self, message: str, detail_code: str):
        super().__init__(message)
        self.detail_code = detail_code


@dataclass(frozen=True)
class ErrorResponse:
    status: int
    payload: dict[str, dict[str, object]]
    headers: dict[str, str] = field(default_factory=dict)

    @property
    def body(self) -> bytes:
        return json.dumps(self.payload, separators=(",", ":")).encode("utf-8")

    def to_bytes(self) -> bytes:
        return json_response_bytes(self.status, self.payload, self.headers)


def json_response_bytes(status: int, payload: Mapping[str, object], headers: dict[str, str] | None = None) -> bytes:
    """Полный HTTP/1.1-ответ с JSON-телом и `Connection: close`."""
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    lines = [
        f"HTTP/1.1 {status} {REASONS.get(status, 'Status')}",
        "Content-Type: application/json",
        f"Content-Length: {len(body)}",
        "Connection: close",
    ]
    lines.extend(f"{key}: {value}" for key, value in (headers or {}).items())
    return ("\r\n".join(lines) + "\r\n\r\n").encode("latin-1") + body


class ErrorHandler:
    """Каждая ошибка транспорта → 502/504 с `retryable: true`; текст очищается от секретов."""

    def build(
        self,
        status: int,
        etype: str,
        message: str,
        *,
        retryable: bool,
        headers: dict[str, str] | None = None,
        extra: dict[str, object] | None = None,
    ) -> ErrorResponse:
        if status == 403:  # инвариант: сбой транспорта не маскируется под отказ в доступе
            status = 502
        error: dict[str, object] = {"type": etype, "message": mask_secrets(message), "retryable": retryable}
        error.update(extra or {})
        return ErrorResponse(status, {"error": error}, dict(headers or {}))

    @staticmethod
    def safe_failure(exc: BaseException, request_id: str = "-", endpoint_id: str = "-") -> SafeFailure | None:
        """Безопасное описание сбоя upstream (без текста исключения и цепочки); для прочих ошибок — None."""
        if not isinstance(exc, UpstreamProtocolError):
            return None
        detail = exc.detail_code if isinstance(exc, UpstreamHeadError) else "protocol_error"
        return build_safe_failure(
            exc,
            code="upstream_unreachable",
            request_id=request_id,
            endpoint_id=endpoint_id,
            retryable=True,
            detail_code=detail,
        )

    def log_failure(self, exc: BaseException, stage: str, request_id: str = "-", endpoint_id: str = "-") -> None:
        """Пишет в лог только безопасные метаданные сбоя upstream (0 секретов, без str(exc))."""
        failure = self.safe_failure(exc, request_id, endpoint_id)
        if failure is not None:
            LOGGER.warning(
                "upstream failure stage=%s code=%s detail_code=%s retryable=%s req_id=%s endpoint=%s",
                stage,
                failure.code,
                failure.detail_code,
                failure.retryable,
                mask_secrets(failure.request_id),
                mask_secrets(failure.endpoint_id),
            )

    def convert(self, exc: BaseException) -> ErrorResponse:
        if isinstance(exc, PoolKeyUnavailableError):
            # Fail-closed отказ ключа пула: локальный 503, без upstream, без деталей причины наружу.
            return self.build(
                503,
                "pool_key_unavailable",
                "pool key is not available",
                retryable=True,
                headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
                extra={"retry_after_seconds": RETRY_AFTER_SECONDS},
            )
        if isinstance(exc, AllProxiesPenalizedError):
            return self.build(502, "proxy_unavailable", str(exc), retryable=True)
        if isinstance(exc, EgressTimeoutError):
            return self.build(504, "proxy_gateway_timeout", str(exc), retryable=True)
        if isinstance(exc, EgressConnectError):
            return self.build(502, "proxy_connect_failed", str(exc), retryable=True)
        if isinstance(exc, UpstreamTimeoutError):
            return self.build(
                504, "upstream_timeout", str(exc) or "upstream sent no response headers in time", retryable=True
            )
        if isinstance(exc, UpstreamProtocolError):
            extra = {"detail_code": exc.detail_code} if isinstance(exc, UpstreamHeadError) else None
            return self.build(502, "upstream_unreachable", str(exc), retryable=True, extra=extra)
        if isinstance(exc, SlotsExhaustedError):
            return self.build(
                503,
                "bridge_overloaded",
                str(exc),
                retryable=True,
                headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
                extra={"retry_after_seconds": RETRY_AFTER_SECONDS},
            )
        if isinstance(exc, BodyTooLargeError):
            return self.build(413, "payload_too_large", str(exc), retryable=False, extra={"limit_bytes": exc.limit})
        if isinstance(exc, ClientTimeoutError):
            return self.build(408, "request_timeout", str(exc), retryable=False)
        if isinstance(exc, NotFoundError):
            return self.build(404, "not_found", str(exc), retryable=False)
        if isinstance(exc, BadRequestError):
            return self.build(400, "bad_request", str(exc), retryable=False)
        return self.build(502, "bridge_internal_error", "internal bridge error", retryable=False)
