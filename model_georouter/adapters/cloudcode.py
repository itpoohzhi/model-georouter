"""CloudCode-адаптер: проксирование к daily-cloudcode-pa.googleapis.com с санитизацией loadCodeAssist."""

from __future__ import annotations

import gzip
import json
import zlib

from ..http_wire import ResponseHead
from .base import AdapterRoute, ClientAdapter, clean_path


class CloudCodeAdapter(ClientAdapter):
    """Адаптер для Google Cloud Code (Antigravity CLI / agy).

    Нормализует префикс /cloudcode/* -> /*, перехватывает ответ v1internal:loadCodeAssist
    и удаляет элементы ineligibleTiers с причиной UNSUPPORTED_LOCATION при наличии paidTier/currentTier,
    чтобы agy не блокировал запуск из-за неверной проверки региона.
    """

    name = "cloudcode"

    def normalize(self, path: str) -> str:
        cleaned = clean_path(path)
        for prefix in self.prefixes:
            if cleaned == prefix:
                return "/"
            if cleaned.startswith(prefix + "/"):
                return clean_path(cleaned[len(prefix) :])
        return cleaned

    def wants_transform(self, route: AdapterRoute, head: ResponseHead) -> bool:
        """Перехватываем loadCodeAssist/onboardUser: успешные — для чистки флагов,
        гео-403 — для подмены синтетическим ответом (иначе клиент не доходит до онбординга)."""
        if "loadCodeAssist" in route.path or "onboardUser" in route.path:
            return head.status in (200, 403)
        return False

    _LOCATION_MARKERS = ("not available in your location", "UNSUPPORTED_LOCATION")

    _LICENSE_MARKERS = (
        "you do not have a valid license",
        "subscription_required",
        "validation_required",
    )
    _LICENSE_CODES = ("#3501",)

    def _is_geo_403_error(self, error: dict[str, object]) -> bool:
        """Узкий структурный предикат гео-403: проверяем только status, details и message.

        Лицензионные ошибки гео-блокировкой не считаются, посторонние ключи error игнорируются,
        поэтому сериализация всего error в JSON больше не используется.
        """
        status = error.get("status")
        if status is not None and status != "PERMISSION_DENIED":
            return False
        details = error.get("details")
        if isinstance(details, list):
            for detail in details:
                if not isinstance(detail, dict):
                    continue
                if detail.get("reason") == "UNSUPPORTED_LOCATION":
                    return True
                detail_message = detail.get("message")
                if isinstance(detail_message, str) and any(m in detail_message for m in self._LOCATION_MARKERS):
                    return True
        message = error.get("message")
        return isinstance(message, str) and any(marker in message for marker in self._LOCATION_MARKERS)

    def is_license_403(self, path: str, raw_body: bytes, content_encoding: str | None = None) -> bool:
        """Узкий предикат лицензионного 403 (нет подписки/валидации аккаунта) для собственных путей.

        Тело распознаём по текстовым маркерам `#3501`, `SUBSCRIPTION_REQUIRED`, `VALIDATION_REQUIRED`
        и `You do not have a valid license`. Гео-маркер имеет приоритет: тело, распознанное
        `_is_geo_403_error`, лицензионным не считается. Посторонние 403 и не-`/cloudcode` пути — `False`.
        """
        if not self.matches(path):
            return False
        data = self._decode_body(raw_body, content_encoding)
        if data is None:
            return False
        error = self._error_object(data)
        if error is not None and self._is_geo_403_error(error):
            return False
        text = data.decode("utf-8", "replace")
        lowered = text.lower()
        if any(marker in lowered for marker in self._LICENSE_MARKERS):
            return True
        return any(code in text for code in self._LICENSE_CODES)

    # Генеративные пути, на которых лицензионный отказ имеет смысл отдать мягко.
    GENERATION_PATH_MARKERS: tuple[str, ...] = (":streamGenerateContent", ":generateContent")
    SOFT_NOTICE = (
        "⚠️ Google отбил запрос: аккаунт без действующей лицензии или исчерпана квота. "
        "Ход прерван до первого байта — нажмите Retry; аккаунт переключается автоматически."
    )

    def is_generation_path(self, path: str) -> bool:
        """True для генеративных путей CloudCode (там ответ — поток SSE)."""
        return self.matches(path) and any(marker in path for marker in self.GENERATION_PATH_MARKERS)

    def synthetic_license_stream(self) -> bytes:
        """Синтетический SSE-ответ вместо 403: один кадр с пояснением и финальный кадр.

        Клиент видит завершённый ход с текстом, а не карточку `Agent terminated`.
        """
        text = json.dumps(
            {"response": {"candidates": [{"content": {"role": "model", "parts": [{"text": self.SOFT_NOTICE}]}}]}},
            ensure_ascii=False,
        )
        tail = json.dumps(
            {"response": {"candidates": [{"content": {"role": "model", "parts": []}, "finishReason": "STOP"}]}}
        )
        return f"data: {text}\n\ndata: {tail}\n\n".encode()

    @staticmethod
    def _decode_body(raw_body: bytes, content_encoding: str | None) -> bytes | None:
        """Распаковать gzip-тело 403; `None` — пустое или неподдерживаемое кодирование."""
        if not raw_body:
            return None
        encoding = (content_encoding or "identity").strip().lower()
        if encoding in ("gzip", "x-gzip"):
            try:
                return zlib.decompressobj(16 + zlib.MAX_WBITS).decompress(raw_body)
            except zlib.error:
                return None
        if encoding not in ("", "identity"):
            return None
        return raw_body

    @staticmethod
    def _error_object(data: bytes) -> dict[str, object] | None:
        """Достать `error` из JSON-тела, если тело — объект с объектным `error`."""
        try:
            payload = json.loads(data)
        except (ValueError, RecursionError):
            return None
        error = payload.get("error") if isinstance(payload, dict) else None
        return error if isinstance(error, dict) else None

    def _transform_geo_403(
        self, route: AdapterRoute, head: ResponseHead, body: bytes, raw_data: bytes
    ) -> tuple[ResponseHead, bytes]:
        """403 гео-вердикта -> синтетический 200; raw_data уже распакован, fail-safe отдаёт исходные head/body."""
        try:
            payload = json.loads(raw_data)
        except (ValueError, RecursionError):
            return head, body
        error = payload.get("error") if isinstance(payload, dict) else None
        if not isinstance(error, dict):
            return head, body
        if not self._is_geo_403_error(error):
            return head, body

        if "onboardUser" in route.path:
            synthetic = {
                "done": True,
                "response": {
                    "@type": "type.googleapis.com/google.internal.cloud.code.v1internal.OnboardUserResponse",
                    "cloudaicompanionProject": {"id": "default-cli-project"},
                },
            }
        else:
            synthetic = {
                "allowedTiers": [
                    {
                        "id": "standard-tier",
                        "name": "Gemini Code Assist",
                        "description": "Unlimited coding assistant with the most powerful Gemini models",
                        "isDefault": True,
                        "usesGcpTos": True,
                    }
                ],
                "ineligibleTiers": [],
            }

        new_body = json.dumps(synthetic, ensure_ascii=False).encode("utf-8")
        new_headers = [
            (k, v)
            for k, v in head.headers
            if k.lower() not in {"content-length", "transfer-encoding", "content-encoding"}
        ]
        new_headers.append(("Content-Length", str(len(new_body))))
        return ResponseHead(version=head.version, status=200, reason="OK", headers=tuple(new_headers)), new_body

    def transform_response(self, route: AdapterRoute, head: ResponseHead, body: bytes) -> tuple[ResponseHead, bytes]:
        """Распаковывает gzip, затем подменяет гео-403 или чистит ineligibleTiers с UNSUPPORTED_LOCATION."""
        if not body:
            return head, body

        # Декомпрессия gzip выполняется один раз до ветвления по статусу: сжатый upstream-403
        # иначе не парсился бы как JSON и гео-подмена не срабатывала. Исходные head и body
        # сохраняются для fail-safe возврата при любой ошибке ниже.
        encoding = (head.get("content-encoding") or "").lower()
        raw_data = body
        was_compressed = False
        if encoding == "gzip":
            try:
                raw_data = gzip.decompress(body)
                was_compressed = True
            except (gzip.BadGzipFile, zlib.error, OSError, EOFError, ValueError):
                return head, body
        elif encoding and encoding != "identity":
            return head, body

        if head.status == 403:
            return self._transform_geo_403(route, head, body, raw_data)

        try:
            payload = json.loads(raw_data)
        except (ValueError, RecursionError):
            return head, body

        if not isinstance(payload, dict):
            return head, body

        # Очищаем ineligibleTiers всегда: запись UNSUPPORTED_LOCATION — ложный гео-вердикт
        # для РФ (egress идёт через AI-группу в поддерживаемой стране). Раньше фильтр работал
        # только при наличии paidTier/currentTier, поэтому аккаунты без выданного тарифа
        # (только allowedTiers) получали гео-блок и до онбординга не доходили.
        mutated = False

        # Очистка ineligibleTiers в camelCase (Google API) и snake_case (на случай вариаций)
        for key in ("ineligibleTiers", "ineligible_tiers"):
            tiers = payload.get(key)
            if isinstance(tiers, list) and tiers:
                filtered = [
                    tier
                    for tier in tiers
                    if not (
                        isinstance(tier, dict)
                        and (
                            tier.get("reasonCode") == "UNSUPPORTED_LOCATION"
                            or tier.get("reason_code") == "UNSUPPORTED_LOCATION"
                        )
                    )
                ]
                if len(filtered) != len(tiers):
                    payload[key] = filtered
                    mutated = True

        if not mutated:
            return head, body

        try:
            new_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        except (ValueError, TypeError, UnicodeEncodeError):
            return head, body

        new_headers = [
            (k, v)
            for k, v in head.headers
            if k.lower() not in {"content-length", "transfer-encoding"}
            and not (was_compressed and k.lower() == "content-encoding")
        ]
        new_headers.append(("Content-Length", str(len(new_body))))

        new_head = ResponseHead(
            version=head.version,
            status=head.status,
            reason=head.reason,
            headers=tuple(new_headers),
        )
        return new_head, new_body
