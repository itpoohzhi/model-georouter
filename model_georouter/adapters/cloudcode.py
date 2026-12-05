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
