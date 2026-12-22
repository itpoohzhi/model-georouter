"""Слой ключей пула: свежее чтение ключа из файла на каждый запрос, fail-closed.

Секрет никогда не попадает в `repr`/`str`/исключения: наружу отдаётся только
фиксированный код причины (`reason`) из закрытого enum.
"""

from __future__ import annotations

import os
import re
import stat

__all__ = ["POOL_KEY_LIMIT", "PoolKeyFailure", "Secret", "read_secret"]

POOL_KEY_LIMIT = 8192
_REASONS = frozenset(
    {
        "open_failed",
        "not_regular",
        "not_private",
        "wrong_owner",
        "empty",
        "too_large",
        "read_failed",
        "close_failed",
        "invalid_format",
    }
)
# Strict plain-token: только печатный ASCII без пробела (NBSP/U+2028 и прочие не-ASCII отбрасываются).
_VALID_TOKEN = re.compile(r"[\x21-\x7e]+\Z")
# Обрезаем только ASCII-whitespace: unicode-пробелы (NBSP, U+2028 и т.п.) на границах
# ДОЛЖНЫ доживать до валидации и давать invalid_format, а не молча срезаться.
_ASCII_WHITESPACE = " \t\n\r\x0b\x0c"


class Secret:
    """Строковый секрет без сериализуемого представления значения."""

    __slots__ = ("_value",)

    def __init__(self, value: str):
        self._value = value

    @property
    def value(self) -> str:
        return self._value

    def __repr__(self) -> str:
        return "Secret(<redacted>)"

    def __str__(self) -> str:
        return "Secret(<redacted>)"


class PoolKeyFailure(Exception):
    """Отказ источника ключа пула; наружу — только код причины, без значения и пути."""

    def __init__(self, reason: str):
        if reason not in _REASONS:
            raise ValueError(f"unknown pool key failure reason: {reason}")
        super().__init__(f"pool key source failed: {reason}")
        self.reason = reason


def _read_open_fd(fd: int) -> tuple[Secret, None] | tuple[None, PoolKeyFailure]:
    """Чтение тела источника по уже открытому fd; закрытие остаётся за вызывающим."""
    try:
        st = os.fstat(fd)
    except OSError:
        return None, PoolKeyFailure("open_failed")
    if not stat.S_ISREG(st.st_mode):
        return None, PoolKeyFailure("not_regular")
    if st.st_mode & 0o077:
        return None, PoolKeyFailure("not_private")
    if hasattr(st, "st_uid") and st.st_uid != os.geteuid():
        return None, PoolKeyFailure("wrong_owner")
    if st.st_size > POOL_KEY_LIMIT:
        return None, PoolKeyFailure("too_large")
    try:
        data = os.read(fd, POOL_KEY_LIMIT)
    except OSError:
        return None, PoolKeyFailure("read_failed")
    if len(data) != st.st_size:
        return None, PoolKeyFailure("read_failed")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None, PoolKeyFailure("invalid_format")
    token = text.strip(_ASCII_WHITESPACE)
    if not token:
        return None, PoolKeyFailure("empty")
    if not _VALID_TOKEN.fullmatch(token):
        return None, PoolKeyFailure("invalid_format")
    return Secret(token), None


def read_secret(path: str) -> tuple[Secret, None] | tuple[None, PoolKeyFailure]:
    """Прочитать ключ из файла свежим, одним открытием и одним bounded-read.

    Инварианты: regular private file владельца процесса; symlink запрещён (`O_NOFOLLOW`);
    размер не более `POOL_KEY_LIMIT`; ровно один `read` со сверкой с `fstat`;
    strict-формат (plain token без внутренних whitespace/NUL/контрольных символов);
    отказ `close` тоже терминален (fail-closed: подготовленный результат не отдаётся).
    Кэша и альтернативных источников нет — любой отказ терминален (fail-closed).
    """
    flags = os.O_RDONLY | getattr(os, "O_CLOEXEC", 0) | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except (OSError, ValueError):
        # ValueError: внедопустимый путь (в т.ч. NUL) — отказ источника, а не внутренняя ошибка.
        return None, PoolKeyFailure("open_failed")
    close_error: OSError | None = None
    try:
        result = _read_open_fd(fd)
    finally:
        try:
            os.close(fd)
        except OSError as exc:
            close_error = exc
    if close_error is not None:
        return None, PoolKeyFailure("close_failed")
    return result
