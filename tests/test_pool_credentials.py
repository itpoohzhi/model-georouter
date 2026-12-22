"""Тесты reader'а ключей пула: границы, fail-closed, формат, ротация, containment секрета."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import pytest

try:  # на базовом дереве модуля нет: файл собирается, каждый тест падает поведенчески (red)
    from model_georouter.pool_credentials import POOL_KEY_LIMIT, PoolKeyFailure, Secret, read_secret

    _MODULE_MISSING = False
except ModuleNotFoundError:  # pragma: no cover — только на дереве до реализации
    _MODULE_MISSING = True


def require_pool_credentials_module() -> None:
    """На базовом дереве модуля нет: падение в теле теста (behavioral red), не в setup."""
    if _MODULE_MISSING:
        pytest.fail("model_georouter.pool_credentials is missing (behavioral red on base tree)")


def write_key(path: Path, content: str, mode: int = 0o600) -> None:
    path.write_text(content, encoding="utf-8")
    path.chmod(mode)


@pytest.fixture
def key_file(tmp_path: Path) -> Path:
    path = tmp_path / "pool.key"
    write_key(path, "POOL-KEY-ONE")
    return path


def ok(result: tuple[Secret, None] | tuple[None, PoolKeyFailure]) -> str:
    secret, failure = result
    assert failure is None and secret is not None
    return secret.value


def reason(result: tuple[Secret, None] | tuple[None, PoolKeyFailure]) -> str:
    secret, failure = result
    assert secret is None and failure is not None
    return failure.reason


def test_read_secret_happy_path(key_file: Path) -> None:
    require_pool_credentials_module()
    assert ok(read_secret(str(key_file))) == "POOL-KEY-ONE"


def test_size_boundaries(tmp_path: Path) -> None:
    """Лимит 8192 байт: файл ровно лимита принят, сверх лимита — `too_large`."""

    require_pool_credentials_module()
    for size, expected in ((0, "empty"), (1, None), (POOL_KEY_LIMIT - 1, None), (POOL_KEY_LIMIT, None)):
        path = tmp_path / f"k{size}"
        write_key(path, "x" * size)
        result = read_secret(str(path))
        assert (reason(result) == expected) if expected else ok(result), (size, result)
    for size in (POOL_KEY_LIMIT + 1, POOL_KEY_LIMIT * 2):
        path = tmp_path / f"k{size}"
        write_key(path, "x" * size)
        assert reason(read_secret(str(path))) == "too_large"


def test_fail_closed_matrix(tmp_path: Path) -> None:
    """Каждый отказ источника различим и терминален."""

    require_pool_credentials_module()
    assert reason(read_secret(str(tmp_path / "missing"))) == "open_failed"
    wide = tmp_path / "wide"
    write_key(wide, "abc", mode=0o644)
    assert reason(read_secret(str(wide))) == "not_private"
    directory = tmp_path / "dir"
    directory.mkdir(mode=0o700)
    assert reason(read_secret(str(directory))) == "not_regular"
    fifo = tmp_path / "fifo"
    os.mkfifo(fifo, 0o600)
    assert reason(read_secret(str(fifo))) == "not_regular"
    target = tmp_path / "target"
    write_key(target, "abc")
    link = tmp_path / "link"
    link.symlink_to(target)
    assert reason(read_secret(str(link))) == "open_failed"  # O_NOFOLLOW: symlink запрещён


def test_strict_format(tmp_path: Path) -> None:
    """Strict plain-token: только печатный ASCII без пробела; NBSP и unicode-пробелы недопустимы.

    Unicode-пробелы на границах (NBSP/U+2028 до/после токена) — invalid_format, а не
    молчаливо обрезанная граница: обрезается только ASCII-whitespace.
    """

    require_pool_credentials_module()
    for name, content, expected in (
        ("space", "abc def", "invalid_format"),
        ("nul", "ab\x00c", "invalid_format"),
        ("newline", "ab\ncd", "invalid_format"),
        ("cr", "ab\rcd", "invalid_format"),
        ("tab", "ab\tcd", "invalid_format"),
        ("control", "ab\x01", "invalid_format"),
        ("nbsp", "ab\xa0cd", "invalid_format"),
        ("unicode_ws", "ab\u2028cd", "invalid_format"),
        ("nbsp_prefix", "\xa0POOL-KEY", "invalid_format"),
        ("nbsp_suffix", "POOL-KEY\xa0", "invalid_format"),
        ("ws2028_prefix", "\u2028POOL-KEY", "invalid_format"),
        ("ws2028_suffix", "POOL-KEY\u2028", "invalid_format"),
        ("nbsp_only", "\xa0\xa0", "invalid_format"),
        ("non_ascii", "ab\xff", "invalid_format"),
        ("empty", "   \n ", "empty"),
        ("valid", "POOL-KEY_123.z-9", None),
        ("padded", "  POOL-KEY  \n", None),
    ):
        path = tmp_path / name
        write_key(path, content)
        result = read_secret(str(path))
        assert (reason(result) == expected) if expected else ok(result), (name, result)


def test_open_failure_on_nul_path(tmp_path: Path) -> None:
    """Путь с NUL (ValueError из os.open) — отказ источника, а не внутренняя ошибка."""

    require_pool_credentials_module()
    assert reason(read_secret(str(tmp_path / "bad\x00path"))) == "open_failed"


def test_wrong_owner_is_terminal(key_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Файл чужого владельца (st_uid != euid) — отказ источника wrong_owner, fail-closed."""

    require_pool_credentials_module()
    real_geteuid = os.geteuid

    def other_euid() -> int:
        return real_geteuid() + 1

    monkeypatch.setattr(os, "geteuid", other_euid)
    assert reason(read_secret(str(key_file))) == "wrong_owner"


def test_read_failure_is_terminal(key_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """OSError из os.read — отказ источника read_failed, без второго чтения и без fallback."""

    require_pool_credentials_module()

    def failing_read(fd: int, n: int) -> bytes:
        raise OSError("read failed (simulated)")

    monkeypatch.setattr(os, "read", failing_read)
    assert reason(read_secret(str(key_file))) == "read_failed"


def test_size_mismatch_between_fstat_and_read_is_terminal(key_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """In-place перезапись между fstat и read (len(data) != st_size) — read_failed, fail-closed.

    Это единственный tear-случай in-place записи, который читатель обязан ловить;
    приостановленный валидный префикс принципиально неотличим от полного ключа
    (см. Rotation contract в docs/pool-go.md) — поэтому ротация только атомарная.
    """
    require_pool_credentials_module()
    real_read = os.read

    def torn_read(fd: int, n: int) -> bytes:
        data = real_read(fd, n)
        return data[:-1] if len(data) > 1 else data  # writer усёк файл после fstat

    monkeypatch.setattr(os, "read", torn_read)
    assert reason(read_secret(str(key_file))) == "read_failed"


def test_close_failure_is_terminal(key_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """OSError из os.close отменяет даже подготовленный результат: fail-closed, reason close_failed."""

    require_pool_credentials_module()
    real_open, real_close = os.open, os.close
    opened: set[int] = set()

    def tracking_open(path: object, flags: int, *args: object, **kwargs: object) -> int:
        fd = real_open(path, flags, *args, **kwargs)  # pyright: ignore[reportArgumentType]
        opened.add(fd)
        return fd

    def failing_close(fd: int) -> None:
        if fd in opened:
            raise OSError("close failed (simulated)")
        real_close(fd)

    monkeypatch.setattr(os, "open", tracking_open)
    monkeypatch.setattr(os, "close", failing_close)
    try:
        assert reason(read_secret(str(key_file))) == "close_failed"
    finally:
        for fd in opened:
            try:
                real_close(fd)
            except OSError:
                pass


def test_secret_never_in_repr_or_exception(key_file: Path) -> None:
    """Значение ключа не появляется в repr/str секрета и исключения отказа."""

    require_pool_credentials_module()
    secret, _ = read_secret(str(key_file))
    assert "POOL-KEY-ONE" not in repr(secret) and "POOL-KEY-ONE" not in str(secret)
    _, failure = read_secret(str(key_file.parent / "missing"))
    assert "POOL-KEY-ONE" not in str(failure) and failure.reason == "open_failed"
    with pytest.raises(ValueError, match="unknown pool key failure reason"):
        raise PoolKeyFailure("leaked-secret-value")


def test_exactly_one_read_per_call(key_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """На один вызов — ровно один `os.read` (fresh read, без повторных чтений)."""

    require_pool_credentials_module()
    calls = {"n": 0}
    real_read = os.read

    def counting_read(fd: int, n: int) -> bytes:
        calls["n"] += 1
        return real_read(fd, n)

    monkeypatch.setattr(os, "read", counting_read)
    assert ok(read_secret(str(key_file))) == "POOL-KEY-ONE"
    assert calls["n"] == 1


def test_atomic_rotation_no_partial_reads(tmp_path: Path) -> None:
    """Ротация через os.replace: конкурентные читатели видят только полные ключи A/B."""

    require_pool_credentials_module()
    rot = tmp_path / "rot"
    tmp_a, tmp_b = tmp_path / "rot.a", tmp_path / "rot.b"
    write_key(tmp_a, "KEY-A")
    write_key(tmp_b, "KEY-B")
    os.replace(tmp_a, rot)
    stop = threading.Event()
    errors: list[str] = []
    seen: set[str] = set()
    lock = threading.Lock()

    def reader() -> None:
        while not stop.is_set():
            secret, failure = read_secret(str(rot))
            if failure is not None:
                errors.append(failure.reason)
            else:
                with lock:
                    seen.add(secret.value)

    threads = [threading.Thread(target=reader) for _ in range(8)]
    for thread in threads:
        thread.start()
    for i in range(200):
        src = tmp_b if i % 2 == 0 else tmp_path / "rot.c"
        write_key(src, "KEY-B" if i % 2 == 0 else "KEY-A")
        os.replace(src, rot)
    stop.set()
    for thread in threads:
        thread.join()
    assert not errors, errors[:5]
    assert seen <= {"KEY-A", "KEY-B"} and seen


def test_read_latency_benchmark(tmp_path: Path) -> None:
    """Средний overhead fresh-чтения на dummy-файле укладывается в 1 мс."""

    require_pool_credentials_module()
    path = tmp_path / "bench"
    write_key(path, "B" * 64)
    assert ok(read_secret(str(path))) == "B" * 64
    n = 500
    started = time.perf_counter_ns()
    for _ in range(n):
        read_secret(str(path))
    mean_ms = (time.perf_counter_ns() - started) / n / 1e6
    assert mean_ms < 1.0, mean_ms


def test_concurrent_burst_808(tmp_path: Path) -> None:
    """808 конкурентных чтений без блокировок: 0 отказов."""

    require_pool_credentials_module()
    path = tmp_path / "burst"
    write_key(path, "KEY-" + "x" * 40)
    results: list[str] = []
    lock = threading.Lock()

    def one() -> None:
        secret, failure = read_secret(str(path))
        with lock:
            results.append(secret.value if failure is None else failure.reason)

    threads = [threading.Thread(target=one) for _ in range(808)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert all(value.startswith("KEY-") for value in results), sorted(set(results))[:5]
    assert len(results) == 808
