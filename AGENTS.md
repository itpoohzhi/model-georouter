# AGENTS.md — `model-georouter`

- Общий канон агентов: `~/work/ai_harness/agent-canon/AGENTS.md` (подключается глобально, здесь не дублируется).
- Стек-профиль AI-SDLC: `~/work/ai_harness/skils/ai-sdlc/python/aisdlc-gcge` (`required_skills`: `cel`, `ai-sdlc`, `teamlead-gate`, `orchestrate-coder-reviewer-summarizer`, `answer-review-loop`, `panel-backends`, `parallel-clones`).

## Стек и архитектура

- Python `>=3.11`, **stdlib-only** (нулевые внешние runtime-зависимости, `pyproject.toml`).
- Длина строки: `120` символов (`ruff`).
- Сервис работает локально (`127.0.0.1:10830`), hot-reload конфига `~/.config/model-georouter/config.json` через `ConfigManager`.
- Контуры с жёсткой изоляцией (не менять без прямого указания владельца): Claude Code (`:10809` UZ-ONLY), OpenAI DE-ONLY (`:10839` / `route-openai-de`), правила `config_guard.py` для `route-de` (`10827`, `10828`, `10829`).
- Legacy-контракт однопроксевого пула (`tests/test_proxy_health_fsm.py::test_one_proxy_pool_preserves_legacy_fast_fail_even_with_policy`) сохранять.
- Секреты (пароли прокси `user:pass@`, ключи) в код, тесты, логи и артефакты не попадают.

## Обязательные проверки до коммита и MR (Full Suite Gate)

1. Тесты: `/Users/aazhiry1/work/src/model-georouter/.venv/bin/python -m pytest -q` (или `.venv/bin/python -m pytest -q`).
2. Линтер: `ruff check .` (в CI зафиксирован `ruff==0.16.10`).
3. Форматирование: `ruff format --check .`.
4. Комментарии и docstrings: на русском (если локальный файл уже на русском), идентификаторы на английском; коммиты в формате `[agent] <type>: <описание на русском>`.
