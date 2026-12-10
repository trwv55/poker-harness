"""Воркер (задача 18): станции по типу задачи, чекпоинты резюме, идемпотентная
отправка, фенсинг, отказ после исчерпания попыток — на настоящем Postgres и
настоящем конвейере (`db_factory`, задача 14), с `FakeSender` вместо сети.

**Почему настоящий конвейер, а не моки.** `_run_hh_scan`/`_run_deep_dive` не
пересказывают решения `parse_file`/`normalize`/`enrich`/`analyze_hand`/
`scan_tournament` — они их вызывают. Подменить их моками значило бы проверить,
что воркер вызывает функции с ожидаемыми именами, а не что чекпоинты и резюме
действительно работают на реальных данных (тот же принцип, что у
`test_regression_grid.py`).

**`test_hh_scan_end_to_end` помечен `slow` (задача 13, тот же рулинг, что и
`test_scan.py`).** Он гонит `scan_tournament` по всем 146 рукам реальной
фикстуры — на холодном кэше эквити это минуты, не секунды (235.8с, задача 13).
Остальные тесты этого модуля используют небольшой СРЕЗ той же настоящей
фикстуры (первые несколько рук), а не синтетику и не полный файл: гарантии
резюме/идемпотентности/фенсинга/отказа не зависят от размера файла, а платить
за них временем полного скана незачем.

**Falsификация каждой гарантии — часть приёмки этой задачи (не только этого
файла).** Для `test_resume_skips_done_stations`, `test_send_idempotent`,
`test_failure_marks_failed_and_notifies`, `test_failure_before_max_attempts_
retries_silently`, `test_stale_worker_cannot_complete_reclaimed_job`,
`test_job_deadline_bounds_a_stuck_station` и `test_hh_scan_end_to_end`
(проверка `calc_cache`) соответствующее поведение `worker/pipeline.py` было
временно сломано и тест действительно покраснел — см. отчёт задачи 18
(`.superpowers/sdd/2026-08-29-poker-harness-v1/task-18-report.md`), раздел
"Falsификация".
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import os
import re
import time
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest
import structlog
from pydantic import BaseModel
from pydantic_ai.messages import ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.test import TestModel
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from harness.analysis import analyze_hand
from harness.analysis import hand_zone as _hand_zone
from harness.contracts import (
    AnalysisResult,
    Assumption,
    PointVerdict,
    Range,
    RawHand,
    ScanSummary,
    SpotKind,
    Street,
    VisionMeta,
    Zone,
)
from harness.engine import enrich
from harness.explanation import hand_replay
from harness.memory.models import Job
from harness.memory.repos import (
    AnalysesRepo,
    HandsRepo,
    PlayersRepo,
    SessionsRepo,
    TournamentsRepo,
)
from harness.normalizer import normalize
from harness.parsers import hh_parser as hh_parser_module
from harness.parsers.hh_parser import parse_file
from harness.parsers.vision_adapter import reading_to_raw
from harness.platform.config import Config
from harness.platform.llm import LLM
from harness.platform.queue import JobsQueue
from harness.presentation import Msg, Photo, hand_analysis_msgs, scan_summary_msg
from harness.worker import pipeline as pipeline_module
from harness.worker.main import _payload, configure_logging
from harness.worker.pipeline import (
    Deps,
    HandDataMissing,
    SourceFileUnavailable,
    _hand_analysis_msg,
    _public_failure_reason,
    notify_reaped_failures,
    run_job,
)
from tests.conftest import FIXTURE_DAILY, requires_fixtures, requires_prompts
from tests.test_hand_replay import _postflop_hand

# Тестовый `Config` — те же плейсхолдеры, что в `test_llm_facade.py`: `LLM` внутри
# `Deps` собирается по-настоящему (тип `Deps.llm` — конкретный класс, не протокол),
# но станции v1-HH его не вызывают ни разу (интерфейсы задачи 18, дословно), так
# что модель никогда не резолвится и в сеть эти тесты не стучатся.
_TEST_CFG = Config(
    llm_vision_model="anthropic:claude-sonnet-test",
    llm_vision_fallback_model="anthropic:claude-opus-test",
    llm_verdict_model="anthropic:claude-haiku-test",
    llm_max_concurrency=4,
    llm_max_per_minute=1000,
    database_url="unused-in-tests",
    telegram_token="unused-in-tests",
)


def _boom(*args: object, **kwargs: object) -> None:
    raise RuntimeError("эта функция не должна была вызываться в этом тесте")


def _raise_for_log() -> None:
    """Падает из ИМЕНОВАННОЙ функции с локальной переменной-приманкой: имя кадра
    доказывает, что в логе трейсбек, а не repr; приманка — что локали в лог не
    утекают (см. `test_configure_logging_renders_real_tracebacks`).
    """
    приватное_содержимое_руки = "тут лежало бы содержимое файла игрока"  # noqa: F841
    raise RuntimeError("падение станции разбора")


class FakeSender:
    """Тестовый `Sender` (протокол задач 18 и 23): список отправленного,
    отредактированного и отправленных картинок, без единого сетевого вызова.
    """

    def __init__(self) -> None:
        self.sent: list[Msg] = []
        self.edits: list[tuple[int, Msg]] = []
        self.photos: list[Photo] = []
        self.typings = 0
        self._next_id = 1000

    async def send(self, chat_id: int, msg: Msg) -> int:
        self.sent.append(msg)
        self._next_id += 1
        return self._next_id

    async def edit(self, chat_id: int, message_id: int, msg: Msg) -> None:
        self.edits.append((message_id, msg))

    async def send_photo(self, chat_id: int, photo: Photo) -> int:
        self.photos.append(photo)
        self._next_id += 1
        return self._next_id

    async def typing(self, chat_id: int) -> None:
        self.typings += 1


@pytest.fixture
def fake_sender() -> FakeSender:
    return FakeSender()


@pytest.fixture(scope="session")
def process_pool():
    """Один процессный пул на весь прогон — переиспользуется между тестами
    (спека §2: скан-расчёты обязаны идти через `run_in_executor(process_pool,
    ...)`, не через `None`/ThreadPoolExecutor по умолчанию). Пересоздавать его
    на каждый тест значило бы платить стоимость запуска подпроцесса (импорт
    всего пакета `harness` заново) многократно без всякой пользы для теста.
    """
    with ProcessPoolExecutor(max_workers=2) as pool:
        yield pool


@pytest.fixture
def queue(db_factory) -> JobsQueue:
    return JobsQueue(db_factory)


@pytest.fixture
def deps(db_factory, queue, fake_sender, process_pool) -> Deps:
    # `model_override=TestModel()` — тесты в сеть не ходят (ограничение задачи 16),
    # а модель в конвейере ещё зовут скриншот и вопрос игрока. `TestModel`
    # PydanticAI сам собирает валидный ответ по схеме, то есть проверяет ровно то,
    # что нужно здесь: что оркестрация умеет вызвать модель и разложить её ответ.
    llm = LLM(_TEST_CFG, db_factory, model_override=TestModel())
    return Deps(
        db_factory=db_factory,
        queue=queue,
        sender=fake_sender,
        llm=llm,
        process_pool=process_pool,
    )


async def _make_scope(db_factory, tg_user_id: int = 1) -> tuple[int, int]:
    """Валидные `player_id`/`session_id` — тот же приём, что в `test_queue.py`
    (задача 15): реальные закоммиченные строки через репозитории, а не голые
    числа, которые FK `jobs.player_id`/`jobs.session_id` (NOT NULL) не пропустят.
    `db_factory` truncate'ит таблицы с `RESTART IDENTITY` между тестами (см.
    `conftest.py`), поэтому первая пара в СВЕЖЕМ тесте всегда `(1, 1)` — то,
    что буквально называет бриф задачи (`enqueue_hh_scan(FIXTURE_DAILY,
    player_id=1, session_id=1)`), не совпадение и не хардкод здесь.
    """
    async with db_factory() as session:
        player = await PlayersRepo(session).get_or_create(tg_user_id=tg_user_id)
        session_row = await SessionsRepo(session).active_or_create(player.id)
        await session.commit()
        return player.id, session_row.id


async def enqueue_hh_scan(
    queue: JobsQueue, source_file: Path, *, player_id: int, session_id: int
) -> int:
    return await queue.enqueue(
        type="hh_scan",
        player_id=player_id,
        session_id=session_id,
        payload={"source_file": str(source_file)},
    )


async def enqueue_deep_dive(
    queue: JobsQueue, hand_no: str, *, player_id: int, session_id: int
) -> int:
    return await queue.enqueue(
        type="deep_dive",
        player_id=player_id,
        session_id=session_id,
        payload={"hand_no": hand_no},
    )


async def job_status(db_factory, job_id: int) -> str:
    async with db_factory() as session:
        job = await session.get(Job, job_id)
        assert job is not None, f"задача {job_id} не найдена"
        return job.status


async def count(db_factory, table: str) -> int:
    async with db_factory() as session:
        result = await session.execute(text(f"SELECT count(*) FROM {table}"))
        return result.scalar_one()


async def _seed_checkpointed_hands(
    db_factory, *, session_id: int, source_file: Path, n: int
) -> tuple[int, list]:
    """Прогоняет первые `n` рук `source_file` через настоящие `parse_file` →
    `normalize` → `enrich` и сохраняет их чекпоинтами `hands.raw/canonical/
    enriched` — то самое состояние, которое `_run_hh_scan` должен УМЕТЬ найти
    и не пересчитывать заново. Возвращает `(tournament_id, raw_hands)`.
    """
    raw_hands = parse_file(source_file.read_text("utf-8"), str(source_file))[:n]
    async with db_factory() as session:
        tournaments_repo = TournamentsRepo(session)
        hands_repo = HandsRepo(session)
        tournament_id = await tournaments_repo.create(
            session_id=session_id, source_file=str(source_file)
        )
        for idx, raw in enumerate(raw_hands):
            hand_id = await hands_repo.save_raw(
                session_id=session_id, tournament_id=tournament_id, raw=raw
            )
            canonical = normalize(raw).model_copy(update={"hand_index": idx})
            await hands_repo.save_canonical(hand_id, canonical)
            await hands_repo.save_enriched(hand_id, enrich(canonical))
        await session.commit()
    return tournament_id, raw_hands


# --- общий кэш расчётов: перенос через границу процесса ---------------------------


def test_equity_cache_seed_and_export_roundtrip():
    """Юнит-проверка самого механизма (без Postgres, без реального скана):
    `_scan_tournament_with_cache` (задача 18) полагается на то, что домешанное
    `equity_cache_seed()` значение ДЕЙСТВИТЕЛЬНО попадает в тот же кэш, который
    читает `_model_equity`, а не просто сохраняется где-то рядом с ним.
    Комплексная проверка (запись в саму `calc_cache`) — часть `test_hh_scan_
    end_to_end` выше (`calc_cache` растёт после реального скана).
    """
    from harness.analysis.preflop import equity_cache_export, equity_cache_seed

    equity_cache_seed({"__task18_test_key__": 0.4242})
    assert equity_cache_export()["__task18_test_key__"] == 0.4242


# --- hh_scan: сквозной прогон на реальной фикстуре (146 рук) ----------------------


@requires_fixtures
@pytest.mark.slow  # реальный скан 146 рук — минуты на холодном кэше (задача 13)
async def test_hh_scan_end_to_end(db_factory, fake_sender, queue, deps):
    player_id, session_id = await _make_scope(db_factory)
    jid = await enqueue_hh_scan(queue, FIXTURE_DAILY, player_id=player_id, session_id=session_id)
    job = await queue.claim("w1")
    assert job is not None
    await run_job(job, deps)

    assert (await job_status(db_factory, jid)) == "done"
    assert fake_sender.edits  # прогресс редактировался
    final = fake_sender.sent[-1]
    # Кнопка «разобрать» стоит под КАЖДЫМ пунктом списка расхождений, а список на
    # этой фикстуре пуст: точки, где вердикт держался на модели колл-диапазонов,
    # вердикта больше не получают. Проверяется то, что от состава списка не
    # зависит, — что игроку ушла именно сводка скана с числом в bb; раскладку
    # кнопок под пунктами закрывает `test_presentation`.
    assert "Скан завершён: 146 рук" in final.text and "BB" in final.text
    assert await count(db_factory, "hands") == 146  # артефакты записаны
    assert await count(db_factory, "traces") == 1
    # Контроллерский рулинг задачи 18, п.1: эквити-кэш скана обязан осесть в
    # `calc_cache` (Postgres), а не только на диске этого процесса — иначе
    # следующий воркер (или следующий масштабированный контейнер) греет его
    # заново, и холодные 235.8с скана (задача 13) возвращаются на каждом old.
    assert await count(db_factory, "calc_cache") > 0


# --- резюме: чекпоинты пропускают уже сделанное ------------------------------------


@requires_fixtures
async def test_resume_skips_done_stations(db_factory, fake_sender, queue, deps, monkeypatch):
    """Спека §8.2: `hands.raw/canonical/enriched` предзаполнены (руки уже прошли
    все три станции в "прошлой попытке"), `jobs.payload["hands_saved"]` это
    подтверждает — задача обязана дойти до конца, ни разу не позвав `parse_file`.
    """
    player_id, session_id = await _make_scope(db_factory)
    tournament_id, raw_hands = await _seed_checkpointed_hands(
        db_factory, session_id=session_id, source_file=FIXTURE_DAILY, n=3
    )

    jid = await queue.enqueue(
        type="hh_scan",
        player_id=player_id,
        session_id=session_id,
        payload={
            "source_file": str(FIXTURE_DAILY),
            "tournament_id": tournament_id,
            "hands_saved": True,
        },
    )

    monkeypatch.setattr("harness.parsers.hh_parser.parse_file", _boom)

    job = await queue.claim("w1")
    assert job is not None
    await run_job(job, deps)  # должен пройти без парсера

    assert (await job_status(db_factory, jid)) == "done"  # чекпоинты работают — §8.2
    assert await count(db_factory, "hands") == len(raw_hands)  # ни одной новой строки


def _small_hh_text(n: int) -> str:
    """Первые `n` блоков `Poker Hand #...` из `FIXTURE_DAILY` как отдельный
    маленький HH-текст — резюме-тесты гоняют парсер и энкиш-цикл по нему, а не
    по всем 146 рукам файла (то дорого — задача 13, `slow`), и всё равно на
    настоящем тексте, не на синтетике.
    """
    full_text = FIXTURE_DAILY.read_text("utf-8")
    blocks = re.split(r"(?=^Poker Hand #)", full_text, flags=re.MULTILINE)
    blocks = [b for b in blocks if b.strip()]
    return "".join(blocks[:n])


@requires_fixtures
async def test_resume_reparses_file_but_skips_already_saved_hands(
    db_factory, fake_sender, queue, deps, tmp_path, monkeypatch
):
    """Фиксирует ровно то, что `test_resume_skips_done_stations` не покрывает
    (fix round 1, Important 5): та задача входит с `hands_saved=True` и
    возвращает `tournament_id` НЕ доходя до цикла по рукам вовсе (`pipeline.
    py`, ветка `if payload.get("hands_saved")`) — резюме "по позиции" (`if idx
    < existing_raw: continue`, `hand_index = idx` из порядка `list_by_
    tournament`) не исполняется НИ РАЗУ ни этим тестом, ни сквозным (тот
    стартует с пустой таблицы, `existing_raw == 0`). Здесь — партийный крах:
    2 из 5 рук уже сохранены (`raw` есть, `canonical`/`enriched` — нет,
    `hands_saved` не выставлен), задача обязана распарсить файл ЗАНОВО (parse_
    file реально вызывается — проверено шпионом, не только выведено из
    отсутствия `_boom`), но НЕ продублировать уже сохранённые 2 руки и
    присвоить корректные, непрерывные `hand_index` всем пяти.
    """
    player_id, session_id = await _make_scope(db_factory)
    small_text = _small_hh_text(5)
    small_file = tmp_path / "small.txt"
    small_file.write_text(small_text, encoding="utf-8")

    # Независимый источник истины: тот же порядок, что даст `parse_file`
    # внутри `_run_hh_scan` на этом же файле — не переиспользует внутренности
    # воркера для проверки его же результата.
    expected_raw = parse_file(small_text, str(small_file))
    assert len(expected_raw) == 5, "sanity: файл должен дать ровно 5 рук"

    async with db_factory() as session:
        tournaments_repo = TournamentsRepo(session)
        hands_repo = HandsRepo(session)
        tournament_id = await tournaments_repo.create(
            session_id=session_id, source_file=str(small_file)
        )
        # Только raw двух первых рук — состояние "упали между сохранением руки
        # №1 и руки №2 в прошлой попытке": raw уже закоммичен, дальше — нет.
        seeded_ids = [
            await hands_repo.save_raw(session_id=session_id, tournament_id=tournament_id, raw=raw)
            for raw in expected_raw[:2]
        ]
        await session.commit()

    jid = await queue.enqueue(
        type="hh_scan",
        player_id=player_id,
        session_id=session_id,
        payload={"source_file": str(small_file), "tournament_id": tournament_id},
    )

    call_count = 0
    real_parse_file = hh_parser_module.parse_file

    def _spy_parse_file(text: str, source_ref: str):
        nonlocal call_count
        call_count += 1
        return real_parse_file(text, source_ref)

    monkeypatch.setattr(hh_parser_module, "parse_file", _spy_parse_file)

    job = await queue.claim("w1")
    assert job is not None
    await run_job(job, deps)

    assert call_count == 1  # файл ДЕЙСТВИТЕЛЬНО перепарсен, не пропущен

    assert (await job_status(db_factory, jid)) == "done"

    async with db_factory() as session:
        records = await HandsRepo(session).list_by_tournament(tournament_id)

    assert len(records) == 5  # не 5+2=7 — старые две не задублированы
    assert [r.id for r in records[:2]] == seeded_ids  # старые строки не заменены новыми
    hand_indices: list[int | None] = []
    hand_nos: list[str] = []
    for r in records:
        assert r.canonical is not None  # чекпоинт validate пройден на всех пяти
        hand_indices.append(r.canonical.hand_index)
        hand_nos.append(r.canonical.hand_no)
    assert hand_indices == [0, 1, 2, 3, 4]  # без сдвига
    assert hand_nos == [r.hand_no for r in expected_raw]


# --- отправка: повторный прогон редактирует, а не дублирует -----------------------


@requires_fixtures
async def test_send_idempotent(db_factory, fake_sender, queue, deps):
    """`payload` уже содержит `result_message_id` — воркер обязан отредактировать
    это сообщение (`Sender.edit`), а не отправить второе (§8.2).
    """
    player_id, session_id = await _make_scope(db_factory)
    _tournament_id, raw_hands = await _seed_checkpointed_hands(
        db_factory, session_id=session_id, source_file=FIXTURE_DAILY, n=1
    )
    hand_no = raw_hands[0].hand_no

    jid = await queue.enqueue(
        type="deep_dive",
        player_id=player_id,
        session_id=session_id,
        payload={"hand_no": hand_no, "result_message_id": 555},
    )

    job = await queue.claim("w1")
    assert job is not None
    await run_job(job, deps)

    assert (await job_status(db_factory, jid)) == "done"
    assert any(message_id == 555 for message_id, _ in fake_sender.edits)  # результат отредактирован
    assert len(fake_sender.sent) == 1  # только прогресс — результат дубля не породил


# --- отказ: провал после исчерпания попыток извещает игрока -----------------------


async def _seed_one_hand_deep_dive_job(
    db_factory, queue: JobsQueue, *, player_id: int, session_id: int
) -> tuple[int, RawHand]:
    _tournament_id, raw_hands = await _seed_checkpointed_hands(
        db_factory, session_id=session_id, source_file=FIXTURE_DAILY, n=1
    )
    jid = await enqueue_deep_dive(
        queue, raw_hands[0].hand_no, player_id=player_id, session_id=session_id
    )
    return jid, raw_hands[0]


async def _enqueue_deep_dive_for_missing_hand(
    queue: JobsQueue, *, player_id: int, session_id: int
) -> int:
    """Задача `deep_dive` на заведомо несуществующую руку — естественный, не
    смонкипатченный источник провала. С fix round 1 (Important 2) вычисление
    `analyze_hand` для НАЙДЕННОЙ руки идёт через процессный пул, и монкипатч
    `harness.worker.pipeline.analyze_hand` в тестовом (родительском) процессе
    туда ненадёжно доходит: `ProcessPoolExecutor` умеет запускать воркеров ДВУМЯ
    разными способами (`multiprocessing` start method), и результат зависит от
    того, какой из них в силе (fix round 2, Item 2 — прежняя версия этого
    докстринга формулировала это как универсальное правило, а не так). На
    `spawn` (дефолт на macOS, где разрабатывался этот код, и на Windows)
    подпроцесс — новый интерпретатор, который переимпортирует `harness.worker.
    pipeline` с нуля, и патч родителя туда физически не долетает. На `fork`
    (дефолт на Linux, где этот код разворачивается — Docker-образ задачи 20)
    подпроцесс копирует память родителя В МОМЕНТ форка: если это происходит
    ПОСЛЕ того, как патч уже применён, воркер его унаследует и увидит. Раз
    результат зависит от платформы и от момента, когда пул реально форкнул
    своих воркеров относительно `monkeypatch.setattr(...)` — полагаться на
    патч через границу процесса нельзя ни при каких обстоятельствах: тест,
    зелёный на dev-машине (macOS), может провалиться в CI/проде (Linux) или
    наоборот. Отсюда — реальный недостижимый вход (`find_by_hand_no` вернёт
    `None`, `_run_deep_dive` бросит `LookupError` ещё ДО процессного пула), а
    не подмена функции внутри него.
    """
    return await enqueue_deep_dive(
        queue, "несуществующая-раздача-999", player_id=player_id, session_id=session_id
    )


@requires_fixtures
async def test_failure_marks_failed_and_notifies(db_factory, fake_sender, queue, deps):
    player_id, session_id = await _make_scope(db_factory)
    jid = await _enqueue_deep_dive_for_missing_hand(
        queue, player_id=player_id, session_id=session_id
    )
    async with db_factory() as session:
        await session.execute(text("UPDATE jobs SET max_attempts = 1 WHERE id = :id"), {"id": jid})
        await session.commit()

    job = await queue.claim("w1")
    assert job is not None
    assert job.attempts >= job.max_attempts  # последняя попытка — иначе тест не о том
    await run_job(job, deps)

    assert (await job_status(db_factory, jid)) == "failed"  # после max_attempts
    assert fake_sender.sent  # игроку отправлено уведомление
    text_sent = fake_sender.sent[-1].text
    assert "Не получилось разобрать" in text_sent
    # fix round 1, Important 1: закрытый набор причин, не `str(exc)` буквально —
    # `LookupError("рука 'несуществующая-раздача-999' не найдена в сессии ...")`
    # несёт номер "руки" (здесь — заведомо приватного вида идентификатор) прямо
    # в тексте исключения; в сообщении игроку его быть не должно ни в каком виде.
    assert "не нашли нужные данные" in text_sent  # честная, закрытая причина
    assert "несуществующая-раздача-999" not in text_sent  # не техническая деталь
    assert "LookupError" not in text_sent  # и не имя типа исключения


@requires_fixtures
async def test_failure_before_max_attempts_retries_silently(db_factory, fake_sender, queue, deps):
    """Дополняет тест выше падением ДО последней попытки (`max_attempts=3` по
    умолчанию, `attempts=1` после первого `claim()`): статус обязан остаться
    `running` (задача ждёт `reap()`, см. докстринг `run_job`), а игрок — не
    получить уведомление о провале, которого по факту ещё нет.
    """
    player_id, session_id = await _make_scope(db_factory)
    jid = await _enqueue_deep_dive_for_missing_hand(
        queue, player_id=player_id, session_id=session_id
    )

    job = await queue.claim("w1")
    assert job is not None
    assert job.attempts < job.max_attempts  # НЕ последняя попытка — иначе тест не о том
    await run_job(job, deps)

    assert (await job_status(db_factory, jid)) == "running"  # не failed — рано
    # Прогресс ("Считаю эквити…") отправляется ДО того, как рука не находится
    # — это не уведомление о провале. Настоящего извещения (`failed_msg`)
    # быть не должно: провал ещё не окончательный.
    assert not any("Не получилось" in msg.text for msg in fake_sender.sent)


async def test_a_job_failed_by_the_reaper_tells_its_player_once(db_factory, fake_sender, queue, deps):
    """Зависшая задача на последней попытке: `reap()` закрывает её `failed`, и
    игрок получает `failed_msg` один раз — повторный вызов не шлёт и не правит.
    Задача, которую `reap()` вернул в очередь, сообщения не получает: провал не
    окончательный."""
    exhausted_player, exhausted_session = await _make_scope(db_factory, tg_user_id=91_001)
    retried_player, retried_session = await _make_scope(db_factory, tg_user_id=91_002)
    exhausted = await queue.enqueue(
        type="agent", player_id=exhausted_player, session_id=exhausted_session, payload={}
    )
    retried = await queue.enqueue(
        type="hh_scan", player_id=retried_player, session_id=retried_session, payload={}
    )
    assert await queue.claim("w-dead") is not None
    assert await queue.claim("w-dead") is not None
    async with db_factory() as session:
        await session.execute(text("UPDATE jobs SET locked_at = now() - interval '20 minutes'"))
        await session.commit()

    reaped = await queue.reap(older_than_minutes=10)
    assert (reaped.failed, reaped.requeued) == ((exhausted,), (retried,))

    await notify_reaped_failures(deps, reaped.failed)
    await notify_reaped_failures(deps, reaped.failed)

    assert [msg.text for msg in fake_sender.sent] == [
        "Не получилось ответить на вопрос: внутренняя ошибка сервиса"
    ]
    assert fake_sender.edits == []
    assert (await job_status(db_factory, exhausted)) == "failed"
    assert (await job_status(db_factory, retried)) == "queued"


# --- фенсинг: переигранная попытка не переписывает нового владельца ---------------


@requires_fixtures
async def test_stale_worker_cannot_complete_reclaimed_job(db_factory, fake_sender, queue, deps):
    """fix round 1, Important 4: `_send_idempotent` обязана перечитывать
    `payload`+`locked_by` из БД непосредственно перед отправкой, а не
    полагаться на снимок, который зомби сделал при захвате. Сценарий — зомби-
    воркер "ожил" уже ПОСЛЕ того, как `reap()` вернул его задачу в очередь,
    новый владелец её подхватил и ПОЛНОСТЬЮ довёл до конца (реальная отправка
    результата игроку) — только тогда зомби, доигрывая ту же станцию по своей
    устаревшей копии `job`, оказывается перед вопросом, который и проверяет
    тест: пошлёт ли он игроку ВТОРОЙ экземпляр того же результата (fix round
    1 нашёл именно это: старый код снимал `payload` один раз при входе в
    станцию и не видел, что `result_message_id` новый владелец уже поставил).

    **Чего этот тест НЕ проверяет (fix round 2, Item 1).** Пред-чек владения в
    `_send_idempotent` останавливает зомби на первой же `_ensure_progress` —
    `run_job` ловит `JobPreconditionFailed` до того, как дело доходит до
    `_finish_fenced`/`deps.queue.complete()`. Значит фенсинг САМОГО `complete()`
    (что `worker_id=job.locked_by` реально доходит до `JobsQueue.complete()`)
    этот сценарий больше не задевает вовсе — его проверяет отдельный,
    следующий тест (`test_finish_fenced_does_not_complete_job_with_stale_
    worker_id`), юнитом на `_finish_fenced`, а не через `run_job` целиком.
    """
    player_id, session_id = await _make_scope(db_factory)
    jid, _raw = await _seed_one_hand_deep_dive_job(
        db_factory, queue, player_id=player_id, session_id=session_id
    )

    stale_job = await queue.claim("w-stale")
    assert stale_job is not None

    async with db_factory() as session:
        await session.execute(
            text("UPDATE jobs SET locked_at = now() - interval '20 minutes' WHERE id = :id"),
            {"id": jid},
        )
        await session.commit()
    assert (await queue.reap(older_than_minutes=10)).total == 1

    new_owner = await queue.claim("w-new")
    assert new_owner is not None
    assert new_owner.locked_by == "w-new"

    # Новый владелец реально доводит задачу до конца — игрок получает и прогресс,
    # и результат.
    await run_job(new_owner, deps)
    assert (await job_status(db_factory, jid)) == "done"
    sent_after_new_owner = len(fake_sender.sent)
    assert sent_after_new_owner >= 1  # результат точно отправлен

    # Зомби "оживает" уже ПОСЛЕ этого и доигрывает свою устаревшую попытку той
    # же станции по своей копии `job` (`stale_job`, взятой ДО reap()). `run_job`
    # не бросает исключение наружу (фенсинг проглочен внутри неё) — но и не
    # имеет права отправить игроку второй экземпляр результата (или прогресса),
    # ни переписать payload нового владельца.
    await run_job(stale_job, deps)

    async with db_factory() as session:
        row = await session.get(Job, jid)
        assert row is not None
        assert row.status == "done"  # не тронуто зомби
        assert row.locked_by == "w-new"  # владение нового воркера не тронуто

    # Дубль НЕ отправлен — зомби остановлен на первой же попытке связаться с
    # игроком (`_send_idempotent` увидела чужого текущего владельца в БД ДО
    # вызова `Sender.send()`), список отправленного не вырос ни на одно сообщение.
    assert len(fake_sender.sent) == sent_after_new_owner


@requires_fixtures
async def test_finish_fenced_does_not_complete_job_with_stale_worker_id(db_factory, queue, deps):
    """Восстанавливает гарантию, которую `test_stale_worker_cannot_complete_
    reclaimed_job` больше не задевает (fix round 2, Item 1): `_finish_fenced`
    обязана передавать `job.locked_by` в `deps.queue.complete()`, и когда он
    не совпадает с текущим владельцем строки, переход обязан быть отклонён —
    не только "какой-то другой механизм остановил зомби раньше", а именно
    ЭТА конкретная передача параметра. Юнит на `_finish_fenced` напрямую, в
    обход всей станции и `run_job`: `stale_job.locked_by` заведомо не тот, что
    сейчас в `jobs.locked_by` (задачу успел подхватить кто-то другой).
    """
    player_id, session_id = await _make_scope(db_factory)
    jid = await enqueue_deep_dive(queue, "неважно-для-этого-теста", player_id=player_id, session_id=session_id)
    real_owner = await queue.claim("w-real")
    assert real_owner is not None
    assert real_owner.locked_by == "w-real"

    # Не настоящая захваченная задача — тот же `id`, но заведомо чужой
    # `locked_by`: `_finish_fenced` смотрит только на эти два поля `job`.
    stale_job = Job(id=jid, locked_by="w-stale")

    completed = await pipeline_module._finish_fenced(deps, stale_job, outcome="complete")

    assert completed is False  # переход отклонён фенсингом, не притворился успешным
    async with db_factory() as session:
        row = await session.get(Job, jid)
        assert row is not None
        assert row.status == "running"  # НЕ done — с чужим worker_id завершить нельзя
        assert row.locked_by == "w-real"  # владение настоящего воркера не тронуто


# --- deep_dive: тоже через процессный пул и тоже с общим кэшем --------------------


@requires_fixtures
def _call_with_pid(fn, args):
    """Функция верхнего уровня (не замыкание — обязана быть пиклимой для
    настоящего `ProcessPoolExecutor`): оборачивает вызываемое и возвращает
    `os.getpid()` вместе с результатом (fix round 2, Item 3) — единственный
    надёжный сигнал "это реально выполнилось в другом процессе", который не
    подделать случайно совпавшим числом вызовов `CalcCacheRepo` до/после.
    """
    return os.getpid(), fn(*args)


class _PidCapturingExecutor:
    """Оборачивает настоящий `ProcessPoolExecutor`: делегирует расчёт ему как
    есть, но перехватывает PID процесса, который РЕАЛЬНО его выполнил.
    Инлайн-выполнение (или `ThreadPoolExecutor`, дефолт `run_in_executor(None,
    ...)` при `process_pool=None`) делит PID с этим тестовым процессом —
    отдельные потоки, не отдельные процессы; отдельный PID даёт только
    настоящий отдельный процесс, а его подделать конструкцией теста нельзя.
    """

    def __init__(self, real_pool: ProcessPoolExecutor) -> None:
        self._real_pool = real_pool
        self.worker_pid: int | None = None

    def submit(self, fn, *args, **kwargs):
        inner_future = self._real_pool.submit(_call_with_pid, fn, args)
        outer_future: Future = Future()

        def _on_done(f: Future) -> None:
            try:
                pid, result = f.result()
            except BaseException as exc:  # noqa: BLE001 — прокинуть как есть
                outer_future.set_exception(exc)
                return
            self.worker_pid = pid
            outer_future.set_result(result)

        inner_future.add_done_callback(_on_done)
        return outer_future


@requires_fixtures
async def test_deep_dive_participates_in_shared_calc_cache(
    db_factory, fake_sender, queue, deps, monkeypatch
):
    """fix round 1, Important 2 (calc_cache-половина находки): `deep_dive` обязан
    читать/писать `calc_cache` тем же путём, что и `hh_scan`. `test_hh_scan_end_
    to_end` доказывает рост таблицы количественно — на реальных 146 руках Монте-
    Карло точка гарантированно встретится; одна случайно выбранная рука `deep_
    dive` такой гарантии не даёт (может целиком закрыться дешёвым правилом зоны,
    ни разу не позвав `_model_equity`). Здесь — поведенческая проверка вместо
    количественной: `CalcCacheRepo.get_all`/`.upsert_many` реально вызваны на
    пути вычисления (`existing is None`), независимо от того, нашлось ли что
    считать по Монте-Карло именно в этой раздаче.

    **fix round 2, Item 3.** Одних счётчиков вызовов `CalcCacheRepo` было
    недостаточно: те вызовы происходят ДО/ПОСЛЕ `run_in_executor`, не внутри
    него, — они совпали бы по числу и если бы `_analyze_hand_with_cache`
    считался инлайн, без какого-либо исполнителя вовсе (замени `process_pool`
    на `None` мысленно — тест остался бы зелёным, пока луп события блокируется
    заново, ровно тот дефект, который чинил Important 2). `_PidCapturingExecutor`
    добавляет позитивный сигнал: PID процесса, реально выполнившего расчёт,
    обязан отличаться от PID этого тестового процесса.
    """
    player_id, session_id = await _make_scope(db_factory)
    jid, _raw = await _seed_one_hand_deep_dive_job(
        db_factory, queue, player_id=player_id, session_id=session_id
    )

    calls = {"get_all": 0, "upsert_many": 0}
    real_get_all = pipeline_module.CalcCacheRepo.get_all
    real_upsert_many = pipeline_module.CalcCacheRepo.upsert_many

    async def _spy_get_all(self, prefix):
        calls["get_all"] += 1
        return await real_get_all(self, prefix)

    async def _spy_upsert_many(self, prefix, entries):
        calls["upsert_many"] += 1
        return await real_upsert_many(self, prefix, entries)

    monkeypatch.setattr(pipeline_module.CalcCacheRepo, "get_all", _spy_get_all)
    monkeypatch.setattr(pipeline_module.CalcCacheRepo, "upsert_many", _spy_upsert_many)

    assert deps.process_pool is not None
    pid_executor = _PidCapturingExecutor(deps.process_pool)
    pid_deps = replace(deps, process_pool=pid_executor)

    job = await queue.claim("w1")
    assert job is not None
    await run_job(job, pid_deps)

    assert (await job_status(db_factory, jid)) == "done"
    assert calls["get_all"] == 1  # прочитан общий кэш перед расчётом
    assert calls["upsert_many"] == 1  # досчитанное записано обратно
    assert pid_executor.worker_pid is not None  # расчёт реально отправлен в исполнитель
    assert pid_executor.worker_pid != os.getpid()  # и выполнен в ДРУГОМ процессе, не инлайн


# --- транзакция: закрыта ДО долгого исполнителя, не держится через него -----------


@requires_fixtures
async def test_hh_scan_closes_transaction_before_executor_call(
    db_factory, fake_sender, queue, process_pool
):
    """fix round 1, Important 3: транзакция, открытая чтением `calc_cache`, обязана
    быть закрыта ДО того, как `run_in_executor` займёт до `_JOB_DEADLINE_S["hh_
    scan"]` секунд снаружи корутины — иначе соединение простаивает "idle in
    transaction" всё это время (блокирует autovacuum, а под `idle_in_transaction_
    session_timeout` соединение обрывается и уносит с собой уже готовый результат
    на `upsert_many`). Проверка — не по побочным эффектам и не по времени: прямой
    перехват момента, когда корутина отдаёт работу процессному пулу, и синхронная
    проверка `AsyncSession.in_transaction()` ИМЕННО в этот момент — той самой
    сессии, что использует `_run_hh_scan`, перехваченной через `db_factory`.
    """
    player_id, session_id = await _make_scope(db_factory)
    tournament_id, _raw_hands = await _seed_checkpointed_hands(
        db_factory, session_id=session_id, source_file=FIXTURE_DAILY, n=3
    )
    jid = await queue.enqueue(
        type="hh_scan",
        player_id=player_id,
        session_id=session_id,
        payload={
            "source_file": str(FIXTURE_DAILY),
            "tournament_id": tournament_id,
            "hands_saved": True,
        },
    )

    captured_sessions: list[AsyncSession] = []

    def _spy_db_factory_fn() -> AsyncSession:
        session = db_factory()
        captured_sessions.append(session)
        return session

    # `async_sessionmaker.__call__` умеет больше, чем эта функция (kwargs на
    # переопределение параметров сессии) — здесь используется только базовый
    # вызов без аргументов, ровно так, как это делает `_run_hh_scan`/`JobsQueue`.
    spy_db_factory = cast("async_sessionmaker[AsyncSession]", _spy_db_factory_fn)

    class _SpyExecutor:
        def __init__(self, real_pool):
            self._real_pool = real_pool
            self.in_transaction_at_submit: bool | None = None

        def submit(self, fn, *args, **kwargs):
            # На момент постановки задачи в пул сессия `_run_hh_scan` уже
            # создана (`captured_sessions` непусто) — синхронная проверка её
            # состояния прямо здесь, до того как исполнитель реально запустится.
            if captured_sessions:
                self.in_transaction_at_submit = captured_sessions[-1].in_transaction()
            return self._real_pool.submit(fn, *args, **kwargs)

    spy_executor = _SpyExecutor(process_pool)
    spy_queue = JobsQueue(spy_db_factory)
    spy_deps = Deps(
        db_factory=spy_db_factory,
        queue=spy_queue,
        sender=fake_sender,
        # `LLM`/`PgLimiter` требуют настоящий `async_sessionmaker` (читают
        # `.kw["bind"]` в конструкторе); шпион тут не нужен — за транзакцией
        # следит сам тест, а модель подменена двойником.
        llm=LLM(_TEST_CFG, db_factory, model_override=TestModel()),
        process_pool=spy_executor,  # type: ignore[arg-type]
    )

    job = await spy_queue.claim("w1")
    assert job is not None
    await run_job(job, spy_deps)

    assert (await job_status(db_factory, jid)) == "done"
    assert spy_executor.in_transaction_at_submit is False


async def test_a_failed_agent_turn_does_not_speak_of_a_hand(
    db_factory, fake_sender, queue, deps, monkeypatch
):
    """Провал хода агента говорит о вопросе, провал разбора — о раздаче."""
    player_id, session_id = await _make_scope(db_factory)
    jid = await queue.enqueue(
        type="agent", player_id=player_id, session_id=session_id, payload={"text": "синт"}
    )

    async def _boom(*args: object, **kwargs: object) -> None:
        raise RuntimeError("синтетический сбой")

    monkeypatch.setattr(pipeline_module, "_dispatch", _boom)
    job = await queue.claim("w1")
    assert job is not None
    await run_job(job, deps)

    assert (await job_status(db_factory, jid)) == "failed"
    assert fake_sender.sent[-1].text.startswith("Не получилось ответить на вопрос:")


# --- дедлайн задачи: зависшая станция не висит вечно -------------------------------


@requires_fixtures
async def test_job_deadline_bounds_a_stuck_station(
    db_factory, fake_sender, queue, deps, monkeypatch
):
    """Контроллерский рулинг задачи 18, п.3: станция, которая не укладывается в
    `_JOB_DEADLINE_S`, не виснет до конца жизни воркера. `_dispatch` подменён на
    функцию, спящую 5 секунд, дедлайн урезан до 0.05с — `run_job` обязан
    вернуться на порядок быстрее (единицы, не секунды), пройдя ту же
    attempts-политику, что и обычное исключение (`asyncio.TimeoutError` ловится
    тем же `except`, что и любой другой сбой станции).
    """
    player_id, session_id = await _make_scope(db_factory)
    jid, _raw = await _seed_one_hand_deep_dive_job(
        db_factory, queue, player_id=player_id, session_id=session_id
    )
    async with db_factory() as session:
        await session.execute(text("UPDATE jobs SET max_attempts = 1 WHERE id = :id"), {"id": jid})
        await session.commit()

    monkeypatch.setitem(pipeline_module._JOB_DEADLINE_S, "deep_dive", 0.05)

    async def _hangs(*args: object, **kwargs: object) -> None:
        await asyncio.sleep(5)

    monkeypatch.setattr(pipeline_module, "_dispatch", _hangs)

    job = await queue.claim("w1")
    assert job is not None

    started = time.monotonic()
    await run_job(job, deps)
    elapsed = time.monotonic() - started

    assert elapsed < 2.0  # дедлайн реально оборвал 5-секундное ожидание
    assert (await job_status(db_factory, jid)) == "failed"
    assert "Не получилось разобрать" in fake_sender.sent[-1].text


# --- логирование: одна настройка на процесс маршрутизирует и лимитер --------------


def test_configure_logging_routes_limiter_warnings_through_structlog():
    """Контроллерский рулинг задачи 18, п.4: `platform/limiter.py` (задача 16)
    зовёт stdlib `logging.getLogger(__name__).warning(...)` — `configure_logging()`
    обязана сделать так, чтобы эта запись ДЕЙСТВИТЕЛЬНО прошла через тот же
    форматтер, что и структлог-события воркера, а не просто "не упасть при
    вызове". Без реальной проверки текста на выходе `logging.lastResort`
    (дефолтный обработчик stdlib logging, который печатает WARNING+ голым
    текстом в stderr, если рут не настроен) прошёл бы незамеченным — здесь
    вывод перехвачен в `io.StringIO()` (не в реальный `stderr`), поэтому если
    маршрутизация не настроена, `buf` останется пустым и тест покраснеет.
    """
    buf = io.StringIO()
    configure_logging(stream=buf)
    try:
        logging.getLogger("harness.platform.limiter").warning("лимитер: слот занят дольше обычного")
    finally:
        # Не оставляем рут сконфигурированным в JSON-на-StringIO для остальных
        # тестов сессии — тот же принцип, что и явный teardown фикстур.
        logging.getLogger().handlers = []

    output = buf.getvalue()
    assert "лимитер: слот занят дольше обычного" in output
    assert "warning" in output.lower()  # уровень добавлен структлог-процессором


def test_configure_logging_renders_real_tracebacks():
    """Fix round 2 задачи 19: в логе обязан быть ТРЕЙСБЕК, а не repr исключения.

    Дефект, который тут пришпилен, глазами не читался — цепочка процессоров
    выглядела законченной, а на выходе были три разных огрызка: `exc_info=exc`
    рендерился как `"RuntimeError('...')"` (без места падения), `.exception()`
    — как `"exc_info": true` (исключения нет вовсе), stdlib-путь — как
    `"<traceback object at 0x...>"`. Под это попадали ВСЕ пути отказа продукта,
    и в первый настоящий сбой в проде мы бы узнали только сам факт сбоя.

    Проверяются все три формы вызова, потому что рендерились они по-разному, и
    ищется имя функции из трейсбека (`_raise_for_log`) — именно оно отличает
    настоящий трейсбек от repr, который тоже содержит и текст, и класс ошибки.
    """
    buf = io.StringIO()
    configure_logging(stream=buf)
    log = structlog.get_logger("тест")
    try:
        for emit in (
            lambda exc: log.error("structlog_exc_info", exc_info=exc),
            lambda exc: log.exception("structlog_exception"),
            lambda exc: logging.getLogger("harness.platform.limiter").exception("stdlib"),
        ):
            try:
                _raise_for_log()
            except RuntimeError as exc:
                emit(exc)
    finally:
        logging.getLogger().handlers = []

    lines = [line for line in buf.getvalue().splitlines() if line.strip()]
    assert len(lines) == 3
    for line in lines:
        record = json.loads(line)
        assert "Traceback (most recent call last)" in record["exception"]
        assert "_raise_for_log" in record["exception"], "repr вместо трейсбека"
        assert "падение станции" in record["exception"]
        # Локали в лог не попадают (`format_exc_info`, не `dict_tracebacks` с
        # `show_locals=True`): в них лежало бы содержимое hand history игрока.
        assert "приватное_содержимое_руки" not in line


def test_configure_logging_muzzles_http_clients_that_log_urls():
    """Живая приёмка 2026-09-05: секрет в логе воркера.

    `httpx` на уровне INFO печатает URL запроса ЦЕЛИКОМ, а Bot API адресуется как
    `https://api.telegram.org/bot<ТОКЕН>/sendMessage` — токен бота лежит в пути.
    Строка `HTTP Request: POST ...` ушла в лог первого же реального прогона.
    Настройка логирования обязана глушить `httpx`/`httpcore` до WARNING.

    Уровни сбрасываются В НАЧАЛЕ теста: без этого он проходил бы и после отката
    правки — уровень, выставленный `configure_logging()` в другом тесте сессии,
    остаётся на глобальном логгере и делал бы проверку зелёной по инерции.
    Проверяется не только уровень, но и то, что запись действительно не
    напечаталась: уровень — механизм, пустой `buf` — само требование.
    """
    for name in ("httpx", "httpcore"):
        logging.getLogger(name).setLevel(logging.NOTSET)

    buf = io.StringIO()
    configure_logging(stream=buf)
    try:
        for name in ("httpx", "httpcore"):
            assert logging.getLogger(name).getEffectiveLevel() >= logging.WARNING
            logging.getLogger(name).info(
                "HTTP Request: POST https://api.telegram.org/botНЕ-ДОЛЖЕН-БЫТЬ-В-ЛОГЕ/sendMessage"
            )
        assert buf.getvalue() == "", "URL с токеном напечатан"
    finally:
        logging.getLogger().handlers = []


# --- round 5: строка traces под llm_calls, честная зона, отказ без утечек -----------


class _Out(BaseModel):
    text: str


def _point(*, dp_index: int, zone: Zone) -> PointVerdict:
    """Точка решения нужной зоны — минимальная валидная форма контракта
    (`assumption` обязателен ровно при `assuming`, см. `PointVerdict`).
    """
    return PointVerdict(
        dp_index=dp_index,
        street=Street.PREFLOP,
        spot=SpotKind.PUSHFOLD_UNOPENED,
        zone=zone,
        action_taken="fold",
        best_action="shove",
        ev_diff_bb=-1.5,
        assumption=(
            None
            if zone is Zone.STRICT
            else Assumption(range=Range(weights={"AA": 1.0}), source="model:test")
        ),
    )


async def test_llm_call_from_inside_a_job_has_a_trace_row_to_reference(db_factory, queue, deps):
    """Round 5, Item D: `llm_calls.trace_id` — FK NOT NULL на `traces`, а строка
    `traces` писалась только в `flush()`, то есть В КОНЦЕ попытки. Любая станция,
    позвавшая `deps.llm(...)`, ложилась нарушением внешнего ключа на ПЕРВОМ же
    вызове. Держалось это лишь тем, что станции v1-HH модель не зовут вовсе
    (`grep 'deps\\.llm' src/harness/worker/` — пусто); первый же вызов модели из
    станции упёрся бы в это сразу.

    Тест зовёт фасад из джоб-подобного контекста — изнутри `_dispatch`, с тем
    самым `trace`, который завёл `run_job`, — то есть ровно так, как это будет
    делать станция. Против прежнего порядка он падает с `ForeignKeyViolationError`.
    """
    player_id, session_id = await _make_scope(db_factory)
    jid = await queue.enqueue(
        type="deep_dive", player_id=player_id, session_id=session_id, payload={"hand_no": "X"}
    )

    seen_trace_ids: list[int] = []

    async def fake_dispatch(job, deps_, trace, started_at):
        seen_trace_ids.append(trace.trace_id)
        await deps_.llm("verdict_text", _Out, prompt="скажи привет", trace_id=trace.trace_id)

    llm = LLM(_TEST_CFG, db_factory, model_override=TestModel())
    job = await queue.claim("w1")
    assert job is not None
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pipeline_module, "_dispatch", fake_dispatch)
        await run_job(job, replace(deps, llm=llm))

    assert (await job_status(db_factory, jid)) == "done", "вызов модели не должен ломать задачу"
    async with db_factory() as session:
        rows = (
            await session.execute(text("SELECT trace_id, status FROM llm_calls ORDER BY id"))
        ).all()
    assert [r.status for r in rows] == ["ok"]
    assert [r.trace_id for r in rows] == seen_trace_ids  # ссылается на трейс ЭТОЙ попытки
    assert await count(db_factory, "traces") == 1  # одна строка на попытку, не две


async def test_trace_row_survives_a_crashed_attempt_and_is_not_duplicated(db_factory, queue, deps):
    """Обратная сторона Item D: строка `traces` заводится в начале, а `flush()`
    её ОБНОВЛЯЕТ. Значит (а) провалившаяся попытка по-прежнему оставляет
    диагностический след — свойство, ради которого `flush` вообще звался в
    `finally`, — и (б) вторая строка на ту же попытку не появляется.
    """
    player_id, session_id = await _make_scope(db_factory)
    await queue.enqueue(
        type="deep_dive", player_id=player_id, session_id=session_id, payload={"hand_no": "X"}
    )

    async def exploding_dispatch(job, deps_, trace, started_at):
        async with trace.span("analyze"):
            raise RuntimeError("станция упала")

    job = await queue.claim("w1")
    assert job is not None
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pipeline_module, "_dispatch", exploding_dispatch)
        await run_job(job, deps)

    async with db_factory() as session:
        rows = (await session.execute(text("SELECT spans FROM traces"))).scalars().all()
    assert len(rows) == 1
    assert [span["name"] for span in rows[0]] == ["analyze"]
    assert "станция упала" in rows[0][0]["error"]


async def test_run_job_swallows_a_failure_of_the_queue_transition(db_factory, queue, deps):
    """Round 5, Item E: `run_job` обещала «никогда не бросает исключение наружу»,
    но `_finish_fenced` ловит только `JobPreconditionFailed` — `LookupError` или
    ошибка SQLAlchemy из `complete()`/`fail()` улетали в цикл воркера. То же
    касалось `trace.flush()` в `finally`: ввод-вывод в БД вообще без `try`.

    Здесь ломается `queue.complete` — самая узкая имитация того же класса сбоя.
    Требование: `run_job` возвращается молча (с логом), цикл воркера жив.
    """
    player_id, session_id = await _make_scope(db_factory)
    await queue.enqueue(
        type="deep_dive", player_id=player_id, session_id=session_id, payload={"hand_no": "X"}
    )

    async def ok_dispatch(job, deps_, trace, started_at):
        return None

    async def broken_complete(*args: object, **kwargs: object) -> None:
        raise LookupError("задача исчезла из БД между станцией и завершением")

    job = await queue.claim("w1")
    assert job is not None
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(pipeline_module, "_dispatch", ok_dispatch)
        mp.setattr(JobsQueue, "complete", broken_complete)
        await run_job(job, deps)  # красный до Item E: LookupError улетал сюда


def test_public_failure_reason_does_not_dress_up_a_plain_key_error():
    """Round 5, Item I: `_PUBLIC_FAILURE_REASONS` ключевался на `LookupError` —
    предке `KeyError` и `IndexError`. Промах по словарю (`payload["hand_no"]`,
    `_STATION_TEXT[station]`, любой `dict` внутри парсера) выдавал игроку
    уверенное и конкретное «не нашли нужные данные по этой раздаче» про совсем
    другую поломку. Набор причин верен, ключ был неверен.
    """
    generic = "внутренняя ошибка сервиса"
    assert _public_failure_reason(KeyError("hand_no")) == generic
    assert _public_failure_reason(IndexError("ranked[0]")) == generic
    assert _public_failure_reason(FileNotFoundError("/data/hh/abc.txt")) == generic
    # Доменные исключения — по-прежнему свои конкретные причины.
    assert _public_failure_reason(HandDataMissing("рука не найдена")) == (
        "не нашли нужные данные по этой раздаче"
    )
    assert _public_failure_reason(SourceFileUnavailable("файл не прочитан")) == (
        "файл раздач недоступен"
    )


def test_hand_zone_says_nothing_when_nothing_was_judged():
    """Round 5, Item H: `zone = ... if result.ranked else Zone.STRICT` ставил самую
    уверенную подпись продукта под сообщением «точек с вердиктом нет». CLAUDE.md
    разрешает `strict` только там, где вывод не опирается на угаданный диапазон —
    а вывода тут нет вообще, значит нет и зоны.
    """
    result = AnalysisResult(hand_no="TM1", points=[], ranked=[])
    assert _hand_zone(result) is None
    msg = hand_analysis_msgs(
        result, _postflop_hand(), 3, None, 1, 5, replay=hand_replay(_postflop_hand())
    )[0]
    assert "зона:" not in msg.text
    assert "строго" not in msg.text


def test_hand_zone_is_the_weakest_of_all_judged_points_not_the_first():
    """Вторая половина Item H: зона бралась у ПЕРВОЙ точки `ranked`, поэтому шапка
    «зона: строго» могла стоять над строками, каждая из которых помечена «(по
    модели диапазонов)». Слабейшее звено определяет, чему можно верить.
    """
    strict_point = _point(dp_index=0, zone=Zone.STRICT)
    assuming_point = _point(dp_index=1, zone=Zone.ASSUMING)

    mixed = AnalysisResult(hand_no="TM1", points=[strict_point, assuming_point], ranked=[0, 1])
    assert _hand_zone(mixed) is Zone.ASSUMING
    hand = _postflop_hand()
    assert "зона: предполагая" in hand_analysis_msgs(
        mixed, hand, 1, _hand_zone(mixed), 1, 5, replay=hand_replay(hand)
    )[0].text

    all_strict = AnalysisResult(hand_no="TM1", points=[strict_point], ranked=[0])
    assert _hand_zone(all_strict) is Zone.STRICT
    assert "зона: строго" in hand_analysis_msgs(
        all_strict, hand, 1, _hand_zone(all_strict), 1, 5, replay=hand_replay(hand)
    )[0].text

    # Незасуженные точки на зону руки не влияют — судится только `ranked`.
    unranked_assuming = AnalysisResult(
        hand_no="TM1", points=[strict_point, assuming_point], ranked=[0]
    )
    assert _hand_zone(unranked_assuming) is Zone.STRICT


def test_a_proven_river_fold_puts_its_zone_in_the_status_line():
    """Точка без цены, но с названной линией, подписывается зоной — иначе вывод
    стоял бы под сообщением без единой пометки доверия, хотя он именно строгий:
    перебор борда диапазона не угадывает.
    """
    from harness.contracts import RIVER_CALL_DETAIL

    river = PointVerdict(
        dp_index=1,
        street=Street.RIVER,
        spot=SpotKind.POSTFLOP,
        zone=Zone.STRICT,
        action_taken="call",
        best_action="fold",
        ev_diff_bb=0.0,
        detail={
            RIVER_CALL_DETAIL: {
                "pot_before": 398_000,
                "to_call": 169_000,
                "required_equity": 0.298,
                "min_value_combos": 701,
                "bluffs_needed_min_value": 215.0,
                "bluff_share": 0.234,
                "fold_proven": True,
            }
        },
    )
    result = AnalysisResult(hand_no="TM1", points=[river], ranked=[])
    assert _hand_zone(result) is Zone.STRICT
    assert (
        "зона: строго"
        in hand_analysis_msgs(
            result, _postflop_hand(), 1, _hand_zone(result), 1, 5,
            replay=hand_replay(_postflop_hand()),
        )[0].text
    )

    # Та же точка без доказательства линии не называет — и зоне взяться неоткуда.
    unproven = river.model_copy(update={"best_action": ""})
    assert _hand_zone(AnalysisResult(hand_no="TM1", points=[unproven], ranked=[])) is None


# --- станция analyze: числа и картинки диапазонов -----------------------------------


async def _seed_hands_and_pick_a_judged_one(
    db_factory, *, session_id: int, n: int
) -> tuple[str, AnalysisResult]:
    """Разложить `n` раздач чекпоинтами и вернуть первую, у которой ЕСТЬ вердикт.

    Судимая точка есть не у каждой раздачи: постфлоп и префлоп вне пуш-фолда
    цены не получают, и тест про вердикт на такой раздаче молча проверял бы
    пустоту.
    """
    _tournament_id, raw_hands = await _seed_checkpointed_hands(
        db_factory, session_id=session_id, source_file=FIXTURE_DAILY, n=n
    )
    async with db_factory() as session:
        hands_repo = HandsRepo(session)
        for raw in raw_hands:
            hand = await hands_repo.find_by_hand_no(session_id, raw.hand_no)
            assert hand is not None and hand.enriched is not None
            result = analyze_hand(hand.enriched)
            if result.ranked:
                return raw.hand_no, result
    raise AssertionError(f"среди первых {n} раздач фикстуры нет ни одной с вердиктом")


async def _seed_hands_and_pick_an_assuming_one(
    db_factory, *, session_id: int, n: int
) -> tuple[str, AnalysisResult]:
    """Первая раздача, у которой есть точка с ДОПУЩЕНИЕМ о диапазоне оппонента.

    Только у таких точек есть что рисовать: матрица показывает допущение, на
    которое опирается вывод в зоне «предполагая» (`_render_ranges`).
    """
    _tournament_id, raw_hands = await _seed_checkpointed_hands(
        db_factory, session_id=session_id, source_file=FIXTURE_DAILY, n=n
    )
    async with db_factory() as session:
        hands_repo = HandsRepo(session)
        for raw in raw_hands:
            hand = await hands_repo.find_by_hand_no(session_id, raw.hand_no)
            assert hand is not None and hand.enriched is not None
            result = analyze_hand(hand.enriched)
            if any(result.points[i].assumption is not None for i in result.ranked):
                return raw.hand_no, result
    raise AssertionError(f"среди первых {n} раздач фикстуры нет точки с допущением")


def _all_texts(sender: FakeSender) -> list[str]:
    """Всё, что игрок увидел: и отправленное, и вписанное правкой сообщения."""
    return [msg.text for msg in sender.sent] + [msg.text for _msg_id, msg in sender.edits]


def _stub_verdict_llm(db_factory, reply: dict[str, object]) -> LLM:
    """Фасад с фиксированным ответом модели — тот же приём, что `TestModel` выше,
    но ответ задаёт тест, а не генератор PydanticAI."""

    def _reply(messages, info: AgentInfo) -> ModelResponse:
        assert info.output_tools
        return ModelResponse(
            parts=[ToolCallPart(info.output_tools[0].name, reply)]
        )

    return LLM(_TEST_CFG, db_factory, model_override=FunctionModel(_reply))


def test_the_payload_carries_parse_mode_when_the_message_has_markup():
    """Разбор с блоком «Что было» едет в HTML; без этого поля Bot API показал
    бы `<b>` и `&amp;` буквально. Без разметки поля нет — как и раньше."""
    assert _payload(Msg(text="x", parse_mode="HTML"), chat_id=1)["parse_mode"] == "HTML"
    assert "parse_mode" not in _payload(Msg(text="x"), chat_id=1)


@requires_fixtures
async def test_the_range_images_are_saved_without_any_model(
    db_factory, fake_sender, queue, deps, tmp_path
):
    """Картинки диапазонов — выход кода, и модели в разборе раздачи больше нет.

    Раздача берётся та, у которой есть точка с допущением: только у таких точек
    есть что рисовать (`_render_ranges`). Если в первых раздачах файла её нет,
    тест проверяет вторую половину утверждения — что разбор всё равно сохранён,
    а список картинок пуст, а не потерян.
    """
    player_id, session_id = await _make_scope(db_factory)
    jid, _raw = await _seed_one_hand_deep_dive_job(
        db_factory, queue, player_id=player_id, session_id=session_id
    )

    job = await queue.claim("w1")
    assert job is not None
    await run_job(job, replace(deps, data_dir=tmp_path))

    assert (await job_status(db_factory, jid)) == "done"
    async with db_factory() as session:
        hand = await HandsRepo(session).find_by_hand_no(session_id, _raw.hand_no)
        assert hand is not None
        record = await AnalysesRepo(session).get_by_hand(hand.id)
    assert record is not None
    assert record.verdict_text is None
    assert record.range_images is not None, "список картинок обязан быть записан"
    for path in record.range_images:
        assert Path(path).exists(), "нарисованная картинка обязана лежать на диске"


# --- задача 22: станция скриншота --------------------------------------------


def _screenshot_raw():
    """Настоящая рука из адаптера, а не сшитая руками: то же чтение, что в его тестах."""
    from tests.test_vision_adapter import HERO_NICK, export_reading

    raw, _checks = reading_to_raw(
        export_reading(), hero_nickname=HERO_NICK, source_ref="screenshot"
    )
    return raw


def _outcome(raw=None, checks=(), refusal=None, hops=(), hand_in_progress=False):
    from harness.parsers.vision_adapter import VisionOutcome

    return VisionOutcome(
        raw=raw,
        checks=list(checks),
        hops=list(hops),
        refusal=refusal,
        hand_in_progress=hand_in_progress,
    )


async def _enqueue_screenshot(queue, tmp_path, *, player_id: int, session_id: int) -> int:
    image = tmp_path / "screen.img"
    image.write_bytes(b"\x89PNG\r\n\x1a\n synthetic")
    return await queue.enqueue(
        type="screenshot_analyze",
        player_id=player_id,
        session_id=session_id,
        payload={"image_file": str(image), "image_hash": "abc123"},
    )


async def _with_nickname(db_factory, player_id: int) -> None:
    async with db_factory() as session:
        await PlayersRepo(session).set_gg_nickname(player_id, "screen_nick")
        await session.commit()


def _stub_vision(monkeypatch, *outcomes):
    """Подменить адаптер: станция проверяется на оркестрации, не на качестве чтения.

    Качество чтения — этаж 2 EVALS.md, и меряет его `eval_runner vision` по
    настоящим скринам; здесь важно только то, что станция делает с результатом.
    """
    calls: list[dict] = []
    queued = list(outcomes)

    async def fake(llm, image, **kwargs):
        calls.append(kwargs)
        return queued.pop(0)

    monkeypatch.setattr("harness.worker.pipeline.vision_extract", fake)
    return calls


async def test_a_clean_screenshot_goes_all_the_way_to_a_verdict(
    deps, queue, db_factory, fake_sender, tmp_path, monkeypatch
):
    player_id, session_id = await _make_scope(db_factory)
    await _with_nickname(db_factory, player_id)
    calls = _stub_vision(monkeypatch, _outcome(raw=_screenshot_raw()))
    await _enqueue_screenshot(queue, tmp_path, player_id=player_id, session_id=session_id)

    job = await queue.claim("w1")
    assert job is not None
    await run_job(job, deps)

    assert calls and calls[0]["gg_nickname"] == "screen_nick"
    async with db_factory() as session:
        status = (await session.get(Job, job.id)).status
        hands = (await session.execute(text("select id, raw from hands"))).all()
    assert status == "done"
    assert len(hands) == 1
    assert fake_sender.sent  # разбор дошёл до игрока


async def test_a_screen_that_is_not_a_hand_is_refused_and_the_job_is_done(
    deps, queue, db_factory, fake_sender, tmp_path, monkeypatch
):
    """Отказ модели — законный исход, а не сбой: задача закрывается, а не падает."""
    player_id, session_id = await _make_scope(db_factory)
    await _with_nickname(db_factory, player_id)
    _stub_vision(monkeypatch, _outcome(refusal="это лобби турнира"))
    await _enqueue_screenshot(queue, tmp_path, player_id=player_id, session_id=session_id)

    job = await queue.claim("w1")
    assert job is not None
    await run_job(job, deps)

    async with db_factory() as session:
        status = (await session.get(Job, job.id)).status
        hands = (await session.execute(text("select id from hands"))).all()
    assert status == "done"
    assert hands == []
    assert any("лобби" in msg.text for msg in fake_sender.sent)


async def test_a_hand_still_in_progress_never_reaches_the_analysis(
    deps, queue, db_factory, fake_sender, tmp_path, monkeypatch
):
    """Живой стол останавливается на станции чтения, а не разбирается впустую.

    Раньше такой экран проходил конвейер целиком и возвращался отказом по каждой
    точке отдельно (`analysis.preflop.verdict_for`, ветка «решение ещё не
    принято»). Проверяется, что не осталось ни следа: строки в `hands` нет
    (значит, ни нормалайзер, ни движок, ни ядро её не видели), задача закрыта, а
    не подвешена вопросом игроку, и игроку сказано, что прислать вместо этого.
    """
    player_id, session_id = await _make_scope(db_factory)
    await _with_nickname(db_factory, player_id)
    _stub_vision(monkeypatch, _outcome(hand_in_progress=True))
    await _enqueue_screenshot(queue, tmp_path, player_id=player_id, session_id=session_id)

    job = await queue.claim("w1")
    assert job is not None
    await run_job(job, deps)

    async with db_factory() as session:
        status = (await session.get(Job, job.id)).status
        hands = (await session.execute(text("select id from hands"))).all()
    assert status == "done"
    assert hands == []
    assert any("ещё идёт" in msg.text for msg in fake_sender.sent)
    assert not any(msg.buttons for msg in fake_sender.sent)


async def test_a_failed_checksum_asks_the_player_and_frees_the_worker(
    deps, queue, db_factory, fake_sender, tmp_path, monkeypatch
):
    """Спека §8.3: вопрос кнопками, `awaiting_user`, воркер свободен.

    Рука при этом уже сохранена — это чекпоинт, ради которого повторное чтение
    не оплачивается второй раз.
    """
    from harness.contracts import VisionCheck

    player_id, session_id = await _make_scope(db_factory)
    await _with_nickname(db_factory, player_id)
    failed = VisionCheck(name="pot", passed=False, detail="не сошлось", options=["31.95", "30.74"])
    _stub_vision(monkeypatch, _outcome(raw=_screenshot_raw(), checks=[failed]))
    await _enqueue_screenshot(queue, tmp_path, player_id=player_id, session_id=session_id)

    job = await queue.claim("w1")
    assert job is not None
    await run_job(job, deps)

    async with db_factory() as session:
        row = (
            await session.execute(text(f"select status, payload from jobs where id = {job.id}"))
        ).mappings().one()
        hands = (await session.execute(text("select id from hands"))).all()
    assert row["status"] == "awaiting_user"
    assert row["payload"]["escalation_field"] == "pot"
    assert row["payload"]["escalations"] == 1
    assert len(hands) == 1
    asked = next(msg for msg in fake_sender.sent if msg.buttons)
    labels = [btn.text for row_ in asked.buttons for btn in row_]
    assert labels == ["31.95", "30.74", "ввести вручную"]


async def _resume_and_run(queue, deps, monkeypatch, job_id: int) -> None:
    """Продолжить задачу после ответа игрока — с ловушкой на повторное чтение.

    Второе чтение обязано не случиться вовсе: чекпоинт `hands.raw` для того и
    существует, иначе каждый ответ игрока оплачивался бы новым вызовом модели.
    """

    async def never(*args, **kwargs):
        raise AssertionError("станция позвала модель повторно после ответа игрока")

    monkeypatch.setattr("harness.worker.pipeline.vision_extract", never)
    await queue.resume(job_id)
    job = await queue.claim("w2")
    assert job is not None
    await run_job(job, deps)


async def _patch_raw(db_factory, hand_id: int, raw) -> None:
    async with db_factory() as session:
        await HandsRepo(session).replace_raw(hand_id, raw)
        await session.commit()


async def test_an_unresolved_checksum_never_reaches_a_verdict_after_the_answer(
    deps, queue, db_factory, fake_sender, tmp_path, monkeypatch
):
    """Ответ, который подставить было некуда, не превращается в вердикт (R1).

    Возобновлённая задача пропускает чтение и идёт в валидатор — а тот про
    неверную масть ничего не знает: дубля нет, деньги сходятся. Без этой
    проверки игрок получил бы разбор «зона: строго» по спорному чтению, то есть
    тихую ошибку ПОСЛЕ того, как его о ней спросили.
    """
    from harness.contracts import VisionCheck

    player_id, session_id = await _make_scope(db_factory)
    await _with_nickname(db_factory, player_id)
    failed = VisionCheck(
        name="cards", passed=False, detail="не сошлось", options=["Ks Ad", "Kh Ad"], subject="N5"
    )
    raw = _screenshot_raw()
    raw.vision = (raw.vision or VisionMeta()).model_copy(update={"checks": [failed]})
    _stub_vision(monkeypatch, _outcome(raw=raw, checks=[failed]))
    job_id = await _enqueue_screenshot(
        queue, tmp_path, player_id=player_id, session_id=session_id
    )

    first = await queue.claim("w1")
    assert first is not None
    await run_job(first, deps)
    await _resume_and_run(queue, deps, monkeypatch, job_id)

    async with db_factory() as session:
        status = (await session.get(Job, job_id)).status
        analyses = (await session.execute(text("select id from analyses"))).all()
    assert status == "done"
    assert analyses == []  # разбора не было
    assert any("не возьмусь" in msg.text for msg in fake_sender.sent)
    assert any("файл" in msg.text.casefold() for msg in fake_sender.sent)


async def test_a_resolved_checksum_lets_the_verdict_through_without_a_second_reading(
    deps, queue, db_factory, fake_sender, tmp_path, monkeypatch
):
    """Ответ, который код подставил, закрывает проверку — и разбор идёт дальше (R1).

    Обратная половина того же инварианта: гейт обязан пропускать, иначе он не
    предохранитель, а глухая стена.
    """
    from harness.contracts import VisionCheck
    from harness.parsers.vision_adapter import apply_vision_answer

    player_id, session_id = await _make_scope(db_factory)
    await _with_nickname(db_factory, player_id)
    failed = VisionCheck(
        name="cards", passed=False, detail="не сошлось", options=["Tc Th", "Td Th"], subject="N3"
    )
    raw = _screenshot_raw()
    raw.vision = (raw.vision or VisionMeta()).model_copy(update={"checks": [failed]})
    _stub_vision(monkeypatch, _outcome(raw=raw, checks=[failed]))
    job_id = await _enqueue_screenshot(
        queue, tmp_path, player_id=player_id, session_id=session_id
    )

    first = await queue.claim("w1")
    assert first is not None
    await run_job(first, deps)

    async with db_factory() as session:
        hand_id = (await session.get(Job, job_id)).hand_id
    assert hand_id is not None
    async with db_factory() as session:
        stored = (await HandsRepo(session).get(hand_id)).raw
    answered = apply_vision_answer(stored, "cards", "Tc Th", subject="N3")
    assert answered is not None
    await _patch_raw(db_factory, hand_id, answered)

    await _resume_and_run(queue, deps, monkeypatch, job_id)

    async with db_factory() as session:
        status = (await session.get(Job, job_id)).status
        analyses = (await session.execute(text("select id from analyses"))).all()
    assert status == "done"
    assert len(analyses) == 1  # разбор состоялся


async def test_the_cascade_hops_land_in_the_trace(
    deps, queue, db_factory, tmp_path, monkeypatch
):
    """Иначе в трейсе осталось бы «зрение отработало», а где расхождение — нет."""
    from harness.contracts import VisionHop

    player_id, session_id = await _make_scope(db_factory)
    await _with_nickname(db_factory, player_id)
    hops = [
        VisionHop(role="primary", model="cheap", failed_checks=["pot"]),
        VisionHop(role="fallback", model="dear", failed_checks=[]),
    ]
    _stub_vision(monkeypatch, _outcome(raw=_screenshot_raw(), hops=hops))
    await _enqueue_screenshot(queue, tmp_path, player_id=player_id, session_id=session_id)

    job = await queue.claim("w1")
    assert job is not None
    await run_job(job, deps)

    async with db_factory() as session:
        spans = await session.scalar(text("select spans from traces order by id desc limit 1"))
    names = [span["name"] for span in spans]
    assert "vision:primary" in names and "vision:fallback" in names
    primary = next(span for span in spans if span["name"] == "vision:primary")
    assert primary["failed_checks"] == ["pot"]


async def test_the_validator_never_asks_a_question_whose_answer_goes_nowhere(
    deps, queue, db_factory, fake_sender, tmp_path, monkeypatch
):
    """Вопрос про поле, которое код подставить не умеет, — мёртвый (R3).

    Игрок отвечает, ответ ложится в eval-датасет, рука остаётся прежней, и
    следующий проход упирается в то же расхождение. Два таких круга кончались
    отказом после двух «Принял, продолжаю» — то есть трата внимания игрока
    впустую. Такие поля не спрашиваются вовсе.
    """
    player_id, session_id = await _make_scope(db_factory)
    await _with_nickname(db_factory, player_id)
    # Рука с невозможным ходом: валидатор спросит про действия, а подставить
    # ответ по этому полю код не умеет — значит, спрашивать нечего.
    raw = _screenshot_raw()
    raw.actions[0].to_amount = 10 * max(seat.stack for seat in raw.seats)
    _stub_vision(monkeypatch, _outcome(raw=raw))
    job_id = await _enqueue_screenshot(
        queue, tmp_path, player_id=player_id, session_id=session_id
    )

    job = await queue.claim("w1")
    assert job is not None
    await run_job(job, deps)

    async with db_factory() as session:
        row = (await session.get(Job, job_id))
        analyses = (await session.execute(text("select id from analyses"))).all()
    assert row.status == "done"
    assert row.payload.get("escalations") is None  # вопроса не было вовсе
    assert analyses == []
    assert any("не возьмусь" in msg.text for msg in fake_sender.sent)
    assert not any(msg.buttons for msg in fake_sender.sent)


async def test_the_validator_asks_about_the_button_with_the_nicknames_it_read(
    deps, queue, db_factory, fake_sender, tmp_path, monkeypatch
):
    """У вопроса валидатора вариантов нет — их берут из прочитанного (R3).

    Контрольная сумма адаптера сравнивает два прочтения и обоими и отвечает;
    валидатор сравнивает прочтение с правилами покера, и второго прочтения у
    него не бывает. Для кнопки дилера варианты — прочитанные с экрана ники.
    """
    player_id, session_id = await _make_scope(db_factory)
    await _with_nickname(db_factory, player_id)
    raw = _screenshot_raw()
    raw.button_seat = 4  # кнопка не на том месте: блайнды перестают сходиться
    _stub_vision(monkeypatch, _outcome(raw=raw))
    job_id = await _enqueue_screenshot(
        queue, tmp_path, player_id=player_id, session_id=session_id
    )

    job = await queue.claim("w1")
    assert job is not None
    await run_job(job, deps)

    async with db_factory() as session:
        row = await session.get(Job, job_id)
    assert row.status == "awaiting_user"
    assert row.payload["escalation_field"] == "button"
    assert row.payload["escalation_options"] == (raw.vision.hero_candidates if raw.vision else [])
    assert row.payload["escalation_options"]
    asked = next(msg for msg in fake_sender.sent if msg.buttons)
    labels = [btn.text for row_ in asked.buttons for btn in row_]
    assert labels[-1] == "ввести вручную"
    assert len(labels) == len(row.payload["escalation_options"]) + 1
    # Номер задачи в кнопке обязателен — иначе ответ уйдёт в чужую руку (R2).
    assert all(
        btn.callback_data.startswith(f"escalate:{job_id}:button:")
        for row_ in asked.buttons
        for btn in row_
    )


async def test_a_fabricated_showdown_never_reaches_the_player_as_a_strict_verdict(
    deps, queue, db_factory, fake_sender, tmp_path, monkeypatch
):
    """Пометка обязана менять то, что видит игрок, а не только лежать в вердикте.

    Раньше рука с доукомплектованными картами показывала вскрытие, которого
    никто не видел, и подписывалась «зона: строго» — самой уверенной подписью
    продукта (ревью раунда 1, C).
    """
    from harness.engine.validation import _FABRICATED_SHOWDOWN

    player_id, session_id = await _make_scope(db_factory)
    await _with_nickname(db_factory, player_id)
    raw = _screenshot_raw()
    # Карты одного из вскрывшихся не прочитаны — движок доукомплектует их сам.
    raw.showdowns = [entry for entry in raw.showdowns if entry.label != "S5"]
    raw.collected = []  # без строки «Победа» сверка выплат молчит, остаётся пометка
    _stub_vision(monkeypatch, _outcome(raw=raw))
    await _enqueue_screenshot(queue, tmp_path, player_id=player_id, session_id=session_id)

    job = await queue.claim("w1")
    assert job is not None
    await run_job(job, deps)

    async with db_factory() as session:
        enriched = (await HandsRepo(session).get(job.hand_id or 1)).enriched
    assert enriched is not None
    assert _FABRICATED_SHOWDOWN in enriched.verdict.not_checked
    shown = [msg for msg in fake_sender.sent if "Рука" in msg.text]
    assert shown, "разбор до игрока не дошёл"
    assert "зона: строго" not in shown[-1].text
    assert "Проверить на этом экране было нечем" in shown[-1].text


async def test_a_confirmed_pot_that_still_does_not_add_up_never_becomes_a_verdict(
    deps, queue, db_factory, fake_sender, tmp_path, monkeypatch
):
    """Опыт ревьюера целиком (раунд 2, F1): пропущенное анте, подтверждённый банк.

    Модель не прочитала пул анте, строки «Победа» на экране нет, игрок нажал
    «показанный банк». Раньше проверка закрывалась ответом, валидатор проходил
    (сверять выплаты не с чем), и разбор уезжал игроку по руке с анте, равным
    нулю. Теперь ответ, который с вкладами не сходится, спор не закрывает.
    """
    from harness.contracts import VisionCheck
    from harness.parsers.vision_adapter import apply_vision_answer

    player_id, session_id = await _make_scope(db_factory)
    await _with_nickname(db_factory, player_id)

    from tests.test_vision_adapter import HERO_NICK, export_reading

    reading = export_reading(ante_pool_shown=None, winners=[])
    raw, _checks = reading_to_raw(reading, hero_nickname=HERO_NICK, source_ref="screenshot")
    failed = VisionCheck(name="pot", passed=False, detail="не сошлось", options=["31.95", "30.74"])
    raw.vision = (raw.vision or VisionMeta()).model_copy(update={"checks": [failed]})
    _stub_vision(monkeypatch, _outcome(raw=raw, checks=[failed]))
    job_id = await _enqueue_screenshot(
        queue, tmp_path, player_id=player_id, session_id=session_id
    )

    first = await queue.claim("w1")
    assert first is not None
    await run_job(first, deps)

    async with db_factory() as session:
        hand_id = (await session.get(Job, job_id)).hand_id
    assert hand_id is not None
    async with db_factory() as session:
        stored = (await HandsRepo(session).get(hand_id)).raw
    answered = apply_vision_answer(stored, "pot", "31.95")  # игрок подтвердил показанное
    assert answered is not None
    await _patch_raw(db_factory, hand_id, answered)

    await _resume_and_run(queue, deps, monkeypatch, job_id)

    async with db_factory() as session:
        analyses = (await session.execute(text("select id from analyses"))).all()
        status = (await session.get(Job, job_id)).status
    assert analyses == []
    assert status == "done"
    assert any("не возьмусь" in msg.text for msg in fake_sender.sent)


async def test_a_failed_check_the_player_cannot_settle_is_not_asked_about_at_all(
    deps, queue, db_factory, fake_sender, tmp_path, monkeypatch
):
    """Эквити — самая частая непройденная сверка, и ответить на неё нечем (F2).

    Варианты у неё — два процента под вопросом «Карты распознаны верно?», а
    подставить процент в руку код не умеет. Вопрос был бы мёртвым: игрок
    отвечает, рука не меняется, следующий проход упирается в то же расхождение.
    """
    from harness.contracts import VisionCheck

    player_id, session_id = await _make_scope(db_factory)
    await _with_nickname(db_factory, player_id)
    failed = VisionCheck(
        name="equity", passed=False, detail="не сошлось", options=["57.28", "53.40"]
    )
    raw = _screenshot_raw()
    raw.vision = (raw.vision or VisionMeta()).model_copy(update={"checks": [failed]})
    _stub_vision(monkeypatch, _outcome(raw=raw, checks=[failed]))
    job_id = await _enqueue_screenshot(
        queue, tmp_path, player_id=player_id, session_id=session_id
    )

    job = await queue.claim("w1")
    assert job is not None
    await run_job(job, deps)

    async with db_factory() as session:
        row = await session.get(Job, job_id)
        analyses = (await session.execute(text("select id from analyses"))).all()
    assert row.status == "done"
    assert "escalations" not in row.payload  # вопроса не было вовсе
    assert analyses == []
    assert not any(msg.buttons for msg in fake_sender.sent)
    assert any("файл" in msg.text.casefold() for msg in fake_sender.sent)


# --- задача 23: картинки диапазонов доходят до игрока --------------------------


@requires_fixtures
async def test_the_rendered_range_pictures_reach_the_player(
    db_factory, fake_sender, queue, deps, tmp_path
):
    """Хвост задачи 22: PNG рисовались и оставались на диске — теперь уходят.

    Отправляется ровно то, что нарисовано (`analyses.range_images`), и каждая
    картинка идёт со своей подписью. Если у раздачи не оказалось ни одной точки
    с допущением, рисовать нечего — тогда проверяется вторая половина
    утверждения: лишних картинок не отправлено.
    """
    player_id, session_id = await _make_scope(db_factory)
    # Раздача с ДОПУЩЕНИЕМ: рисуются только такие точки (`_render_ranges`), и на
    # раздаче без них тест проверял бы пустоту (та же ловушка, что у теста про
    # текст модели, — см. `_seed_hands_and_pick_a_judged_one`). С 2026-10-03
    # открытие первым от 13bb судит чарт в зоне «строго», и первая точка с
    # допущением в фикстуре — 51-я раздача.
    hand_no, _result = await _seed_hands_and_pick_an_assuming_one(
        db_factory, session_id=session_id, n=60
    )
    jid = await enqueue_deep_dive(queue, hand_no, player_id=player_id, session_id=session_id)

    job = await queue.claim("w1")
    assert job is not None
    await run_job(job, replace(deps, data_dir=tmp_path))

    assert (await job_status(db_factory, jid)) == "done"
    async with db_factory() as session:
        hand = await HandsRepo(session).find_by_hand_no(session_id, hand_no)
        assert hand is not None
        record = await AnalysesRepo(session).get_by_hand(hand.id)
    assert record is not None
    assert record.range_images, "у этой раздачи обязана быть хотя бы одна точка с допущением"
    assert [photo.path for photo in fake_sender.photos] == record.range_images
    for photo in fake_sender.photos:
        assert photo.caption.strip(), "картинка без подписи не говорит, чей это диапазон"


async def test_a_repeated_attempt_does_not_send_the_same_picture_twice(
    db_factory, fake_sender, queue, deps, tmp_path
):
    """Отправленную картинку не отредактировать — поэтому отметка идёт счётчиком.

    Повтор попытки (обычное дело: `reap()` вернул задачу, воркер вошёл в ту же
    станцию) обязан продолжить с непосланной картинки, а не прислать все заново.
    """
    from harness.worker.pipeline import _send_range_photos

    player_id, session_id = await _make_scope(db_factory)
    first = tmp_path / "a.png"
    second = tmp_path / "b.png"
    for path in (first, second):
        path.write_bytes(b"PNG")
    photos = [
        Photo(path=str(first), caption="колл шова: допущение"),
        Photo(path=str(second), caption="пуш-фолд: допущение"),
    ]
    job_id = await queue.enqueue(
        type="deep_dive", player_id=player_id, session_id=session_id, payload={"hand_no": "X"}
    )
    job = await queue.claim("w1")
    assert job is not None and job.id == job_id

    async with db_factory() as session:
        await _send_range_photos(deps, session, job_id, "w1", 777, photos)
        await session.commit()
    assert [photo.path for photo in fake_sender.photos] == [str(first), str(second)]

    async with db_factory() as session:
        await _send_range_photos(deps, session, job_id, "w1", 777, photos)
        await session.commit()
    assert len(fake_sender.photos) == 2, "повтор попытки прислал картинки заново"


async def test_a_repeat_attempt_does_not_send_the_overflow_twice(
    db_factory, fake_sender, queue, deps
):
    """Хвост сырых чисел едет вторым сообщением под СВОИМ ключом.

    Второй `result_message_id` был бы невозможен: ключ один, и повторная попытка
    либо переписала бы разбор хвостом, либо прислала хвост заново.
    """
    from harness.worker.pipeline import _send_analysis

    player_id, session_id = await _make_scope(db_factory)
    job_id = await queue.enqueue(
        type="deep_dive", player_id=player_id, session_id=session_id, payload={"hand_no": "X"}
    )
    job = await queue.claim("w1")
    assert job is not None
    msgs = [Msg(text="разбор раздачи"), Msg(text="1. ривер — хвост чисел")]

    async with db_factory() as session:
        await _send_analysis(deps, session, job_id, "w1", 777, msgs)
    assert [msg.text for msg in fake_sender.sent] == [m.text for m in msgs]
    async with db_factory() as session:
        row = await session.get(Job, job_id)
        assert row is not None
        assert row.payload["result_message_id"] != row.payload["raw_overflow_message_id"]

    async with db_factory() as session:
        await _send_analysis(deps, session, job_id, "w1", 777, msgs)
    assert len(fake_sender.sent) == 2, "повтор прислал сообщения заново"
    assert len(fake_sender.edits) == 2, "повтор обязан отредактировать оба"


async def test_a_hand_that_fits_sends_only_one_message(
    db_factory, fake_sender, queue, deps
):
    """Обратная сторона: одного сообщения хватает — второй ключ не заводится."""
    from harness.worker.pipeline import _send_analysis

    player_id, session_id = await _make_scope(db_factory)
    job_id = await queue.enqueue(
        type="deep_dive", player_id=player_id, session_id=session_id, payload={"hand_no": "X"}
    )
    job = await queue.claim("w1")
    assert job is not None

    async with db_factory() as session:
        await _send_analysis(deps, session, job_id, "w1", 777, [Msg(text="разбор раздачи")])
    assert len(fake_sender.sent) == 1
    async with db_factory() as session:
        row = await session.get(Job, job_id)
        assert row is not None
        assert "raw_overflow_message_id" not in row.payload


async def test_a_missing_picture_file_does_not_take_the_verdict_away(
    db_factory, fake_sender, queue, deps, tmp_path
):
    """Картинка — дополнение к числам, а не они сами: пропавший файл не роняет задачу."""
    from harness.worker.pipeline import _send_range_photos

    player_id, session_id = await _make_scope(db_factory)
    job_id = await queue.enqueue(
        type="deep_dive", player_id=player_id, session_id=session_id, payload={"hand_no": "X"}
    )
    job = await queue.claim("w1")
    assert job is not None

    async with db_factory() as session:
        await _send_range_photos(
            deps,
            session,
            job_id,
            "w1",
            777,
            [Photo(path=str(tmp_path / "нет-такого.png"), caption="колл шова")],
        )
        await session.commit()

    assert fake_sender.photos == []
    assert (await job_status(db_factory, job_id)) == "running"


# --- станция вопроса ----------------------------------------------------------------


@requires_prompts
async def test_a_question_is_answered_with_the_calculation_that_produced_it(
    db_factory, queue, deps, fake_sender
):
    """Задача `question` целиком: модель зовёт инструмент, игрок видит подпись.

    Раздачи кладутся в базу построителем — без них знаменатель частоты нулевой,
    и ответ проверял бы форматирование пустоты.
    """
    from pydantic_ai.models.function import FunctionModel

    from tests.test_calcs import _open_from, _store
    from tests.test_question_routing import _Script

    player_id, session_id = await _make_scope(db_factory)
    async with db_factory() as session:
        for index in (1, 2):
            await _store(
                session,
                session_id=session_id,
                raw=_open_from("CO", tournament_id="T1", hand_no=f"W{index}"),
            )
        await session.commit()

    jid = await queue.enqueue(
        type="question",
        player_id=player_id,
        session_id=session_id,
        payload={"question": "как часто я вхожу в банк"},
    )
    script = _Script(
        [("hero_frequency", {"stat": "vpip"})],
        "Вы входите в банк в 100.0% раздач (2 из 2).",
    )
    job = await queue.claim("w1")
    assert job is not None
    await run_job(
        job, replace(deps, llm=LLM(_TEST_CFG, db_factory, model_override=FunctionModel(script)))
    )

    assert (await job_status(db_factory, jid)) == "done"
    texts = _all_texts(fake_sender)
    assert any("Посчитано: ваша частота." in text for text in texts)
    assert any("Вы входите в банк в 100.0% раздач (2 из 2)." in text for text in texts)


@requires_prompts
async def test_a_question_without_a_calculation_shows_the_refusal_not_the_model(
    db_factory, queue, deps, fake_sender
):
    """Модель ответила, не позвав инструмент, — игрок видит отказ, а не её текст."""
    from pydantic_ai.models.function import FunctionModel

    from tests.test_question_routing import _Script

    player_id, session_id = await _make_scope(db_factory)
    jid = await queue.enqueue(
        type="question",
        player_id=player_id,
        session_id=session_id,
        payload={"question": "что мне открывать с 12 бб"},
    )
    script = _Script([], "С 12 бб открывайте 25% рук.")
    job = await queue.claim("w1")
    assert job is not None
    await run_job(
        job, replace(deps, llm=LLM(_TEST_CFG, db_factory, model_override=FunctionModel(script)))
    )

    assert (await job_status(db_factory, jid)) == "done"
    texts = _all_texts(fake_sender)
    assert any("нет расчёта" in text for text in texts)
    assert not [text for text in texts if "25% рук" in text]


# --- задача агента ------------------------------------------------------------------


async def _seed_two_hands(db_factory, session_id: int) -> None:
    from tests.test_calcs import _open_from, _store

    async with db_factory() as session:
        for index in (1, 2):
            await _store(session, session_id=session_id,
                         raw=_open_from("CO", tournament_id="T1", hand_no=f"A{index}"))
        await session.commit()


async def test_an_agent_job_answers_journals_and_keeps_the_evening_history(
    db_factory, queue, deps, fake_sender, monkeypatch
):
    """Задача `agent` целиком: ответ игроку, запись хода в журнал, история вечера."""
    from pydantic_ai.models.function import FunctionModel

    from tests.test_agent import _GOOD, _VPIP, _TurnScript

    monkeypatch.setattr("harness.agent.prompt.load_system_prompt", lambda: "СИНТ")
    player_id, session_id = await _make_scope(db_factory)
    await _seed_two_hands(db_factory, session_id)

    jid = await queue.enqueue(type="agent", player_id=player_id, session_id=session_id,
                              payload={"text": "как часто я вхожу в банк"})
    job = await queue.claim("w1")
    assert job is not None
    script = _TurnScript([([_VPIP], _GOOD)])
    await run_job(job, replace(deps, llm=LLM(_TEST_CFG, db_factory, model_override=FunctionModel(script))))

    assert (await job_status(db_factory, jid)) == "done"
    assert any(_GOOD in text and "Посчитано:" in text for text in _all_texts(fake_sender))
    assert fake_sender.typings >= 1
    async with db_factory() as session:
        history = (await session.execute(
            text("select agent_history from sessions where id = :s"), {"s": session_id}
        )).scalar_one()
        spans = (await session.execute(
            text("select spans from traces where job_id = :j"), {"j": jid}
        )).scalar_one()
    assert history
    turn = next(s for s in spans if s["name"] == "agent_turn")
    assert turn["state"] == "prose" and turn["calls"][0]["calc"] == "hero_frequency"
    assert turn["calls"][0]["zone"] == "strict" and turn["rewrite"] is False


async def test_a_text_spot_job_stops_before_hero_and_stays_out_of_hands(
    db_factory, queue, deps, fake_sender, monkeypatch
):
    from harness.contracts.natural_hand import NaturalAction, NaturalHand, NaturalRead

    source = "8 игроков, BB 99, CO открыл 2 BB, BTN пуш до 28 BB, SB пас. Есть колл?"
    raw = NaturalHand(
        table_size=8, hero_position="BB", hero_cards="99", source_text=source,
        actions=[
            NaturalAction(position="CO", kind="raise", amount="2", quote="CO открыл 2 BB"),
            NaturalAction(position="BTN", kind="all_in", amount="28", quote="BTN пуш до 28 BB"),
            NaturalAction(position="SB", kind="fold", quote="SB пас"),
        ],
    )

    async def extracted(_llm, _text, _trace_id, *, active=None):
        return NaturalRead(intent="new_hand", hand=raw)

    monkeypatch.setattr(pipeline_module, "read_natural_hand", extracted)
    async def no_opinion(*args, **kwargs):
        return None
    monkeypatch.setattr(pipeline_module, "natural_opinion", no_opinion)
    player_id, session_id = await _make_scope(db_factory)
    jid = await queue.enqueue(
        type="agent", player_id=player_id, session_id=session_id,
        payload={"text": source},
    )
    job = await queue.claim("w1")
    assert job is not None
    await run_job(job, deps)

    assert await job_status(db_factory, jid) == "done"
    assert any("Если CO сбросят" in message for message in _all_texts(fake_sender))
    async with db_factory() as session:
        state = await SessionsRepo(session).agent_state(session_id)
        rows = (await session.execute(text(
            "select id, status, snapshot from decision_spots where session_id = :session_id"
        ), {"session_id": session_id})).all()
        hand_count = (await session.execute(text("select count(*) from hands"))).scalar_one()
    assert len(rows) == 1 and rows[0].status == "verified"
    assert rows[0].snapshot["positions_after_hero"] == ["CO"]
    assert state.active_spot_id == rows[0].id and state.last_analysis_id is None
    assert hand_count == 0


async def test_full_spot_after_draft_replaces_source_instead_of_appending(
    db_factory, queue, deps, monkeypatch
):
    from harness.contracts.decision_spot import RawDecisionSpot
    from harness.contracts.natural_hand import NaturalAction, NaturalHand, NaturalRead
    from harness.memory.repos import DecisionSpotsRepo
    source = "BTN открыл, я 3-бет с AKs на SB, BTN колл. Флоп K72. Что делать?"
    raw = NaturalHand(
        hero_position="SB", hero_cards="AKs", flop="K72", source_text=source,
        actions=[
            NaturalAction(position="BTN", kind="raise", quote="BTN открыл"),
            NaturalAction(position="SB", kind="raise", quote="я 3-бет с AKs на SB"),
            NaturalAction(position="BTN", kind="call", quote="BTN колл"),
        ],
    )
    seen: list[str] = []

    async def extracted(_llm, message, _trace_id, *, active=None):
        seen.append(message)
        return NaturalRead(intent="new_hand", hand=raw)

    monkeypatch.setattr(pipeline_module, "read_natural_hand", extracted)
    async def no_opinion(*args, **kwargs):
        return None
    monkeypatch.setattr(pipeline_module, "natural_opinion", no_opinion)
    player_id, session_id = await _make_scope(db_factory)
    async with db_factory() as session:
        await DecisionSpotsRepo(session).save(
            player_id=player_id, session_id=session_id,
            source_text="Старый черновик", raw=RawDecisionSpot().model_dump(mode="json"),
            canonical=None, snapshot=None,
        )
        await session.commit()
    await queue.enqueue(
        type="agent", player_id=player_id, session_id=session_id,
        payload={"text": source},
    )
    job = await queue.claim("w1")
    assert job is not None
    await run_job(job, deps)
    assert seen == [source]
    async with db_factory() as session:
        sources = (await session.execute(text(
            "select source_text from decision_spots where session_id = :session_id order by id"
        ), {"session_id": session_id})).scalars().all()
    assert sources == ["Старый черновик", source]


async def test_short_text_correction_replays_current_scenario(
    db_factory, queue, deps, fake_sender, monkeypatch
):
    from harness.contracts.natural_hand import (
        NaturalAction,
        NaturalHand,
        NaturalPlayer,
        NaturalRead,
    )

    original_text = "BTN открыл, я 3-бет с AKs на SB, BTN колл. Флоп K72. Что делать?"
    original = NaturalHand(
        hero_position="SB", hero_cards="AKs", flop="K72", source_text=original_text,
        actions=[
            NaturalAction(position="BTN", kind="raise", quote="BTN открыл"),
            NaturalAction(position="SB", kind="raise", quote="я 3-бет с AKs на SB"),
            NaturalAction(position="BTN", kind="call", quote="BTN колл"),
        ],
    )
    correction = NaturalHand(
        players=[NaturalPlayer(position="BTN", stack_bb="18", quote="у BTN было 18 BB")],
        source_text="у BTN было 18 BB",
    )
    seen_active: list[bool] = []

    async def extracted(_llm, message, _trace_id, *, active=None):
        seen_active.append(active is not None)
        if message == original_text:
            return NaturalRead(intent="new_hand", hand=original)
        return NaturalRead(intent="correction", hand=correction)

    monkeypatch.setattr(pipeline_module, "read_natural_hand", extracted)
    async def no_opinion(*args, **kwargs):
        return None
    monkeypatch.setattr(pipeline_module, "natural_opinion", no_opinion)
    player_id, session_id = await _make_scope(db_factory)
    for message in (original_text, "у BTN было 18 BB"):
        await queue.enqueue(
            type="agent", player_id=player_id, session_id=session_id,
            payload={"text": message},
        )
        job = await queue.claim("w1")
        assert job is not None
        await run_job(job, deps)
    assert seen_active == [False, True]
    async with db_factory() as session:
        rows = (await session.execute(text(
            "select version, status, canonical from decision_spots "
            "where session_id = :session_id order by id"
        ), {"session_id": session_id})).all()
    assert [row.version for row in rows] == [1, 2]
    assert all(row.status == "verified" for row in rows)
    assert rows[0].canonical["stacks_behind_bb"]["BTN"]["value"] == "40"
    assert rows[1].canonical["stacks_behind_bb"]["BTN"]["value"] == "18"
    assert "BTN стек 40 BB" not in _all_texts(fake_sender)[-1]


async def test_natural_extract_schema_failure_gets_a_specific_reply(
    db_factory, queue, deps, fake_sender, monkeypatch
):
    from harness.platform.llm import LLMSchemaError

    async def unreadable(*args, **kwargs):
        raise LLMSchemaError("synthetic invalid output")

    monkeypatch.setattr(pipeline_module, "read_natural_hand", unreadable)
    player_id, session_id = await _make_scope(db_factory)
    jid = await queue.enqueue(
        type="agent", player_id=player_id, session_id=session_id,
        payload={"text": "Я BB с 99, BTN пуш. Есть колл?"},
    )
    job = await queue.claim("w1")
    assert job is not None
    await run_job(job, deps)
    assert await job_status(db_factory, jid) == "done"
    assert any("не получилось прочитать описание раздачи" in message
               for message in _all_texts(fake_sender))


async def test_replaying_saved_clarification_does_not_call_model_again(
    db_factory, queue, deps, fake_sender, monkeypatch
):
    from harness.contracts.decision_spot import RawDecisionSpot, SpotFact
    from harness.memory.repos import DecisionSpotsRepo

    async def forbidden_extract(*args, **kwargs):
        raise AssertionError("saved clarification must not call model again")

    monkeypatch.setattr(pipeline_module, "extract_decision_spot", forbidden_extract)
    player_id, session_id = await _make_scope(db_factory)
    source = "Старый спот\nУточнение: 5"
    raw = RawDecisionSpot(
        source_text=source,
        table_size=SpotFact(value="5", quote="Уточнение: 5", status="known"),
    )
    async with db_factory() as session:
        await DecisionSpotsRepo(session).save(
            player_id=player_id, session_id=session_id,
            source_text=source, raw=raw.model_dump(mode="json"),
            canonical=None, snapshot=None,
        )
        await session.commit()
    jid = await queue.enqueue(
        type="agent", player_id=player_id, session_id=session_id,
        payload={"text": "5"},
    )
    job = await queue.claim("w1")
    assert job is not None
    await run_job(job, deps)

    assert await job_status(db_factory, jid) == "done"
    async with db_factory() as session:
        count = (await session.execute(text("select count(*) from decision_spots"))).scalar_one()
    assert count == 1
    assert any("целиком одним сообщением" in message for message in _all_texts(fake_sender))


async def test_short_ante_reply_does_not_mutate_saved_spot_or_call_model(
    db_factory, queue, deps, monkeypatch
):
    from harness.contracts.decision_spot import RawDecisionSpot, SpotFact
    from harness.memory.repos import DecisionSpotsRepo

    async def forbidden_extract(*args, **kwargs):
        raise AssertionError("ante payer reply must not call model")

    monkeypatch.setattr(pipeline_module, "extract_decision_spot", forbidden_extract)
    player_id, session_id = await _make_scope(db_factory)
    source = "5 игроков, анте 100"
    raw = RawDecisionSpot(
        source_text=source,
        table_size=SpotFact(value="5", quote="5 игроков", status="known"),
        ante=SpotFact(value="100", quote="анте 100", status="known"),
    )
    async with db_factory() as session:
        await DecisionSpotsRepo(session).save(
            player_id=player_id, session_id=session_id,
            source_text=source, raw=raw.model_dump(mode="json"),
            canonical=None, snapshot=None,
        )
        await session.commit()
    jid = await queue.enqueue(
        type="agent", player_id=player_id, session_id=session_id,
        payload={"text": "каждый"},
    )
    job = await queue.claim("w1")
    assert job is not None
    await run_job(job, deps)

    assert await job_status(db_factory, jid) == "done"
    async with db_factory() as session:
        latest = (await session.execute(text(
            "select raw from decision_spots where session_id = :session_id order by id desc limit 1"
        ), {"session_id": session_id})).scalar_one()
    assert latest["ante_type"] == "unknown"


async def _agent_range_turn(db_factory, queue, deps, *, with_analysis: bool):
    """Задача `agent`, в которой модель зовёт `opponent_range`; вечер с разбором
    синтетической руки (указатель `last_analysis_id` выставлен) или без него.
    Возвращает запись хода из журнала и то, что инструмент вернул модели."""
    from pydantic_ai.models.function import FunctionModel

    from tests.test_agent import _RANGE_CALL, _TurnScript
    from tests.test_calcs import stored_analysis

    player_id, session_id = await _make_scope(db_factory)
    if with_analysis:
        async with db_factory() as session:
            analysis_id = await stored_analysis(session, session_id=session_id)
            await SessionsRepo(session).set_last_analysis(session_id, analysis_id)
            await session.commit()
    jid = await queue.enqueue(type="agent", player_id=player_id, session_id=session_id,
                              payload={"text": "какой диапазон у BB"})
    job = await queue.claim("w1")
    assert job is not None
    script = _TurnScript([([_RANGE_CALL], "Ответ без чисел.")])
    await run_job(job, replace(deps, llm=LLM(_TEST_CFG, db_factory, model_override=FunctionModel(script))))
    assert (await job_status(db_factory, jid)) == "done"
    async with db_factory() as session:
        spans = (await session.execute(
            text("select spans from traces where job_id = :j"), {"j": jid}
        )).scalar_one()
    return next(s for s in spans if s["name"] == "agent_turn"), script.returns


async def test_the_agent_job_hands_the_evening_analysis_to_the_range_tool(
    db_factory, queue, deps, fake_sender, monkeypatch, tmp_path
):
    """Воркер передаёт ходу агента указатель разбора вечера: `opponent_range`
    считается по чарту (зона `strict`), а не отвечает отказом «разбора нет»."""
    from harness.analysis.charts import lookup
    from tests.test_opponent_range import defend_file

    monkeypatch.setattr("harness.agent.prompt.load_system_prompt", lambda: "СИНТ")
    monkeypatch.setattr(lookup, "DEFAULT_DEFEND_PATH", defend_file(tmp_path))
    turn, returns = await _agent_range_turn(db_factory, queue, deps, with_analysis=True)
    call = turn["calls"][0]
    assert call["calc"] == "opponent_range" and call["zone"] == "strict"
    assert "Источник: чарт защиты BB против BTN" in call["output"]
    assert not any("Разбора руки в этом вечере нет" in r for r in returns)


async def test_the_agent_job_without_an_evening_analysis_gets_the_range_refusal(
    db_factory, queue, deps, fake_sender, monkeypatch
):
    monkeypatch.setattr("harness.agent.prompt.load_system_prompt", lambda: "СИНТ")
    turn, returns = await _agent_range_turn(db_factory, queue, deps, with_analysis=False)
    assert not [c for c in turn["calls"] if c.get("zone")]
    assert any("Разбора руки в этом вечере нет" in r for r in returns)


async def test_the_agent_job_marks_the_change_of_hand_in_the_evening_history(
    db_factory, queue, deps, fake_sender, monkeypatch
):
    """Воркер берёт руку хода из `sessions.last_analysis_id`: два хода о руке вечера
    идут без отметки, ход после сброса разбора получает отметку «не о конкретной
    руке» перед вопросом; в истории вечера реплики помечены рукой, игрок отметку
    не видит."""
    from harness.agent.history import HAND_KEY, NO_HAND_MARK
    from tests.test_agent import _marks, _TurnScript
    from tests.test_calcs import stored_analysis

    monkeypatch.setattr("harness.agent.prompt.load_system_prompt", lambda: "СИНТ")
    player_id, session_id = await _make_scope(db_factory)
    async with db_factory() as session:
        analysis_id = await stored_analysis(session, session_id=session_id)
        await SessionsRepo(session).set_last_analysis(session_id, analysis_id)
        await session.commit()
    marks: list[list[str]] = []
    for index in range(3):
        if index == 2:
            async with db_factory() as session:
                await SessionsRepo(session).set_last_analysis(session_id, None)
                await session.commit()
        script = _TurnScript([([], "Ответ без чисел.")])
        await queue.enqueue(type="agent", player_id=player_id, session_id=session_id,
                            payload={"text": f"вопрос {index + 1}"})
        job = await queue.claim("w1")
        assert job is not None
        await run_job(
            job, replace(deps, llm=LLM(_TEST_CFG, db_factory, model_override=FunctionModel(script)))
        )
        marks.append(_marks(script.seen[0][-1]))

    assert marks == [[], [], [NO_HAND_MARK]]
    assert not any(NO_HAND_MARK in text for text in _all_texts(fake_sender))
    async with db_factory() as session:
        history = (await session.execute(
            text("select agent_history from sessions where id = :s"), {"s": session_id}
        )).scalar_one()
    tags = [
        message["metadata"][HAND_KEY]
        for message in history
        if message["kind"] == "request"
        and any(part["part_kind"] == "user-prompt" for part in message["parts"])
    ]
    assert tags == [analysis_id, analysis_id, None]


async def test_an_agent_job_stores_only_the_final_answer_and_no_progress_message(
    db_factory, queue, deps, fake_sender, monkeypatch
):
    """Reaper считает задачу с `result_message_id` доставленной: под этим ключом
    обязан лежать итоговый ответ, а промежуточных сообщений у хода нет вовсе."""
    from pydantic_ai.models.function import FunctionModel

    from tests.test_agent import _GOOD, _VPIP, _TurnScript

    monkeypatch.setattr("harness.agent.prompt.load_system_prompt", lambda: "СИНТ")
    player_id, session_id = await _make_scope(db_factory)
    await _seed_two_hands(db_factory, session_id)
    jid = await queue.enqueue(type="agent", player_id=player_id, session_id=session_id,
                              payload={"text": "вопрос"})
    job = await queue.claim("w1")
    assert job is not None
    script = _TurnScript([([_VPIP], _GOOD)])
    await run_job(job, replace(deps, llm=LLM(_TEST_CFG, db_factory, model_override=FunctionModel(script))))

    assert len(fake_sender.sent) == 1 and _GOOD in fake_sender.sent[0].text
    async with db_factory() as session:
        payload = (await session.get(Job, jid)).payload  # type: ignore[union-attr]
    assert payload["result_message_id"] == 1001 and "progress_message_id" not in payload


async def test_the_next_agent_job_sees_the_evening_history(
    db_factory, queue, deps, fake_sender, monkeypatch
):
    """Второй ход вечера получает первый из `sessions.agent_history`: число из
    расчёта первого хода проходит проверку без нового вызова."""
    from pydantic_ai.models.function import FunctionModel

    from tests.test_agent import _GOOD, _VPIP, _TurnScript

    monkeypatch.setattr("harness.agent.prompt.load_system_prompt", lambda: "СИНТ")
    player_id, session_id = await _make_scope(db_factory)
    await _seed_two_hands(db_factory, session_id)
    script = _TurnScript([([_VPIP], _GOOD), ([], "Те же 100.0% (2 из 2).")])
    llm_deps = replace(deps, llm=LLM(_TEST_CFG, db_factory, model_override=FunctionModel(script)))
    for question in ("первый", "второй"):
        await queue.enqueue(type="agent", player_id=player_id, session_id=session_id,
                            payload={"text": question})
        job = await queue.claim("w1")
        assert job is not None
        await run_job(job, llm_deps)

    assert any(text.startswith("Те же 100.0% (2 из 2).") for text in _all_texts(fake_sender))


async def test_after_a_numbers_only_turn_the_next_turn_sees_only_what_the_player_saw(
    db_factory, queue, deps, fake_sender, monkeypatch
):
    """Состояние 2: отвергнутые черновики и просьба переписать в историю вечера не
    попадают (решение контроллера, вопрос владельца 2), а в журнале остаются
    (вопрос 3)."""
    from pydantic_ai.messages import ModelMessagesTypeAdapter
    from pydantic_ai.models.function import FunctionModel

    from harness.agent.run import REWRITE_HEAD
    from tests.test_agent import _VPIP, _TurnScript

    monkeypatch.setattr("harness.agent.prompt.load_system_prompt", lambda: "СИНТ")
    player_id, session_id = await _make_scope(db_factory)
    await _seed_two_hands(db_factory, session_id)
    bad, worse = "Вы входите в 43.0% раздач.", "Вы входите в 44.0% раздач."
    script = _TurnScript([([_VPIP], bad), ([], worse), ([], "Те же 100.0% (2 из 2).")])
    seen_by_model: list[str] = []

    def model(messages, info):
        seen_by_model.append(ModelMessagesTypeAdapter.dump_json(messages).decode())
        return script(messages, info)

    llm_deps = replace(deps, llm=LLM(_TEST_CFG, db_factory, model_override=FunctionModel(model)))
    jobs = []
    for question in ("первый", "второй"):
        jobs.append(await queue.enqueue(type="agent", player_id=player_id, session_id=session_id,
                                        payload={"text": question}))
        job = await queue.claim("w1")
        assert job is not None
        await run_job(job, llm_deps)

    assert [await job_status(db_factory, jid) for jid in jobs] == ["done", "done"]
    last_request = seen_by_model[-1]
    assert bad not in last_request and worse not in last_request
    assert REWRITE_HEAD not in last_request
    assert "Посчитано: ваша частота." in last_request
    async with db_factory() as session:
        spans = (await session.execute(
            text("select spans from traces where job_id = :j"), {"j": jobs[0]}
        )).scalar_one()
    turn = next(s for s in spans if s["name"] == "agent_turn")
    assert turn["state"] == "numbers" and turn["drafts"] == [bad, worse]


async def test_a_failing_typing_indicator_does_not_fail_the_agent_turn(
    db_factory, queue, deps, fake_sender, monkeypatch
):
    from pydantic_ai.models.function import FunctionModel

    from tests.test_agent import _GOOD, _VPIP, _TurnScript

    async def broken_typing(chat_id: int) -> None:
        raise RuntimeError("синтетический сбой индикатора")

    monkeypatch.setattr("harness.agent.prompt.load_system_prompt", lambda: "СИНТ")
    monkeypatch.setattr(fake_sender, "typing", broken_typing)
    player_id, session_id = await _make_scope(db_factory)
    await _seed_two_hands(db_factory, session_id)
    jid = await queue.enqueue(type="agent", player_id=player_id, session_id=session_id,
                              payload={"text": "вопрос"})
    job = await queue.claim("w1")
    assert job is not None
    script = _TurnScript([([_VPIP], _GOOD)])
    await run_job(job, replace(deps, llm=LLM(_TEST_CFG, db_factory, model_override=FunctionModel(script))))

    assert (await job_status(db_factory, jid)) == "done"
    assert any(_GOOD in text for text in _all_texts(fake_sender))


async def test_a_failed_send_leaves_the_evening_history_unchanged(
    db_factory, queue, deps, fake_sender, monkeypatch
):
    """История вечера пишется только после того, как ответ ушёл игроку (M2):
    упавшая отправка не оставляет в истории ответа, которого игрок не видел."""
    from pydantic_ai.models.function import FunctionModel

    from tests.test_agent import _GOOD, _VPIP, _TurnScript

    sent = fake_sender.send

    async def failing_send(chat_id: int, msg: Msg) -> int:
        if _GOOD in msg.text:
            raise RuntimeError("синтетический сбой отправки")
        return await sent(chat_id, msg)

    monkeypatch.setattr("harness.agent.prompt.load_system_prompt", lambda: "СИНТ")
    monkeypatch.setattr(fake_sender, "send", failing_send)
    player_id, session_id = await _make_scope(db_factory)
    await _seed_two_hands(db_factory, session_id)
    jid = await queue.enqueue(type="agent", player_id=player_id, session_id=session_id,
                              payload={"text": "вопрос"})
    job = await queue.claim("w1")
    assert job is not None
    script = _TurnScript([([_VPIP], _GOOD)])
    await run_job(job, replace(deps, llm=LLM(_TEST_CFG, db_factory, model_override=FunctionModel(script))))

    assert (await job_status(db_factory, jid)) == "failed"
    async with db_factory() as session:
        history = (await session.execute(
            text("select agent_history from sessions where id = :s"), {"s": session_id}
        )).scalar_one()
    assert not history


@requires_fixtures
async def test_a_hand_analysis_becomes_the_agent_context_and_a_new_file_resets_it(
    db_factory, queue, deps
):
    """Разбор руки ставит указатель вечера; новый файл HH его сбрасывает
    (план агента, отклонение 2): агент не отвечает про старую руку после нового файла."""
    player_id, session_id = await _make_scope(db_factory)
    jid, _raw = await _seed_one_hand_deep_dive_job(
        db_factory, queue, player_id=player_id, session_id=session_id
    )
    job = await queue.claim("w1")
    assert job is not None
    await run_job(job, deps)
    assert (await job_status(db_factory, jid)) == "done"

    async def pointer() -> int | None:
        async with db_factory() as session:
            return (await session.execute(
                text("select last_analysis_id from sessions where id = :s"), {"s": session_id}
            )).scalar_one()

    async with db_factory() as session:
        analysis_id = (await session.execute(text("select id from analyses"))).scalar_one()
    assert await pointer() == analysis_id

    scan = await enqueue_hh_scan(queue, FIXTURE_DAILY, player_id=player_id, session_id=session_id)
    job = await queue.claim("w1")
    assert job is not None
    await run_job(job, deps)
    assert (await job_status(db_factory, scan)) == "done"
    assert await pointer() is None


# --- развилка «Что было»: блок принадлежит разбору раздачи, не скану HH ---------------


def test_a_hand_analysis_always_carries_the_what_happened_block():
    """Разбор ОДНОЙ раздачи собирается единственной функцией, и она сама строит
    реплей — забыть его нельзя, не удалив строку сознательно.

    До этого теста оба пути разбора (скрин и кнопка «разобрать») звали
    сборщик сообщения напрямую, а `replay` был необязательным аргументом со
    значением `None`: новый путь, забывший его передать, молча терял блок и не
    ронял ни одного теста.
    """
    enriched = _postflop_hand()
    msgs = _hand_analysis_msg(
        analyze_hand(enriched),
        enriched,
        elapsed_s=3,
        quota_left=1,
        quota_total=5,
        stats=None,
    )
    assert "Что было" in msgs[0].text


def test_the_hh_scan_summary_never_carries_the_what_happened_block():
    """Вторая сторона развилки, и держать надо именно пару: тест только на первую
    пропустил бы «а давайте покажем ход раздачи и в сводке скана».

    Ход раздачи — свойство ОДНОЙ раздачи. В файле турнира их сотни, и ни одна не
    выделена; сводка называет руки номерами, а рассказывает про турнир.
    """
    summary = ScanSummary(
        hands_total=1,
        hands_with_decision=0,
        items=[],
        close_calls=[],
        total_loss_bb=0.0,
        hands_failed=0,
        points_total=4,
        points_judged=0,
    )
    assert "Что было" not in scan_summary_msg(summary, quota_left=1, quota_total=5).text


_SYNTHETIC_HH = """Poker Hand #SYNTH1: Tournament #1, Synthetic Hold'em No Limit - \
Level5(100/200(20)) - 2026/01/01 00:00:00
Table 'S1' 3-max Seat #1 is the button
Seat 1: Alice (2,000 in chips)
Seat 2: Bob (2,000 in chips)
Seat 3: Hero (2,000 in chips)
Alice: posts the ante 20
Bob: posts the ante 20
Hero: posts the ante 20
Bob: posts small blind 100
Hero: posts big blind 200
*** HOLE CARDS ***
Dealt to Alice\x20
Dealt to Bob\x20
Dealt to Hero [Ah Kd]
Alice: folds
Bob: raises 500 to 600
Hero: folds
Uncalled bet (400) returned to Bob
Bob collected 460 from pot
*** SUMMARY ***
Total pot 460 | Rake 0 | Jackpot 0 | Bingo 0 | Fortune 0 | Tax 0
Seat 1: Alice (button) folded before Flop
Seat 2: Bob (small blind) collected (460)
Seat 3: Hero (big blind) folded before Flop
"""
"""Одна выдуманная раздача в формате GG: три места, герой пасует на рейз.

Синтетика здесь законна ровно потому, что тест проверяет ОРКЕСТРАЦИЮ (кому
воркер шлёт второе сообщение), а не качество разбора: про качество говорит
регрессионная сетка на настоящих руках, и она гейтится `@requires_fixtures`.
Настоящие hand history в репозиторий не кладутся (CLAUDE.md, публикация).
"""


_SYNTHETIC_HH_SECOND = """Poker Hand #SYNTH2: Tournament #1, Synthetic Hold'em No Limit - \
Level5(100/200(20)) - 2026/01/01 00:01:00
Table 'S1' 3-max Seat #2 is the button
Seat 1: Alice (2,000 in chips)
Seat 2: Bob (2,000 in chips)
Seat 3: Hero (2,000 in chips)
Alice: posts the ante 20
Bob: posts the ante 20
Hero: posts the ante 20
Hero: posts small blind 100
Alice: posts big blind 200
*** HOLE CARDS ***
Dealt to Alice\x20
Dealt to Bob\x20
Dealt to Hero [7h 2c]
Bob: folds
Hero: folds
Uncalled bet (100) returned to Alice
Alice collected 260 from pot
*** SUMMARY ***
Total pot 260 | Rake 0 | Jackpot 0 | Bingo 0 | Fortune 0 | Tax 0
Seat 1: Alice (big blind) collected (260)
Seat 2: Bob (button) folded before Flop
Seat 3: Hero (small blind) folded before Flop
"""
"""Вторая раздача того же турнира: Bob пасует. Своя выборка у него — одна рука,
и VPIP по ней 0%; посчитай разбор SYNTH1 вместе с собой, вышло бы 50%."""


async def _deep_dive_text(
    deps, queue, db_factory, fake_sender, tmp_path, hh: str, hand_no: str
) -> str:
    """Скан файла, затем разбор одной его раздачи; текст первого сообщения разбора."""
    player_id, session_id = await _make_scope(db_factory)
    source = tmp_path / "hand.txt"
    source.write_text(hh, encoding="utf-8")
    await enqueue_hh_scan(queue, source, player_id=player_id, session_id=session_id)
    job = await queue.claim("w1")
    assert job is not None
    await run_job(job, deps)
    sent_before = len(fake_sender.sent)
    jid = await enqueue_deep_dive(queue, hand_no, player_id=player_id, session_id=session_id)
    job = await queue.claim("w1")
    assert job is not None
    await run_job(job, replace(deps, data_dir=tmp_path))
    assert (await job_status(db_factory, jid)) == "done"
    return next(m.text for m in fake_sender.sent[sent_before:] if "Что было:" in m.text)


async def test_a_single_hand_file_prints_no_opponent_frequencies(
    deps, queue, db_factory, fake_sender, tmp_path
):
    """Файл из одной раздачи: других рук у соперника нет, и частот нет.

    Прежде в выборку входила сама разбираемая рука, и открывший банк получал
    «VPIP 100%, PFR 100%» — измерение на той руке, которую оно якобы описывает.
    Вместо частот у оставшегося в раздаче — его стек до раздачи.
    """
    text = await _deep_dive_text(
        deps, queue, db_factory, fake_sender, tmp_path, _SYNTHETIC_HH, "SYNTH1"
    )
    assert "VPIP" not in text and "PFR" not in text
    assert "SB (10BB) опен 3.0" in text


def _copies_of_the_second_hand(n: int) -> str:
    """`n` синтетических раздач того же турнира с разными номерами: Bob в каждой пасует."""
    return "\n\n".join(
        _SYNTHETIC_HH_SECOND.replace("#SYNTH2:", f"#SYNTHX{i}:") for i in range(n)
    )


async def test_opponent_frequencies_come_only_from_other_hands(
    deps, queue, db_factory, fake_sender, tmp_path
):
    """Двадцать других раздач турнира: частоты Bob при разборе SYNTH1 — по ним,
    разбираемая в выборку не входит (раздач ровно 20, не 21)."""
    text = await _deep_dive_text(
        deps,
        queue,
        db_factory,
        fake_sender,
        tmp_path,
        _SYNTHETIC_HH + "\n\n" + _copies_of_the_second_hand(20),
        "SYNTH1",
    )
    assert "VPIP 0%, PFR 0%, раздач 20)" in text
    assert "SB (10BB · " in text


async def test_nineteen_other_hands_are_not_enough_for_frequencies(
    deps, queue, db_factory, fake_sender, tmp_path
):
    """Порог 20 на целом пути (`test_frequencies_appear_only_from_twenty_other_hands`
    — на нём же в реплее): 19 других раздач — в скобке один стек."""
    text = await _deep_dive_text(
        deps,
        queue,
        db_factory,
        fake_sender,
        tmp_path,
        _SYNTHETIC_HH + "\n\n" + _copies_of_the_second_hand(19),
        "SYNTH1",
    )
    assert "VPIP" not in text
    assert "SB (10BB) опен 3.0" in text


async def test_an_hh_scan_sends_the_summary_and_nothing_else(
    deps, queue, db_factory, fake_sender, tmp_path
):
    """Скан файла — одна сводка, и в ней дверь в разбор под каждой раздачей.

    Рассказ по турниру и отчёт с числами из скана убраны (решение владельца
    2026-09-12): первым отвечал рассказ модели, а второй был третьим подряд
    сообщением с числами, мимо которых игрок пролистывал к кнопкам.
    """
    player_id, session_id = await _make_scope(db_factory)
    source = tmp_path / "hand.txt"
    source.write_text(_SYNTHETIC_HH, encoding="utf-8")
    await enqueue_hh_scan(queue, source, player_id=player_id, session_id=session_id)

    job = await queue.claim("w1")
    assert job is not None
    await run_job(job, deps)

    summary = fake_sender.sent[-1]
    assert summary.text.startswith("Скан завершён: 1 рука.")
    assert "Турнир. Раздач" not in "".join(_all_texts(fake_sender)), "отчёт больше не шлётся"
    assert [b.callback_data for row in summary.buttons for b in row] == ["deep:SYNTH1"]

    async with db_factory() as session:
        row = await session.get(Job, job.id)
        assert row is not None
        assert "report_message_id" not in row.payload
        assert "story_message_id" not in row.payload


async def test_the_model_assessment_block_reaches_the_player_journal_and_history(
    db_factory, queue, deps, fake_sender, monkeypatch
):
    """Task 12: прошедший блок «Оценка модели» — под прозой с заголовком, в журнале
    полем `assumption`, в истории вечера; выброшенный — нигде, кроме черновиков."""
    from pydantic_ai.messages import ModelMessagesTypeAdapter
    from pydantic_ai.models.function import FunctionModel

    from tests.test_agent import _BAD_BLOCK, _BLOCK, _GOOD, _VPIP, _TurnScript

    monkeypatch.setattr("harness.agent.prompt.load_system_prompt", lambda: "СИНТ")
    player_id, session_id = await _make_scope(db_factory)
    await _seed_two_hands(db_factory, session_id)
    script = _TurnScript(
        [([_VPIP], _GOOD), ([_VPIP], _GOOD), ([], _GOOD), ([], "Синт-ответ 100.0%.")],
        assumptions={0: _BLOCK, 1: _BAD_BLOCK, 2: _BAD_BLOCK},
    )
    seen_by_model: list[str] = []

    def model(messages, info):
        seen_by_model.append(ModelMessagesTypeAdapter.dump_json(messages).decode())
        return script(messages, info)

    llm_deps = replace(deps, llm=LLM(_TEST_CFG, db_factory, model_override=FunctionModel(model)))
    jobs = []
    for question in ("первый", "второй", "третий"):
        jobs.append(await queue.enqueue(type="agent", player_id=player_id, session_id=session_id,
                                        payload={"text": question}))
        job = await queue.claim("w1")
        assert job is not None
        await run_job(job, llm_deps)

    first, second = fake_sender.sent[0], fake_sender.sent[1]
    assert first.parse_mode == "HTML"
    assert first.text.startswith(f"{_GOOD}\n\n<b>Оценка модели</b>\n{_BLOCK}\n\nПосчитано:")
    assert second.parse_mode is None and "Оценка модели" not in second.text
    spans = []
    async with db_factory() as session:
        for jid in jobs[:2]:
            rows = (await session.execute(
                text("select spans from traces where job_id = :j"), {"j": jid}
            )).scalar_one()
            spans.append(next(s for s in rows if s["name"] == "agent_turn"))
    assert spans[0]["assumption"] == _BLOCK and spans[0]["assumption_dropped"] is False
    assert spans[1]["assumption"] is None and spans[1]["assumption_dropped"] is True
    last_request = seen_by_model[-1]
    assert _BLOCK in last_request and "эквити против них" not in last_request
