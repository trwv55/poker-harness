"""Эндпоинты API реплеера (спека §5): health, турниры, список рук, одна рука.

Слой только читает БД и сериализует. Сборка кадров и панелей — чистый
`presentation.replay_view.replay_view`, зона руки — чистый
`analysis.hand_zone.hand_zone`; здесь нет ни одного решения о деньгах, ни одной
формулы и ни одной второй копии правил списка:

* улицу руки называет `presentation.replay_view.street_reached_from`;
* разность стеков героя считает `contracts.enriched.stack_delta_bb`;
* BB печатает `presentation.replay_view.bb_text`, знак — `signed_bb`;
* «карты оппонентов скрыты» — `provenance_hides_opponent_cards`.

`GET /api/hands/{id}` собирает ответ ОДНИМ объектом (`ReplayView`), панели едут
внутри: отдельного эндпоинта «панель точки» нет, экран открывается одним
запросом (спека §5).
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Query

from harness.analysis.hand_zone import hand_zone
from harness.api.deps import DevDep, SessionDep
from harness.api.errors import ApiError
from harness.api.schemas import HealthResponse, TournamentItem, TournamentList
from harness.contracts import Street
from harness.contracts.enriched import stack_delta_bb
from harness.contracts.replay import HandList, HandListItem, ReplayView
from harness.explanation.hand_replay import signed_bb
from harness.memory.repos import AnalysesRepo, HandsRepo, HandSummary, TournamentsRepo
from harness.presentation.replay_view import (
    bb_text,
    provenance_hides_opponent_cards,
    replay_view,
    street_reached_from,
)

__all__ = ["router"]

router = APIRouter(prefix="/api")

# Предел страницы: больше списку рук v1 не нужно (спека §7: `limit=200` для
# экрана, `limit=500` для соседей), а неограниченный `limit` вернул бы весь том.
_MAX_LIMIT = 500
_DEFAULT_LIMIT = 50


@router.get("/health")
async def health() -> HealthResponse:
    """Жив ли процесс. Базы не касается: health отвечает и при пустом DSN/БД."""
    return HealthResponse(ok=True, schema_version=1)


@router.get("/tournaments")
async def list_tournaments(
    _dev: DevDep,
    session: SessionDep,
    limit: Annotated[int, Query(ge=1, le=_MAX_LIMIT)] = _DEFAULT_LIMIT,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> TournamentList:
    """Турниры для входа в список рук без бота (спека §5)."""
    total, rows = await TournamentsRepo(session).summary_page(limit=limit, offset=offset)
    return TournamentList(
        total=total,
        items=[
            TournamentItem(
                id=row.id,
                source_file=row.source_file,
                hands_total=row.hands_total,
                session_id=row.session_id,
            )
            for row in rows
        ],
    )


@router.get("/hands")
async def list_hands(
    _dev: DevDep,
    session: SessionDep,
    tournament_id: Annotated[int | None, Query(ge=1)] = None,
    session_id: Annotated[int | None, Query(ge=1)] = None,
    limit: Annotated[int, Query(ge=1, le=_MAX_LIMIT)] = _DEFAULT_LIMIT,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> HandList:
    """Страница списка рук в порядке `hands.id` — порядке файла (спека §5).

    v1 ходит по `tournament_id`; `session_id` заведён сразу, чтобы второй этап
    (скриншоты) не менял контракт. Если не задан ни один, отдаётся общий список:
    dev в v1 видит все руки (спека §6), и отдельного «моего» списка нет.
    """
    total, rows = await HandsRepo(session).summary_page(
        tournament_id=tournament_id,
        session_id=session_id,
        limit=limit,
        offset=offset,
    )
    return HandList(total=total, items=[_hand_item(row) for row in rows])


@router.get("/hands/{hand_id}")
async def get_hand(
    hand_id: int,
    _dev: DevDep,
    session: SessionDep,
) -> ReplayView:
    """Ответ реплеера одной руки — единственный запрос экрана (спека §5).

    Отказы в оболочке контракта: `not_found` (руки нет), `no_canonical` (строка
    сохранена, но нормализация не дошла), `no_enriched` (чекпоинт enriched не
    пройден — кадров нет). Порядок проверок именно такой: он называет САМУЮ
    раннюю недоделанную станцию конвейера, а не последнюю.
    """
    record = await HandsRepo(session).find(hand_id)
    if record is None:
        raise ApiError(404, "not_found", "рука не найдена")
    if record.canonical is None:
        raise ApiError(
            409,
            "no_canonical",
            "рука сохранена, но не дошла до движка: каноническая раздача не собрана",
        )
    enriched = record.enriched
    if enriched is None:
        raise ApiError(409, "no_enriched", "чекпоинт enriched не пройден: кадров нет")

    analysis_record = await AnalysesRepo(session).get_by_hand(hand_id)
    analysis = None if analysis_record is None else analysis_record.result
    zone = (
        None
        if analysis is None
        else hand_zone(analysis, enriched.verdict.not_checked)
    )
    return replay_view(
        enriched,
        analysis,
        hand_id=hand_id,
        tournament_id=record.tournament_id,
        session_id=record.session_id,
        hand_zone=zone,
    )


def _hand_item(row: HandSummary) -> HandListItem:
    """Строка `HandList` из SQL-проекции — без полного JSONB и без второй формулы.

    `hero_delta_bb` — `None`, когда героя нет за столом или движок не отдал его
    стек на конец руки: это не ноль (спека §4.1). Разность считает
    `stack_delta_bb` — та же функция, которой пользуется `hero_stack_delta_bb` в
    реплее.
    """
    boards = {Street(key): cards for key, cards in row.boards.items()}
    last_action_street = (
        None if row.last_action_street is None else Street(row.last_action_street)
    )
    hero_delta_bb = (
        None
        if row.hero_stack is None or row.hero_stack_end is None
        else signed_bb(stack_delta_bb(row.hero_stack, row.hero_stack_end, row.bb))
    )
    return HandListItem(
        hand_id=row.hand_id,
        hand_no=row.hand_no,
        hand_index=row.hand_index,
        tournament_id=row.tournament_id,
        session_id=row.session_id,
        provenance=row.provenance,
        level=row.level,
        sb=row.sb,
        bb=row.bb,
        ante=row.ante,
        hero_position=row.hero_position,
        hero_cards=list(row.hero_cards),
        street_reached=street_reached_from(boards, last_action_street),
        pot_bb=bb_text(row.final_pot, row.bb),
        hero_delta_bb=hero_delta_bb,
        validation=row.validation,
        analyzed=row.analyzed,
        hero_decisions=row.hero_decisions,
        hidden_opponent_cards=provenance_hides_opponent_cards(row.provenance),
    )
