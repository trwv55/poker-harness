"""Кадры, карты, формат и панели реплеера — плюс страховка против движка.

Модуль держит ровно две вещи, и вторая важнее первой.

**1. Правила сборки кадра** (спека `docs/superpowers/specs/2026-12-09-replayer-web-spec.md`,
§3–§4). Кадр `0` — мёртвые деньги записанных постов, дальше по действию; банк
включает ставки текущего круга и растёт на каждом действии; стек места — стартовый
минус анте и вклады; борд открывается по улицам; непоколленная ставка возвращается
на последнем кадре; карты берутся только из источника. Имена тестов — по правилам:
`test_the_first_frame_is_the_dead_money_from_the_recorded_posts`,
`test_the_pot_grows_by_the_committed_amount_not_by_the_call`,
`test_the_stack_is_the_start_minus_ante_and_committed`,
`test_the_board_opens_street_by_street`,
`test_a_walk_returns_the_uncalled_bet_on_the_last_frame`,
`test_the_tag_words_are_the_language_of_the_player`,
`test_the_preflop_raise_gets_its_ordinal_name`,
`test_the_tag_and_the_pot_are_counted_from_the_same_number`,
`test_the_view_never_shows_the_cards_the_engine_filled_in`,
`test_a_screenshot_hides_the_opponents_cards_and_a_hand_history_does_not`,
`test_a_frame_that_opens_a_panel_names_an_existing_panel`,
`test_the_panel_carries_the_conditions_of_its_decision_point`.

**2. Страховка против самого движка** — обязательная часть задачи (спека §3:
«Без них B — это вторая реализация денежной арифметики, а её в проекте уже
ловили»). Кадры собирает не движок, поэтому единственное доказательство их
верности — сверка с тем, что движок посчитал сам:

* конец каждой улицы равен `EngineReport.pot_by_street` этой улицы
  (`test_the_end_of_every_street_matches_the_engine_pot`);
* конец руки равен `final_pot` и `stacks_end`
  (`test_the_end_of_the_hand_is_the_engine_pot_and_stacks`);
* любое расхождение с `final_pot` объясняется ровно возвратом непоколленной
  ставки (`test_the_only_difference_from_the_engine_pot_is_the_uncalled_return`);
* и всё это — на РЕГРЕССИОННОЙ СЕТКЕ из 318 рук, а не на одном примере
  (`test_the_frames_match_the_engine_on_the_regression_grid`, гейт
  `@requires_fixtures`): без приватных HH он пропускается с явной причиной, а не
  падает и не зеленеет молча.

**Чего здесь нет.** Подгонки чисел под движок: если формула на какой-то руке не
сходится, тест КРАСНЫЙ, и это сигнал разобраться, а не повод поправить ожидание.
Тест, который потребовал бы «подогнать», должен падать.

Синтетические руки строятся `RawHand` + `normalize` (как в `tests/test_engine.py`):
текст hand history в новых файлах не появляется — публикация запрещена
(`.githooks/pre-push`). Раскладка мест задана от кнопки так, чтобы подписи мест
совпали с позициями нормалайзера: иначе тест проверял бы мою ошибку в раскладке.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from harness.contracts import (
    ActionKind,
    Collected,
    EnrichedHand,
    PointVerdict,
    Post,
    PostKind,
    Provenance,
    RawAction,
    RawHand,
    SeatInfo,
    ShowdownEntry,
    SidePot,
    Street,
    SummaryInfo,
    Uncalled,
    VisionMeta,
)
from harness.contracts.analysis import AnalysisResult, SpotKind, Zone
from harness.contracts.replay import (
    ERROR_CODES,
    ErrorResponse,
    HandList,
    ReplayFrame,
    ReplayView,
)
from harness.engine import enrich
from harness.normalizer import normalize
from harness.presentation.replay_view import (
    bb_text,
    opponent_cards_hidden,
    replay_view,
    street_reached,
)
from tests.conftest import FIXTURE_DAILY, FIXTURE_PKO, requires_fixtures

ROOT = Path(__file__).parent.parent
WEB_FIXTURES = ROOT / "web" / "fixtures"
FIXTURE_FILES = [FIXTURE_DAILY, FIXTURE_PKO]

# Момент раздачи во всех синтетических руках один и тот же: фикстуры обязаны быть
# воспроизводимыми байт в байт, иначе тест «фикстуры — то, что пишет генератор
# сегодня» падал бы от одного запуска к другому.
_T0 = datetime(2026, 12, 1, 19, 42, 11, tzinfo=UTC)

# Место за столом по позиции: кнопка на месте 3, шесть занятых мест. Подписи мест
# совпадают с позициями, которые выведет нормалайзер, — так тест читается без
# сверки в уме.
_SEAT_BY_POSITION = {"SB": 4, "BB": 5, "UTG": 6, "HJ": 1, "CO": 2, "BTN": 3}

# Ключ величины в `ReplayView.frames` и `totals`: фишки кадра против банка.
_SMALL_BLIND = 500
_BIG_BLIND = 1000
_ANTE = 100


def _acts(*rows: tuple[Street, str, ActionKind, int | None, int | None, str]) -> list[RawAction]:
    """Действия источника: (улица, место, вид, доплата, итог, строка)."""
    return [
        RawAction(
            street=street,
            label=label,
            kind=kind,
            amount=amount,
            to_amount=to_amount,
            raw_line=line,
        )
        for street, label, kind, amount, to_amount, line in rows
    ]


def _six_max(
    *,
    actions: list[RawAction],
    boards: dict[Street, list[str]] | None = None,
    posts: list[Post] | None = None,
    antes: int = 0,
    dealt: dict[str, list[str]] | None = None,
    showdowns: list[ShowdownEntry] | None = None,
    uncalled: list[Uncalled] | None = None,
    collected: list[Collected] | None = None,
    summary: SummaryInfo | None = None,
    provenance: Provenance = Provenance.HAND_HISTORY,
    vision: VisionMeta | None = None,
    hand_no: str = "RC-synthetic",
    stacks: dict[str, int] | None = None,
    hero_position: str = "UTG",
    sb: int = _SMALL_BLIND,
    bb: int = _BIG_BLIND,
    level: int = 12,
) -> EnrichedHand:
    """Синтетическая рука 6-max: `RawHand` -> `CanonicalHand` -> `EnrichedHand`.

    Герой поставлен на позицию `hero_position` заменой подписи места: остальные
    места подписаны позициями, поэтому порядок хода на префлопе виден прямо в
    `actions` (первым ходит UTG). Стеки по умолчанию — 100000, чтобы блайнды и
    анте не упирались в олл-ин там, где тест про другое.
    """
    labels = {
        position: ("Hero" if position == hero_position else position)
        for position in _SEAT_BY_POSITION
    }

    def seat(label: str) -> str:
        """Подпись места по позиции: герой на месте UTG подписан «Hero»."""
        return labels.get(label, label)

    seats = [
        SeatInfo(
            seat=seat,
            label=labels[position],
            stack=(stacks or {}).get(position, 100_000),
        )
        for position, seat in _SEAT_BY_POSITION.items()
    ]
    hand_posts = [
        Post(label=seat(post.label), kind=post.kind, amount=post.amount)
        for post in posts or []
    ]
    if antes:
        hand_posts += [
            Post(label=labels[position], kind=PostKind.ANTE, amount=antes)
            for position in _SEAT_BY_POSITION
        ]
    raw = RawHand(
        provenance=provenance,
        source_ref="synthetic",
        hand_no=hand_no,
        tournament_id="900001",
        tournament_name="Synthetic",
        level=level,
        sb=sb,
        bb=bb,
        ante=antes,
        timestamp=_T0,
        table_name="s",
        max_seats=6,
        button_seat=_SEAT_BY_POSITION["BTN"],
        seats=sorted(seats, key=lambda seat: seat.seat),
        posts=hand_posts,
        actions=[
            action.model_copy(update={"label": seat(action.label)}) for action in actions
        ],
        boards=boards or {},
        dealt={seat(label): cards for label, cards in (dealt or {}).items()},
        showdowns=[
            entry.model_copy(update={"label": seat(entry.label)}) for entry in showdowns or []
        ],
        uncalled=[
            entry.model_copy(update={"label": seat(entry.label)}) for entry in uncalled or []
        ],
        collected=[
            entry.model_copy(update={"label": seat(entry.label)}) for entry in collected or []
        ],
        summary=summary,
        vision=vision,
    )
    return enrich(normalize(raw))


def _blinds(sb: int = _SMALL_BLIND, bb: int = _BIG_BLIND) -> list[Post]:
    return [
        Post(label="SB", kind=PostKind.SMALL_BLIND, amount=sb),
        Post(label="BB", kind=PostKind.BIG_BLIND, amount=bb),
    ]


def _pot(total: int) -> SummaryInfo:
    """`SUMMARY` источника с банком, который в этой руке действительно собрался."""
    return SummaryInfo(total_pot=total, rake=0, jackpot=0, bingo=0, fortune=0, tax=0)


def hand_hero_opens_then_checks() -> EnrichedHand:
    """Обычная рука: герой открывает с UTG, BB коллирует, дальше чек до ривера.

    Банк по улицам: 7100 префлоп (анте 600 + SB 500 + два вклада по 3000), флоп
    15100 (два вклада по 4000), тёрн и ривер не меняются. Числа посчитаны
    постами и вкладами источника, а не движком: сводка `SUMMARY` — независимый
    факт, и вердикт `pass` доказывает, что движок собрал те же деньги.
    """
    actions = _acts(
        (Street.PREFLOP, "Hero", ActionKind.RAISE, None, 3000, "Hero: raises 2,000 to 3,000"),
        (Street.PREFLOP, "HJ", ActionKind.FOLD, None, None, "HJ: folds"),
        (Street.PREFLOP, "CO", ActionKind.FOLD, None, None, "CO: folds"),
        (Street.PREFLOP, "BTN", ActionKind.FOLD, None, None, "BTN: folds"),
        (Street.PREFLOP, "SB", ActionKind.FOLD, None, None, "SB: folds"),
        (Street.PREFLOP, "BB", ActionKind.CALL, 2000, None, "BB: calls 2,000"),
        (Street.FLOP, "BB", ActionKind.CHECK, None, None, "BB: checks"),
        (Street.FLOP, "Hero", ActionKind.BET, 4000, None, "Hero: bets 4,000"),
        (Street.FLOP, "BB", ActionKind.CALL, 4000, None, "BB: calls 4,000"),
        (Street.TURN, "BB", ActionKind.CHECK, None, None, "BB: checks"),
        (Street.TURN, "Hero", ActionKind.CHECK, None, None, "Hero: checks"),
        (Street.RIVER, "BB", ActionKind.CHECK, None, None, "BB: checks"),
        (Street.RIVER, "Hero", ActionKind.CHECK, None, None, "Hero: checks"),
    )
    return _six_max(
        actions=actions,
        antes=_ANTE,
        posts=_blinds(),
        boards={
            Street.FLOP: ["Kd", "Td", "3s"],
            Street.TURN: ["Qd"],
            Street.RIVER: ["2d"],
        },
        dealt={"Hero": ["Kc", "Qc"], "BB": ["As", "Ah"]},
        showdowns=[
            ShowdownEntry(label="BB", cards=["As", "Ah"]),
            ShowdownEntry(label="Hero", cards=["Kc", "Qc"]),
        ],
        summary=_pot(15_100),
        hand_no="RC-normal",
    )


def hand_walk() -> EnrichedHand:
    """Все спасовали на рейз: последний кадр возвращает непоколленную ставку.

    Герой пасует первым (UTG), HJ открывает 3000, остальные пасуют. Ставка HJ
    сверх большого блайнда (2000) возвращается ему на конце руки, поэтому банк
    последнего кадра МЕНЬШЕ предыдущего — это возврат сдачи, а не ошибка
    (`test_a_walk_returns_the_uncalled_bet_on_the_last_frame`).
    """
    actions = _acts(
        (Street.PREFLOP, "Hero", ActionKind.FOLD, None, None, "Hero: folds"),
        (Street.PREFLOP, "HJ", ActionKind.RAISE, None, 3000, "HJ: raises 2,000 to 3,000"),
        (Street.PREFLOP, "CO", ActionKind.FOLD, None, None, "CO: folds"),
        (Street.PREFLOP, "BTN", ActionKind.FOLD, None, None, "BTN: folds"),
        (Street.PREFLOP, "SB", ActionKind.FOLD, None, None, "SB: folds"),
        (Street.PREFLOP, "BB", ActionKind.FOLD, None, None, "BB: folds"),
    )
    return _six_max(
        actions=actions,
        posts=_blinds(),
        dealt={"Hero": ["7d", "2c"]},
        uncalled=[Uncalled(label="HJ", amount=2000)],
        collected=[Collected(label="HJ", amount=2500)],
        summary=_pot(2500),
        hand_no="RC-walk",
    )


def hand_double_call() -> EnrichedHand:
    """Герой называет сумму дважды за улицу: колл на опен и колл на ре-рейз.

    Вклады героя (малый блайнд): колл до 3000, потом колл до 9000. Сумма
    `committed_after` дала бы 3000+9000, то есть посчитала бы его деньги дважды;
    банк префлопа — 21 000 (UTG 3000, герой 9000, BB 9000). На флопе BB ставит,
    герой пасует — ставка возвращается, и конечный банк остаётся 21 000.
    """
    actions = _acts(
        (Street.PREFLOP, "UTG", ActionKind.RAISE, None, 3000, "UTG: raises 2,000 to 3,000"),
        (Street.PREFLOP, "HJ", ActionKind.FOLD, None, None, "HJ: folds"),
        (Street.PREFLOP, "CO", ActionKind.FOLD, None, None, "CO: folds"),
        (Street.PREFLOP, "BTN", ActionKind.FOLD, None, None, "BTN: folds"),
        (Street.PREFLOP, "SB", ActionKind.CALL, 2500, None, "SB: calls 2,500"),
        (Street.PREFLOP, "BB", ActionKind.RAISE, None, 9000, "BB: raises 6,000 to 9,000"),
        (Street.PREFLOP, "UTG", ActionKind.FOLD, None, None, "UTG: folds"),
        (Street.PREFLOP, "SB", ActionKind.CALL, 6000, None, "SB: calls 6,000"),
        (Street.FLOP, "SB", ActionKind.CHECK, None, None, "SB: checks"),
        (Street.FLOP, "BB", ActionKind.BET, 5000, None, "BB: bets 5,000"),
        (Street.FLOP, "SB", ActionKind.FOLD, None, None, "SB: folds"),
    )
    return _six_max(
        actions=actions,
        posts=_blinds(),
        boards={Street.FLOP: ["Kd", "Td", "3s"]},
        dealt={"Hero": ["Kc", "Qc"]},
        hero_position="SB",
        uncalled=[Uncalled(label="BB", amount=5000)],
        collected=[Collected(label="BB", amount=21_000)],
        summary=_pot(21_000),
        hand_no="RC-double",
    )


def hand_short_all_in() -> EnrichedHand:
    """Олл-ин до вскрытия: шов героя, колл, ранаут борда без единого хода.

    Ставки 50/100 и стеки по 5000: шов 5000, колл 5000, банк 10 150 (SB 50 и BB
    100 — мёртвые деньги). Борд доезжает до ривера картами, ходов на новых улицах
    нет — единственное место, где этот борд показать, последний кадр руки.
    """
    actions = _acts(
        (Street.PREFLOP, "Hero", ActionKind.RAISE, None, 5000, "Hero: raises 4,900 to 5,000"),
        (Street.PREFLOP, "HJ", ActionKind.FOLD, None, None, "HJ: folds"),
        (Street.PREFLOP, "CO", ActionKind.FOLD, None, None, "CO: folds"),
        (Street.PREFLOP, "BTN", ActionKind.CALL, 5000, None, "BTN: calls 5,000"),
        (Street.PREFLOP, "SB", ActionKind.FOLD, None, None, "SB: folds"),
        (Street.PREFLOP, "BB", ActionKind.FOLD, None, None, "BB: folds"),
    )
    return _six_max(
        actions=actions,
        sb=50,
        bb=100,
        level=1,
        stacks=dict.fromkeys(_SEAT_BY_POSITION, 5000),
        posts=_blinds(50, 100),
        boards={
            Street.FLOP: ["Kd", "Td", "3s"],
            Street.TURN: ["Qd"],
            Street.RIVER: ["2d"],
        },
        dealt={"Hero": ["Ah", "Kh"], "BTN": ["Qs", "Qh"]},
        showdowns=[
            ShowdownEntry(label="Hero", cards=["Ah", "Kh"]),
            ShowdownEntry(label="BTN", cards=["Qs", "Qh"]),
        ],
        summary=_pot(10_150),
        hand_no="RC-allin",
    )


def hand_screenshot(*, summary: SummaryInfo | None = None) -> EnrichedHand:
    """Рука со скриншота: карты героя прочитаны, карт оппонента источник не знает.

    Тот же шов с коллом, что `hand_short_all_in`, но провенанс — `screenshot`:
    экран не показывает карт оппонента, и вскрытие оппонента движок решает на
    доукомплектованных картах — это попадает в `not_checked` (`pass`, но
    «проверено не всё»).
    """
    actions = _acts(
        (Street.PREFLOP, "Hero", ActionKind.RAISE, None, 5000, "Hero: raises 4,900 to 5,000"),
        (Street.PREFLOP, "HJ", ActionKind.FOLD, None, None, "HJ: folds"),
        (Street.PREFLOP, "CO", ActionKind.FOLD, None, None, "CO: folds"),
        (Street.PREFLOP, "BTN", ActionKind.CALL, 5000, None, "BTN: calls 5,000"),
        (Street.PREFLOP, "SB", ActionKind.FOLD, None, None, "SB: folds"),
        (Street.PREFLOP, "BB", ActionKind.FOLD, None, None, "BB: folds"),
    )
    return _six_max(
        actions=actions,
        provenance=Provenance.SCREENSHOT,
        vision=VisionMeta(
            confidence={"hero_cards": 0.93, "pot": 0.71},
            needs_review=["pot"],
            unsure_fields=["pot"],
            image_hash="synthetic-image",
            displayed_pot=10_150,
        ),
        sb=50,
        bb=100,
        level=1,
        stacks=dict.fromkeys(_SEAT_BY_POSITION, 5000),
        posts=_blinds(50, 100),
        boards={
            Street.FLOP: ["Kd", "Td", "3s"],
            Street.TURN: ["Qd"],
            Street.RIVER: ["2d"],
        },
        dealt={"Hero": ["Ah", "Kh"]},
        showdowns=[ShowdownEntry(label="Hero", cards=["Ah", "Kh"])],
        summary=summary,
        hand_no="RC-screen",
    )


def _verdict(dp_index: int, *, zone: Zone = Zone.STRICT, **over: Any) -> PointVerdict:
    """Вердикт точки для панели: зона и допущение согласованы, как требует тип.

    Свои вердикты вместо прогона ядра — чтобы тест панели не зависел от того, что
    ядро сегодня умеет оценивать: панель показывает то, что ей дали.
    """
    payload: dict[str, Any] = {
        "dp_index": dp_index,
        "street": Street.RIVER,
        "spot": SpotKind.PREFLOP_OTHER,
        "zone": zone,
        "action_taken": "call",
        "best_action": "fold",
        "ev_diff_bb": -1.25,
        "tools": ["equity"],
    }
    payload.update(over)
    return PointVerdict.model_validate(payload)


def _analysis(en: EnrichedHand, *points: PointVerdict) -> AnalysisResult:
    return AnalysisResult(hand_no=en.hand.hand_no, points=list(points), ranked=[], total_ev_loss_bb=-1.25)


def _view(
    en: EnrichedHand,
    analysis: AnalysisResult | None = None,
    *,
    hand_zone: Zone | None = None,
    tournament_id: int | None = 17,
    session_id: int | None = None,
) -> ReplayView:
    return replay_view(
        en,
        analysis,
        hand_id=1041,
        tournament_id=tournament_id,
        session_id=session_id,
        hand_zone=hand_zone,
    )


def _frames_on(view: ReplayView, street: Street) -> list[ReplayFrame]:
    return [frame for frame in view.frames if frame.street is street and frame.action is not None]


def _raw_end_pot(view: ReplayView) -> int:
    """Банк к концу руки БЕЗ возврата сдачи — по одним кадрам.

    Предпоследний кадр плюс прибавка последнего действия. У паса прибавки нет
    (`amount_chips` нет), поэтому такой кадр банк не меняет. Так расхождение с
    `final_pot` можно назвать, не пересчитывая вклады заново.
    """
    last = view.frames[-1]
    if last.action is None or len(view.frames) == 1:
        return last.pot_chips
    previous = view.frames[-2]
    before = next(
        (bet.chips for bet in previous.bets if bet.label == last.action.label), 0
    )
    added = 0 if last.action.amount_chips is None else last.action.amount_chips - before
    return previous.pot_chips + added


def _check_against_engine(en: EnrichedHand, view: ReplayView) -> None:
    """Сверка кадров с движком — общая для синтетики и для сетки на 318 руках.

    Три утверждения спеки §3 и ни одного допуска:

    * конец каждой улицы, о которой движок записал банк, равен `pot_by_street`;
    * конец руки — `final_pot` и `stacks_end`;
    * разница между собранным банком и `final_pot` — ровно `uncalled` источника.
    """
    hand = en.hand
    report = en.report
    for street, expected in report.pot_by_street.items():
        index = list(Street).index(street)
        up_to = [frame for frame in view.frames if list(Street).index(frame.street) <= index]
        assert up_to, f"{hand.hand_no}: нет кадров до улицы {street}"
        assert up_to[-1].pot_chips == expected, (
            f"{hand.hand_no}: банк на конце {street} — {up_to[-1].pot_chips}, "
            f"движок сказал {expected}"
        )
    last = view.frames[-1]
    assert last.pot_chips == report.final_pot, hand.hand_no
    for seat in view.seats:
        if seat.label in report.stacks_end:
            assert last.stacks and next(
                stack.chips for stack in last.stacks if stack.label == seat.label
            ) == report.stacks_end[seat.label], (hand.hand_no, seat.label)
    uncalled = sum(entry.amount for entry in hand.uncalled)
    assert _raw_end_pot(view) - last.pot_chips == uncalled, hand.hand_no


# --- кадры -------------------------------------------------------------------


def test_the_first_frame_is_the_dead_money_from_the_recorded_posts():
    """Кадр 0: банк — сумма записанных постов, ставки — блайнды, хода ещё нет.

    Мёртвые деньги берутся из постов источника, а не из «анте × игроков + bb»:
    только так на коротком стека не окажется фишек, которых он не платил.
    """
    en = hand_hero_opens_then_checks()
    view = _view(en)
    first = view.frames[0]
    assert first.step == 0 and first.action is None
    assert first.street is Street.PREFLOP and first.board == []
    assert first.pot_chips == sum(post.amount for post in en.hand.posts) == 2100
    assert {bet.label: bet.chips for bet in first.bets} == {"SB": 500, "BB": 1000}
    assert first.to_act == "UTG"
    assert first.hero_dp_index is None


def test_the_pot_grows_by_the_committed_amount_not_by_the_call():
    """Двойной колл героя за улицу считается один раз: 21 000, а не 27 000.

    Сумма всех `committed_after` подряд посчитала бы первый колл героя и рейз
    спасовавшего UTG ещё раз — это и есть вторая арифметика ставок, которую тест
    ловит.
    """
    en = hand_double_call()
    view = _view(en)
    preflop = _frames_on(view, Street.PREFLOP)
    assert preflop[-1].pot_chips == 21_000
    naive = sum(
        action.committed_after for action in en.hand.actions if action.street is Street.PREFLOP
    )
    assert naive == 27_000 and naive != preflop[-1].pot_chips


def test_the_stack_is_the_start_minus_ante_and_committed():
    """Стек места на кадре — стартовый стек минус анте и вклады к шагу.

    Три точки: старт (анте уже в банке, но блайнды ещё перед местами), после
    открытия героя и после колла BB. Числа — записанные посты и вклады.
    """
    en = hand_hero_opens_then_checks()
    view = _view(en)
    stacks = {
        frame.step: {stack.label: stack.chips for stack in frame.stacks}
        for frame in view.frames[:7]
    }
    # 100 000 - анте 100 у всех; у блайндов ещё их посты.
    assert stacks[0]["Hero"] == 100_000 - 100
    assert stacks[0]["SB"] == 100_000 - 100 - 500
    assert stacks[0]["BB"] == 100_000 - 100 - 1000
    assert stacks[1]["Hero"] == 100_000 - 100 - 3000
    assert stacks[6]["BB"] == 100_000 - 100 - 3000


def test_the_frames_conserve_chips_on_every_hand():
    """Ни один кадр не создаёт и не теряет фишек: стеки плюс банк — старт раздачи.

    Свойство, которое ловит ошибку в анте (уровень вместо поста короткого стека)
    и в двойном счёте блайнда. Последний кадр исключён: на нём банк уже раздан, и
    в стеках он же — складывать его второй раз нельзя по определению.
    """
    en = hand_hero_opens_then_checks()
    view = _view(en)
    start = sum(player.stack for player in en.hand.players)
    for frame in view.frames[:-1]:
        assert sum(stack.chips for stack in frame.stacks) + frame.pot_chips == start, frame.step


def test_the_board_opens_street_by_street():
    """Борд кадра — карты, открытые к шагу; внутри улицы он один и тот же."""
    en = hand_hero_opens_then_checks()
    view = _view(en)
    boards = {
        street: {tuple(frame.board) for frame in _frames_on(view, street)}
        for street in (Street.PREFLOP, Street.FLOP, Street.TURN, Street.RIVER)
    }
    assert boards[Street.PREFLOP] == {()}
    assert boards[Street.FLOP] == {("Kd", "Td", "3s")}
    assert boards[Street.TURN] == {("Kd", "Td", "3s", "Qd")}
    assert boards[Street.RIVER] == {("Kd", "Td", "3s", "Qd", "2d")}


def test_the_last_frame_of_a_run_out_shows_the_whole_board():
    """Олл-ин-ранаут: ходов на новых улицах нет, борд виден на последнем кадре.

    Иначе карты, которыми решилась раздача, не показал бы ни один кадр.
    """
    en = hand_short_all_in()
    view = _view(en)
    last = view.frames[-1]
    assert last.street is Street.PREFLOP
    assert last.board == ["Kd", "Td", "3s", "Qd", "2d"]


def test_a_walk_returns_the_uncalled_bet_on_the_last_frame():
    """Пас всех до одного: банк последнего кадра меньше предыдущего — это возврат.

    Непоколленная ставка возвращается по `CanonicalHand.uncalled` на конце руки:
    банк падает с 4500 до 2500, а стек ставившего поднимается на те же 2000.
    Подгонять числа тут нечего — оба конца записаны в источнике.
    """
    en = hand_walk()
    view = _view(en)
    previous, last = view.frames[-2], view.frames[-1]
    assert previous.pot_chips == 4500
    assert last.pot_chips == 2500 == en.report.final_pot
    before = next(stack.chips for stack in previous.stacks if stack.label == "HJ")
    after = next(stack.chips for stack in last.stacks if stack.label == "HJ")
    # На последнем кадре стек — записанный `stacks_end` (там уже и возврат, и
    # выигранный банк): 100 000 - 3000 + 2000 + 2500.
    assert after == before + 2000 + 2500 == en.report.stacks_end["HJ"]


def test_the_end_of_the_hand_is_the_engine_pot_and_stacks():
    """Конец руки — записанные `final_pot` и `stacks_end`, а не выведенные заново.

    Распределение банка между претендентами не выводится из `side_pots` (там
    только претенденты), поэтому конечные стеки берутся у движка как есть —
    и это проверяется на всех четырёх синтетических формах раздачи.
    """
    for en in (
        hand_hero_opens_then_checks(),
        hand_walk(),
        hand_short_all_in(),
        hand_screenshot(),
    ):
        view = _view(en)
        last = view.frames[-1]
        assert last.pot_chips == en.report.final_pot, en.hand.hand_no
        assert {stack.label: stack.chips for stack in last.stacks} == en.report.stacks_end
        assert view.totals.stacks_end_bb == {
            label: bb_text(chips, en.hand.bb) for label, chips in en.report.stacks_end.items()
        }


def test_the_end_of_every_street_matches_the_engine_pot():
    """Сверка с движком на каждой улице каждой синтетической руки.

    Банк улицы в движке — `pot_by_street`; кадр на конце улицы обязан дать то же
    число. Это первое из трёх страховочных утверждений спеки §3.
    """
    for en in (
        hand_hero_opens_then_checks(),
        hand_walk(),
        hand_short_all_in(),
        hand_double_call(),
        hand_screenshot(),
    ):
        _check_against_engine(en, _view(en))


def test_the_only_difference_from_the_engine_pot_is_the_uncalled_return():
    """Всякое расхождение банка кадра с `final_pot` — ровно возврат сдачи.

    Иначе формула собрала бы не тот банк, и объяснять это было бы нечем: у руки
    без возврата разница обязана быть нулевой.
    """
    for en in (
        hand_hero_opens_then_checks(),
        hand_walk(),
        hand_short_all_in(),
        hand_double_call(),
    ):
        view = _view(en)
        uncalled = sum(entry.amount for entry in en.hand.uncalled)
        assert _raw_end_pot(view) - view.frames[-1].pot_chips == uncalled
        if not en.hand.uncalled:
            assert _raw_end_pot(view) == view.frames[-1].pot_chips == en.report.final_pot


# --- формат и слово действия --------------------------------------------------


def test_the_bb_format_has_no_tail_and_one_helper():
    """Формат BB один на весь экран: `100`, `97.4`, `2.1`, без хвоста `.0`.

    Помощник публичный и собран из `bb()` — второго округления в проекте не
    заводится, поэтому он не может разойтись с блоком «Что было».
    """
    assert bb_text(100_000, 1000) == "100"
    assert bb_text(97_400, 1000) == "97.4"
    assert bb_text(2100, 1000) == "2.1"
    assert bb_text(0, 1000) == "0"
    assert bb_text(10_150, 100) == "101.5"


def test_the_tag_words_are_the_language_of_the_player():
    """Тег говорит словами игрока: рейз, колл, фолд, чек, бет, олл-ин.

    Ни одного английского токена контракта («raise», «call») в теге: там, где
    игрок читает «рейз», движок пишет `ActionKind.RAISE`.
    """
    en = hand_hero_opens_then_checks()
    view = _view(en)
    tags = [frame.action.text for frame in view.frames if frame.action is not None]
    assert tags[0] == "опен 3"
    assert "фолд" in tags and "чек" in tags and "бет 4" in tags
    words = {"опен", "3-бет", "4-бет", "5-бет", "рейз", "колл", "фолд", "чек", "бет", "олл-ин"}
    assert all(text.split()[0] in words for text in tags)


def test_the_preflop_raise_gets_its_ordinal_name():
    """Рейзы префлопа получают порядковое имя: опен, 3-бет, 4-бет.

    Счёт — записанные действия улицы; одно и то же действие в блоке «Что было»
    читается теми же словами.
    """
    en = hand_double_call()
    view = _view(en)
    tags = [frame.action.text for frame in view.frames if frame.action is not None]
    assert tags[0] == "опен 3"
    assert tags[5] == "3-бет 9"


def test_the_tag_and_the_pot_are_counted_from_the_same_number():
    """Тег и банк считаются от одного числа — `committed_after` (raise-to).

    Прибавка банка на действии равна прибавке вклада этого места, а не доплате
    «сколько добавил»: иначе игрок увидел бы «рейз 2.3» при банке, выросшем на 1.3.
    """
    en = hand_hero_opens_then_checks()
    view = _view(en)
    for index in range(1, len(view.frames)):
        previous, frame = view.frames[index - 1], view.frames[index]
        action = frame.action
        assert action is not None
        # Вклад этого места на предыдущем кадре: на новой улице его ещё нет, и
        # `bets` предыдущего кадра пуст по определению.
        before = next((bet.chips for bet in previous.bets if bet.label == action.label), 0)
        if action.amount_chips is None:
            assert frame.pot_chips == previous.pot_chips
            continue
        added = action.amount_chips - before
        assert frame.pot_chips == previous.pot_chips + added, frame.step
        assert action.text.endswith(f" {bb_text(action.amount_chips, en.hand.bb)}")


# --- карты -------------------------------------------------------------------


def test_the_view_never_shows_the_cards_the_engine_filled_in():
    """Карты — только из источника; доукомплектованные движком не показываются.

    У скриншота карт оппонента нет вовсе, и в кадре они не появляются, хотя
    движок их раздал из остатка колоды, чтобы проиграть руку.
    """
    en = hand_screenshot()
    view = _view(en)
    seat = next(seat for seat in view.seats if seat.label == "BTN")
    assert seat.cards == []
    source = {(entry.label, tuple(entry.cards)) for entry in en.hand.showdowns}
    for seat in view.seats:
        known = en.hand.dealt.get(seat.label, []) or next(
            (list(entry.cards) for entry in en.hand.showdowns if entry.label == seat.label),
            [],
        )
        assert seat.cards == known
    assert ("BTN", ()) not in source


def test_a_screenshot_hides_the_opponents_cards_and_a_hand_history_does_not():
    """`hidden_opponent_cards`/`cards_hidden` — про источник, а не про движок.

    Скриншот не показывает карт оппонентов никогда: у его мест рубашка и подпись
    «карты не показаны». У hand history карты соперника известны, если он их
    показал, и герой видит свои всегда — и на скриншоте тоже.
    """
    screen = _view(hand_screenshot())
    assert opponent_cards_hidden(hand_screenshot().hand) is True
    hidden = {seat.label: seat.cards_hidden for seat in screen.seats}
    assert hidden["Hero"] is False and hidden["BTN"] is True
    # Карты героя экран показывает — они прочитаны и прятать их нечем.
    assert next(seat for seat in screen.seats if seat.is_hero).cards == ["Ah", "Kh"]

    history = _view(hand_hero_opens_then_checks())
    assert opponent_cards_hidden(hand_hero_opens_then_checks().hand) is False
    assert all(seat.cards_hidden is False for seat in history.seats)
    hero = next(seat for seat in history.seats if seat.is_hero)
    assert hero.cards == ["Kc", "Qc"] and hero.cards_hidden is False


def test_a_screenshot_keeps_the_cards_the_screen_actually_showed():
    """Флаг «рубашкой» не отменяет факт: показанные экраном карты остаются в данных.

    Экран сам решает, когда открыть вскрытие; выбросить прочитанное значило бы
    потерять факт источника, а не спрятать его. Отдельный случай от «карт нет
    вовсе» и потому отдельный тест: без него решение «прятать» тихо превратилось
    бы в «забыть».
    """
    en = hand_screenshot()
    with_shown_opponent = en.model_copy(
        update={
            "hand": en.hand.model_copy(
                update={
                    "showdowns": [
                        *en.hand.showdowns,
                        ShowdownEntry(label="BTN", cards=["Qs", "Qh"]),
                    ]
                }
            )
        }
    )
    en = enrich(with_shown_opponent.hand)
    view = _view(en)
    seat = next(seat for seat in view.seats if seat.label == "BTN")
    assert seat.cards == ["Qs", "Qh"]
    assert seat.cards_hidden is True


def test_the_hero_cards_come_from_the_source_dealt_line():
    """Карты героя — из `dealt` источника, и только оттуда."""
    en = hand_hero_opens_then_checks()
    view = _view(en)
    hero = next(seat for seat in view.seats if seat.is_hero)
    assert hero.cards == en.hand.dealt["Hero"] == ["Kc", "Qc"]
    assert hero.stack_start_chips == 100_000
    assert hero.stack_start_bb == "100"


# --- панели решений ----------------------------------------------------------


def test_a_frame_that_opens_a_panel_names_an_existing_panel():
    """`hero_dp_index` ведёт в существующую панель — и только на решении героя.

    Панель открывается там, где герой действовал и где есть вердикт; кадр без
    решения героя номера не несёт вовсе.
    """
    en = hand_walk()
    decision = en.report.decision_points[0]
    analysis = _analysis(en, _verdict(decision.index))
    view = _view(en, analysis)
    frames = [frame for frame in view.frames if frame.hero_dp_index is not None]
    assert len(frames) == 1
    assert frames[0].action is not None and frames[0].action.is_hero
    assert frames[0].hero_dp_index == decision.index
    assert [panel.dp_index for panel in view.points] == [decision.index]
    assert {frame.hero_dp_index for frame in view.frames} <= {None, decision.index}


def test_the_panel_carries_the_conditions_of_its_decision_point():
    """Условия панели — числа движка как есть: банк к решению, доплата, стек, SPR.

    `pot_before` движка может отличаться от банка на столе (когда стек героя
    упирается в потолок банка), и подменять одно другим нельзя.
    """
    en = hand_hero_opens_then_checks()
    decision = en.report.decision_points[0]
    analysis = _analysis(en, _verdict(decision.index, ev_diff_bb=-0.4))
    view = _view(en, analysis)
    panel = view.points[0]
    assert panel.conditions.position == decision.position
    assert panel.conditions.to_call_bb == bb_text(decision.to_call, en.hand.bb)
    assert panel.conditions.pot_before_bb == bb_text(decision.pot_before, en.hand.bb)
    assert panel.conditions.eff_stack_bb == bb_text(decision.eff_stack, en.hand.bb)
    assert panel.conditions.spr == (None if decision.spr is None else f"{decision.spr:.1f}")
    assert panel.ev_diff_bb == "−0.4"


def test_the_assumption_is_one_ready_line():
    """Допущение едет одной готовой строкой — как её печатает блок разбора бота.

    Клиент не склеивает «источник» и «долю рук» сам: текст собирает `presentation`,
    и веб с ботом говорят об одном допущении одинаково.
    """
    en = hand_walk()
    decision = en.report.decision_points[0]
    analysis = _analysis(
        en,
        _verdict(
            decision.index,
            zone=Zone.ASSUMING,
            assumption={
                "range": {"weights": {"AA": 1.0}},
                "source": "архетип",
                "note": "по частотам поля",
            },
            interval={"point_bb": -1.25, "low_bb": -3.0, "high_bb": 0.5, "near_zero": False},
            tools=["equity_vs_range"],
        ),
    )
    panel = _view(en, analysis).points[0]
    assert panel.zone is Zone.ASSUMING
    assert panel.assumption is not None
    assert panel.assumption.startswith("источник архетип · доля рук в диапазоне ")
    assert panel.assumption.endswith(" · по частотам поля")
    assert panel.interval is not None
    assert (panel.interval.point_bb, panel.interval.low_bb, panel.interval.high_bb) == (
        "−1.2",
        "−3.0",
        "+0.5",
    )
    assert panel.interval.near_zero is False
    assert panel.tools == ["equity_vs_range"]
    assert panel.ev_diff_bb == "−1.2"


def test_without_analysis_the_panels_are_absent_and_the_answer_says_so():
    """Руки без разбора: панелей нет, `available` false, ни одного индекса панели.

    «Разбора нет» не выдаётся за «разбор ничего не нашёл»: поля `None`, а не ноль.
    """
    view = _view(hand_hero_opens_then_checks())
    assert view.points == []
    assert view.analysis.available is False
    assert view.analysis.total_ev_loss_bb is None
    assert view.analysis.zone is None
    assert all(frame.hero_dp_index is None for frame in view.frames)


def test_the_hand_zone_is_not_invented():
    """Зона руки — из данных; её нет — `None`, а не самая уверенная подпись.

    Правило «по слабейшей из показанных точек» живёт в одном месте проекта
    (`worker.pipeline._hand_zone`), а не здесь, поэтому сборщик её только
    переносит.
    """
    en = hand_walk()
    decision = en.report.decision_points[0]
    analysis = _analysis(en, _verdict(decision.index))
    assert _view(en, analysis).analysis.zone is None
    assert _view(en, analysis, hand_zone=Zone.ASSUMING).analysis.zone is Zone.ASSUMING


def test_the_totals_name_the_final_pot_and_the_hero_delta():
    """Итог: конечный банк в BB и изменение стека героя тем же счётом, что в боте."""
    from harness.contracts.enriched import hero_stack_delta_bb
    from harness.explanation.hand_replay import signed_bb

    en = hand_walk()
    view = _view(en)
    assert view.totals.final_pot_bb == bb_text(en.report.final_pot, en.hand.bb)
    assert view.totals.hero_delta_bb == signed_bb(hero_stack_delta_bb(en))
    assert view.totals.side_pots == []


def test_a_split_pot_lists_its_parts_and_a_single_pot_stays_silent():
    """Деление банка — частями; у неделёного банка частей нет.

    Движок кладёт в `side_pots` ВСЕ поты, включая главный, поэтому список из одного
    элемента — обычный банк, и печатать его «частями» нечем (то же правило, что в
    блоке «Что было»). Претенденты приходят ключами мест, а не готовым текстом.
    """
    en = hand_short_all_in()
    split = en.model_copy(
        update={
            "report": en.report.model_copy(
                update={
                    "side_pots": [
                        SidePot(amount=5000, eligible=["Hero", "BTN"]),
                        SidePot(amount=5150, eligible=["BTN"]),
                    ]
                }
            )
        }
    )
    parts = _view(split).totals.side_pots
    assert [(part.amount_chips, part.amount_bb, part.eligible) for part in parts] == [
        (5000, "50", ["Hero", "BTN"]),
        (5150, "51.5", ["BTN"]),
    ]
    single = en.model_copy(
        update={
            "report": en.report.model_copy(
                update={"side_pots": [SidePot(amount=10_150, eligible=["Hero", "BTN"])]}
            )
        }
    )
    assert _view(single).totals.side_pots == []


def test_a_seat_without_an_end_stack_gets_no_result():
    """Нет стека на конец руки — нет итога: `None`, а не выдуманный ноль."""
    en = hand_walk()
    truncated = en.model_copy(
        update={"report": en.report.model_copy(update={"stacks_end": {"HJ": 102_500}})}
    )
    view = _view(truncated)
    assert view.totals.hero_delta_bb is None
    assert all(seat.result_bb is None for seat in view.seats if seat.label != "HJ")


def test_a_wrong_analysis_is_not_a_missing_analysis():
    """Разбор другой руки — рассинхрон данных, а не «нет разбора»: отказ с текстом."""
    en = hand_walk()
    foreign = AnalysisResult(hand_no="RC-other", points=[], ranked=[], total_ev_loss_bb=0.0)
    with pytest.raises(ValueError, match="RC-other"):
        _view(en, foreign)


# --- статус, контракт, ошибки -------------------------------------------------


def test_the_status_plate_carries_the_verdict_and_the_engine_trace():
    """Плашка статуса: вердикт, причины, непроверенное и трасса движка.

    У скриншота вскрытие решено на доукомплектованных картах — это видно в
    `not_checked`, хотя вердикт `pass`: «проверено не всё» и «не прошло проверку»
    разные сообщения.
    """
    en = hand_screenshot()
    view = _view(en)
    assert view.status.validation is en.verdict.status
    assert view.status.not_checked == en.verdict.not_checked
    assert view.status.not_checked
    assert view.status.reasons == en.verdict.reasons == []
    assert view.status.illegal_actions == [] and view.status.forfeits == []
    assert view.status.completeness is en.hand.completeness
    assert view.status.vision is not None
    assert view.status.vision.needs_review == ["pot"]
    assert view.status.vision.confidence["pot"] == 0.71


def test_a_rejected_hand_keeps_the_reason_and_the_frames():
    """`reject` не отменяет реплеер: кадры на месте, причина названа.

    Реплеер остаётся доступным (спека §7, п.4), а «почему» приходит полем
    `reasons`, а не собирается клиентом из русского текста движка.
    """
    en = hand_hero_opens_then_checks()
    broken = en.model_copy(
        update={"hand": en.hand.model_copy(update={"summary": _pot(15_000)})}
    )
    rechecked = enrich(broken.hand)
    assert rechecked.verdict.status == "reject"
    view = _view(rechecked)
    assert view.status.validation == "reject"
    assert view.status.reasons and "pot mismatch" in view.status.reasons[0]
    assert len(view.frames) == len(rechecked.hand.actions) + 1


def test_the_error_envelope_keeps_a_known_code():
    """Оболочка ошибки: код из закрытого списка спеки §4.3 и человеческий текст."""
    assert ERROR_CODES == {"not_found", "not_dev", "no_canonical", "no_enriched", "bad_request"}
    error = ErrorResponse.model_validate(
        {"error": {"code": "not_found", "message": "рука не найдена"}}
    )
    assert error.error.code == "not_found"
    with pytest.raises(ValidationError):
        ErrorResponse.model_validate({"error": {"code": "какая-то ошибка", "message": "?"}})


def test_the_contract_rejects_frames_that_are_not_numbered_from_zero():
    """Тип падает на дыре в нумерации кадров: по номеру клиент ходит стрелками."""
    view = _view(hand_walk())
    payload = view.model_dump(mode="json")
    payload["frames"] = payload["frames"][:1]
    payload["frames"][0]["step"] = 1
    with pytest.raises(ValidationError):
        ReplayView.model_validate(payload)


def test_the_contract_rejects_a_frame_linking_a_missing_panel():
    """`hero_dp_index` без панели — сломанный экран, и тип его не пропускает."""
    view = _view(hand_walk())
    payload = view.model_dump(mode="json")
    payload["frames"][1]["hero_dp_index"] = 7
    with pytest.raises(ValidationError):
        ReplayView.model_validate(payload)


def test_the_street_reached_is_the_latest_of_board_and_last_action():
    """`street_reached` — позднейшая из «борд доехал» и «последнее действие»."""
    assert street_reached(hand_hero_opens_then_checks().hand) is Street.RIVER
    assert street_reached(hand_short_all_in().hand) is Street.RIVER
    assert street_reached(hand_walk().hand) is Street.PREFLOP


def test_the_hand_block_carries_the_list_context():
    """Шапка руки несёт оба адреса списка: турнир у hand history, сессию у скрина.

    Счётчик «рука k из M» и переход к соседним рукам считаются по идентификатору
    списка; у скриншота турнира нет вовсе, и без `session_id` экран потерял бы
    контекст, хотя рука в базе привязана к сессии (спека §2).
    """
    screen = _view(hand_screenshot(), tournament_id=None, session_id=5)
    assert screen.hand.tournament_id is None and screen.hand.session_id == 5
    history = _view(hand_hero_opens_then_checks(), tournament_id=17, session_id=None)
    assert history.hand.tournament_id == 17 and history.hand.session_id is None


def test_the_view_survives_the_json_round_trip():
    """Ответ реплеера переживает сериализацию в JSON и обратно — как в фикстурах.

    Раунд-трип — то, что делает контракт контрактом: клиент получает ровно этот
    документ, и фикстуры проверяются тем же типом.
    """
    view = _view(hand_screenshot())
    assert ReplayView.model_validate_json(view.model_dump_json()) == view


# --- страховка на регрессионной сетке ----------------------------------------


@requires_fixtures
@pytest.mark.parametrize("path", FIXTURE_FILES)
def test_the_frames_match_the_engine_on_the_regression_grid(path: Path):
    """318 рук: имена в докстринге модуля, число здесь — смысл гейта.

    `test_the_end_of_every_street_matches_the_engine_pot` и
    `test_the_only_difference_from_the_engine_pot_is_the_uncalled_return` на одном
    примере доказывают формулу, но не её устойчивость к формам раздачи, которых в
    синтетике нет: возврат сложной формы, форфейт GG, короткий стек на анте. Здесь
    проходят ВСЕ руки файлов — те же, на которых стоит регрессионная сетка проекта.
    """
    from harness.parsers.hh_parser import parse_file

    raws = parse_file(path.read_text(encoding="utf-8"), source_ref=path.name)
    assert len(raws) in (146, 172)
    for raw in raws:
        en = enrich(normalize(raw))
        view = _view(en)
        _check_against_engine(en, view)
        start = sum(player.stack for player in en.hand.players)
        for frame in view.frames[:-1]:
            assert sum(stack.chips for stack in frame.stacks) + frame.pot_chips == start, (
                en.hand.hand_no,
                frame.step,
            )
            assert all(stack.chips >= 0 for stack in frame.stacks), (en.hand.hand_no, frame.step)


# --- фикстуры ----------------------------------------------------------------


def _fixtures_generator() -> Any:
    """Модуль генератора фикстур — импортом по пути, как внешний инструмент.

    `scripts/` не пакет, и в sys.path его нет: тест грузит файл напрямую, чтобы
    проверка «фикстуры — то, что генератор пишет сегодня» не требовала ставить
    скрипт в путь импорта.
    """
    path = ROOT / "scripts" / "replay_fixtures.py"
    spec = importlib.util.spec_from_file_location("replay_fixtures_under_test", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Модуль обязан быть в `sys.modules` ДО исполнения: `dataclass` в нём ищет
    # аннотации через `sys.modules[cls.__module__]` и на незарегистрированном
    # модуле падает.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_the_fixtures_are_valid_contract_documents():
    """Фикстуры проверяются теми же pydantic-моделями, что и ответ API (§9).

    Каждый файл — валидный `ReplayView`, список рук — валидный `HandList`, а
    манифест перечисляет все кейсы спеки §9: обычную руку, руку без разбора,
    `escalate`, `reject`, олл-ин, скрытые карты оппонентов.
    """
    manifest = json.loads((WEB_FIXTURES / "manifest.json").read_text(encoding="utf-8"))
    cases = {case["case"]: case for case in manifest["cases"]}
    assert set(cases) >= {
        "hand_history",
        "no_analysis",
        "escalate",
        "reject",
        "all_in",
        "hidden_cards",
    }
    seen: set[int] = set()
    for case in manifest["cases"]:
        document = json.loads((WEB_FIXTURES / case["file"]).read_text(encoding="utf-8"))
        view = ReplayView.model_validate(document)
        assert view.hand.hand_id == case["hand_id"]
        assert view.hand.tournament_id == case["tournament_id"]
        assert view.hand.session_id == case["session_id"]
        assert view.hand.hand_id not in seen
        seen.add(view.hand.hand_id)
    hand_list = HandList.model_validate(
        json.loads((WEB_FIXTURES / manifest["hand_list"]).read_text(encoding="utf-8"))
    )
    assert hand_list.total == len(hand_list.items)
    assert {item.hand_id for item in hand_list.items} == seen


def test_the_fixtures_are_what_the_generator_writes_today():
    """Фикстуры на диске совпадают с выводом генератора — иначе фронт смотрит на ложь.

    Без этой сверки контракт и фикстуры расходятся молча: правится сборщик, а
    клиент продолжает разрабатываться против вчерашнего документа.
    """
    generator = _fixtures_generator()
    generated = generator.build_documents()
    on_disk = {
        name: json.loads((WEB_FIXTURES / name).read_text(encoding="utf-8"))
        for name in generated
    }
    assert set(on_disk) == set(generated)
    for name, document in generated.items():
        assert on_disk[name] == document, f"{name} на диске не совпадает с генератором"
