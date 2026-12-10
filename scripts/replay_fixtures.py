"""Фикстуры реплеера для фронтенда: синтетические руки, прогнанные конвейером.

Пишет `web/fixtures/*.json` и `web/fixtures/manifest.json` — ровно те документы,
которые отдаёт `GET /api/hands/{id}` (и `GET /api/hands` для списка). Фронтенд
разрабатывается на них, пока API не готов (спека
`docs/superpowers/specs/2026-12-09-replayer-web-spec.md`, §9), и проверяет их
своей `zod`-схемой; Python-тест проверяет те же файлы pydantic-моделями
(`tests/test_replay_view.py`).

**Руки синтетические, и это не удобство, а условие публикации.** Репозиторий
открыт, реальные hand history в него не попадают (`.githooks/pre-push`,
`docs/publishing-policy.md`). Поэтому рука строится `RawHand` + `normalize`:
никакого текста формата GG, никакого маркера `Poker Hand #` в файлах. Числа
(посты, вклады, `SUMMARY`) заданы руками и посчитаны на бумаге — так фикстура
доказывает формулу кадров, а не повторяет её.

**Набор кейсов — спека §9** плюс один сверх него: возврат непоколленной ставки
(`walk_uncalled`), потому что это единственное место, где банк на экране
УМЕНЬШАЕТСЯ на последнем кадре, и фронт обязан это пережить.

Существование кейсов проверяется утверждением, а не надеждой: генератор падает,
если рука не получила задуманный вердикт. Иначе `escalate` в фикстурах незаметно
стал бы `pass`, и фронт отлаживал бы плашку, которой на экране не бывает.

Запуск:

    uv run python scripts/replay_fixtures.py

Проверки дублируют `tests/test_replay_view.py` намеренно (та же практика, что у
`scripts/grid_report.py`): генератор — инструмент данных, гейт — тест.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from harness.analysis import analyze_hand
from harness.contracts import (
    ActionKind,
    AnalysisResult,
    Collected,
    EnrichedHand,
    Post,
    PostKind,
    Provenance,
    RawAction,
    RawHand,
    SeatInfo,
    ShowdownEntry,
    Street,
    SummaryInfo,
    Uncalled,
    ValidationStatus,
    VisionMeta,
)
from harness.contracts.enriched import hero_stack_delta_bb
from harness.contracts.replay import HandList, HandListItem, ReplayView
from harness.engine import enrich
from harness.explanation.hand_replay import signed_bb
from harness.normalizer import normalize
from harness.presentation.replay_view import (
    bb_text,
    opponent_cards_hidden,
    replay_view,
    street_reached,
)
from harness.worker.pipeline import _hand_zone

ROOT = Path(__file__).parent.parent
OUT = ROOT / "web" / "fixtures"

# Момент раздачи у всех фикстур один и тот же: генерация обязана быть
# воспроизводимой, иначе тест «фикстуры — то, что генератор пишет сегодня» падал бы
# от одного запуска к другому, а диффы пестрели бы датами.
_T0 = datetime(2026, 12, 1, 19, 42, 11, tzinfo=UTC)

# Рассадка 6-max: подпись места -> место. Кнопка на месте 3, поэтому позиции
# нормалайзера (SB, BB, UTG, HJ, CO, BTN) совпадают с подписями мест, и порядок
# хода на префлопе читается прямо в списке действий.
_SEAT_BY_POSITION = {"SB": 4, "BB": 5, "UTG": 6, "HJ": 1, "CO": 2, "BTN": 3}

_SCHEMA_VERSION = 1

# Синтетический идентификатор турнира в БАЗЕ (не строковый номер источника):
# у скриншотных рук турнира нет, у них есть сессия.
_TOURNAMENT = 17
_SESSION = 5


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
    sb: int = 500,
    bb: int = 1000,
    level: int = 12,
) -> EnrichedHand:
    """Синтетическая рука 6-max: `RawHand` -> `CanonicalHand` -> `EnrichedHand`.

    Подписи мест — позициями, герой занимает позицию `hero_position` (подпись
    места меняется на «Hero», позиции остальных не двигаются). Все подписи в
    постах, действиях и вскрытиях задаются позициями и переводятся здесь же —
    так сценарий руки читается без сверки мест по кнопке.
    """
    labels = {
        position: ("Hero" if position == hero_position else position)
        for position in _SEAT_BY_POSITION
    }

    def seat(label: str) -> str:
        return labels.get(label, label)

    seats = [
        SeatInfo(seat=seat_no, label=labels[position], stack=(stacks or {}).get(position, 100_000))
        for position, seat_no in _SEAT_BY_POSITION.items()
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
        tournament_name="Synthetic $0",
        level=level,
        sb=sb,
        bb=bb,
        ante=antes,
        timestamp=_T0,
        table_name="s",
        max_seats=6,
        button_seat=_SEAT_BY_POSITION["BTN"],
        seats=sorted(seats, key=lambda seat_info: seat_info.seat),
        posts=hand_posts,
        actions=[action.model_copy(update={"label": seat(action.label)}) for action in actions],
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


def _blinds(sb: int = 500, bb: int = 1000) -> list[Post]:
    return [
        Post(label="SB", kind=PostKind.SMALL_BLIND, amount=sb),
        Post(label="BB", kind=PostKind.BIG_BLIND, amount=bb),
    ]


def _pot(total: int) -> SummaryInfo:
    """`SUMMARY` источника с банком, который в этой руке действительно собрался."""
    return SummaryInfo(total_pot=total, rake=0, jackpot=0, bingo=0, fortune=0, tax=0)


# --- руки --------------------------------------------------------------------


def hand_hero_opens_then_checks() -> EnrichedHand:
    """Обычная рука GG: герой открывает с UTG, BB коллирует, чек до ривера.

    Банк по улицам: 7100 префлоп (анте 600 + SB 500 + два вклада по 3000), флоп
    15 100 (два вклада по 4000), тёрн и ривер не меняются. Числа посчитаны на
    бумаге по постам и вкладам — сводка `SUMMARY` становится независимым фактом,
    и вердикт `pass` доказывает, что движок собрал те же деньги.
    """
    return _six_max(
        actions=_acts(
            (
                Street.PREFLOP,
                "Hero",
                ActionKind.RAISE,
                None,
                3000,
                "Hero: raises 2,000 to 3,000",
            ),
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
        ),
        antes=100,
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
        hand_no="RC-1001",
    )


def hand_double_call() -> EnrichedHand:
    """Двойной колл героя за улицу: колл на опен и колл на ре-рейз.

    Банк префлопа 21 000 (UTG 3000, герой 9000, BB 9000): блайнд героя сидит в
    его же вкладе, а первый колл не считается дважды. На флопе BB ставит, герой
    пасует — ставка возвращается, конечный банк остаётся 21 000.
    """
    return _six_max(
        actions=_acts(
            (
                Street.PREFLOP,
                "UTG",
                ActionKind.RAISE,
                None,
                3000,
                "UTG: raises 2,000 to 3,000",
            ),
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
        ),
        posts=_blinds(),
        boards={Street.FLOP: ["Kd", "Td", "3s"]},
        dealt={"Hero": ["Kc", "Qc"]},
        hero_position="SB",
        uncalled=[Uncalled(label="BB", amount=5000)],
        collected=[Collected(label="BB", amount=21_000)],
        summary=_pot(21_000),
        hand_no="RC-1002",
    )


def hand_all_in() -> EnrichedHand:
    """Олл-ин до вскрытия: шов героя, колл, ранаут борда без единого хода.

    Ставки 50/100 и стеки по 5000: шов 5000, колл 5000, банк 10 150 (мёртвые SB
    50 и BB 100). Борд доезжает до ривера картами, ходов на новых улицах нет —
    единственное место, где этот борд показать, последний кадр руки.
    """
    return _six_max(
        actions=_acts(
            (
                Street.PREFLOP,
                "Hero",
                ActionKind.RAISE,
                None,
                5000,
                "Hero: raises 4,900 to 5,000 and is all-in",
            ),
            (Street.PREFLOP, "HJ", ActionKind.FOLD, None, None, "HJ: folds"),
            (Street.PREFLOP, "CO", ActionKind.FOLD, None, None, "CO: folds"),
            (Street.PREFLOP, "BTN", ActionKind.CALL, 5000, None, "BTN: calls 5,000"),
            (Street.PREFLOP, "SB", ActionKind.FOLD, None, None, "SB: folds"),
            (Street.PREFLOP, "BB", ActionKind.FOLD, None, None, "BB: folds"),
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
        dealt={"Hero": ["Ah", "Kh"], "BTN": ["Qs", "Qh"]},
        showdowns=[
            ShowdownEntry(label="Hero", cards=["Ah", "Kh"]),
            ShowdownEntry(label="BTN", cards=["Qs", "Qh"]),
        ],
        summary=_pot(10_150),
        hand_no="RC-1005",
    )


def hand_walk() -> EnrichedHand:
    """Все спасовали на рейз: на последнем кадре возвращается непоколленная ставка.

    Герой пасует первым (UTG), HJ открывает 3000, остальные пасуют. Ставка HJ
    сверх большого блайнда (2000) возвращается ему, поэтому банк последнего кадра
    МЕНЬШЕ предыдущего: 4500 -> 2500. Это не ошибка кадра, а возврат сдачи.
    """
    return _six_max(
        actions=_acts(
            (Street.PREFLOP, "Hero", ActionKind.FOLD, None, None, "Hero: folds"),
            (Street.PREFLOP, "HJ", ActionKind.RAISE, None, 3000, "HJ: raises 2,000 to 3,000"),
            (Street.PREFLOP, "CO", ActionKind.FOLD, None, None, "CO: folds"),
            (Street.PREFLOP, "BTN", ActionKind.FOLD, None, None, "BTN: folds"),
            (Street.PREFLOP, "SB", ActionKind.FOLD, None, None, "SB: folds"),
            (Street.PREFLOP, "BB", ActionKind.FOLD, None, None, "BB: folds"),
        ),
        posts=_blinds(),
        dealt={"Hero": ["7d", "2c"]},
        uncalled=[Uncalled(label="HJ", amount=2000)],
        collected=[Collected(label="HJ", amount=2500)],
        summary=_pot(2500),
        hand_no="RC-1007",
    )


def hand_screenshot(
    *, hand_no: str = "RC-1006", collected: list[Collected] | None = None
) -> EnrichedHand:
    """Рука со скриншота: карты героя прочитаны, карт оппонента источник не знает.

    Тот же шов с коллом, что `hand_all_in`, но провенанс — `screenshot`: экран не
    показывает карт оппонента, вскрытие оппонента движок решает на
    доукомплектованных картах, и это попадает в `not_checked` — вердикт `pass`,
    но «проверено не всё». Сводки `SUMMARY` у скриншота нет: живой стол её не
    печатает.
    """
    return _six_max(
        actions=_acts(
            (
                Street.PREFLOP,
                "Hero",
                ActionKind.RAISE,
                None,
                5000,
                "Hero: raises 4,900 to 5,000 and is all-in",
            ),
            (Street.PREFLOP, "HJ", ActionKind.FOLD, None, None, "HJ: folds"),
            (Street.PREFLOP, "CO", ActionKind.FOLD, None, None, "CO: folds"),
            (Street.PREFLOP, "BTN", ActionKind.CALL, 5000, None, "BTN: calls 5,000"),
            (Street.PREFLOP, "SB", ActionKind.FOLD, None, None, "SB: folds"),
            (Street.PREFLOP, "BB", ActionKind.FOLD, None, None, "BB: folds"),
        ),
        provenance=Provenance.SCREENSHOT,
        vision=VisionMeta(
            confidence={"hero_cards": 0.93, "pot": 0.71},
            needs_review=["pot"],
            unsure_fields=["pot"],
            image_hash="synthetic-screen",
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
        collected=collected,
        summary=None,
        hand_no=hand_no,
    )


@dataclass(frozen=True)
class Case:
    """Один файл фикстур: рука, разбор и адреса руки в БД.

    `hand_index` — как в базе, с нуля (спека §2); на экране «рука N из M» номер
    считает клиент. Идентификаторы синтетические, но разных рук — разные.
    """

    name: str
    title: str
    description: str
    hand: EnrichedHand
    analysis: AnalysisResult | None
    hand_id: int
    hand_index: int
    tournament_id: int | None
    session_id: int | None
    shows: tuple[str, ...]


def _analyzed(hand: EnrichedHand) -> AnalysisResult:
    return analyze_hand(hand)


def build_cases() -> list[Case]:
    """Кейсы спеки §9 плюс возврат непоколленной ставки.

    Разбор прогоняется только там, где он есть в жизни: руку с `reject`/`escalate`
    в глубокий разбор не отправляют, поэтому у этих кейсов панелей нет — так же,
    как их не будет в ответе API.
    """
    normal = hand_hero_opens_then_checks()
    double_call = hand_double_call()
    all_in = hand_all_in()
    walk = hand_walk()
    screen = hand_screenshot()
    escalate_source = hand_screenshot(hand_no="RC-1003")
    reject = hand_hero_opens_then_checks()
    reject = reject.model_copy(
        update={
            "hand": reject.hand.model_copy(
                update={"hand_no": "RC-1004", "summary": _pot(15_000)}
            )
        }
    )
    reject = enrich(reject.hand)
    escalate = escalate_source.model_copy(
        update={
            "hand": escalate_source.hand.model_copy(
                update={"collected": [Collected(label="Hero", amount=1500)]}
            )
        }
    )
    escalate = enrich(escalate.hand)

    return [
        Case(
            name="hand_history",
            title="Обычная рука из hand history",
            description=(
                "Разбор есть: панели решений на кадрах героя, вскрытие показано, "
                "карты оппонента известны."
            ),
            hand=normal,
            analysis=_analyzed(normal),
            hand_id=1041,
            hand_index=0,
            tournament_id=_TOURNAMENT,
            session_id=None,
            shows=("replay", "decision_panel", "showdown"),
        ),
        Case(
            name="no_analysis",
            title="Рука без разбора",
            description=(
                "Реплеер работает, панелей нет: `analysis.available = false`, "
                "кадры не открывают панель."
            ),
            hand=double_call,
            analysis=None,
            hand_id=1042,
            hand_index=1,
            tournament_id=_TOURNAMENT,
            session_id=None,
            shows=("replay", "no_analysis", "uncalled_return"),
        ),
        Case(
            name="escalate",
            title="Проверено не полностью (escalate)",
            description=(
                "Скриншот: выплата не сошлась с расчётом, а вскрытие решено на "
                "доукомплектованных картах — плашка статуса со списком проверок."
            ),
            hand=escalate,
            analysis=None,
            hand_id=1043,
            hand_index=0,
            tournament_id=None,
            session_id=_SESSION,
            shows=("replay", "escalate", "hidden_opponent_cards"),
        ),
        Case(
            name="reject",
            title="Не прошла проверку (reject)",
            description=(
                "Банк сводки не сошёлся с расчётом: реплеер остаётся доступным, "
                "плашка называет причину, панели разбора нет."
            ),
            hand=reject,
            analysis=None,
            hand_id=1044,
            hand_index=2,
            tournament_id=_TOURNAMENT,
            session_id=None,
            shows=("replay", "reject"),
        ),
        Case(
            name="all_in",
            title="Олл-ин до вскрытия",
            description=(
                "Шов и колл на префлопе, борд доезжает без ходов: карты ранаута "
                "видны на последнем кадре, тёрн и ривер своих кадров не имеют."
            ),
            hand=all_in,
            analysis=_analyzed(all_in),
            hand_id=1045,
            hand_index=3,
            tournament_id=_TOURNAMENT,
            session_id=None,
            shows=("replay", "all_in", "runout_board"),
        ),
        Case(
            name="hidden_cards",
            title="Скрытые карты оппонентов (скриншот)",
            description=(
                "Источник не показывает карт оппонента: у мест `cards_hidden`, "
                "вскрытие решено на доукомплектованных картах — строка в `not_checked`."
            ),
            hand=screen,
            analysis=_analyzed(screen),
            hand_id=1046,
            hand_index=1,
            tournament_id=None,
            session_id=_SESSION,
            shows=("replay", "hidden_opponent_cards", "not_checked"),
        ),
        Case(
            name="walk_uncalled",
            title="Все спасовали: возврат непоколленной ставки",
            description=(
                "Банк последнего кадра меньше предыдущего: непоколленная ставка "
                "возвращена. Кейс сверх §9 — этого движения денег не видно больше нигде."
            ),
            hand=walk,
            analysis=_analyzed(walk),
            hand_id=1047,
            hand_index=4,
            tournament_id=_TOURNAMENT,
            session_id=None,
            shows=("replay", "uncalled_return"),
        ),
    ]


def _view(case: Case) -> ReplayView:
    """Ответ реплеера для кейса — тот же сборщик, что у API.

    `hand_index` проставляет воркер при сохранении; здесь рука собирается мимо
    базы, поэтому номер ставится явно — иначе в фикстуре списка не было бы «руки
    N из M».
    """
    hand = case.hand.hand.model_copy(update={"hand_index": case.hand_index})
    en = case.hand.model_copy(update={"hand": hand})
    zone = None if case.analysis is None else _hand_zone(case.analysis, en.verdict.not_checked)
    return replay_view(
        en,
        case.analysis,
        hand_id=case.hand_id,
        tournament_id=case.tournament_id,
        session_id=case.session_id,
        hand_zone=zone,
    )


def _list_item(case: Case) -> HandListItem:
    """Строка списка рук: только записанные величины, ни одного пересчёта.

    `hero_decisions` — число точек решения героя в отчёте движка; `pot_bb` —
    `final_pot` в BB; `hidden_opponent_cards` — тот же признак источника, что у
    мест. Всё остальное — поля канона как есть.
    """
    hand = case.hand.hand
    hero = next((player for player in hand.players if player.label == hand.hero_label), None)
    delta = hero_stack_delta_bb(case.hand) if hero is not None else None
    return HandListItem(
        hand_id=case.hand_id,
        hand_no=hand.hand_no,
        hand_index=case.hand_index,
        tournament_id=case.tournament_id,
        session_id=case.session_id,
        provenance=hand.provenance,
        level=hand.level,
        sb=hand.sb,
        bb=hand.bb,
        ante=hand.ante,
        hero_position=None if hero is None else hero.position,
        hero_cards=list(hand.dealt.get(hand.hero_label, [])),
        street_reached=street_reached(hand),
        pot_bb=bb_text(case.hand.report.final_pot, hand.bb),
        hero_delta_bb=None if delta is None else signed_bb(delta),
        validation=case.hand.verdict.status,
        analyzed=case.analysis is not None,
        hero_decisions=len(case.hand.report.decision_points),
        hidden_opponent_cards=opponent_cards_hidden(hand),
    )


def _manifest(cases: list[Case]) -> dict[str, Any]:
    """Манифест: какие кейсы есть, что каждый показывает и где лежит.

    `shows` — состояния экрана из спеки §7, которые кейс делает достижимыми:
    по нему фронтенд выбирает, что открыть, не читая описаний.
    """
    return {
        "schema_version": _SCHEMA_VERSION,
        "generated_by": "scripts/replay_fixtures.py",
        "note": "Руки синтетические: реальные hand history в репозиторий не попадают.",
        "hand_list": "hand_list.json",
        "api": {
            "hand_list": "GET /api/hands?tournament_id=17",
            "replay": "GET /api/hands/{hand_id}",
        },
        "cases": [
            {
                "case": case.name,
                "title": case.title,
                "description": case.description,
                "file": f"{case.name}.json",
                "hand_id": case.hand_id,
                "hand_index": case.hand_index,
                "tournament_id": case.tournament_id,
                "session_id": case.session_id,
                "validation": case.hand.verdict.status,
                "shows": list(case.shows),
            }
            for case in cases
        ],
    }


def build_documents() -> dict[str, dict[str, Any]]:
    """Все документы фикстур по именам файлов — так их проверяет тест дрейфа.

    Функция без побочных эффектов: ничего не пишет и не читает окружение, поэтому
    её можно звать из теста и сравнивать с файлами на диске.
    """
    cases = build_cases()
    documents: dict[str, dict[str, Any]] = {}
    items: list[HandListItem] = []
    for case in cases:
        _assert_expected_verdict(case)
        documents[f"{case.name}.json"] = _view(case).model_dump(mode="json")
        items.append(_list_item(case))
    documents["hand_list.json"] = HandList(total=len(items), items=items).model_dump(mode="json")
    documents["manifest.json"] = _manifest(cases)
    return documents


def _assert_expected_verdict(case: Case) -> None:
    """Кейс обязан получить тот вердикт, ради которого заведён.

    Без этой проверки `escalate` мог бы незаметно стать `pass`: плашка, которую
    фронт отлаживает, на экране не появлялась бы никогда, а фикстура считалась бы
    верной.
    """
    expected = {
        "hand_history": ValidationStatus.PASS,
        "no_analysis": ValidationStatus.PASS,
        "escalate": ValidationStatus.ESCALATE,
        "reject": ValidationStatus.REJECT,
        "all_in": ValidationStatus.PASS,
        "hidden_cards": ValidationStatus.PASS,
        "walk_uncalled": ValidationStatus.PASS,
    }[case.name]
    status = case.hand.verdict.status
    if status is not expected:
        raise SystemExit(
            f"кейс {case.name}: ожидался вердикт {expected}, получен {status}: "
            f"{case.hand.verdict.reasons}"
        )


def main() -> None:
    """Записать фикстуры: по файлу на кейс плюс список и манифест."""
    documents = build_documents()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, document in sorted(documents.items()):
        path = OUT / name
        path.write_text(
            json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(f"написан {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
