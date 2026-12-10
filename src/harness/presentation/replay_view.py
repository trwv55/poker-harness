"""Сборка ответа реплеера: кадры раздачи, места, панели решений.

Спека — `docs/superpowers/specs/2026-12-09-replayer-web-spec.md`, §3 (кадры) и
§4 (контракт). Модуль **чистый**: данных из БД, Телеграма и `harness.platform` он
не знает, вход приходит аргументами, ответ возвращается значением (`ReplayView`
из `contracts.replay`). Единственная новая логика во всей задаче — здесь: движок
не меняется (вариант B спеки), кадры собираются из уже посчитанного
`EnrichedHand`.

**Деньги кадров — суммы записанных величин, а не вторая арифметика ставок.**

* мёртвые деньги кадра — записанные посты источника (`Post`): анте и блайнды;
* вклады — `CanonicalAction.committed_after` («итого поставлено на улице после
  действия», raise-to), а не приращения и не суммы из `RawAction`;
* анте места — его собственный записанный пост, а не поле уровня: у короткого
  стека пост урезан, и `hand.ante` вычел бы у него больше, чем он заплатил
  (на сетке из 318 рук это ровно одна рука, и она видна тестом сохранения фишек,
  `test_the_frames_conserve_chips_on_every_hand`);
* непоколленная ставка возвращается только на последнем кадре руки и берётся из
  `CanonicalHand.uncalled`, а не досчитывается как «лишнее сверх второго вклада»;
* стеки на конец руки и конечный банк — ЗАПИСАННЫЕ `EngineReport.stacks_end` и
  `EngineReport.final_pot`: распределение банка выводить нечем (кто выиграл —
  знает движок, а `side_pots` перечисляет только претендентов).

Ни одно из этих чисел не подгоняется под движок. Расхождение — сигнал: тесты
`tests/test_replay_view.py` сверяют конец каждой улицы с `pot_by_street`, конец
руки с `final_pot`/`stacks_end`, а всякую разницу с `final_pot` — с `uncalled`
(спека §3, «страховочные тесты»).

**Карты — только из источника.** `dealt` героя и `showdowns`; карты, которые
движок доукомплектовал из остатка колоды, не показываются никогда — в
`CanonicalHand` их и нет, и это единственная причина, по которой модуль может их
«не увидеть». `boards` идут в кадры по улицам.

**Формат BB — один на весь экран** (`bb_text`): не больше одного знака после
точки, без хвоста `.0` (`100`, `97.4`, `2.3`). Он собран ИЗ существующего `bb()`
снятием хвоста, а не второй формулой округления, — так у блока «Что было» и у
экрана не может разъехаться округление. Знак величины — типографский минус
существующего `signed_bb()`, клиент знак не рисует.

Тесты модуля названы в его докстрингах поимённо — каждый держит одно из правил
выше; сетка на 318 руках гейтится `@requires_fixtures` и без приватных HH
пропускается, а не падает.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from harness.contracts.analysis import (
    AnalysisResult,
    Assumption,
    EvInterval,
    Zone,
)
from harness.contracts.canonical import CanonicalAction, CanonicalHand
from harness.contracts.enriched import DecisionPoint, EnrichedHand, hero_stack_delta_bb
from harness.contracts.raw import ActionKind, PostKind, Provenance, Street
from harness.contracts.replay import (
    ActionView,
    AnalysisView,
    ChipStack,
    ConditionsView,
    DecisionPanel,
    HandView,
    IntervalView,
    ReplayFrame,
    ReplayView,
    SeatView,
    SidePotView,
    StatusView,
    TotalsView,
    VisionStatusView,
)
from harness.explanation.hand_replay import bb, signed_bb

__all__ = [
    "bb_text",
    "opponent_cards_hidden",
    "provenance_hides_opponent_cards",
    "replay_view",
    "street_reached",
    "street_reached_from",
]

# Точность разности стеков — та же, что у `hero_stack_delta_bb` (`_DELTA_PRECISION`
# в `contracts.enriched`): итог места считается одной величиной и одной точностью,
# иначе герой и оппонент с одинаковым изменением стека показали бы разные числа.
_DELTA_PRECISION = 6

# Слова действий — язык игрока, не токены движка. Словарь тот же по составу, что
# `explanation.hand_replay._ACTION_WORD` и `presentation.messages._ACTION_WORD`:
# тег кадра читается рядом с блоком «Что было» в боте, и «bet» вместо «бет» было
# бы видно игроку (`test_the_tag_words_are_the_language_of_the_player`).
_ACTION_WORD: dict[ActionKind, str] = {
    ActionKind.FOLD: "фолд",
    ActionKind.CHECK: "чек",
    ActionKind.CALL: "колл",
    ActionKind.BET: "бет",
    ActionKind.RAISE: "рейз",
}

# Порядковые имена рейзов префлопа: первый — «опен», дальше 3-бет, 4-бет. Счёт уже
# записанных действий улицы, не новая величина; правило и словарь — те же, что в
# блоке «Что было» (`test_the_preflop_raise_gets_its_ordinal_name`).
_RERAISE_WORD: dict[int, str] = {1: "опен", 2: "3-бет", 3: "4-бет", 4: "5-бет"}

# Виды действий, у которых у места стоят фишки: у паса и чека показывать нечего.
_MONEY_ACTIONS = frozenset({ActionKind.CALL, ActionKind.BET, ActionKind.RAISE})

# Ключ сопоставления кадра с точкой решения: `DecisionPoint.action` — то же
# действие канона, но после круга через базу это другой объект. Сравниваем по
# составу, а не по идентичности: (улица, место, вид, итог) однозначно называет
# действие одного места внутри улицы, потому что вклад на улице только растёт.
_ActionKey = tuple[Street, str, ActionKind, int]


def bb_text(value_chips: int, big_blind: int) -> str:
    """Сумма в BB для экрана: не больше одного знака после точки, без хвоста `.0`.

    Единственный формат величин реплеера (спека §4.2): `100`, `97.4`, `2.3`, — и
    публичный, потому что им же пользуется список рук (`HandListItem.pot_bb`) и
    панели. Собран ИЗ `bb()`: второй формулы округления в проекте не заводится,
    расходиться с «Что было» нечему (`test_the_bb_format_has_no_tail_and_one_
    helper`). Ровно так же снимает хвост `explanation.hand_replay._stack_bb` —
    когда у него появится публичное имя, этот помощник должен исчезнуть.
    """
    return bb(value_chips, big_blind).removesuffix(".0")


def provenance_hides_opponent_cards(provenance: Provenance) -> bool:
    """Правило «карты оппонентов скрыты» — по ОДНОМУ провенансу, без руки.

    Нужно списку рук: `GET /api/hands` строит `HandListItem` из SQL-проекции и
    целой `CanonicalHand` не имеет, а `hidden_opponent_cards` обязан отвечать тем
    же правилом, что `SeatView.cards_hidden` в реплее. Вторая копия `provenance
    is Provenance.SCREENSHOT` разошлась бы с этой при первом же новом источнике.
    """
    return provenance is Provenance.SCREENSHOT


def opponent_cards_hidden(hand: CanonicalHand) -> bool:
    """Источник не показывает карт оппонентов никогда — это скриншот.

    Та же величина, что `HandListItem.hidden_opponent_cards` и `SeatView.
    cards_hidden` у всех мест кроме героя: клиент по ней рисует рубашку с
    подписью «карты не показаны», а не пустое место. У hand history карты
    соперника бывают известны (вскрытие), у скрина их в данных нет вовсе
    (`test_a_screenshot_hides_the_opponents_cards_and_a_hand_history_does_not`).
    """
    return provenance_hides_opponent_cards(hand.provenance)


def street_reached_from(
    boards: Mapping[Street, Sequence[str]], last_action_street: Street | None
) -> Street:
    """Та же улица, но по частям: `boards` и улица последнего действия.

    Списку рук (`GET /api/hands`) `CanonicalHand` целиком недоступен — он читает
    jsonb по путям, а не десериализует канон (спека §5). Поэтому правило живёт
    здесь ОДИН раз, а `street_reached` ниже передаёт сюда те же два факта из
    руки. Вторая реализация «самой поздней улицы» в SQL разошлась бы с реплеем
    молча.
    """
    seen: list[Street] = [street for street in boards if boards[street]]
    if last_action_street is not None:
        seen.append(last_action_street)
    return max(seen, key=_street_index, default=Street.PREFLOP)


def street_reached(hand: CanonicalHand) -> Street:
    """Самая поздняя улица, до которой дошла раздача: борд или последнее действие.

    Правило спеки §4.1 — «самая поздняя улица с картами борда или последняя улица
    действия», и берётся позднейшая из двух: олл-ин-ранаут доезжает до ривера
    картами, не имея там ни одного хода, а раздача, кончившаяся пасом на флопе,
    доходит до флопа действием (`test_the_street_reached_is_the_latest_of_board_
    and_last_action`). Меньше префлопа не бывает: пост блайндов — не улица.
    """
    return street_reached_from(
        hand.boards, hand.actions[-1].street if hand.actions else None
    )


def _street_index(street: Street) -> int:
    return list(Street).index(street)


def _antes(hand: CanonicalHand) -> tuple[dict[str, int], int]:
    """Анте по местам — записанными постами: `(по местам, всего мёртвых анте)`.

    Мёртвые анте для банка и анте для стека берутся из одного источника, иначе
    кадр не сойдётся сам с собой: поле уровня `hand.ante` совпадает с постом в
    317 руках из 318, а в одной — короткий стек заплатил меньше, и вычитать у него
    уровень значило бы выдумать фишки, которых он не платил
    (`test_the_frames_conserve_chips_on_every_hand`).
    """
    per_seat: dict[str, int] = dict.fromkeys((player.label for player in hand.players), 0)
    total = 0
    for post in hand.posts:
        if post.kind is PostKind.ANTE:
            per_seat[post.label] = per_seat.get(post.label, 0) + post.amount
            total += post.amount
    return per_seat, total


def _blinds(hand: CanonicalHand) -> dict[str, int]:
    """Блайнды, уже сидящие перед местами на старте раздачи (из записанных постов).

    Канон говорит, что блайнды входят в `committed_after` первого круга
    (`contracts.canonical`), поэтому вклады мест считаются от действий; но первый
    кадр показывает ставки ДО первого хода, и брать их, кроме постов, неоткуда.
    """
    blinds: dict[str, int] = {}
    for post in hand.posts:
        if post.kind in (PostKind.SMALL_BLIND, PostKind.BIG_BLIND):
            blinds[post.label] = blinds.get(post.label, 0) + post.amount
    return blinds


def _action_key(action: CanonicalAction) -> _ActionKey:
    return (action.street, action.label, action.kind, action.committed_after)


def _action_word(action: CanonicalAction, raise_ordinal: int) -> str:
    """Слово действия для тега: олл-ин, порядковый рейз префлопа или вид действия.

    Порядок проверок — как в блоке «Что было»: `олл-ин` перекрывает вид действия
    (у олл-ина видно, что это шов или колл на стек, но игрок читает «олл-ин»), а
    порядковое имя получает только повышение префлопа.
    """
    if action.is_all_in and action.kind in _MONEY_ACTIONS:
        return "олл-ин"
    if action.kind is ActionKind.RAISE and action.street is Street.PREFLOP:
        return _RERAISE_WORD.get(raise_ordinal, "рейз")
    return _ACTION_WORD[action.kind]


def _action_text(hand: CanonicalHand, action: CanonicalAction, raise_ordinal: int) -> str:
    """Тег действия: слово и — у действий с деньгами — «сколько стало» в BB.

    Число берётся из `committed_after` (raise-to), того же, что стоит в
    `amount_bb`: тег и банк обязаны считаться от одного числа, иначе игрок увидит
    «рейз 2.3» при банке, выросшем на 1.3 (спека §4.2,
    `test_the_tag_and_the_pot_are_counted_from_the_same_number`).
    """
    word = _action_word(action, raise_ordinal)
    if action.kind not in _MONEY_ACTIONS:
        return word
    return f"{word} {bb_text(action.committed_after, hand.bb)}"


def _raise_ordinals(hand: CanonicalHand) -> dict[int, int]:
    """Номер рейза префлопа по индексу действия в руке: 1 — опен, 2 — 3-бет.

    Считаются только повышения префлопа: постфлоп-рейзы порядковых имён не носят,
    и попади они в счёт — «опен» уехал бы не на первый опен раздачи.
    """
    ordinals: dict[int, int] = {}
    raises = 0
    for index, action in enumerate(hand.actions):
        if action.street is Street.PREFLOP and action.kind is ActionKind.RAISE:
            raises += 1
            ordinals[index] = raises
    return ordinals


def _board(hand: CanonicalHand, street: Street, *, final: bool) -> list[str]:
    """Борд кадра: карты, открытые к шагу.

    Внутри улицы борд один и тот же — все карты улиц до текущей включительно.
    У ПОСЛЕДНЕГО кадра руки борд полный: раздача кончилась, и карты ранаута
    открыты, иначе олл-ин, доехавший до ривера без единого хода, не показал бы
    своего борда ни в одном кадре (`test_the_last_frame_of_a_run_out_shows_the_
    whole_board`).
    """
    streets = (
        list(Street)
        if final
        else [item for item in Street if _street_index(item) <= _street_index(street)]
    )
    return [card for item in streets for card in hand.boards.get(item, [])]


def _position_by_label(hand: CanonicalHand) -> dict[str, str]:
    return {player.label: player.position for player in hand.players}


def _frames(en: EnrichedHand, panels: Mapping[_ActionKey, int]) -> list[ReplayFrame]:
    """Кадры раздачи: старт и по одному на действие, из записанных величин.

    Банк кадра — мёртвые анте плюс вклады всех улиц к шагу включительно, поэтому
    он включает ставки текущего круга (они же показаны отдельно, в `bets`) и
    растёт на каждом действии (спека §3.2). Стек места — стартовый стек минус
    анте и все вклады к шагу (спека §3.3).

    На последнем кадре деньги уже разведены: непоколленная ставка возвращена
    (`CanonicalHand.uncalled`), банк — `final_pot`, стеки — `stacks_end`. Поэтому
    на нём банк может УМЕНЬШИТЬСЯ против предыдущего кадра: это возврат сдачи, а
    не ошибка (`test_a_walk_returns_the_uncalled_bet_on_the_last_frame`).
    """
    hand = en.hand
    report = en.report
    antes, ante_total = _antes(hand)
    positions = _position_by_label(hand)
    ordinals = _raise_ordinals(hand)
    last_step = len(hand.actions)
    uncalled = sum(entry.amount for entry in hand.uncalled)
    frames: list[ReplayFrame] = []
    # Вклады по местам и улицам: последнее записанное значение на узел, блайнды —
    # из постов. Сумма всех `committed_after` подряд сосчитала бы колл дважды,
    # если место называло сумму дважды за улицу
    # (`test_the_pot_grows_by_the_committed_amount_not_by_the_call`).
    per_seat: dict[str, dict[Street, int]] = {
        player.label: {street: 0 for street in Street} for player in hand.players
    }
    for label, chips in _blinds(hand).items():
        if label in per_seat:
            per_seat[label][Street.PREFLOP] = chips

    for step in range(last_step + 1):
        final = step == last_step
        action = hand.actions[step - 1] if step else None
        street = action.street if action is not None else Street.PREFLOP
        if action is not None:
            row = per_seat.setdefault(action.label, {item: 0 for item in Street})
            row[action.street] = action.committed_after
        committed_all = {label: sum(row.values()) for label, row in per_seat.items()}
        pot = ante_total + sum(committed_all.values())
        chips_left = {
            player.label: player.stack - antes.get(player.label, 0) - committed_all.get(
                player.label, 0
            )
            for player in hand.players
        }
        if final:
            pot -= uncalled
            for player in hand.players:
                end = report.stacks_end.get(player.label)
                if end is not None:
                    chips_left[player.label] = end

        bets = [
            ChipStack(
                label=player.label,
                chips=per_seat[player.label][street],
                bb=bb_text(per_seat[player.label][street], hand.bb),
            )
            for player in hand.players
            if per_seat[player.label][street] > 0
        ]
        stacks = [
            ChipStack(
                label=player.label,
                chips=chips_left[player.label],
                bb=bb_text(chips_left[player.label], hand.bb),
            )
            for player in hand.players
        ]
        dp_index = None if action is None else panels.get(_action_key(action))
        frames.append(
            ReplayFrame(
                step=step,
                street=street,
                board=_board(hand, street, final=final),
                action=None
                if action is None
                else ActionView(
                    label=action.label,
                    position=positions.get(action.label, action.label),
                    kind=action.kind,
                    amount_bb=bb_text(action.committed_after, hand.bb)
                    if action.kind in _MONEY_ACTIONS
                    else None,
                    amount_chips=action.committed_after
                    if action.kind in _MONEY_ACTIONS
                    else None,
                    is_all_in=action.is_all_in,
                    is_hero=action.label == hand.hero_label,
                    text=_action_text(hand, action, ordinals.get(step - 1, 0)),
                ),
                pot_chips=pot,
                pot_bb=bb_text(pot, hand.bb),
                bets=bets,
                stacks=stacks,
                to_act=positions.get(hand.actions[step].label)
                if step < last_step
                else None,
                hero_dp_index=dp_index,
            )
        )
    return frames


def _delta_bb(en: EnrichedHand, label: str) -> str | None:
    """Изменение стека места за раздачу в BB со знаком — или `None`, если нечем.

    У героя — `hero_stack_delta_bb` (единственная формулировка его итога в
    проекте, спека §4.1: `hero_delta_bb` — это она), у остальных — та же разность
    стеков движка той же точности. `None`, когда движок не отдал стек на конец
    руки: у прерванного реплея итог не выводится, а выдумывать ноль нельзя
    (`test_a_seat_without_an_end_stack_gets_no_result`).
    """
    hand = en.hand
    end = en.report.stacks_end.get(label)
    start = next((player.stack for player in hand.players if player.label == label), None)
    if end is None or start is None:
        return None
    if label == hand.hero_label:
        return signed_bb(hero_stack_delta_bb(en))
    return signed_bb(round((end - start) / hand.bb, _DELTA_PRECISION))


def _cards(en: EnrichedHand) -> dict[str, list[str]]:
    """Карты мест — только из источника: `dealt` героя и записи вскрытия.

    У героя карты известны всегда (у скрина они видны на столе) — из `dealt`, а
    если источник их туда не положил, из его же записи вскрытия. У остальных —
    только то, что игроки показали: доукомплектованные движком карты не
    показываются никогда, и в каноне их нет
    (`test_the_view_never_shows_the_cards_the_engine_filled_in`).
    """
    hand = en.hand
    shown: dict[str, list[str]] = {}
    for entry in hand.showdowns:
        if entry.cards:
            shown.setdefault(entry.label, []).extend(entry.cards)
    cards: dict[str, list[str]] = {}
    for player in hand.players:
        if player.label == hand.hero_label:
            source = list(hand.dealt.get(player.label, [])) or list(shown.get(player.label, []))
        else:
            source = list(shown.get(player.label, []))
        cards[player.label] = source
    return cards


def _seats(en: EnrichedHand) -> list[SeatView]:
    """Места за столом: позиция, стартовый стек, карты и итог раздачи.

    `cards_hidden` ставится месту, чьих карт источник не показывает (скриншот).
    Сами карты источника при этом не выбрасываются: если экран их всё же показал
    (вскрытие), это факт, и прятать его от клиента — не наше решение; флаг
    говорит «по умолчанию рубашкой», а показывать или нет — решает экран
    (`test_a_screenshot_hides_the_opponents_cards_and_a_hand_history_does_not`).
    """
    hand = en.hand
    hidden = opponent_cards_hidden(hand)
    cards = _cards(en)
    return [
        SeatView(
            seat=player.seat,
            label=player.label,
            position=player.position,
            identity=player.identity,
            is_hero=player.label == hand.hero_label,
            stack_start_bb=bb_text(player.stack, hand.bb),
            stack_start_chips=player.stack,
            cards=cards[player.label],
            cards_hidden=hidden and player.label != hand.hero_label,
            result_bb=_delta_bb(en, player.label),
        )
        for player in hand.players
    ]


def _status(en: EnrichedHand) -> StatusView:
    """Плашка статуса: вердикт валидатора и то, чего на этом входе не проверить.

    `illegal_actions` и `forfeits` берутся из отчёта движка как есть: это его
    трасса, и пересказывать её своими словами значило бы завести второй источник
    правды о том, что движок увидел.
    """
    hand = en.hand
    vision = hand.vision
    return StatusView(
        validation=en.verdict.status,
        reasons=list(en.verdict.reasons),
        not_checked=list(en.verdict.not_checked),
        illegal_actions=list(en.report.illegal_actions),
        forfeits=list(en.report.forfeits),
        completeness=hand.completeness,
        vision=None
        if vision is None
        else VisionStatusView(
            needs_review=list(vision.needs_review),
            unsure_fields=list(vision.unsure_fields),
            confidence=dict(vision.confidence),
            image_hash=vision.image_hash,
        ),
    )


def _totals(en: EnrichedHand) -> TotalsView:
    """Итог раздачи: конечный банк, изменение стека героя, деление банка.

    Деление печатается, только когда его было: движок кладёт в `side_pots` все
    поты, включая главный, и один элемент — это неделёный банк (то же правило, что
    в блоке «Что было», `explanation.hand_replay._side_pots_line`).
    """
    hand = en.hand
    hero = hand.hero_label
    report = en.report
    return TotalsView(
        final_pot_bb=bb_text(report.final_pot, hand.bb),
        hero_delta_bb=_delta_bb(en, hero),
        side_pots=[]
        if len(report.side_pots) <= 1
        else [
            SidePotView(
                amount_chips=pot.amount,
                amount_bb=bb_text(pot.amount, hand.bb),
                eligible=list(pot.eligible),
            )
            for pot in report.side_pots
        ],
        stacks_end_bb={
            label: bb_text(chips, hand.bb) for label, chips in report.stacks_end.items()
        },
    )


def _interval(interval: EvInterval | None) -> IntervalView | None:
    """Интервал EV — три величины со знаком, как их печатает блок разбора."""
    if interval is None:
        return None
    return IntervalView(
        point_bb=signed_bb(interval.point_bb),
        low_bb=signed_bb(interval.low_bb),
        high_bb=signed_bb(interval.high_bb),
        near_zero=interval.near_zero,
    )


def _assumption_text(assumption: Assumption | None) -> str | None:
    """Допущение точки — готовая строка, теми же словами, что блок разбора в боте.

    Клиент текст не склеивает (правило единого голоса: человеческие пояснения
    собирает `presentation`), поэтому в контракт едет строка, а не два поля. Состав
    и подписи — те же, что в `presentation.messages` («источник … · доля рук в
    диапазоне … · заметка»), чтобы веб и бот говорили об одном допущении одинаково
    (`test_the_assumption_is_one_ready_line`). Сам диапазон (веса 169 классов)
    остаётся здесь: его потребитель — картинка матрицы, а она вне v1 (спека §12).
    """
    if assumption is None:
        return None
    share = f"{100.0 * assumption.range.fraction_of_hands():.1f}%"
    note = f" · {assumption.note}" if assumption.note else ""
    return f"источник {assumption.source} · доля рук в диапазоне {share}{note}"


def _conditions(decision: DecisionPoint, hand: CanonicalHand) -> ConditionsView:
    """Условия точки — числа движка как есть, без подмены банком на столе.

    `pot_before` движка может отличаться от банка кадра, когда стек героя
    упирается в потолок банка (`engine.replay`): подменять одно другим нельзя, а
    подписать на экране — обязательно (спека §4.2).
    """
    spr = decision.spr
    return ConditionsView(
        position=decision.position,
        to_call_bb=bb_text(decision.to_call, hand.bb),
        pot_before_bb=bb_text(decision.pot_before, hand.bb),
        eff_stack_bb=bb_text(decision.eff_stack, hand.bb),
        spr=None if spr is None else f"{spr:.1f}",
    )


def _panels(en: EnrichedHand, analysis: AnalysisResult | None) -> list[DecisionPanel]:
    """Панели решений: вердикт ядра плюс условия точки из движка.

    Связь вердикта с кадром — по `PointVerdict.dp_index` и `DecisionPoint.index`:
    движок перечисляет решения героя подряд с нуля, поэтому индекс и есть ключ.
    Вердикт, чьей точки в отчёте движка нет, пропускается: у него нет условий, а
    панель без условий — половина ответа, выданная за целый (это же — след
    рассинхрона при смене движка, и видно его в тесте контракта, а не на экране).
    """
    if analysis is None:
        return []
    by_index = {decision.index: decision for decision in en.report.decision_points}
    panels = [
        DecisionPanel(
            dp_index=point.dp_index,
            street=point.street,
            spot=point.spot,
            zone=point.zone,
            action_taken=point.action_taken,
            best_action=point.best_action,
            ev_diff_bb=signed_bb(point.ev_diff_bb),
            interval=_interval(point.interval),
            assumption=_assumption_text(point.assumption),
            tools=list(point.tools),
            mismatch=point.mismatch,
            conditions=_conditions(by_index[point.dp_index], en.hand),
        )
        for point in analysis.points
        if point.dp_index in by_index
    ]
    panels.sort(key=lambda panel: panel.dp_index)
    return panels


def _panels_by_action(en: EnrichedHand, panels: list[DecisionPanel]) -> dict[_ActionKey, int]:
    """Индекс панели по действию кадра — для `ReplayFrame.hero_dp_index`.

    Кадр открывает панель тогда и только тогда, когда на нём стоит решение героя,
    у которого панель есть. Поэтому `hero_dp_index` заполняется здесь, а не в
    `_frames`: связь «действие → точка решения» знает движок, а «точка → панель» —
    этот словарь, и смешивать их в одном месте значило бы потерять одно из правил
    (`test_a_frame_that_opens_a_panel_names_an_existing_panel`).
    """
    known = {panel.dp_index for panel in panels}
    return {
        _action_key(decision.action): decision.index
        for decision in en.report.decision_points
        if decision.index in known
    }


def replay_view(
    en: EnrichedHand,
    analysis: AnalysisResult | None = None,
    *,
    hand_id: int,
    tournament_id: int | None = None,
    session_id: int | None = None,
    hand_zone: Zone | None = None,
) -> ReplayView:
    """Собрать ответ реплеера одной руки из уже посчитанного и уже разобранного.

    `en` — конвейерный выход (`hands.enriched`), `analysis` — разбор
    (`analyses.result`), `None` у неразобранной руки: реплеер тогда работает, а
    панелей нет, и `analysis.available` говорит это клиенту прямо, чтобы «разбора
    нет» не читалось как «разбор ничего не нашёл».

    `hand_id`, `tournament_id` и `session_id` — идентификаторы В БАЗЕ (у скриншота
    турнира нет: `None`, зато есть сессия); их знает только тот, кто читает БД, а
    модуль чистый — поэтому они приходят сюда аргументами, а не добываются здесь
    запросом. Для перехода между руками нужен идентификатор списка, и строковый
    номер турнира из источника (`CanonicalHand.tournament_id`) им не является
    (`test_the_hand_block_carries_the_list_context`).

    `hand_zone` — зона доверия всей руки. Её НЕ выводим здесь: правило «по
    слабейшей из показанных точек» живёт в одном месте проекта
    (`worker.pipeline._hand_zone`, читается статус-строкой бота), и вторая
    реализация развела бы две подписи одного разбора. Нет зоны в данных —
    `None` (спека §4.2: «зона руки не выдумывается»). Считает её вызывающий:
    у API это тот же `_hand_zone`, у генератора фикстур — он же, и разойтись
    двум зонам одной руки негде.

    Разбор другой руки — не «нет разбора», а рассинхрон данных: панели собрать не
    из чего, и тихо отдать пустой список значило бы соврать игроку о том, что его
    руку не разбирали.
    """
    hand = en.hand
    if analysis is not None and analysis.hand_no != hand.hand_no:
        raise ValueError(
            f"разбор руки {analysis.hand_no!r} подан для руки {hand.hand_no!r}"
        )
    panels = _panels(en, analysis)
    return ReplayView(
        hand=HandView(
            hand_id=hand_id,
            hand_no=hand.hand_no,
            hand_index=hand.hand_index,
            provenance=hand.provenance,
            tournament_id=tournament_id,
            session_id=session_id,
            level=hand.level,
            sb=hand.sb,
            bb=hand.bb,
            ante=hand.ante,
            ante_type=hand.ante_type,
            timestamp=hand.timestamp,
            hero_label=hand.hero_label,
        ),
        status=_status(en),
        seats=_seats(en),
        frames=_frames(en, _panels_by_action(en, panels)),
        points=panels,
        totals=_totals(en),
        analysis=AnalysisView(
            available=analysis is not None,
            zone=hand_zone,
            total_ev_loss_bb=None
            if analysis is None
            else signed_bb(analysis.total_ev_loss_bb),
        ),
    )
