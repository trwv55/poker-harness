"""Маршрутизация вопроса игрока к расчёту: модель выбирает имя, считает код.

Расчёты словаря подключены модели инструментами: у `/ask` — шесть, у агента —
все имена `CalcName` (диапазон соперника и эквити против него — только агенту,
`AGENT_ONLY_CALCS`). Модель не пишет SQL и
не считает: она называет инструмент и подставляет параметры, инструмент зовёт
`calcs.run` и возвращает выжимку его выхода, модель излагает эту выжимку
словами. Всё, что в ответе окажется сверх выхода инструмента, отбраковывается
(`explanation.question.check_answer`).

**Четыре ограничения, и каждое здесь механическое, а не в тексте промпта.**

1. *Число только из выхода инструмента.* Разрешённые числа — выход того
   вызова, который действительно состоялся (`CalcRun.digest`), а не всё, что
   модель могла бы вспомнить; непрошедший текст теряется целиком
   (`test_a_number_the_tool_did_not_return_costs_the_whole_prose`).
2. *Ответ называет расчёт.* `CalcRun.result` возвращается вызывающему, и подпись
   собирает `presentation` по полю `CalcResult.calc` — модель в подписи не
   участвует (`test_the_answer_names_the_calculation_it_came_from`).
3. *Один вопрос — один расчёт.* Второй успешный вызов инструмента не
   выполняется вовсе: он возвращает отказ, а первый результат остаётся
   единственным (`test_the_second_calculation_is_refused`). Перебор срезов
   запрещён не уговором: нарежь достаточно мелко, и отклонение найдётся по
   случайности. Это правило `/ask`; у агента потолок 8
   (`CalcRun(max_calcs=…)`, `test_the_ninth_calculation_is_refused`).
4. *Нет подходящего расчёта — отказ.* Ответ без единого вызова инструмента
   игроку не показывается вовсе (`result is None`,
   `test_a_question_without_a_calculation_is_refused`), сколько бы уверенно он
   ни звучал: сказать что-то о покере, ничего не посчитав, модель может всегда.

**Почему пакет `calcs`, а не `explanation`.** Инструменту нужна база, а
конвейерные пакеты про базу не знают (CLAUDE.md, правило зависимостей).
Выжимка и проверка ответа живут в `explanation.question` — они чистые, — а
склейка «база + модель» здесь, рядом со словарём, который она вызывает.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypeVar

from pydantic import BaseModel
from pydantic_ai import ToolReturn
from pydantic_ai.tools import Tool
from sqlalchemy.ext.asyncio import AsyncSession

from harness.analysis.charts import parse_range
from harness.calcs import run
from harness.contracts import (
    BetSizeThreshold,
    CalcName,
    CalcParams,
    CalcResult,
    CoverageParams,
    DefenseParams,
    DefenseResult,
    EquityVsRangeParams,
    EquityVsRangeResult,
    FieldThreshold,
    FrequencyStat,
    HeroFrequencyParams,
    LeaksParams,
    OpponentFrequencyParams,
    OpponentRangeParams,
    OpponentRangeResult,
    PointFilter,
    RangeNarrowing,
    SpotKind,
    Street,
    Subject,
    ThresholdParams,
    ThresholdResult,
    ThresholdSide,
    Window,
    Zone,
)
from harness.explanation.question import (
    QuestionDraft,
    agent_digest,
    check_answer,
    question_digest,
    question_prompt,
    size_bb,
)
from harness.explanation.verdict_text import Digest, UnfaithfulText
from harness.memory.repos import OpponentsRepo

__all__ = ["CalcRun", "QuestionLLM", "QuestionOutcome", "answer_question", "tools_for"]

_T = TypeVar("_T", bound=BaseModel)

# Окно, которое модель вправе назвать. Идентификатор сессии в параметрах
# инструмента не появляется: его подставляет код по вопросу «этот вечер или
# вся история», а выдуманный моделью номер сессии молча сузил бы выборку.
WindowArg = Literal["all", "evening"]

# Сколько раз модели дают исправить СВОЙ аргумент, не уронив задачу. Ноль
# (умолчание `Agent(retries=0)` в фасаде) означал бы, что опечатка в значении
# перечисления стоит игроку всего ответа: расчёта при неудачной проверке
# аргумента не случилось, поэтому повтор здесь ничего не пересчитывает
# (`test_a_wrong_argument_value_is_handed_back_to_the_model`).
_TOOL_RETRIES = 1

_ONE_CALC_ONLY = (
    "Расчёт по этому вопросу уже выполнен. Один вопрос — один расчёт: "
    "ответьте по тому, что уже посчитано."
)


class QuestionLLM(Protocol):
    """Та часть фасада `platform.llm.LLM`, которой пользуется маршрутизация.

    Протокол, а не импорт класса: тестам нужен двойник без сети и без
    Postgres, а настоящий `LLM` подходит под него структурно — у него шире
    `purpose` и конкретнее метаданные.
    """

    async def __call__(
        self,
        purpose: Literal["question_answer"],
        schema: type[_T],
        *,
        prompt: str,
        tools: Sequence[Tool[None]] = (),
        trace_id: int,
    ) -> tuple[_T, Any]: ...


@dataclass(frozen=True, slots=True)
class QuestionOutcome:
    """Чем кончился вопрос: расчёт (если он нашёлся) и слова к нему (если прошли).

    Две независимые величины, и оба `None` — законные состояния:

    * `result is None` — подходящего расчёта в словаре нет, игроку идёт отказ
      со списком того, что посчитать можно;
    * `result` есть, `prose is None` — числа посчитаны, а слова к ним не
      прошли проверку; игрок получает числа без прозы.
    """

    result: CalcResult | None
    prose: str | None


class CalcRun:
    """Расчёты одного хода и их выжимки — то, что копит прогон.

    Не возвращаемое значение, а объект: инструменты замыкаются на нём, и после
    вызова модели вызывающий читает отсюда то, что действительно посчиталось.
    `max_calcs=1` — `/ask`: второй успешный вызов получает отказ
    (`test_the_second_calculation_is_refused`). Агент передаёт 8 (спека агента
    №1, §5): девятый получает отказ (`test_the_ninth_calculation_is_refused`).
    `calls` — журнал каждого вызова, удачного или нет: имя, параметры, выход,
    зона, время (спека агента №1, §8, «Журнал»;
    `test_the_journal_names_calls_checks_and_the_rewrite`).

    `sizes_from` — откуда вправе прийти банк и ставка для `defense_frequency` и
    порога `bet_size`. `None` — `/ask`: размеры из вопроса игрока, не
    проверяются (`test_ask_does_not_check_the_sizes`). Агент передаёт числа
    сводки разбора, реплик игрока и выходов расчётов вечера; к ним добавляются
    выходы расчётов этого хода
    (`test_a_size_from_an_earlier_calculation_of_the_same_turn_is_computed`).
    Размер не оттуда — инструмент не считает и отвечает модели отказом
    (`test_an_invented_pot_is_refused_by_the_tool_and_allows_nothing`,
    `test_a_pot_from_the_hand_summary_is_computed_and_shown_in_bb`).

    С `sizes_from` размеры у этих двух инструментов в BB, как в разборе
    (`pot_before_bb`, `bet_bb`), у `/ask` — в фишках
    (`test_agent_tools_take_sizes_in_bb_and_ask_tools_in_chips`): сводка печатает
    суммы в BB, и целые фишки из неё не взять. Внутрь расчёта они идут целыми
    сотыми долями BB (`_BB_SCALE`); выход зависит только от отношения ставки к
    банку (`test_sizes_in_bb_give_the_same_result_as_chips_of_the_same_ratio`).

    `analysis_id` — указатель разбора руки вечера, его подставляет код, не
    модель. Без него `opponent_range` и `equity_vs_range` не считают и отвечают
    модели отказом (`test_without_a_hand_analysis_the_range_tool_says_so`).

    `narrowings` — сужения `equity_vs_range` из истории вечера, к ним добавляются
    удачные сужения этого хода; `equity_vs_range` берёт из них сужение строго
    предыдущей улицы (`prior_for`). `player_classes` — классы, которые игрок назвал записью
    в репликах этой руки: только их `equity_vs_range` добавляет вне чарта
    (план 2026-10-17, пп. 6 и 9).
    """

    def __init__(
        self,
        max_calcs: int = 1,
        sizes_from: frozenset[float] | None = None,
        analysis_id: int | None = None,
        narrowings: Sequence[RangeNarrowing] = (),
        player_classes: frozenset[str] = frozenset(),
    ) -> None:
        self.max_calcs = max_calcs
        self.sizes_from = sizes_from
        self.analysis_id = analysis_id
        self.discussion_session_id: int | None = None
        self.user_literal_ranges: frozenset[str] = frozenset()
        self.literal_required: bool = False
        self.literal_error: str | None = None
        self.narrowings: list[RangeNarrowing] = list(narrowings)
        self.player_classes = player_classes
        self.results: list[CalcResult] = []
        self.digests: list[Digest] = []
        self.calls: list[dict[str, Any]] = []

    def actual_for(
        self, analysis_id: int, opponent_position: str
    ) -> tuple[dict[Street, RangeNarrowing], list[Street]]:
        """Актуальные сужения этого соперника в этой руке по улицам и улицы, чьё сужение
        сброшено: по порядку сужений в разговоре пересужение более ранней улицы
        сбрасывает сужения более поздних (решение владельца 2026-10-28;
        `test_a_new_flop_narrowing_resets_the_turn_narrowing`). Позицию к верхнему регистру
        приводит граница инструмента (`test_a_lower_case_position_is_the_same_opponent`)."""
        streets = list(Street)
        actual: dict[Street, RangeNarrowing] = {}
        reset: set[Street] = set()
        for narrowing in self.narrowings:
            if (narrowing.analysis_id, narrowing.opponent_position) != (
                analysis_id, opponent_position
            ):
                continue
            later = [st for st in actual if streets.index(st) > streets.index(narrowing.street)]
            for st in later:
                del actual[st]
                reset.add(st)
            reset.discard(narrowing.street)
            actual[narrowing.street] = narrowing
        return actual, sorted(reset, key=streets.index)

    def prior_for(
        self, analysis_id: int, opponent_position: str, street: Street
    ) -> RangeNarrowing | None:
        """Актуальное сужение того же соперника в той же руке строго на предыдущей
        улице (`actual_for`); у ривера без сужения тёрна — сужение флопа (годно оно,
        только если на тёрне ставок не было: это решает ядро по руке,
        `opponent_range.previous_streets`); `None` — нет ни того, ни другого
        (`test_the_prior_is_the_last_narrowing_of_the_previous_street`). Что без него,
        решает `opponent_range.narrow`: флоп сужается от стартового, тёрн и ривер —
        отказ."""
        streets = list(Street)
        index = streets.index(street)
        if index == 0:
            return None
        actual, _reset = self.actual_for(analysis_id, opponent_position)
        candidates = [streets[index - 1]]
        if street is Street.RIVER:
            candidates.append(Street.FLOP)
        for previous in candidates:
            if previous in actual:
                return actual[previous]
        return None

    def reset_for(self, analysis_id: int, opponent_position: str) -> list[Street]:
        """Улицы, чьё сужение сброшено пересужением более ранней (`actual_for`)."""
        return self.actual_for(analysis_id, opponent_position)[1]

    def last_for(self, analysis_id: int, opponent_position: str) -> RangeNarrowing | None:
        """Последнее сужение этого соперника в этой руке, любой улицы: его классы вне
        чарта `added` принимает без новой просьбы игрока
        (`test_classes_named_earlier_in_the_same_hand_are_added_and_after_a_new_hand_not`);
        сужение другой руки или другого соперника — нет
        (`test_an_added_class_of_one_hand_and_opponent_opens_no_other`)."""
        for narrowing in reversed(self.narrowings):
            if (narrowing.analysis_id, narrowing.opponent_position) == (
                analysis_id, opponent_position
            ):
                return narrowing
        return None

    def unsourced_sizes(self, calc: CalcName, pot_before_bb: float, bet_bb: float) -> str | None:
        """Отказ модели, если банк или ставка (в BB) не из разрешённого источника;
        `None` — размеры годятся. Отказ пишется в журнал ошибкой вызова."""
        if self.sizes_from is None:
            return None
        known = self.sizes_from.union(*(digest.allowed for digest in self.digests))
        missing = [n for n in (pot_before_bb, bet_bb) if float(n) not in known]
        if not missing:
            return None
        return self._size_error(
            calc, pot_before_bb, bet_bb,
            _UNSOURCED_SIZES.format(numbers=", ".join(size_bb(n) for n in missing)),
        )

    def chips_for(
        self, calc: CalcName, pot_before_bb: float, bet_bb: float
    ) -> tuple[int, int] | str:
        """Размеры агента в BB → целые сотые BB для расчёта, либо отказ модели:
        размер не положителен (`test_a_non_positive_size_is_refused_by_the_tool`)
        или не из разрешённого источника (`unsourced_sizes`)."""
        pot, bet = round(pot_before_bb * _BB_SCALE), round(bet_bb * _BB_SCALE)
        if pot <= 0 or bet <= 0:
            return self._size_error(calc, pot_before_bb, bet_bb, _NON_POSITIVE_SIZE)
        refusal = self.unsourced_sizes(calc, pot_before_bb, bet_bb)
        return refusal if refusal is not None else (pot, bet)

    def _size_error(
        self, calc: CalcName, pot_before_bb: float, bet_bb: float, refusal: str
    ) -> str:
        self.calls.append({
            "calc": calc.value,
            "params": {"pot_before_bb": pot_before_bb, "bet_bb": bet_bb},
            "error": refusal,
        })
        return refusal

    @property
    def for_agent(self) -> bool:
        """Прогон агента: размеры сверяются (`sizes_from` задан). У агента и свои
        выходы расчётов (`agent_digest`), у `/ask` — прежние (`question_digest`)."""
        return self.sizes_from is not None

    @property
    def result(self) -> CalcResult | None:
        """Первый расчёт хода; `None` — ни одного удачного вызова инструмента."""
        return self.results[0] if self.results else None

    @property
    def digest(self) -> Digest | None:
        return self.digests[0] if self.digests else None


_UNSOURCED_SIZES = (
    "Расчёт не выполнен: {numbers} нет ни в сводке раздачи, ни в словах игрока, ни в "
    "выходе расчётов. Банк и ставку берите оттуда как есть, не выводите сами; если "
    "их там нет — спросите игрока."
)

_NON_POSITIVE_SIZE = (
    "Расчёт не выполнен: банк и ставка должны быть положительными, в BB, как в разборе."
)

# Размер агента в BB идёт в расчёт целыми сотыми долями BB: сводка печатает
# суммы с одним знаком, и сотые их не искажают.
_BB_SCALE = 100

_CALC_CAP = "Потолок расчётов на один ответ — {cap}: ответьте по тому, что уже посчитано."

# Зона доверия по инструменту (CLAUDE.md): измерения, арифметика, диапазон по чарту и
# эквити против категорий его раскладки не опираются на угаданный диапазон; сужение
# агентом — опирается (спека 2026-10-14, §6.2; спека 2026-10-24, §14.2).
_TOOL_ZONE: dict[CalcName, Zone] = {
    name: Zone.ASSUMING if name is CalcName.EQUITY_VS_RANGE else Zone.STRICT for name in CalcName
}

_NO_HAND = "Разбора руки в этом вечере нет — диапазон соперника считать не по чему."


async def _perform(
    db: AsyncSession,
    player_id: int,
    run_state: CalcRun,
    params: CalcParams,
    sizes_bb: tuple[float, float] | None = None,
    opponent: str | None = None,
) -> str | ToolReturn:
    """Выполнить расчёт, если потолок не взят, и вернуть модели выжимку его выхода.

    Ошибку параметра (неизвестная позиция) модель получает текстом и вправе
    позвать инструмент заново: неудавшийся вызов расчётом не считается и
    попытку из потолка не тратит
    (`test_a_bad_parameter_does_not_spend_the_single_calculation`).

    Удачный расчёт возвращается `ToolReturn`: модель видит тот же текст
    выжимки, а метаданные (имя расчёта, разрешённые числа, частота) остаются в
    истории для проверок агента (`test_history_survives_serialization`); что
    модели они не уходят — контракт pydantic-ai (`ToolReturn.metadata`), тестом
    здесь не закреплено.

    `sizes_bb` — банк и ставка агента в BB, как он их передал: журнал пишет их
    рядом с параметрами, а результат защиты несёт их для показа вместо сотых
    масштаба (`test_a_pot_from_the_hand_summary_is_computed_and_shown_in_bb`).

    Агент видит свой выход (`agent_digest`, с ником `opponent` в уровне данных),
    `/ask` — прежний (`test_the_agent_sees_its_own_output`,
    `test_the_ask_digest_is_unchanged_by_the_agent_one`).
    Вывод порога (`outcome`) лежит в метаданных: по нему проверка агента
    разрешает «в плюсе» и «в минусе» (`threshold_decided`).
    Числа `opponent_range` (доля рук и комбо) лежат в `chart`; эквити по категориям
    обоих выходов — в `equity`, одно эквити до флопа — в `preflop_equity`
    (`_equity_numbers`); все они и в `allowed`, но ни в `frequency`, ни в `chart`
    эквити не попадает
    (`test_the_agent_reads_the_range_by_the_chart_and_counts_equity_against_its_narrowing`,
    `test_equity_numbers_are_calculation_numbers_and_never_a_measured_frequency`).
    Сужение удачного `equity_vs_range` (`RangeNarrowing`) лежит в `narrowed` и
    добавляется в `run_state.narrowings` (`history.narrowings_in`).
    """
    if getattr(params, 'analysis_id', None) is not None and run_state.discussion_session_id is not None:
        from sqlalchemy import select

        from harness.memory.models import Session as SessionRow
        current = await db.scalar(select(SessionRow.id).where(
            SessionRow.id == run_state.discussion_session_id,
            SessionRow.player_id == player_id, SessionRow.closed_at.is_(None),
            SessionRow.last_analysis_id == run_state.analysis_id,
            SessionRow.active_spot_id.is_(None)))
        if current is None:
            return 'Текущая рука изменилась или недоступна. Выберите её снова.'
    params_json = params.model_dump(mode="json")
    if sizes_bb is not None:
        params_json["sizes_bb"] = {"pot_before_bb": sizes_bb[0], "bet_bb": sizes_bb[1]}
    if len(run_state.results) >= run_state.max_calcs:
        run_state.calls.append({"calc": params.calc.value, "params": params_json, "refused": True})
        if run_state.max_calcs == 1:
            return _ONE_CALC_ONLY
        return _CALC_CAP.format(cap=run_state.max_calcs)
    started = time.monotonic()
    try:
        result = await run(db, player_id, params)
    except ValueError as exc:
        run_state.calls.append({
            "calc": params.calc.value,
            "params": params_json,
            "error": str(exc),
            "duration_s": round(time.monotonic() - started, 3),
        })
        return f"Расчёт не выполнен: {exc}"
    if sizes_bb is not None and isinstance(result, DefenseResult):
        result = result.model_copy(update={"pot_before_bb": sizes_bb[0], "bet_bb": sizes_bb[1]})
    digest = (
        agent_digest(result, opponent=opponent)
        if run_state.for_agent
        else question_digest(result)
    )
    run_state.results.append(result)
    run_state.digests.append(digest)
    run_state.calls.append({
        "calc": result.calc.value,
        "params": params_json,
        "output": digest.text,
        "zone": _TOOL_ZONE[result.calc].value,
        "duration_s": round(time.monotonic() - started, 3),
    })
    stat = getattr(result, "stat", None)
    outcome = getattr(result, "outcome", None)
    # Измеренная частота (не порог и не доля защиты): опора действию соперника в
    # проверке допущения агента (`agent_checks._backed`).
    measurement = getattr(result, "measurement", None)
    frequency: list[float] = []
    if measurement is not None:
        frequency = [float(measurement.numerator), float(measurement.denominator)]
        if measurement.share is not None:
            frequency.append(round(100.0 * measurement.share, 1))
    # Порог `frequency_vs_threshold` в процентах, как его печатает выход: опора арифметики
    # порога в проверке агента (`history.threshold_numbers_in`).
    thresholds = (
        [round(100.0 * result.threshold, 1)] if isinstance(result, ThresholdResult) else []
    )
    chart: list[float] = []
    equity, preflop_equity, literal_equity = _equity_numbers(result, opponent)
    narrowed: dict[str, Any] | None = None
    if isinstance(result, OpponentRangeResult):
        chart = [round(100.0 * result.hands_share, 1), float(round(result.live_combos))]
    elif isinstance(result, EquityVsRangeResult) and result.range_source == "chart_narrowing" and isinstance(params, EquityVsRangeParams):
        narrowing = RangeNarrowing(
            analysis_id=params.analysis_id,
            opponent_position=params.opponent_position,
            street=params.street,
            classes=list(parse_range(result.range_text).weights),
            agent_added=result.agent_added,
        )
        run_state.narrowings.append(narrowing)
        narrowed = narrowing.model_dump(mode="json")
    return ToolReturn(
        return_value=digest.text,
        metadata={
            "calc": result.calc.value,
            "allowed": sorted(digest.allowed),
            "stat": stat.value if stat is not None else None,
            "outcome": outcome.value if outcome is not None else None,
            "frequency": frequency,
            "chart": chart,
            "equity": equity,
            "preflop_equity": preflop_equity,
            "literal_equity": literal_equity,
            "threshold": thresholds,
            "narrowed": narrowed,
        },
    )


def _equity_numbers(
    result: CalcResult, opponent: str | None
) -> tuple[list[float], list[float], list[float]]:
    """Эквити выхода в процентах: по категориям, chart-префлоп и user-literal.

    Совпавшее с другим числом того же выхода (комбо, доля чарта) не считается
    эквити для правила о метке допущения (§14.11).
    """
    if not isinstance(result, (OpponentRangeResult, EquityVsRangeResult)):
        return [], [], []
    found = {round(100.0 * g.equity, 1) for g in result.layout if g.equity is not None}
    update: dict[str, Any] = {
        "layout": [g.model_copy(update={"equity": None}) for g in result.layout],
    }
    single: set[float] = set()
    literal: set[float] = set()
    if isinstance(result, EquityVsRangeResult):
        update["preflop_equity"] = None
        update["literal_equity"] = None
        if result.range_source == "chart_narrowing" and result.preflop_equity is not None:
            single = {round(100.0 * result.preflop_equity, 1)}
        elif result.range_source == "user_literal":
            total = result.literal_equity
            if total is None:
                total = result.preflop_equity
            if total is not None:
                literal = {round(100.0 * total, 1)}
    plain = agent_digest(result.model_copy(update=update), opponent=opponent).allowed
    return sorted(found - plain), sorted(single - plain), sorted(literal - plain)


def _window(window: WindowArg, session_id: int) -> Window:
    return Window(session_id=session_id) if window == "evening" else Window()


async def _opponent_id(db: AsyncSession, player_id: int, nick: str) -> int | None:
    """Номер оппонента по нику в руме; `None`, если такого ника игрок не называл.

    Ник, а не номер, потому что номер модели неоткуда взять правильным, а
    выдуманный номер дал бы выборку чужого оппонента или пустую.
    """
    for record in await OpponentsRepo(db).list_for_player(player_id):
        if record.nick.casefold() == nick.casefold():
            return record.opponent_id
    return None


def _unknown_opponent(nick: str) -> str:
    return (
        f"Оппонента с ником {nick!r} игрок не называл. Привязка оппонента к его "
        f"местам делается командой /alias, и без неё считается поле."
    )


def tools_for(
    db: AsyncSession, player_id: int, session_id: int, run_state: CalcRun
) -> list[Tool[None]]:
    """Инструменты по именам словаря `CalcName`, и ни одного сверх.

    Агент (`sizes_from` задан) получает по одному инструменту на каждое имя
    (`test_the_agent_tool_set_covers_every_calculation_name_exactly_once`),
    `/ask` — все, кроме `AGENT_ONLY_CALCS`
    (`test_the_ask_tool_set_covers_every_ask_calculation_exactly_once`,
    `test_ask_does_not_get_the_agent_only_calculations`): набор, из которого
    выбирает модель, и набор, который умеет считать код, — один и тот же
    список, а не две копии, способные разойтись.
    """

    run_state.discussion_session_id = session_id

    async def hero_frequency(
        stat: FrequencyStat, position: str | None = None, window: WindowArg = "all"
    ) -> str | ToolReturn:
        """Частота самого игрока по его разобранным раздачам.

        Args:
            stat: какая частота измеряется.
            position: позиция игрока за столом, например BTN; без неё — все позиции.
            window: `evening` — текущий вечер, `all` — вся история разборов.
        """
        return await _perform(
            db,
            player_id,
            run_state,
            HeroFrequencyParams(stat=stat, position=position, window=_window(window, session_id)),
        )

    async def opponent_frequency(
        stat: FrequencyStat,
        opponent: str | None = None,
        position: str | None = None,
        window: WindowArg = "all",
    ) -> str | ToolReturn:
        """Частота оппонента: названного ником либо поля целиком.

        Args:
            stat: какая частота измеряется.
            opponent: ник в руме, если спрашивают про конкретного; без него — поле.
            position: позиция оппонента за столом; без неё — все позиции.
            window: `evening` — текущий вечер, `all` — вся история разборов.
        """
        opponent_id: int | None = None
        if opponent is not None:
            opponent_id = await _opponent_id(db, player_id, opponent)
            if opponent_id is None:
                return _unknown_opponent(opponent)
        return await _perform(
            db,
            player_id,
            run_state,
            OpponentFrequencyParams(
                stat=stat,
                opponent_id=opponent_id,
                position=position,
                window=_window(window, session_id),
            ),
            opponent=opponent,
        )

    async def coverage(
        street: Street | None = None,
        spot: SpotKind | None = None,
        position: str | None = None,
        window: WindowArg = "all",
    ) -> str | ToolReturn:
        """Сколько точек решения разобрано, у скольких посчитана цена и какова сумма.

        Args:
            street: улица точки решения; без неё — все улицы.
            spot: тип спота; без него — все споты.
            position: позиция игрока; без неё — все позиции.
            window: `evening` — текущий вечер, `all` — вся история разборов.
        """
        return await _perform(
            db,
            player_id,
            run_state,
            CoverageParams(
                filter=PointFilter(
                    street=street,
                    spot=spot,
                    position=position,
                    window=_window(window, session_id),
                )
            ),
        )

    async def leaks(window: WindowArg = "all") -> str | ToolReturn:
        """Типы повторяющихся расхождений с ценой каждого.

        Args:
            window: `evening` — текущий вечер, `all` — вся история разборов.
        """
        return await _perform(
            db, player_id, run_state, LeaksParams(window=_window(window, session_id))
        )

    async def defense_frequency(pot_before: int, bet: int) -> str | ToolReturn:
        """Требуемая частота защиты против ставки — арифметика, данных не требует.

        Args:
            pot_before: банк в фишках ДО ставки соперника.
            bet: размер ставки соперника в фишках.
        """
        return await _perform(
            db, player_id, run_state, DefenseParams(pot_before=pot_before, bet=bet)
        )

    async def defense_frequency_bb(pot_before_bb: float, bet_bb: float) -> str | ToolReturn:
        """Арифметика ставки, данных не требует: при какой доле фолдов ставка
        окупается для ставящего и сколько нужно защищаться защищающемуся.

        Args:
            pot_before_bb: банк ДО ставки — в BB, как в разборе.
            bet_bb: размер ставки (вашей или соперника) — в BB, как в разборе.
        """
        sized = run_state.chips_for(CalcName.DEFENSE_FREQUENCY, pot_before_bb, bet_bb)
        if isinstance(sized, str):
            return sized
        return await _perform(
            db, player_id, run_state, DefenseParams(pot_before=sized[0], bet=sized[1]),
            sizes_bb=(pot_before_bb, bet_bb),
        )

    async def threshold(
        stat: FrequencyStat,
        subject: Subject,
        sizes: tuple[int, int] | None,
        side: ThresholdSide,
        opponent: str | None,
        position: str | None,
        window: WindowArg,
        sizes_bb: tuple[float, float] | None = None,
    ) -> str | ToolReturn:
        """Общее тело `frequency_vs_threshold`; `sizes` — банк и ставка для расчёта,
        `None` — порог `field`."""
        opponent_id: int | None = None
        if subject is Subject.OPPONENT:
            if opponent is None:
                return (
                    "Для частоты конкретного оппонента нужен его ник в руме; "
                    "без ника считается поле (`subject=field`)."
                )
            opponent_id = await _opponent_id(db, player_id, opponent)
            if opponent_id is None:
                return _unknown_opponent(opponent)
        chosen: BetSizeThreshold | FieldThreshold = (
            BetSizeThreshold(pot_before=sizes[0], bet=sizes[1], side=side)
            if sizes is not None
            else FieldThreshold()
        )
        return await _perform(
            db,
            player_id,
            run_state,
            ThresholdParams(
                subject=subject,
                stat=stat,
                opponent_id=opponent_id,
                position=position,
                window=_window(window, session_id),
                threshold=chosen,
            ),
            sizes_bb=sizes_bb,
            opponent=opponent if subject is Subject.OPPONENT else None,
        )

    async def frequency_vs_threshold(
        stat: FrequencyStat,
        subject: Subject = Subject.HERO,
        threshold_source: Literal["bet_size", "field"] = "field",
        pot_before: int | None = None,
        bet: int | None = None,
        side: ThresholdSide = ThresholdSide.FOLD,
        opponent: str | None = None,
        position: str | None = None,
        window: WindowArg = "all",
    ) -> str | ToolReturn:
        """Частота против порога: утверждение либо число недостающих наблюдений.

        Args:
            stat: какая частота измеряется.
            subject: чья частота — `hero`, `opponent` или `field`.
            threshold_source: `bet_size` — арифметика от размера ставки,
                `field` — измеренная частота поля.
            pot_before: банк в фишках до ставки; нужен при `bet_size`.
            bet: размер ставки в фишках; нужен при `bet_size`.
            side: какая из двух арифметических частот берётся порогом.
            opponent: ник в руме; нужен при `subject=opponent`.
            position: позиция за столом; без неё — все позиции.
            window: `evening` — текущий вечер, `all` — вся история разборов.
        """
        sizes: tuple[int, int] | None = None
        if threshold_source == "bet_size":
            if pot_before is None or bet is None:
                return (
                    "Порог от размера ставки требует банка до ставки и самой ставки "
                    "в фишках."
                )
            sizes = (pot_before, bet)
        return await threshold(stat, subject, sizes, side, opponent, position, window)

    async def frequency_vs_threshold_bb(
        stat: FrequencyStat,
        subject: Subject = Subject.HERO,
        threshold_source: Literal["bet_size", "field"] = "field",
        pot_before_bb: float | None = None,
        bet_bb: float | None = None,
        side: ThresholdSide = ThresholdSide.FOLD,
        opponent: str | None = None,
        position: str | None = None,
        window: WindowArg = "all",
    ) -> str | ToolReturn:
        """Частота против порога: утверждение либо число недостающих наблюдений.

        Args:
            stat: какая частота измеряется.
            subject: чья частота — `hero`, `opponent` или `field`.
            threshold_source: `bet_size` — арифметика от размера ставки,
                `field` — измеренная частота поля.
            pot_before_bb: банк до ставки — в BB, как в разборе; нужен при `bet_size`.
            bet_bb: размер ставки — в BB, как в разборе; нужен при `bet_size`.
            side: какая из двух арифметических частот берётся порогом.
            opponent: ник в руме; нужен при `subject=opponent`.
            position: позиция за столом; без неё — все позиции.
            window: `evening` — текущий вечер, `all` — вся история разборов.
        """
        if threshold_source != "bet_size":
            return await threshold(stat, subject, None, side, opponent, position, window)
        if pot_before_bb is None or bet_bb is None:
            return (
                "Порог от размера ставки требует банка до ставки и самой ставки "
                "в BB, как в разборе."
            )
        sized = run_state.chips_for(CalcName.FREQUENCY_VS_THRESHOLD, pot_before_bb, bet_bb)
        if isinstance(sized, str):
            return sized
        return await threshold(
            stat, subject, sized, side, opponent, position, window,
            sizes_bb=(pot_before_bb, bet_bb),
        )

    async def opponent_range(opponent_position: str, street: Street) -> str | ToolReturn:
        """Стартовый диапазон соперника по чарту в последней разобранной руке.

        Линию соперника до флопа, глубину, число мест и анте код берёт из руки сам.
        После флопа — и раскладка по категориям на борде с эквити вашей руки против
        каждой: на флопе — стартового диапазона, на тёрне — вашего сужения флопа этого
        соперника, на ривере — сужения тёрна (если на тёрне ставок не было — и флопа). Без
        прошлого сужения раскладки нет — сначала сузьте прошлую улицу; новое сужение
        ранней улицы сбрасывает сужения поздних. Имена категорий можно передать в
        `equity_vs_range`.

        Args:
            opponent_position: позиция соперника за столом, как в сводке разбора, например BB.
            street: улица точки решения — по ней из комбо убираются карты борда.
        """
        if run_state.analysis_id is None:
            return _NO_HAND
        opponent_position = opponent_position.upper()
        return await _perform(
            db, player_id, run_state,
            OpponentRangeParams(
                analysis_id=run_state.analysis_id,
                opponent_position=opponent_position,
                street=street,
                prior=run_state.prior_for(run_state.analysis_id, opponent_position, street),
                reset=run_state.reset_for(run_state.analysis_id, opponent_position),
            ),
        )

    async def equity_vs_range(
        opponent_position: str,
        street: Street,
        hands: str,
        added: str | None = None,
        added_reason: str | None = None,
        mode: Literal["chart", "literal"] = "chart",
    ) -> str | ToolReturn:
        """Эквити руки против диапазона на выбранной улице.

        `mode=literal` считает весь явно написанный игроком диапазон с заданными им
        весами и возвращает одно эквити на префлопе, флопе, тёрне или ривере.
        `mode=chart` сохраняет сужение стартового диапазона по чарту: до флопа
        возвращается одно эквити, а после флопа — эквити по категориям суженного.
        У chart-режима тёрн сужается только из сужения флопа этого соперника в этой
        руке, ривер — из сужения тёрна (если на тёрне ставок не было — и из сужения
        флопа). Новое сужение ранней улицы сбрасывает сужения поздних.

        Args:
            opponent_position: позиция соперника за столом, как в сводке разбора.
            street: улица точки решения; борд и ваши карты берутся из руки.
            hands: в режиме chart — классы рук и имена категорий из раскладки
                `opponent_range`; в literal — диапазон, явно указанный игроком.
            added: классы вне чарта: которые игрок сам назвал в своём сообщении
                («22-77») — по его просьбе, или ваши — тогда с `added_reason`.
            mode: chart сужает диапазон по чарту и сохраняет поведение по категориям;
                literal считает явный диапазон игрока с его весами (без веса — 100%)
                на любой улице, без чарта.
            added_reason: ваша причина добавить классы `added` вне чарта, одной фразой
                («на низких лимитах BB часто коллирует пары, которые по GTO 3-бетит»);
                без неё `added` — только классы, названные игроком.
        """
        if run_state.analysis_id is None:
            return _NO_HAND
        # Позиция — верхним регистром на границе инструмента: «bb» — тот же BB
        # (`test_a_lower_case_position_is_the_same_opponent`).
        opponent_position = opponent_position.upper()
        if run_state.literal_error is not None:
            return (
                f'Запись literal диапазона не прочитана: {run_state.literal_error}. '
                'Уточните её, диапазон из прошлой реплики не подставлен.'
            )
        if mode == 'chart' and run_state.literal_required:
            return 'Игрок задал literal диапазон: нужен mode=literal, чартовые веса не подставляются.'
        if mode == 'literal':
            from harness.agent.literal_range import canonical_literal
            try:
                literal = canonical_literal(hands)
            except ValueError as exc:
                return f'Не прочитана запись literal диапазона: {exc}'
            if literal not in run_state.user_literal_ranges:
                return 'Нужна явно написанная игроком запись диапазона; модель не может придумать literal range.'
            if added or added_reason:
                return 'Literal диапазон не смешивается с добавлениями к чарту.'
            return await _perform(db, player_id, run_state, EquityVsRangeParams(
                analysis_id=run_state.analysis_id, opponent_position=opponent_position,
                street=street, hands=literal, mode='literal', literal_source=literal))
        last = run_state.last_for(run_state.analysis_id, opponent_position)
        return await _perform(
            db, player_id, run_state,
            EquityVsRangeParams(
                analysis_id=run_state.analysis_id,
                opponent_position=opponent_position,
                street=street,
                hands=hands,
                added=added,
                added_reason=added_reason,
                prior=run_state.prior_for(run_state.analysis_id, opponent_position, street),
                reset=run_state.reset_for(run_state.analysis_id, opponent_position),
                player_classes=sorted(run_state.player_classes),
                kept_classes=last.classes if last is not None else [],
                kept_agent=last.agent_added if last is not None else {},
            ),
        )

    # Агент (`sizes_from` задан) получает размеры в BB, `/ask` — в фишках.
    in_bb = run_state.for_agent
    by_name: dict[CalcName, Any] = {
        CalcName.HERO_FREQUENCY: hero_frequency,
        CalcName.OPPONENT_FREQUENCY: opponent_frequency,
        CalcName.COVERAGE: coverage,
        CalcName.LEAKS: leaks,
        CalcName.DEFENSE_FREQUENCY: defense_frequency_bb if in_bb else defense_frequency,
        CalcName.FREQUENCY_VS_THRESHOLD: (
            frequency_vs_threshold_bb if in_bb else frequency_vs_threshold
        ),
    }
    # Диапазон и эквити — только агенту: им нужна рука разбора вечера (`AGENT_ONLY_CALCS`).
    if in_bb:
        by_name[CalcName.OPPONENT_RANGE] = opponent_range
        by_name[CalcName.EQUITY_VS_RANGE] = equity_vs_range
    # Эквити — барьер (`sequential`): сужение тёрна, вызванное в одном ответе после
    # флопа, видит сужение флопа (`test_the_flop_and_the_turn_narrowed_in_one_answer_chain`).
    return [
        Tool(
            function, name=name.value, max_retries=_TOOL_RETRIES,
            sequential=name is CalcName.EQUITY_VS_RANGE,
        )
        for name, function in by_name.items()
    ]


async def answer_question(
    db: AsyncSession,
    llm: QuestionLLM,
    *,
    player_id: int,
    session_id: int,
    question: str,
    trace_id: int,
) -> QuestionOutcome:
    """Один вызов модели с инструментами: что посчитано и что об этом сказано.

    Модель зовётся один раз; повторов при непрошедшем тексте нет — числа уже
    посчитаны, и платить второй раз за слова к ним незачем (то же решение, что
    у `verdict_text`).
    """
    run_state = CalcRun()
    tools = tools_for(db, player_id, session_id, run_state)
    draft, _meta = await llm(
        "question_answer",
        QuestionDraft,
        prompt=question_prompt(question),
        tools=tools,
        trace_id=trace_id,
    )
    if run_state.result is None or run_state.digest is None:
        return QuestionOutcome(result=None, prose=None)
    try:
        check_answer(draft.answer, run_state.digest.allowed)
    except UnfaithfulText:
        return QuestionOutcome(result=run_state.result, prose=None)
    return QuestionOutcome(result=run_state.result, prose=draft.answer.strip())
