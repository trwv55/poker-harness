"""Словарь параметризованных расчётов: имена, параметры, форма результата.

Закрытый набор: расчёт выбирается ИМЕНЕМ из `CalcName`, параметры приходят
типом, результат называет расчёт, которым получен. Живёт в контрактах по той же
причине, что `history.py`: типы читают два пакета по разные стороны правила
зависимостей — `memory` (выборка SQL) и `presentation` (печать), — а
композицию делает `harness.calcs`, который тянет и то и другое.

**Каждая величина приходит со своим знаменателем.** Доля наружу отдаётся
свойством `Measurement.share`, а хранятся числитель и знаменатель: результат, в
котором осталась только доля, невозможно ни сложить с другим окном, ни прочесть
как «5 из 7».

**Доверительного интервала здесь нет ни у одного типа.** Решение владельца
2026-09-09: интервал считается и решает, утверждать или нет, но наружу не
выводится. Отсутствие поля — не умолчание, а механизм: числа, которого нет в
результате, не может быть и в тексте (`explanation.faithfulness` сверяет числа
текста с выходом инструмента), поэтому граница держится формой типа, а не
договорённостью (`test_no_result_carries_an_interval_bound`).

**Оценка только там, где эталон вычислим.** `FrequencyResult` — измерение без
вердикта: постфлопного эталона в проекте нет. Вердикт даёт
`ThresholdResult`, и порог у него приходит либо арифметикой от размера ставки
(`BetSizeThreshold`), либо измерением поля (`FieldThreshold`) — третьего
источника в наборе нет. Стартовый диапазон соперника (`OpponentRangeResult`) берётся
из чарта — эталона владельца; сужение диапазона с эквити по его категориям
(`EquityVsRangeResult`) — допущение агента, оценкой не является.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator

from harness.contracts.analysis import SpotKind
from harness.contracts.history import LeakStat
from harness.contracts.raw import Street

__all__ = [
    "AGENT_ONLY_CALCS",
    "POSITIONS",
    "RANGE_CATEGORY_NAMES",
    "AbsentGroup",
    "AbsentGroupName",
    "BetSizeThreshold",
    "CalcName",
    "CalcParams",
    "CalcResult",
    "CategoryClass",
    "CategoryGroup",
    "CategoryKept",
    "CategoryMark",
    "CoverageParams",
    "CoverageResult",
    "DefenseParams",
    "DefenseResult",
    "EquityVsRangeParams",
    "EquityVsRangeResult",
    "FieldThreshold",
    "FrequencyResult",
    "FrequencyStat",
    "HeroFrequencyParams",
    "LeaksParams",
    "LeaksResult",
    "Measurement",
    "OpponentFrequencyParams",
    "OpponentRangeParams",
    "OpponentRangeResult",
    "PointFilter",
    "RangeCategory",
    "RangeLine",
    "RangeNarrowing",
    "SolverAction",
    "SolverGuide",
    "Subject",
    "ThresholdOutcome",
    "ThresholdParams",
    "ThresholdResult",
    "ThresholdSide",
    "Window",
]


# Позиции, по которым фильтруются расчёты. Список повторяет тот, которым
# нормализатор подписывает места (`normalizer.POSITIONS_BY_COUNT`), и повторяет
# его ЦЕЛИКОМ: равенство двух множеств пришпилено
# `test_positions_are_the_ones_the_normalizer_writes`, поэтому новая позиция в
# нормализаторе краснит этот файл, а не тихо перестаёт находиться фильтром.
# Копия, а не импорт: `contracts` не импортируют ни один пакет конвейера.
POSITIONS: frozenset[str] = frozenset(
    {"BTN", "SB", "BB", "UTG", "UTG+1", "UTG+2", "LJ", "HJ", "CO"}
)

# Линия соперника до флопа, которую покрывают чарты (спека 2026-10-14, §6.1): опен
# рейзом или олл-ином и лимп SB — опен-чарт; колл, 3-бет, олл-ин BB против одного опена
# рейзом и чек BB после лимпа SB — чарт защиты. Остальное — отказ
# (`analysis.opponent_range.range_spot`).
RangeLine = Literal["open_raise", "open_allin", "limp", "call", "check", "three_bet", "allin"]


class CalcName(StrEnum):
    """Имя расчёта. Закрытый набор: маршрутизация выбирает из него и только из него."""

    HERO_FREQUENCY = "hero_frequency"
    OPPONENT_FREQUENCY = "opponent_frequency"
    COVERAGE = "coverage"
    LEAKS = "leaks"
    DEFENSE_FREQUENCY = "defense_frequency"
    FREQUENCY_VS_THRESHOLD = "frequency_vs_threshold"
    OPPONENT_RANGE = "opponent_range"
    EQUITY_VS_RANGE = "equity_vs_range"


# Расчёты только агента: им нужна рука разбора вечера и улица точки решения, у
# `/ask` нет ни того, ни другого (спека 2026-10-14, §6; `/ask` без изменений).
AGENT_ONLY_CALCS: frozenset[CalcName] = frozenset(
    {CalcName.OPPONENT_RANGE, CalcName.EQUITY_VS_RANGE}
)


class FrequencyStat(StrEnum):
    """Названная частота — та, у которой в `PlayerStats` есть свой знаменатель.

    Улица и спот здесь не отдельные фильтры, а часть самой величины: у продолженной
    ставки флопа знаменатель — число возможностей поставить её на флопе, у второго
    барреля — число ставок на тёрне после своей ставки на флопе. Перемножить
    название частоты на улицу значило бы попросить знаменатель, которого никто не
    определял (`analysis/player_stats.py`, докстринги формул).
    """

    VPIP = "vpip"
    PFR = "pfr"
    RERAISE = "reraise"
    FOLD_TO_CBET = "fold_to_cbet"
    CBET_FLOP = "cbet_flop"
    BARREL_TURN = "barrel_turn"
    BARREL_RIVER = "barrel_river"
    FOLD_TO_TURN_BARREL = "fold_to_turn_barrel"
    RAISE_CBET = "raise_cbet"
    RAISE_TURN_BARREL = "raise_turn_barrel"
    SHOWDOWN = "showdown"


class Subject(StrEnum):
    """Чья частота измеряется.

    `FIELD` — все оппоненты героя в его же руках, сложенные в одно число: сшивка
    для него не нужна, и это измерение поля, а не теория (иерархия источников
    эталона, решение владельца 2026-09-09).
    """

    HERO = "hero"
    OPPONENT = "opponent"
    FIELD = "field"


class ThresholdSide(StrEnum):
    """Какая из двух арифметических частот берётся порогом.

    Порог из размера ставки — это пара чисел, дающая в сумме единицу, и сравнить
    частоту сдачи с частотой защиты значило бы сравнить её с дополнением к
    нужному числу. Сторона называется параметром, а не угадывается по имени
    статистики.
    """

    DEFEND = "defend"
    FOLD = "fold"


class ThresholdOutcome(StrEnum):
    """Итог сравнения с порогом.

    `UNDECIDED` — интервал накрывает порог. Это не «данных мало», а состояние,
    к которому прилагается число недостающих наблюдений
    (`ThresholdResult.observations_needed`).
    """

    ABOVE = "above"
    BELOW = "below"
    UNDECIDED = "undecided"


class Window(BaseModel):
    """Окно, из которого расчёт отвечает: вечер, начало отсчёта, или всё.

    Обе величины — колонки таблицы `sessions` (`id`, `started_at`), а не время
    внутри руки: вечер в этом продукте и есть единица времени
    (SESSIONS_UX, «сессия = вечер»), а у таблицы `hands` собственной отметки
    времени нет вовсе.

    Окно едет в результате каждого расчёта, который от него зависит: отчёт,
    не называющий окно, читается как ответ по всей игре.
    """

    session_id: int | None = None
    since: datetime | None = None


class PointFilter(BaseModel):
    """Фильтры по точкам решения — колонки `decision_points`, поле в поле."""

    street: Street | None = None
    spot: SpotKind | None = None
    position: str | None = None
    window: Window = Window()


class Measurement(BaseModel):
    """Числитель и знаменатель одной величины.

    Доля — свойство, а не поле: записанная рядом, она могла бы разойтись со
    своей парой, а расхождение подписи со знаменателем — та самая ошибка,
    ради которой счётчики и хранятся парами (`PlayerStats`).
    """

    numerator: int
    denominator: int

    @property
    def share(self) -> float | None:
        """Доля от нуля до единицы; `None` при нулевом знаменателе.

        «0 из 0» — не ноль процентов, а отсутствие наблюдений; то же правило и
        та же причина, что у `PlayerStats._share`.
        """
        return None if self.denominator == 0 else self.numerator / self.denominator


class FrequencyResult(BaseModel):
    """Измеренная частота — без оценки.

    Оценки здесь нет и не будет: эталона для постфлопных частот в проекте нет,
    а спрашивать его у модели запрещено (решение владельца). Сравнение с
    порогом — отдельный расчёт (`ThresholdResult`), и порог у него берётся из
    вычислимого источника.
    """

    calc: CalcName
    subject: Subject
    stat: FrequencyStat
    opponent_id: int | None = None
    position: str | None = None
    window: Window
    measurement: Measurement


class CoverageResult(BaseModel):
    """Сколько точек под фильтром, сколько судимых, во сколько обошлись.

    Три величины, три РАЗНЫХ знаменателя, и вложены они друг в друга:

    * `judged` — судимых из всех попавших под фильтр (`contracts.is_judged`);
    * `priced` — из судимых те, у которых расхождение отрицательно, то есть те,
      что и составили сумму;
    * `loss_bb` — сумма по `priced` и только по ним.

    Сумма и покрытие НЕ смешиваются намеренно: «разобрано» и «цена посчитана» —
    разные множества, и одно число на оба означало бы, что нули точек без цены
    поданы как «здесь не потеряно» (решение владельца о третьем исходе точки).
    """

    calc: CalcName
    filter: PointFilter
    judged: Measurement
    priced: Measurement
    loss_bb: float


class LeaksResult(BaseModel):
    """Типы ликов с ценой плюс окно, из которого они посчитаны.

    `judged` едет рядом со списком не для украшения: в список попадают только
    судимые точки — ценовые и сверенные с чартом, — и без своего знаменателя
    список читается как полная картина игры. Лики по чарту цены не имеют
    (`loss_bb` у них ноль).
    """

    calc: CalcName
    window: Window
    judged: Measurement
    leaks: list[LeakStat]


class DefenseResult(BaseModel):
    """Требуемая частота защиты из размера ставки — арифметика, данных не требует.

    `pot_before` — банк ДО ставки соперника, `bet` — сама ставка. Обозначение
    другое, чем у `pot_odds.required_equity` (там банк уже со ставкой внутри), и
    поэтому названо здесь явно: `required_equity` в этом результате посчитана
    тем самым вызовом, с приведённым к его виду банком.

    `defend_frequency` + `fold_frequency` = 1.

    `pot_before_bb` / `bet_bb` — размеры так, как их передал агент: в BB, как в
    разборе. Тогда `pot_before` / `bet` — они же в сотых долях BB (масштаб, а не
    фишки руки), и показываются игроку и модели именно BB
    (`test_a_pot_from_the_hand_summary_is_computed_and_shown_in_bb`). У `/ask` оба
    `None`, размеры в фишках.
    """

    calc: CalcName
    pot_before: int
    bet: int
    pot_before_bb: float | None = None
    bet_bb: float | None = None
    defend_frequency: float
    fold_frequency: float
    required_equity: float


class ThresholdResult(BaseModel):
    """Частота против порога: утверждение либо число недостающих наблюдений.

    `outcome` — по доверительному интервалу измерения, а не по числу
    наблюдений: утверждение выдаётся, только когда интервал целиком по одну
    сторону порога. Сам интервал в результат не входит (см. докстринг модуля).

    `reference` заполнен, когда порог — измерение поля: у порога тогда свой
    знаменатель, и без него «порог 61%» выглядел бы величиной, которую кто-то
    знает точно.

    `observations_needed` — сколько наблюдений у ИЗМЕРЯЕМОГО нужно, чтобы при
    той же доле знак определился; заполнен ровно при `UNDECIDED`
    (`test_observations_needed_is_filled_exactly_when_undecided`), и `None`
    внутри `UNDECIDED` означает, что при этой доле не хватит никакого числа.
    """

    calc: CalcName
    subject: Subject
    stat: FrequencyStat
    opponent_id: int | None = None
    position: str | None = None
    window: Window
    measurement: Measurement
    threshold: float
    threshold_source: Literal["bet_size", "field"]
    reference: Measurement | None = None
    outcome: ThresholdOutcome
    observations_needed: int | None = None


# Заметные группы классов, о которых выход `opponent_range` говорит, что их нет в колл-
# или чек-диапазоне защиты (план 2026-10-17, п. 8): карманные пары, одномастные и
# разномастные тузы, бродвеи — две карты от десятки, без туза и не пара.
AbsentGroupName = Literal["pairs", "suited_aces", "offsuit_aces", "broadways"]


class AbsentGroup(BaseModel):
    """Классы группы, которых нет в колл- (чек-) диапазоне защиты вовсе, но которые
    чарт той же записи играет рейзом и/или олл-ином (`analysis.opponent_range.absent_groups`).

    `classes` — в порядке `all_classes()`; `whole` — отсутствуют все классы группы;
    `raised`, `all_in` — хоть один из них чарт играет рейзом, олл-ином."""

    group: AbsentGroupName
    classes: list[str]
    whole: bool
    raised: bool
    all_in: bool


class RangeCategory(StrEnum):
    """Категория класса на борде (спека 2026-10-24, §4); порядок членов — порядок печати,
    от сильной к слабой. Готовые руки — по `HandCategory`, дро — по `DrawKind`, когда
    готовой руки нет или она слабее пары; бэкдоры и оверкарты — по `draws`."""

    FULL_HOUSE_PLUS = "full_house_plus"
    STRAIGHT_OR_FLUSH = "straight_or_flush"
    SET = "set"
    TRIPS = "trips"
    TWO_PAIR = "two_pair"
    OVERPAIR = "overpair"
    TOP_PAIR_STRONG_KICKER = "top_pair_strong_kicker"
    TOP_PAIR_WEAK_KICKER = "top_pair_weak_kicker"
    MIDDLE_PAIR = "middle_pair"
    WEAK_PAIR = "weak_pair"
    COMBO_DRAW = "combo_draw"
    FLUSH_DRAW = "flush_draw"
    OPEN_ENDED = "open_ended"
    DOUBLE_GUTSHOT = "double_gutshot"
    GUTSHOT = "gutshot"
    BACKDOORS_OVERCARDS = "backdoors_overcards"
    NOTHING = "nothing"


# Имя категории — одно на выход `opponent_range` и вход `equity_vs_range` (`hands`):
# печатает его изложение, разбирает ядро. Без запятых и цифр: запятая делит `hands`,
# цифра стала бы числом в сверке.
RANGE_CATEGORY_NAMES: dict[RangeCategory, str] = {
    RangeCategory.FULL_HOUSE_PLUS: "фулл-хаус и сильнее",
    RangeCategory.STRAIGHT_OR_FLUSH: "стрит или флеш",
    RangeCategory.SET: "сет",
    RangeCategory.TRIPS: "трипс",
    RangeCategory.TWO_PAIR: "две пары",
    RangeCategory.OVERPAIR: "оверпара",
    RangeCategory.TOP_PAIR_STRONG_KICKER: "топ-пара с сильным кикером",
    RangeCategory.TOP_PAIR_WEAK_KICKER: "топ-пара со слабым кикером",
    RangeCategory.MIDDLE_PAIR: "средняя пара",
    RangeCategory.WEAK_PAIR: "слабая пара",
    RangeCategory.COMBO_DRAW: "комбо-дро",
    RangeCategory.FLUSH_DRAW: "флеш-дро",
    RangeCategory.OPEN_ENDED: "двусторонний",
    RangeCategory.DOUBLE_GUTSHOT: "двойной гатшот",
    RangeCategory.GUTSHOT: "гатшот",
    RangeCategory.BACKDOORS_OVERCARDS: "бэкдоры и старшие карты",
    RangeCategory.NOTHING: "ничего",
}


class CategoryMark(BaseModel):
    """Пометка класса: категория (дро при готовой руке или другая категория части
    комбо), которая есть у `combos` из `of` его живых комбо сверх категории класса."""

    category: RangeCategory
    combos: int
    of: int


class CategoryClass(BaseModel):
    """Класс в раскладке: доля в диапазоне (`weight`) и живые комбо с этой долей."""

    hand_class: str
    weight: float
    combos: float
    marks: list[CategoryMark] = []


class CategoryGroup(BaseModel):
    """Категория раскладки и её классы в порядке `all_classes()`. `equity` — эквити руки
    героя против этой категории (спека 2026-10-24, §14) в раскладках `opponent_range` и
    суженного в `equity_vs_range`; у категорий ориентира солвера (борд выгрузки) — `None`."""

    category: RangeCategory
    classes: list[CategoryClass]
    equity: float | None = None

    @property
    def combos(self) -> float:
        return sum(item.combos for item in self.classes)


class SolverAction(BaseModel):
    """Действие выгрузки-ориентира (`call`, `raise`, `fold`, `allin`) и его классы по
    категориям на борде выгрузки."""

    action: Literal["call", "raise", "fold", "allin"]
    layout: list[CategoryGroup]


class SolverGuide(BaseModel):
    """Солверный ориентир на флопе (спека 2026-10-24, §6) — данные владельца, как чарт:
    ближайшая выгрузка по ключу спота, типу борда и корзине ставки. `board`, `bet_share` —
    выгрузки, `hand_board`, `hand_bet_share` — руки."""

    board: list[str]
    bet_share: float
    hand_board: list[str]
    hand_bet_share: float
    actions: list[SolverAction]


class CategoryKept(BaseModel):
    """Что сужение оставило от категории раскладки исходного диапазона (спека 2026-10-24,
    §5): классов и комбо всего и оставлено, убранные классы."""

    category: RangeCategory
    classes: int
    kept_classes: int
    combos: float
    kept_combos: float
    removed: list[str] = []


class RangeNarrowing(BaseModel):
    """Сужение диапазона соперника на улице — классы, переданные в `equity_vs_range`
    (вместе с добавленными вне чарта). Ключ — разбор руки, позиция соперника,
    улица (план 2026-10-17, п. 6). `agent_added` — классы вне чарта, добавленные агентом
    по своей причине (спека 2026-10-24, §7): класс → причина."""

    analysis_id: int
    opponent_position: str
    street: Street
    classes: list[str]
    agent_added: dict[str, str] = {}


class OpponentRangeResult(BaseModel):
    """Стартовый диапазон соперника по чарту — зона `strict`: диапазон не угадан, а
    взят из эталона владельца по линии, которую код прочёл в руке.

    `hands_share` — `Range.fraction_of_hands` (от 1326 комбо); `live_combos` —
    взвешенные комбо без карт героя и борда улицы `street`. `chart_seats` и
    `table_seats` расходятся на столе 4–7 мест (8-max по позиции от конца — правило).
    """

    calc: CalcName
    opponent_position: str
    street: Street
    line: RangeLine
    opener_position: str
    chart: Literal["open", "defend"]
    chart_seats: int
    table_seats: int
    chart_position: str
    vs_chart_position: str | None = None
    chart_depth_bb: float
    range_text: str
    hands_share: float
    live_combos: float
    # Только у колла и чека защиты; у прочих линий пусто.
    absent: list[AbsentGroup] = []
    # Раскладка по категориям на борде улицы (спека 2026-10-24, §4, §14) с эквити руки
    # героя против каждой категории: на флопе — стартового диапазона, на тёрне — сужения
    # флопа этой руки (`layout_of="flop"`), на ривере — сужения тёрна (`"turn"`), после
    # чек-чек тёрна — и флопа (`"flop_turn_checked"`). Без исходного сужения раскладки нет,
    # а `layout_refusal` — «сначала сузьте …» (§14.11). До флопа раскладки нет.
    layout_of: Literal["start", "flop", "turn", "flop_turn_checked"] | None = None
    layout: list[CategoryGroup] = []
    layout_refusal: str | None = None
    # Солверный ориентир — только на флопе и только при выгрузке в библиотеке (§6);
    # `solver_error` — библиотека не прочиталась.
    solver: SolverGuide | None = None
    solver_error: str | None = None


class EquityVsRangeResult(BaseModel):
    """Эквити героя против диапазона в зоне `assuming`.

    `user_literal` хранит явные веса пользователя: до флопа общее эквити лежит в
    `preflop_equity`, на постфлопе — в `literal_equity`. `chart_narrowing` хранит
    сужение агента с весами чарта; до флопа у него одно общее эквити, а после флопа
    — раскладка суженного по категориям на борде с эквити против каждой. Общее
    эквити результата занимает не больше одного из двух полей.
    """

    calc: CalcName
    opponent_position: str
    street: Street
    range_text: str
    live_combos: float
    range_source: Literal["chart_narrowing", "user_literal"] = "chart_narrowing"
    # Классы вне чарта (входят и в `range_text`): все добавленные — и игроком, и агентом;
    # из них агентом по своей причине — `agent_added` (класс → причина, спека 2026-10-24, §7).
    added: list[str] = []
    agent_added: dict[str, str] = {}
    # Сводка по категориям раскладки исходного диапазона на борде (спека 2026-10-24, §5):
    # исходный — стартовый на флопе, сужение флопа на тёрне, сужение тёрна на ривере.
    # `kept_combos` из `source_combos` — без добавленных вне исходного.
    categories_of: Literal["start", "flop", "turn", "flop_turn_checked"] | None = None
    categories: list[CategoryKept] = []
    source_combos: float | None = None
    kept_combos: float | None = None
    # Раскладка суженного (оставленные и добавленные классы) с эквити по категориям.
    layout: list[CategoryGroup] = []
    preflop_equity: float | None = None
    literal_equity: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_single_total_equity(self) -> EquityVsRangeResult:
        if self.preflop_equity is not None and self.literal_equity is not None:
            raise ValueError("only one total equity field may be populated")
        if self.range_source == "user_literal":
            if self.street is Street.PREFLOP:
                if self.preflop_equity is None or self.literal_equity is not None:
                    raise ValueError("preflop user_literal results require preflop_equity only")
            elif self.literal_equity is None or self.preflop_equity is not None:
                raise ValueError("postflop user_literal results require literal_equity only")
        if self.literal_equity is not None and (
            self.range_source != "user_literal" or self.street is Street.PREFLOP
        ):
            raise ValueError("literal_equity is only valid for postflop user_literal results")
        return self


class HeroFrequencyParams(BaseModel):
    calc: Literal[CalcName.HERO_FREQUENCY] = CalcName.HERO_FREQUENCY
    stat: FrequencyStat
    position: str | None = None
    window: Window = Window()


class OpponentFrequencyParams(BaseModel):
    """Частота оппонента: по сшивке (`opponent_id`) либо по полю целиком.

    `opponent_id is None` — поле: все оппоненты героя в его руках сложены в одно
    число. Это источник по умолчанию (решение владельца 2026-09-09): сшивка для
    него не нужна, копится быстро, и за столом против незнакомого места игрок
    тоже не знает, кто перед ним.
    """

    calc: Literal[CalcName.OPPONENT_FREQUENCY] = CalcName.OPPONENT_FREQUENCY
    stat: FrequencyStat
    opponent_id: int | None = None
    position: str | None = None
    window: Window = Window()


class CoverageParams(BaseModel):
    calc: Literal[CalcName.COVERAGE] = CalcName.COVERAGE
    filter: PointFilter = PointFilter()


class LeaksParams(BaseModel):
    calc: Literal[CalcName.LEAKS] = CalcName.LEAKS
    window: Window = Window()


class DefenseParams(BaseModel):
    """`pot_before` — банк ДО ставки соперника; `bet` — ставка. Оба в фишках."""

    calc: Literal[CalcName.DEFENSE_FREQUENCY] = CalcName.DEFENSE_FREQUENCY
    pot_before: int
    bet: int


class BetSizeThreshold(BaseModel):
    """Порог арифметикой от размера ставки — данных не требует вовсе.

    Одинаков для любого соперника, поставившего в этот размер, и верен при
    допущении, что тот ставит широко: против места, открывающего редко,
    пересбрасывать правильно, и вывод «вы сдаётесь слишком часто» был бы
    вредным (иерархия источников эталона, пункт 3).
    """

    source: Literal["bet_size"] = "bet_size"
    pot_before: int
    bet: int
    side: ThresholdSide


class FieldThreshold(BaseModel):
    """Порог — измеренная частота поля по той же статистике и тем же фильтрам.

    Неопределённостей тогда две, и сравнение идёт интервалом РАЗНОСТИ, а не
    измерения с точкой (`analysis.frequency.compare_to_reference`).
    """

    source: Literal["field"] = "field"


class ThresholdParams(BaseModel):
    calc: Literal[CalcName.FREQUENCY_VS_THRESHOLD] = CalcName.FREQUENCY_VS_THRESHOLD
    subject: Subject
    stat: FrequencyStat
    opponent_id: int | None = None
    position: str | None = None
    window: Window = Window()
    threshold: Annotated[BetSizeThreshold | FieldThreshold, Field(discriminator="source")]


class OpponentRangeParams(BaseModel):
    """`analysis_id` подставляет код (указатель разбора вечера), не модель; он же —
    `prior`, сужение флопа этого соперника в этой руке для раскладки тёрна."""

    calc: Literal[CalcName.OPPONENT_RANGE] = CalcName.OPPONENT_RANGE
    analysis_id: int
    opponent_position: str
    street: Street
    prior: RangeNarrowing | None = None
    # Улицы, чьё сужение сброшено пересужением более ранней (§14.11) — от кода.
    reset: list[Street] = []


class EquityVsRangeParams(BaseModel):
    """`hands` — классы без весов, `added` — классы вне чарта по просьбе игрока или, с
    `added_reason` (причина одной фразой), по решению модели; все три от модели. `analysis_id`, `prior` (сужение строго предыдущей улицы) и
    `player_classes` (классы, названные игроком записью в репликах этой руки),
    `kept_classes` (классы последнего сужения этого соперника в этой руке) и `kept_agent`
    (добавленные в нём агентом, с причиной) — от кода."""

    calc: Literal[CalcName.EQUITY_VS_RANGE] = CalcName.EQUITY_VS_RANGE
    analysis_id: int
    opponent_position: str
    street: Street
    hands: str = Field(min_length=1, max_length=2048)
    mode: Literal["chart", "literal"] = "chart"
    literal_source: str | None = Field(default=None, max_length=2048)
    added: str | None = None
    added_reason: str | None = None
    prior: RangeNarrowing | None = None
    reset: list[Street] = []
    player_classes: list[str] = []
    kept_classes: list[str] = []
    kept_agent: dict[str, str] = {}

    @model_validator(mode='after')
    def validate_source_mode(self):
        if self.mode == 'literal':
            if not self.literal_source or self.analysis_id <= 0:
                raise ValueError('literal requires an owned analysis and explicit user range')
            if self.added or self.added_reason or self.prior or self.reset or self.kept_classes or self.kept_agent:
                raise ValueError('literal range cannot mix chart narrowing/history/added parameters')
        elif self.literal_source is not None:
            raise ValueError('chart mode cannot carry a literal source')
        return self


CalcParams = Annotated[
    HeroFrequencyParams
    | OpponentFrequencyParams
    | CoverageParams
    | LeaksParams
    | DefenseParams
    | ThresholdParams
    | OpponentRangeParams
    | EquityVsRangeParams,
    Field(discriminator="calc"),
]

CalcResult = (
    FrequencyResult
    | CoverageResult
    | LeaksResult
    | DefenseResult
    | ThresholdResult
    | OpponentRangeResult
    | EquityVsRangeResult
)
