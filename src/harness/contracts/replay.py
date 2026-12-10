"""Контракт JSON реплеера сыгранной руки: список рук, кадры, панели решений.

Спека — `docs/superpowers/specs/2026-12-09-replayer-web-spec.md`, §4. Здесь
ОПИСАНЫ формы ответа read-only API и файлов `web/fixtures/*.json`; собирает их
`presentation.replay_view`. Сам контракт не знает ни БД, ни HTTP, ни Telegram —
это чистый пакет по правилу зависимостей (CLAUDE.md), поэтому в моделях нет ни
одного поля, которое пришлось бы добывать запросом.

**Деньги приходят двумя формами, и это правило контракта, а не удобство.**
`*_chips` (int) нужны для `aria`, сортировки и сравнений; `*_bb` (str) — уже
готовая строка для показа, её форматирует код (`presentation.replay_view.bb_text`:
не больше одного знака после точки, без хвоста `.0`), а клиент приписывает только
единицу «BB» отдельным элементом вёрстки. Ни одного арифметического действия над
деньгами на клиенте нет — там, где у величины есть знак, он тоже пришёл готовым
(типографский минус, `_signed_bb`).

**Отсутствие значения — не ноль.** Поля, которых в выходе движка или ядра нет
вовсе, объявлены `| None` и приходят `null` (`hero_delta_bb`, `result_bb`,
`zone`, `spr`, `interval`, `amount_bb` у паса и чека). Правило то же, что в
`contracts.analysis`: «не посчитано» и «посчитано ноль» — разные ответы, и
подставить второй вместо первого значило бы выдумать число о деньгах.

**Инварианты, которые держит сам тип** (проверяются `model_validator`, а не
договорённостью с фронтендом):

* шаги кадров — непрерывный ряд `0..n−1`
  (`test_the_contract_rejects_frames_that_are_not_numbered_from_zero`);
* `frames[].hero_dp_index` указывает на существующую панель `points[]`
  (`test_a_frame_that_opens_a_panel_names_an_existing_panel`) — клиент открывает
  панель по этому числу и не должен уметь промахнуться.

Поэтому фикстуры и ответ API проверяются тем же типом с двух сторон (Python —
`ReplayView.model_validate`, фронтенд — `zod`), и расхождение контракта ломает
обе сборки, а не всплывает на интеграции (спека §9).
"""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, model_validator

from harness.contracts.analysis import SpotKind, Zone
from harness.contracts.canonical import Identity
from harness.contracts.enriched import ValidationStatus
from harness.contracts.raw import ActionKind, Completeness, Provenance, Street

__all__ = [
    "ERROR_CODES",
    "ActionView",
    "AnalysisView",
    "ChipStack",
    "ConditionsView",
    "DecisionPanel",
    "ErrorResponse",
    "ErrorView",
    "HandList",
    "HandListItem",
    "HandView",
    "IntervalView",
    "ReplayFrame",
    "ReplayView",
    "SeatView",
    "SidePotView",
    "StatusView",
    "TotalsView",
    "VisionStatusView",
]


# Коды отказа из спеки §4.3 дословно — закрытый список. Не `StrEnum`: значений
# всего пять, и они живут подсказкой для того, кто пишет эндпоинт, а не
# перечислением, по которому ходят циклом; тип-перечисление заставило бы каждого
# читателя импортировать его ради сравнения со строкой. Неверный код сломал бы
# разбор ошибки на клиенте, который по коду выбирает текст («рука не найдена» /
# «нет доступа»), поэтому проверяется он, а не только подразумевается.
ERROR_CODES: frozenset[str] = frozenset(
    {"not_found", "not_dev", "no_canonical", "no_enriched", "bad_request"}
)


class ErrorView(BaseModel):
    """Оболочка ошибки: код для клиента, текст для человека.

    `code` — из закрытого списка `ERROR_CODES`
    (`test_the_error_envelope_keeps_a_known_code`): по нему клиент решает, что
    показать, и опечатка в нём
    равнялась бы «неизвестной ошибке» вместо честного текста. `message` —
    человеческая строка, её клиент показывает как есть.
    """

    code: str
    message: str

    @model_validator(mode="after")
    def _code_is_known(self) -> ErrorView:
        if self.code not in ERROR_CODES:
            raise ValueError(f"неизвестный код ошибки: {self.code!r}")
        return self


class ErrorResponse(BaseModel):
    """Ответ API при отказе — единственная форма, кроме успешных ответов."""

    error: ErrorView


class ChipStack(BaseModel):
    """Фишки одного места на кадре: `chips` для машины, `bb` для показа.

    Одна форма на два списка кадра (`bets` и `stacks`): это одна и та же величина
    — фишки у места, — и два разных типа дали бы клиенту две ветки разбора одной
    сущности.
    """

    label: str
    chips: int
    bb: str


class HandListItem(BaseModel):
    """Строка списка рук (спека §4.1) — то, из чего выбирают, что открыть.

    `hand_index` — как в базе, с нуля; номер на экране «рука N из M» считает
    клиент, прибавляя единицу, потому что нумерация в базе — не то, что читает
    игрок. `hero_delta_bb` — `hero_stack_delta_bb` (изменение стека героя по
    стекам движка), `None`, когда героя за столом нет: чужую руку не показываем,
    и выдумывать её итог нечем.

    `street_reached` — самая поздняя улица, до которой раздача дошла (правило —
    `presentation.replay_view.street_reached`). `pot_bb` — `final_pot` в BB, а не
    банк на конец показанной улицы: список отвечает на вопрос «чем кончилось».

    `hidden_opponent_cards` — источник не показывает карт оппонентов никогда
    (скриншот), и список обязан сказать это до открытия руки: иначе рубашка на
    столе читалась бы как «не прочитали», а не как «их там нет».
    """

    hand_id: int
    hand_no: str
    hand_index: int | None
    tournament_id: int | None
    session_id: int | None
    provenance: Provenance
    level: int
    sb: int
    bb: int
    ante: int
    hero_position: str | None
    hero_cards: list[str]
    street_reached: Street
    pot_bb: str
    hero_delta_bb: str | None
    validation: ValidationStatus
    analyzed: bool
    hero_decisions: int
    hidden_opponent_cards: bool


class HandList(BaseModel):
    """Страница списка рук: `total` — сколько всего, `items` — сколько просили.

    `total` больше длины `items` — это не расхождение, а пагинация; поэтому
    инварианта «сумма совпала» здесь нет и быть не может.
    """

    total: int
    items: list[HandListItem]


class HandView(BaseModel):
    """Шапка раздачи внутри ответа реплеера (спека §4.2, блок `hand`).

    `tournament_id` и `session_id` — идентификаторы В БАЗЕ (int), а не строковый
    номер турнира из источника: по ним клиент листает соседние руки, и подменять
    одно другим значило бы отдать ссылку в никуда. Адресация рук в спеке §2:
    рука привязана к турниру (hand history) ИЛИ к сессии (скриншот), поэтому у
    руки со скриншота `tournament_id` — `None`, а контекст списка («рука k из M»,
    переход к соседям) несут `session_id` и `hand_index`
    (`test_the_hand_block_carries_the_list_context`). Пустое значение обоих сразу
    означает «рука вне списка», и это, а не ноль, — честный ответ.

    `timestamp` — момент раздачи, как записан в источнике; у скриншота он
    заведомо невозможный (экран времени не печатает), и это видно клиенту как
    дата первого года, а не подставленное «сейчас» (`contracts.raw._NO_TIMESTAMP`).
    """

    hand_id: int
    hand_no: str
    hand_index: int | None
    provenance: Provenance
    tournament_id: int | None
    session_id: int | None
    level: int
    sb: int
    bb: int
    ante: int
    ante_type: str
    timestamp: datetime
    hero_label: str


class VisionStatusView(BaseModel):
    """Статус чтения скриншота — то, насколько рука прочитана, а не сыграна.

    Поля выбраны те, что клиент показывает словами: `needs_review` — что стоит
    перепроверить, `unsure_fields` — какие поля модель назвала нетвёрдо,
    `confidence` — её же уверенность по полям. Разметка чтения (`VisionCheck`,
    `VisionHop`) сюда не входит: это трасса каскада моделей, у экрана нет её
    потребителя (тот же довод, что у `detail` точки в спеке §4.2).
    """

    needs_review: list[str]
    unsure_fields: list[str]
    confidence: dict[str, float]
    image_hash: str | None


class StatusView(BaseModel):
    """Плашка статуса над столом (спека §7, п. 4) — и повод её не рисовать.

    `validation` — вердикт валидатора; `not_checked` — проверки, которые на этом
    входе выполнить было НЕ ИЗ ЧЕГО (молчаливый `pass` неотличим от
    проверенного входа); `illegal_actions` и `forfeits` — что движок записал в
    трассу: невозможные действия и пасы игроков, ушедших в олл-ин вынужденной
    ставкой. Клиент показывает `reject` с причиной, `escalate` — со списком
    `not_checked`; тексты причин приходят полем, а не собираются на клиенте.

    `reasons` — причины расхождений словами валидатора. В примере §4.2 их нет, но
    спека §7 требует их для `reject` («раздача не прошла проверку» + причина), а
    собирать причину на клиенте из русских строк движка значило бы завести вторую
    формулировку вывода. Пустой список — расхождений нет, а не «не смотрели».

    `completeness` — рука целиком или незавершённая раздача; `vision` — статус
    чтения, `None` у руки из hand history.
    """

    validation: ValidationStatus
    reasons: list[str]
    not_checked: list[str]
    illegal_actions: list[str]
    forfeits: list[str]
    completeness: Completeness
    vision: VisionStatusView | None


class SeatView(BaseModel):
    """Место за столом: кто сидит, с чем начал и что у него на руках.

    `label` — ключ места во всей руке (у GG это хэш ника), показывается позиция и
    «Вы» у героя; ярлык клиенту нужен для сопоставления с кадрами, а не для
    показа.

    `cards` — ТОЛЬКО карты источника: `dealt` героя и показанные вскрытия; карты,
    доукомплектованные движком из остатка колоды, сюда не попадают никогда
    (`test_the_view_never_shows_the_cards_the_engine_filled_in`). `cards_hidden` —
    источник этих карт не знает (скриншот не показывает карт оппонентов): клиент
    рисует рубашку и подпись «карты не показаны», а не пустое место.

    `result_bb` — изменение стека места за раздачу по стекам движка. `None`, когда
    движок не отдал стек на конец руки (прерванный реплей): вывести итог из
    ничего нельзя.
    """

    seat: int
    label: str
    position: str
    identity: Identity
    is_hero: bool
    stack_start_bb: str
    stack_start_chips: int
    cards: list[str]
    cards_hidden: bool
    result_bb: str | None


class ActionView(BaseModel):
    """Действие кадра: кто, что, на сколько — и слово для тега.

    `amount_bb`/`amount_chips` — «сколько стало», то есть `committed_after` канона
    (raise-to), а не «сколько добавил»: тег и банк обязаны считаться от одного
    числа, иначе игрок увидит «рейз 2.3» при банке, выросшем на 1.3. У паса и чека
    денег нет вовсе — поля `null`, а не ноль.

    `text` — готовая подпись тега («рейз 6», «колл 1.4», «фолд», «чек»,
    «олл-ин 12»): слово зависит от вида действия, улицы и порядка рейзов на
    префлопе, поэтому собирает его код (`presentation.replay_view`), а клиент
    показывает как есть.
    """

    label: str
    position: str
    kind: ActionKind
    amount_bb: str | None
    amount_chips: int | None
    is_all_in: bool
    is_hero: bool
    text: str


class ReplayFrame(BaseModel):
    """Состояние руки после одного действия; кадр `0` — старт раздачи.

    `pot_chips` — мёртвые деньги плюс все вклады к шагу включительно, ВКЛЮЧАЯ
    ставки текущего круга (они показаны и отдельно, в `bets`): поэтому банк растёт
    на каждом действии, а не только на границе улицы. Собран кадр из записанных
    величин (`posts` и `committed_after`) без второй арифметики ставок; сверка с
    движком — `tests/test_replay_view.py`.

    `bets` — вклады ТЕКУЩЕГО круга, включая вклады уже спасовавших: их деньги
    лежат в банке до сбора ставок, и убрать их с экрана значило бы показать банк,
    который не складывается из фишек у мест. `stacks` — остаток стека за местом:
    стартовый стек минус анте и все вклады к шагу.

    `board` — карты, открытые к шагу: внутри улицы борд один и тот же, на конце
    руки — весь борд раздачи (иначе олл-ин-ранаут не показать ни в одном кадре).

    `to_act` — позиция того, кто ходит следующим, по записи источника, а не по
    выведенному заново порядку хода; на последнем кадре `None`.

    `hero_dp_index` — номер точки решения героя, на которой открывается панель
    разбора (`points[]`); `None`, если панели на этом кадре нет.
    """

    step: int
    street: Street
    board: list[str]
    action: ActionView | None
    pot_chips: int
    pot_bb: str
    bets: list[ChipStack]
    stacks: list[ChipStack]
    to_act: str | None
    hero_dp_index: int | None


class IntervalView(BaseModel):
    """Интервал EV решения — три величины в BB и признак «через ноль».

    `near_zero` — интервал лежит по обе стороны нуля: оба варианта допустимы, и
    цена решения в таком случае ноль. Признак приходит готовым
    (`EvInterval.near_zero`), а не выводится клиентом из знаков концов.
    """

    point_bb: str
    low_bb: str
    high_bb: str
    near_zero: bool


class ConditionsView(BaseModel):
    """Условия точки решения — числа движка КАК ЕСТЬ, без подмены.

    `pot_before_bb` — банк к решению из `DecisionPoint.pot_before`; на экране он
    подписан «банк к решению», потому что может отличаться от банка на столе,
    когда стек героя упирается в потолок банка. Подменять одно другим нельзя, а
    подписать обязательно (спека §4.2). `spr` — строка с одним знаком после
    точки, как в блоке «Что было» (`presentation.messages`), либо `None`, когда
    движок SPR не назвал.
    """

    position: str
    to_call_bb: str
    pot_before_bb: str
    eff_stack_bb: str
    spr: str | None


class DecisionPanel(BaseModel):
    """Панель решения героя: что сыграно, что было лучше и на каких условиях.

    Это `PointVerdict` ядра плюс условия точки из движка. `action_taken` и
    `best_action` — токены ядра («fold», «call», «shove»), а не слова тега: их
    переводит клиент, и перевод один на панель и список (`_ACTION_WORD` бота).
    `best_action` пуст, когда лучшей линии ядро не называет (тёрн и флоп без
    доказанной линии) — пустая строка и есть «лучшего действия нет».

    `ev_diff_bb` — цена расхождения, `< 0` = потеря. У точки по чарту цены нет, и
    тогда заполнен `mismatch` (как в `PointVerdict`), а не `ev_diff_bb`.

    `assumption` — ГОТОВАЯ строка о допущении зоны «предполагая» («источник …
    · доля рук в диапазоне …% · …»), а не объект: сам диапазон (`Range`, веса по
    169 классам) вне v1 — его потребитель картинка матрицы (спека §12), а текст
    собирает `presentation`, как и везде (правило единого голоса). Клиент этот
    текст не склеивает и знака не рисует.

    `detail` в контракт v1 не входит (спека §4.2): постфлоп-строки — отдельная
    работа, и отдавать на клиент `structure` без потребителя нельзя.
    """

    dp_index: int
    street: Street
    spot: SpotKind
    zone: Zone
    action_taken: str
    best_action: str
    ev_diff_bb: str
    interval: IntervalView | None
    assumption: str | None
    tools: list[str]
    mismatch: bool | None
    conditions: ConditionsView


class SidePotView(BaseModel):
    """Часть разделённого банка: сколько в ней фишек и кто на неё претендует.

    Список `TotalsView.side_pots` пуст, когда банк не делился: движок кладёт в
    `side_pots` ВСЕ поты, включая главный, и один элемент означал бы неделёный
    банк — печатать его нечем (то же правило, что в блоке «Что было»).
    """

    amount_chips: int
    amount_bb: str
    eligible: list[str]


class TotalsView(BaseModel):
    """Итог раздачи: конечный банк, изменение стека героя, деление банка.

    `hero_delta_bb` — `None`, когда героя нет за столом или движок не отдал его
    стек на конец руки. `stacks_end_bb` — стеки на конец руки по стекам движка в
    BB, по ключу места; у прерванного реплея там неполная картина, и это честно
    видно по `status.illegal_actions`.
    """

    final_pot_bb: str
    hero_delta_bb: str | None
    side_pots: list[SidePotView]
    stacks_end_bb: dict[str, str]


class AnalysisView(BaseModel):
    """Есть ли разбор и чему в нём можно верить.

    `available` — руку разбирали вовсе; `total_ev_loss_bb` — суммарная цена
    расхождений (сумма отрицательных, `<= 0`), `None` без разбора. `zone` — зона
    доверия ВСЕЙ руки, и она НЕ выводится здесь: правило «по слабейшей из
    показанных точек» живёт в одном месте проекта (`worker.pipeline._hand_zone`,
    читается статус-строкой бота), и вторая его реализация развела бы две подписи
    одного разбора. Нет зоны в данных — `None`, а не самая уверенная подпись
    продукта под разбором, в котором вывода не было.
    """

    available: bool
    zone: Zone | None
    total_ev_loss_bb: str | None


class ReplayView(BaseModel):
    """Ответ реплеера одной руки (спека §4.2) — всё, что нужно одному экрану.

    Панели едут здесь же (`points`), а не отдельным эндпоинтом: экран открывается
    одним запросом (спека §5).

    Инварианты кадров проверяются здесь, а не только в сборщике: тип — последняя
    граница перед клиентом, и фикстуры проходят её тоже.
    """

    hand: HandView
    status: StatusView
    seats: list[SeatView]
    frames: list[ReplayFrame]
    points: list[DecisionPanel]
    totals: TotalsView
    analysis: AnalysisView

    @model_validator(mode="after")
    def _frames_are_numbered_and_link_existing_panels(self) -> ReplayView:
        """Кадры идут подряд с нуля, а `hero_dp_index` ведёт в существующую панель.

        Два инварианта, оба нужны клиенту: по номеру кадра он ходит стрелками и
        собирает deep link `?step=`, а по `hero_dp_index` открывает панель. Дыра в
        нумерации или номер панели, которой нет, — это не «странный ответ», а
        сломанный экран, и падать он должен здесь, а не в браузере.
        """
        steps = [frame.step for frame in self.frames]
        if steps != list(range(len(steps))):
            raise ValueError(f"кадры обязаны идти подряд с нуля, пришло {steps[:10]}")
        panels = {panel.dp_index for panel in self.points}
        dangling = sorted(
            {
                frame.hero_dp_index
                for frame in self.frames
                if frame.hero_dp_index is not None and frame.hero_dp_index not in panels
            }
        )
        if dangling:
            raise ValueError(f"кадр открывает панель, которой нет в points: {dangling}")
        return self
