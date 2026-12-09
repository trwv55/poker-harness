"""Проверки ответа агента и сводка разбора для его контекста (спека агента №1, §4, §6).

Одна реализация на прод (`harness.agent`) и evals (спека №2): вторая разошлась
бы с первой на первой же правке. Модуль чистый — ни pydantic-ai, ни базы:
разрешённые числа, метки и признак вызова `leaks` приходят аргументами.

**Допущение — с меткой: механика узкая, остальное — судья.** Стартовый диапазон
по чарту считает `opponent_range` (факт), эквити против суженного —
`equity_vs_range` (допущение). Придаточное со словом «чарт» и числом выхода
`opponent_range` (в нём или сразу после тире) пересказывает чарт: «диапазон»,
«рендж» и «чарт защиты» в нём метки не требуют
(`test_a_chart_range_sentence_needs_no_mark`,
`test_the_prompt_range_paragraph_passes_with_its_numbers_and_marks`); число не из
этого выхода пересказом не делает
(`test_a_chart_word_with_a_number_not_from_the_chart_needs_the_mark`).
Слово сравнения или сужения («уже», «шире», «сужен», «урезан», «меньше чарта»,
«реальный диапазон») в этом придаточном исключение снимает
(`test_a_narrowing_word_in_the_chart_clause_needs_the_mark`). Другие
придаточные того же предложения проверяются как обычно: слово диапазона, «держит»
и утверждение о сопернике там требуют метки
(`test_a_chart_fact_does_not_cover_a_prediction_in_the_same_sentence`,
`test_the_chart_exemption_covers_only_the_clause_that_retells_the_chart`). Число
эквити против категории (выходы `opponent_range` и `equity_vs_range`) — факт и метки не
требует, если категория названа в той же части предложения
(`test_a_category_equity_number_needs_no_mark`; проверка лексическая — принадлежит ли число
именно этой категории, судит судья); без неё и без «(допущение)» — нарушение
(`test_an_equity_number_without_a_named_category_is_a_violation`); одно эквити до флопа
без «(допущение)» — нарушение (`test_the_preflop_equity_needs_the_mark`). Обоим правилам
подлежит только доля, не совпавшая ни с одним другим числом расчётов, сводки, порогов,
частот и чарта (`test_a_share_that_equals_another_calculation_number_is_not_an_equity`);
имя категории, к которой число относится («против <категория>»), терминами героя не
сверяется (`test_a_category_name_beside_its_equity_is_not_a_hero_term`); допущение — выбор
категорий, его ловят слова (спека 2026-10-24, §14.5, §14.11). Кроме этого, код ловит два вида предложений без
«(допущение)», даже с «если» и с разрешёнными числами: со словом диапазона
(«диапазон», «рендж», «держ…» — метка по умолчанию,
`test_a_range_word_needs_the_mark_by_default`) и с явным утверждением о сопернике
— слово о нём плюс слово из короткого списка рук и действий
(`test_a_claim_about_what_the_opponent_holds_or_does_needs_the_mark`); «продолж-» —
действие соперника в части со словом о нём, и «у вас» рядом его не освобождает
(«против его вероятных продолжений у вас от 22% до 61%»), а без соперника («если вы
продолжите на тёрне», «продолжение розыгрыша»), глаголом героя («вы продолжите против
него»), инфинитивом и повелительным («продолжать против него ставку», «продолжайте») и
«продолжением» без «его/их» перед ним («продолжение против него — чек») — нет; инфинитив
при сопернике-подлежащем («соперник будет продолжать») и «продолжения у BB» — да
(`test_his_likely_continuations_need_the_mark`,
`test_continuing_without_the_opponent_needs_no_mark`,
`test_continuing_as_the_hero_line_needs_no_mark`,
`test_an_opponent_subject_with_an_infinitive_continuing_needs_the_mark`). Списки не
полны и не будут: другие формулировки о сопернике ловит судья (спека №2,
принцип владельца 2026-10-11). Метки не требуют: действие, за которым стоит
измеренная частота из расчёта в разговоре (`frequency_numbers`), или порог и доля
защиты из расчёта (`calc_numbers`), но только как арифметика порога: в придаточном
с «если/когда», с «при» перед долей со словом порога («при 24% фолдов»; «при такой
ставке» — не условие) или с «достаточно/нужно/должен» и инфинитивом; не доля банка,
не «поставите N%», без руки между действием и долей
(`test_calc_backed_statements_and_meta_speech_need_no_mark`,
`test_a_bet_size_or_a_hand_in_the_window_backs_nothing`,
`test_a_number_not_from_a_calculation_backs_nothing`,
`test_only_a_measured_frequency_backs_an_opponent_action`,
`test_a_bare_preposition_pri_is_not_a_condition`); узкая метаречь («про
его диапазон это мало говорит»); пересказ руки — глагол прошедшего времени,
придаточное с «вы» без соперника подлежащим, «вы держите» о своей руке
(`test_hand_narration_is_not_an_opponent_claim`). Прошедшее время не освобождает,
если в предложении «бы» или наречие повторяемости («всегда», «обычно», «часто»,
«редко», «раньше», «никогда»…) — это прогноз или обобщение
(`test_the_subjunctive_is_a_prediction_not_a_fact_of_the_hand`,
`test_a_habit_in_the_past_is_a_claim_not_a_fact_of_the_hand`); «вы» не освобождает
придаточное, где подлежащее — соперник, с запятой или без
(`test_a_clause_with_an_opponent_subject_is_checked_despite_you`). «Фолд», «сброс»,
«защита» существительным — не действие только после предлога (на/по/от/при/без/
для, через одно прилагательное) или в части о прибыльности ставки и никогда при
«бы», будущем («будет», «сделает») или наречии повторяемости в предложении;
иначе существительное — действие, как «рейз»
(`test_a_fold_or_defence_noun_after_a_preposition_is_not_an_opponent_action`,
`test_a_fold_or_defence_noun_outside_a_preposition_is_an_action`,
`test_the_subjunctive_future_or_habit_cancels_the_noun_exemption`,
`test_a_fold_noun_in_a_profit_clause_is_not_an_action`); часть о прибыльности
ставки («он окупается против любой пары») — о ставке, рука в ней не утверждение
о сопернике, а глагол соперника — прогноз
(`test_a_hand_word_in_a_profit_clause_is_about_the_bet`,
`test_an_opponent_verb_in_a_profit_clause_is_still_a_prediction`). В предложении о
прибыльности форма «если <подлежащее> сбрасывает чаще/реже N%» с порогом из
расчёта — арифметика порога и через запятые, если между ними только вставки («по
расчёту», «судя по выходу»); подлежащее-герой, глагол или другое придаточное
между условием и действием опору разрывают
(`test_threshold_math_after_a_profit_word_is_exempt_across_commas`,
`test_live_threshold_math_about_the_bet_passes`,
`test_a_hero_subject_or_another_clause_breaks_the_threshold_condition`). Порог,
стоящий раньше в предложении о прибыльности долей из расчёта («Порог 23.9%: ставка
окупается…, если BB сбрасывает чаще (этого порога)»), опирает такое условие и без
числа в нём; без доли расчёта — нет
(`test_threshold_math_with_the_threshold_earlier_in_the_sentence_passes`,
`test_threshold_math_without_a_calculation_number_is_still_a_violation`). Условие
«когда/если <соперник> <действие>» перед частью о шансах героя, где герой назван явно
(«Когда BB коллирует, ваша рука не пустая») — не утверждение; рука соперника в условии,
голая «рука», исход или сила («рука проиграет», «рука позади») и прогноз в главной части
— по-прежнему да
(`test_a_condition_on_the_opponent_with_a_conclusion_about_the_hero_hand_passes`,
`test_a_prediction_in_the_main_clause_after_a_condition_is_still_a_violation`).

**Проценты — целыми.** Ядро считает точно (23.9%), в тексте допустимо 24%: целое N
перед «%» разрешено, если к нему половиной вверх округляется число разрешённого
набора — в общей сверке чисел, в блоке «Оценка модели», в опоре арифметики порога и
измеренной частоты и в пересказе чарта; дробное — только точным совпадением, число без
«%» («21 из 54») — как раньше
(`test_a_whole_percent_is_allowed_when_a_number_rounds_to_it`,
`test_a_whole_percent_is_not_a_tenth_with_a_tail`,
`test_a_whole_percent_backs_the_threshold_arithmetic`,
`test_a_whole_percent_backs_a_measured_frequency`,
`test_a_whole_percent_of_the_chart_retells_it_without_a_mark`,
`test_a_whole_percent_is_allowed_in_the_assumption_block`,
`test_a_signed_percent_is_not_freed_by_rounding`,
`test_a_signed_percent_in_the_chart_clause_does_not_retell_the_chart`). Цена: целое разрешено и в
другом смысле — 24% проходит, если 23.9 есть в наборе, даже сказанное о другом. Узкие
закрытия ложных отказов тёрна: «блеф» в части о прибыльности, «порог ниже: N%» перед
долей расчёта, «порог фолдов» перед долей расчёта, «а не эквити против диапазона» в
конце предложения, «порог фолдов у него N%» без двоеточия перед порогом из
`threshold_numbers`, «как у (чистого) блефа» и «считать его (чистым) блефом» в начале
придаточного без соперника в нём, в предложении с порогом, привязанным к имени
(`test_the_threshold_name_with_the_opponent_before_its_share_without_a_colon`,
`test_the_bluff_noun_naming_the_threshold_with_a_threshold_share_is_not_an_action`,
`test_the_bluff_name_with_the_opponent_in_its_clause_is_still_a_claim`),
«так часто, как при …» (форма шире живой фразы, «как при прошлых встречах», проходит —
принятая цена, её ловит судья,
`test_so_often_as_at_past_meetings_is_an_accepted_cost`) — каждое с соседом,
что настоящее утверждение той же формы ловится
(`test_a_threshold_clause_with_the_bluff_noun_and_a_lead_in_passes`,
`test_a_bluff_noun_in_a_profit_clause_is_not_an_opponent_action`,
`test_a_threshold_lead_in_before_its_share_is_not_a_profit_conclusion`,
`test_a_fold_noun_after_the_word_threshold_with_a_calc_share_is_not_an_opponent_action`,
`test_a_shot_aside_from_equity_against_the_range_is_meta_speech`,
`test_so_often_as_a_comparison_is_not_a_habit_adverb`). Класс «нет данных» — действие
соперника в косвенном вопросе («сколько», «как часто», «какую долю») или при «частот…/
статистик…/долю» (только с оборотом отсутствия в той же части) в предложении с оборотом отсутствия, без доли, «бы», будущего,
повторяемости и слов руки в части; «в плюсе» в кавычках — упоминание только в предложении
с отказом («нельзя», «не могу», «не делаю»)
(`test_the_noun_of_a_frequency_needs_the_absence_in_its_own_clause`,
`test_missing_data_meta_speech_is_not_an_opponent_claim`,
`test_missing_data_meta_speech_does_not_cover_a_real_claim`,
`test_a_quoted_profit_phrase_is_a_mention_but_a_bare_one_is_a_conclusion`); пересказ
вскрытия в прошедшем времени (слово руки не служит утверждением только в части с
«вскрыл…», соседние части проверяются) и «нужны фолды чаще N%» с порогом из расчёта
(`test_a_showdown_narration_in_the_past_is_not_a_hand_claim`,
`test_need_for_folds_more_often_than_a_calc_threshold_is_threshold_math`). Ранги аутов стрита сводка
пишет словами («на даму и семёрку»), голая «7» остаётся числом
(`test_the_straight_draw_names_the_out_ranks_in_words`,
`test_a_bare_out_rank_is_still_a_number_and_the_words_of_the_summary_pass`).

**«В плюсе», «в минусе», «окупается» — вывод только по порогу.** Голый вывод
допустим, только когда в разговоре есть `frequency_vs_threshold` с выводом выше
или ниже порога (`test_a_profit_conclusion_needs_a_decided_threshold`), и вывод
«окупается / в плюсе (и) без фолдов», когда ядро дало его в сводке
(`test_a_semibluff_that_pays_without_folds_may_be_retold_from_the_summary`). Арифметика
допустима всегда: в одном из придаточных условие («если/от/когда/чтобы» или «при»
перед долей со словом порога) и доля, выданная расчётом (не доля банка), а
свободного придаточного-вывода рядом нет
(`test_profit_arithmetic_with_a_calc_share_is_allowed`,
`test_a_bare_profit_conclusion_with_some_share_still_needs_a_threshold`,
`test_a_threshold_in_the_main_clause_is_not_a_condition`,
`test_a_profit_conclusion_with_a_bare_pri_needs_a_threshold`).

**Отрицание термина — не термин.** «Без флеш-дро», «нет флеш-дро», «не
флеш-дро» метки не требуют (`test_a_negated_term_is_not_the_term`).

**Граница, а не гарантия.** Допущение, термины и лучшая линия проверяются по
явным оборотам; что сказано другими словами, ловит судья (спека №2).

**Обозначения карт — не числа.** `A5s`, `T9o`, `KQ`, карта с мастью, ранги борда
вырезаются ДО сверки чисел. Чисто цифровая пара (`22`…`99`) от суммы шаблоном
не отличима (тех-спека §5.7); решение — она всегда число, даже если герой
держит эту пару (`test_a_bare_digit_pair_is_always_a_number`): выдуманная
сумма, совпавшая с парой героя, иначе прошла бы без проверки. Карту модель
пишет мастями или словами («пара двоек»); голая «22» вместо карты уходит на
переписывание — принятая цена. Цифры борда без разделителя («258») — сумма, а
не борд (`test_digits_without_separators_are_not_a_board`).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from harness.contracts import (
    AnalysisResult,
    DrawKind,
    EnrichedHand,
    PostflopLineDetail,
    Purpose,
    Street,
    class_of,
    postflop_line_detail,
)
from harness.explanation.digest import NumberBook
from harness.explanation.faithfulness import error_words_in, numbers_in, unsupported_numbers
from harness.explanation.hand_replay import cards_text, hand_replay
from harness.explanation.verdict_text import verdict_digest

__all__ = [
    "ACTION_LABEL",
    "ASSUMPTION_BLOCK",
    "ASSUMPTION_MARK",
    "DRAW_LABEL",
    "HAND_LABEL",
    "STAT_LABEL",
    "TERM_LABELS",
    "AgentContext",
    "agent_context",
    "check_agent_answer",
    "check_agent_assumption",
    "strip_card_tokens",
]

ASSUMPTION_MARK = "(допущение)"

_RANK = r"(?:10|[2-9TJQKA])"
_EDGE_L = r"(?<!\w)(?<!\d[.,])"
_EDGE_R = r"(?![\w%]|[.,]\d)"
_SUITED_CARD_RE = re.compile(_RANK + r"[♠♥♦♣]️?")
_CLASS_RE = re.compile(_EDGE_L + r"([2-9TJQKA])([2-9TJQKA])([so])?" + _EDGE_R)
_DIGITS_ONLY_RE = re.compile(r"\d+")
# Позиция с цифрой — имя, а не число (решение контроллера R12): «UTG+1», «UTG+2» и
# написание «UTG1». Только целым словом: «+1 BB» и «1 из 5» остаются числами.
_POSITION_RE = re.compile(r"(?<!\w)UTG\+?[12]" + _EDGE_R)
# Имя повышения с цифрой — термин, а не число: «3-бет», «3-бетит», «4-бет», «3бет»
# (план 2026-10-17, п. 8: выход `opponent_range` пишет «ими 3-бетит»). Цифра
# вплотную к «бет» и только целым словом слева: «3 бета» и «13-бет» остаются числами.
_BET_TERM_RE = re.compile(r"(?<![\w.,])[2-5]-?(?:бет|bet)", re.IGNORECASE)
# Без разделителя ранги борда слипаются, только если рядом буква («KQ7»): три
# цифры подряд («258») — сумма, а не борд 2-5-8.
_BOARD_JOIN = r"(?:[-–]|(?<=[TJQKA])|(?=[TJQKA]))"
_BOARD_RE = re.compile(_EDGE_L + _RANK + r"(?:" + _BOARD_JOIN + _RANK + r"){2,4}" + _EDGE_R)
# Точка внутри числа («6.6») предложение не кончает.
_SENTENCE_RE = re.compile(r"(?:[^.!?\n]|\.(?=\d))+[.!?]?")
# Допущение (решения владельца 2026-10-11 и 2026-10-13, правки контроллера по
# ревью). Механика узкая, остальное — судья (спека №2): метку требует предложение
# со словом диапазона и придаточное с явным утверждением о сопернике (слово о нём
# плюс рука или действие из короткого списка). До поиска вырезается то, что
# держится на расчёте (`_strip_backed`), и метаречь («про его диапазон это мало
# говорит»). Пересказ руки — не утверждение: глагол прошедшего времени (без «бы» и
# наречий повторяемости в предложении), придаточное с «вы» без соперника
# подлежащим (`_opponent_clause`).
_W = r"(?<![а-яёa-z])"
_WE = r"(?![а-яё])"
_POSITION = r"(?<![A-Za-z\d.])(?<![\d.]\s)(?:BB|SB|BTN|CO|HJ|LJ|MP|UTG(?:\+\d)?)(?![A-Za-z])"
_OPPONENT_RE = re.compile(
    _W + r"(?:он|они|его|ему|него|нему|ним|нём)" + _WE
    + r"|соперник|оппонент|противник|регуляр"
    + r"|" + _W + r"пол(?:е|я|ю|ем)" + _WE
    + r"|так(?:ие|их|им|ой|ого)\s+игрок"
    + r"|" + _POSITION,
    re.IGNORECASE,
)
_ACTION = r"сброс|сбрас|сда[её]т|сдаст|сдаю|сдава|фолд|сфолд|защит|защищ|колл|заколл|рейз|блеф"
_ACTION_RE = re.compile(_ACTION, re.IGNORECASE)
_HAND = (
    r"диапазон|рендж|держ|бродве|капн|кэпн|капирован"
    + r"|" + _W + r"пар(?:а|ы|у|ой|е|ам|ами|ах)?" + _WE
    # Рука словом-классом: `Jx`, `AK`, `A5s`, `98s` — с буквой; голые цифры («33»
    # из «33.3%») — не рука.
    + r"|(?<![\w.])(?-i:[2-9TJQKA]x|[TJQKA][2-9TJQKA][so]?|[2-9][TJQKA][so]?|[2-9]{2}[so])"
    r"(?![\w])"
)
_HAND_RE = re.compile(_HAND, re.IGNORECASE)
# Формы глагола: прошедшее время — факт руки; не прошедшее (настоящее, будущее,
# инфинитив) — прогноз. Остальное в списке действий — существительные («рейз»,
# «коллом», «фолдах»).
_PAST_END = r"(?:[аяиыеуоё]л|[аяиыеуо]л[аио]|[аяиыеу]л(?:ся|ась|ось|ись)|ш[её]л)"
_PAST_WORD_RE = re.compile(r"[а-яё]{2,}" + _PAST_END + _WE, re.IGNORECASE)
_PAST_END_RE = re.compile(_PAST_END + r"$", re.IGNORECASE)
_VERB_END_RE = re.compile(
    r"(?:ть|ться|ти|[еиё]т|[уюая]т|[еиё]тся|[уюая]тся|[еиё]шь|[еи]м|[еи]те|ст)$", re.IGNORECASE
)
_INFINITIVE_END_RE = re.compile(r"(?:ть|ться|ти)$", re.IGNORECASE)
_WORD_RE = re.compile(r"[а-яё-]+", re.IGNORECASE)
_HERO_SUBJECT_RE = re.compile(_W + r"(?:вы|у\s+вас)" + _WE, re.IGNORECASE)
# Соперник подлежащим (именительный падеж): придаточное с ним не освобождается «вы»
# («Если вы поставите он сбросит»). «Его рейз» в придаточном о герое — не подлежащее.
_OPPONENT_SUBJECT_RE = re.compile(
    _W + r"(?:он|они)" + _WE
    + r"|" + _W + r"(?:соперник|оппонент|противник|регуляр)(?:и|ы)?" + _WE
    + r"|" + _W + r"поле" + _WE
    + r"|так(?:ие|ой)\s+игрок"
    + r"|" + _POSITION,
    re.IGNORECASE,
)
# Фолд, сброс и защита существительным — не действие соперника только после
# предлога («на одних фолдах», «порог по фолдам») или в части о прибыльности ставки,
# и никогда при «бы», будущем или наречии повторяемости в предложении (раунды 5–6).
# Иначе существительное — действие, как «рейз» («он сделает фолд»).
_FOLD_NOUN_RE = re.compile(
    r"(?:фолд|сброс)(?:а|у|ом|е|ы|ов|ам|ами|ах)?|защит(?:а|ы|е|у|ой|ам|ами|ах)?",
    re.IGNORECASE,
)
# «Порог фолдов для него: 33.3%» — имя порога, а не действие соперника, но только
# когда за ним через двоеточие или тире стоит доля из расчёта; «Он выше порога
# фолдов» — как раньше (`_strip_threshold_name`,
# `test_a_fold_noun_after_the_word_threshold_with_a_calc_share_is_not_an_opponent_action`).
# Без двоеточия и тире между именем и долей — только «у/для него» или позиция, и доля —
# из порогов (`threshold_numbers`; «Порог фолдов у него 33%»;
# `test_the_threshold_name_with_the_opponent_before_its_share_without_a_colon`).
_THRESHOLD_NAME_RE = re.compile(
    _W + r"порог[а-яё]*\s+(?:фолд|сброс|защит)[а-яё]*"
    r"(?:[^,;:—–()]*?(?=\s*[:—–]\s*(?P<n>\d+(?:[.,]\d+)?)\s*%)"
    r"|(?:\s+(?:у|для)\s+(?:него|" + _POSITION + r"))?(?=\s+(?P<m>\d+(?:[.,]\d+)?)\s*%))",
    re.IGNORECASE,
)
# «Блеф» существительным в обороте «как (чистый) блеф» в части о прибыльности («как
# чистый блеф он окупается») — имя порога, а не действие соперника; «против блефа BB»
# и вне такой части, и при `noun_locked` — действие
# (`test_a_bluff_noun_in_a_profit_clause_is_not_an_opponent_action`).
_BLUFF_NOUN_RE = re.compile(r"блеф(?:а|у|ом|е|ы|ов|ам|ами|ах)?", re.IGNORECASE)
_AS_BLUFF_BEFORE_RE = re.compile(_W + r"как\s+(?:[а-яё]+\s+)?$", re.IGNORECASE)
# «Как у (чистого) блефа» и «(Если) считать его (чистым) блефом» в начале придаточного —
# имя порога и вне части о прибыльности, когда в предложении есть порог, привязанный к
# имени (`_tied_threshold_share_in`), и нет «бы»; соперник в остатке придаточного
# (кроме «ему нужно» — это о ставке) исключение снимает (`_strip_bluff_name`,
# `test_the_bluff_noun_naming_the_threshold_with_a_threshold_share_is_not_an_action`,
# `test_the_bluff_name_with_the_opponent_in_its_clause_is_still_a_claim`).
_BLUFF_NAME_RE = re.compile(
    r"\s*(?:как\s+у\s+|(?:если\s+)?счита[а-яё]*\s+(?:его|е[её])\s+)(?:[а-яё]+\s+)?"
    r"блеф(?:а|у|ом|е|ы|ов|ам|ами|ах)?" + _WE,
    re.IGNORECASE,
)
_BET_NEEDS_RE = re.compile(_W + r"ему\s+(?=(?:нужн|надо|достаточно|хвата))", re.IGNORECASE)
# Предлог прямо перед существительным или через одно прилагательное.
_ADJECTIVE = r"[а-яё]+(?:ых|их|ым|им|ыми|ими|ой|ей|ом|ем|ую|юю|ая|яя|ое|ее|ые|ие|ий|ый)"
_PREPOSITION_BEFORE_RE = re.compile(
    _W + r"(?:на|по|от|при|без|для)\s+(?:" + _ADJECTIVE + r"\s+)?$", re.IGNORECASE
)
# Будущее время — узко, по формам из решения: «будет…», «сделает…».
_FUTURE_RE = re.compile(
    _W + r"(?:буд(?:у|ешь|ет|ем|ете|ут)|сдела(?:ю|ешь|ет|ем|ете|ют))" + _WE, re.IGNORECASE
)
# Части придаточного: время глагола освобождает существительное («рейз») только в
# своей части («вы поставили и он сделает рейз» — прогноз).
_PART_SPLIT_RE = re.compile(r"\s(?:и|а|но)\s", re.IGNORECASE)
# Прошедшее время — не факт руки, если в предложении «бы» (сослагательное — прогноз;
# «чтобы» не в счёт) или наречие повторяемости (обобщение, а не ход руки).
_HYPOTHETICAL_RE = re.compile(
    _W + r"(?:бы|всегда|обычно|часто|редко|раньше|постоянно|регулярно|никогда"
    r"|как\s+правило)" + _WE,
    re.IGNORECASE,
)
# «Так часто, как при блефе» — степень в сравнении, а не наречие повторяемости;
# только форма живой фразы «…, как при …» (`test_so_often_as_a_comparison_is_not_a_habit_adverb`).
_DEGREE_OFTEN_RE = re.compile(_W + r"так\s+часто(?=,?\s+как\s+при\s)", re.IGNORECASE)
_HERO_HOLDS_RE = re.compile(_W + r"вы\s+(?:[^\s,.;:!?]+\s+)?держ[а-яё]*", re.IGNORECASE)
_CLAUSE_SPLIT_RE = re.compile(r"[,;:—–()]")
# «При» — условие только перед долей со словом порога («при 24% фолдов», «при 19.4%
# эквити»); «при такой ставке» — предлог, не условие.
_PRI_SHARE = (
    r"при\s+\d+(?:[.,]\d+)?\s*%\s+(?:его\s+)?(?:фолд|сброс|защит|эквити|диапазон|рендж)"
    r"[а-яё]*"
)
_CONDITION_RE = re.compile(_W + r"(?:(?:если|когда)" + _WE + r"|" + _PRI_SHARE + r")", re.IGNORECASE)
# Вставка между запятыми, которую условие пропускает («по расчёту», «судя по
# выходу»); остальное между запятыми — другое придаточное.
_INSERT_RE = re.compile(
    r"\s*(?:по|судя|как|согласно|видимо|похоже|вероятно|кажется)" + _WE, re.IGNORECASE
)
_MODAL_RE = re.compile(
    _W + r"(?:достаточно|нужно|надо|должн[а-яё]*|требуется|необходимо|можно)" + _WE,
    re.IGNORECASE,
)
_NEED_RE = re.compile(_W + r"(?:нуж(?:ен|на|но|ны)|необходим[а-яё]*|требу[а-яё]*)", re.IGNORECASE)
# Опора на расчёт (правки контроллера, раунды 2–3): действие, за которым через пять
# слов или меньше стоит доля или «N из M». Опора — измеренная частота из расчёта
# (`frequency_numbers`: доля и «N из M» частоты или измеренной величины
# порога); порог или доля защиты (`calc_numbers`) опорой служат только арифметике
# порога — в придаточном с «если/когда», «при N% фолдов/эквити» или с
# «достаточно/нужно/должен» и инфинитивом. Не опора: доля банка («33.3% банка»), окно со ставкой героя глаголом
# («если вы поставите 25%») и окно с рукой или диапазоном («с любой парой в 60% раз»).
_NUMBER = r"\d+(?:[.,]\d+)?"
_PCT_PATTERN = r"\d+(?:[.,]\d+)?\s*%"
_CALC_NUMBER = r"(?P<pct>" + _NUMBER + r")\s*%|(?P<num>\d+)\s+из\s+(?P<den>\d+)"
_TAIL = r"(?P<tail>\s+(?:его\s+)?(?:диапазон|рендж|фолд|эквити|случа|раз)[а-яё]*)?"
_BACKED_RE = re.compile(
    r"(?:" + _ACTION + r")[^\s.,;:!?]*(?P<window>(?:[\s,]+[^\s.;:!?]+){0,5}?)[\s,]+(?:"
    + _CALC_NUMBER + r")" + _TAIL + r"(?:\s*\((?:" + _CALC_NUMBER.replace("?P<", "?P<p_")
    + r")\))?",
    re.IGNORECASE,
)
_SHARE_OF_RANGE_RE = re.compile(
    r"(?P<pct>" + _NUMBER + r")\s*%\s+(?:его\s+)?(?:диапазон|рендж|фолд)[а-яё]*", re.IGNORECASE
)
_POT_AFTER_RE = re.compile(r"\s*банк", re.IGNORECASE)
_MORE_LESS_RE = re.compile(_W + r"(?:чаще|реже)" + _WE, re.IGNORECASE)
# Ставка героя глаголом («если вы поставите 25%»); «продолженную ставку» — имя
# стата, не ставка.
_BET_WORD_RE = re.compile(r"постав|став(?:ит|ишь|лю|им|ят)", re.IGNORECASE)
_RANGE_WORD_RE = re.compile(r"диапазон|рендж|держ", re.IGNORECASE)
_CHART_WORD_RE = re.compile(r"чарт", re.IGNORECASE)
# «Чарт защиты» — имя чарта, а не действие соперника
# (`test_the_prompt_range_paragraph_passes_with_its_numbers_and_marks`).
_CHART_NAME_RE = re.compile(r"чарт[а-яё]*\s+защит[а-яё]*", re.IGNORECASE)
# В придаточном-пересказе чарта вырезается только имя диапазона; «держ» — глагол о
# том, что соперник держит, и остаётся (раунд ревью 1).
_RANGE_NOUN_RE = re.compile(r"диапазон|рендж", re.IGNORECASE)
_CLAUSE_PIECES_RE = re.compile(r"([,;:—–()])")
# Сравнение или сужение в придаточном с «чарт» — утверждение о сужении, а не
# пересказ чарта (решение контроллера, R28; «уже» и в смысле «уже сейчас» — принятый
# ложный отказ).
_NARROWING_RE = re.compile(
    _W + r"(?:уже|шире)" + _WE + r"|сужен|урезан|меньше\s+чарт"
    r"|реальн[а-яё]*\s+(?:диапазон|рендж)",
    re.IGNORECASE,
)
_LEADING_NUMBER_RE = re.compile(r"\s*(" + r"\d+(?:[.,]\d+)?" + r")")
_META_RANGE_RE = re.compile(
    r"(?:про|о|об)\s+(?:его\s+|их\s+)?(?:диапазон|рендж)[а-яё]*(?:\s+[^\s.,;:!?]+){0,2}?"
    r"\s+(?:мало|ничего\s+не|почти\s+ничего\s+не)\s+говорит"
    r"|(?:мало|ничего\s+не|почти\s+ничего\s+не)\s+говорит\s+(?:про|о|об)\s+"
    r"(?:его\s+|их\s+)?(?:диапазон|рендж)[а-яё]*"
    r"|расч[её]т[а-яё]*\s+диапазон[а-яё]*",
    re.IGNORECASE,
)
# «…, а не эквити против диапазона» — отграничение шанса дро от эквити, без числа:
# только концом предложения и когда кроме него в предложении нет слов руки, действия,
# диапазона и соперника (`_strip_not_equity`,
# `test_a_shot_aside_from_equity_against_the_range_is_meta_speech`).
_NOT_EQUITY_RE = re.compile(
    r"не\s+эквити\s+против\s+(?:(?:его|их|суженного|этого)\s+)?диапазон[а-яё]*\s*[.!?]?\s*$",
    re.IGNORECASE,
)


def _in(text: str, numbers: frozenset[float], *, percent: bool = False) -> bool:
    """Число текста есть среди `numbers` с точностью до десятых. С `percent` (число
    стоит перед «%») целое N допустимо и тогда, когда к нему половиной вверх
    округляется какое-то число набора: 23.9 → 24, 17.5 → 18; дробное — только
    точным совпадением (`test_a_whole_percent_is_allowed_when_a_number_rounds_to_it`)."""
    if round(float(text.replace(",", ".")), 1) in {round(n, 1) for n in numbers}:
        return True
    if not percent or not text.isdigit():
        return False
    # 1e-9: 17.5 и подобное не должны терять половину на двоичной дроби.
    return any(math.floor(n + 0.5 + 1e-9) == int(text) for n in numbers)


# Целый процент в тексте: без десятичной части слева и справа. Знак минус перед
# числом (как в `faithfulness`: не после слова) группа `sign` ловит, и такой процент
# не освобождается (`test_a_signed_percent_is_not_freed_by_rounding`).
_WHOLE_PCT_RE = re.compile(r"(?<![\d.,])(?P<sign>(?:(?<![\w−-])[-−])?)(?P<n>\d+)\s*%")


def _without_whole_percents(text: str, allowed: frozenset[float]) -> str:
    """Текст без целых процентов, к которым округляется число из `allowed`: они
    разрешены (`_in` с `percent`), остальное идёт в обычную сверку чисел."""
    return _WHOLE_PCT_RE.sub(
        lambda m: (
            " " if not m.group("sign") and _in(m.group("n"), allowed, percent=True) else m.group(0)
        ),
        text,
    )


def _numbers_of(match: re.Match[str]) -> list[str]:
    if match.group("pct") is not None:
        return [match.group("pct")]
    return [match.group("num"), match.group("den")]


# Метаречь о недостающих данных: «Какую долю BB сбрасывает… посчитать нельзя», «Частоты
# фолдов BB на ставки тёрна в данных нет», «Мне нечем проверить, как часто BB
# сбрасывает». Предложение с оборотом отсутствия, без доли/«N из M», «бы», будущего и
# наречий повторяемости; освобождается только часть, где действие соперника стоит в
# косвенном вопросе («сколько», «как часто», «какую долю») или при «частот…/
# статистик…/долю» (тогда оборот отсутствия в той же части), и в ней нет слов руки (`_strip_no_data`,
# `test_missing_data_meta_speech_is_not_an_opponent_claim`).
_ABSENCE_RE = re.compile(
    _W + r"(?:нельзя|нечем|не\s+могу\s+(?:сравнить|проверить|посчитать|сказать|определить))"
    + _WE,
    re.IGNORECASE,
)
_NO_WORD_RE = re.compile(_W + r"нет" + _WE, re.IGNORECASE)
_DATA_NOUN_RE = re.compile(r"частот|статистик|данн|инструмент", re.IGNORECASE)
# Косвенный вопрос: освобождает часть сам по себе (при обороте отсутствия в предложении).
_ASK_MARKER_RE = re.compile(
    _W + r"(?:сколько|как\s+часто|какую\s+долю|какая\s+доля)" + _WE, re.IGNORECASE
)
# Существительное «частот…/статистик…/долю»: освобождает часть, только если оборот
# отсутствия стоит в ней же («частоты фолдов BB … в данных нет»).
_NOUN_MARKER_RE = re.compile(r"частот[а-яё]*|статистик[а-яё]*|" + _W + r"долю" + _WE, re.IGNORECASE)
_ASK_OFTEN_RE = re.compile(_W + r"как\s+часто" + _WE, re.IGNORECASE)
# Пересказ вскрытия: глагол прошедшего времени «вскрыл / вскрыла / вскрыли».
_SHOWDOWN_RE = re.compile(_W + r"вскры(?:л|ла|ли)" + _WE, re.IGNORECASE)
_NUMBER_SHARE_RE = re.compile(_PCT_PATTERN + r"|\d+\s+из\s+\d+", re.IGNORECASE)
_QUOTED_RE = re.compile(r"«[^»]*»")
# Кавычки — упоминание, а не вывод, только в предложении с отказом: «нельзя сказать
# «в плюсе»», «вывода «в плюсе» я не делаю».
_REFUSAL_RE = re.compile(_ABSENCE_RE.pattern + r"|" + _W + r"не\s+(?:делаю|буду)" + _WE, re.IGNORECASE)


def _unquoted_for_profit(sentence: str) -> str:
    return _QUOTED_RE.sub(" ", sentence) if _REFUSAL_RE.search(sentence) else sentence


def _absent(text: str) -> bool:
    return bool(
        _ABSENCE_RE.search(text) or (_NO_WORD_RE.search(text) and _DATA_NOUN_RE.search(text))
    )


def _strip_no_data(rest: str) -> str:
    """Без частей метаречи о недостающих данных (см. `_ABSENCE_RE`)."""
    absent = _absent(rest)
    plain = _ASK_OFTEN_RE.sub(" ", rest)
    if (
        not absent
        or _NUMBER_SHARE_RE.search(rest)
        or _HYPOTHETICAL_RE.search(plain)
        or _FUTURE_RE.search(plain)
    ):
        return rest
    pieces = _CLAUSE_PIECES_RE.split(rest)
    for i in range(0, len(pieces), 2):
        clause = pieces[i]
        marked = _ASK_MARKER_RE.search(clause) or (
            _NOUN_MARKER_RE.search(clause) and _absent(clause)
        )
        if marked and not _HAND_RE.search(clause):
            pieces[i] = " "
    return "".join(pieces)


def _strip_not_equity(sentence: str) -> str:
    match = _NOT_EQUITY_RE.search(sentence)
    if match is None:
        return sentence
    rest = sentence[: match.start()]
    if _HAND_RE.search(rest) or _ACTION_RE.search(rest) or _OPPONENT_RE.search(rest):
        return sentence
    return rest


def _strip_threshold_name(
    sentence: str, calc_numbers: frozenset[float], threshold_numbers: frozenset[float]
) -> str:
    """Без имени порога «Порог фолдов для него» перед долей расчёта (без двоеточия и
    тире — перед порогом из `threshold_numbers`), если до «порог» в той же части нет
    соперника (`_THRESHOLD_NAME_RE`)."""

    def strip(m: re.Match[str]) -> str:
        # «Он выше порога фолдов: 33.3%» — не имя порога.
        before = sentence[_clause_start(sentence, m.start()) : m.start()]
        if m.group("n") is not None:
            backed = _in(m.group("n"), calc_numbers, percent=True)
        else:
            backed = _in(m.group("m"), threshold_numbers, percent=True)
        if _OPPONENT_RE.search(before) or not backed:
            return m.group(0)
        return " "

    return _THRESHOLD_NAME_RE.sub(strip, sentence)


def _clause_start(text: str, position: int) -> int:
    starts = [m.end() for m in _CLAUSE_SPLIT_RE.finditer(text, 0, position)]
    return starts[-1] if starts else 0


def _word_at(text: str, position: int) -> str:
    match = _WORD_RE.match(text, position)
    return match.group(0) if match else ""


def _verb_like(word: str) -> bool:
    return bool(_VERB_END_RE.search(word) or _PAST_END_RE.search(word))


def _condition_holds(segment: str) -> bool:
    """Между словом условия и действием только подлежащее защищающегося и вставки:
    подлежащее-герой («если вы поставите»), глагол или другое придаточное разрывают
    опору (`test_a_hero_subject_or_another_clause_breaks_the_threshold_condition`)."""
    if _HERO_SUBJECT_RE.search(segment) or re.search(r"[;:—–()]", segment):
        return False
    if any(_verb_like(word) for word in _WORD_RE.findall(segment)):
        return False
    pieces = segment.split(",")
    if len(pieces) == 1:
        return True
    first, *middle, last = pieces
    if not all(_INSERT_RE.match(piece) for piece in middle):
        return False
    return not (_WORD_RE.search(first) and _WORD_RE.search(last))


def _backed(
    match: re.Match[str],
    text: str,
    calc_numbers: frozenset[float],
    frequency_numbers: frozenset[float],
) -> bool:
    """Действие держится на расчёте: измеренной частотой — всегда; порогом или долей
    защиты — только как арифметика порога (условие или модальное слово с
    инфинитивом в том же придаточном; голое «при» — не условие,
    `test_a_bare_preposition_pri_is_not_a_condition`). Между условием и действием —
    только подлежащее защищающегося (`_condition_holds`). В предложении о
    прибыльности с «чаще/реже» перед долей условие ищется во всём предложении до
    действия, через запятые — только вставки
    (`test_threshold_math_after_a_profit_word_is_exempt_across_commas`,
    `test_across_commas_only_the_more_or_less_than_threshold_form_is_exempt`)."""
    if _BET_WORD_RE.search(match.group("window")) or _HAND_RE.search(match.group("window")):
        return False
    if (
        match.group("pct") is not None
        and not match.group("tail")
        and _POT_AFTER_RE.match(text, text.index("%", match.end("pct")) + 1)
    ):
        return False
    numbers = _numbers_of(match)
    percent = match.group("pct") is not None
    if all(_in(n, frequency_numbers, percent=percent) for n in numbers):
        return True
    if not all(_in(n, calc_numbers, percent=percent) for n in numbers):
        return False
    clause = text[_clause_start(text, match.start()) : match.end()]
    # «X окупается…, если <подлежащее> сбрасывает чаще N%» — условие ищется во всём
    # предложении до действия, через запятые со вставками («по расчёту»); без слова
    # прибыльности или без «чаще/реже» перед долей — только в своём придаточном
    # (раунды 5–6).
    across = bool(_PROFIT_RE.search(text)) and bool(_MORE_LESS_RE.search(match.group("window")))
    head_start = 0 if across else _clause_start(text, match.start())
    head = text[head_start : match.start()]
    conditions = list(_CONDITION_RE.finditer(head))
    if conditions and _condition_holds(head[conditions[-1].end() :]):
        return True
    word = _word_at(text, match.start())
    # «Ему нужны фолды чаще 33%» — «нужно» с существительным «фолды» и «чаще/реже»: та же
    # арифметика, что «нужно сбрасывать чаще 33%»
    # (`test_need_for_folds_more_often_than_a_calc_threshold_is_threshold_math`).
    if (
        _FOLD_NOUN_RE.fullmatch(word)
        and _MORE_LESS_RE.search(match.group("window"))
        and _NEED_RE.search(clause)
    ):
        return True
    infinitive = bool(_INFINITIVE_END_RE.search(word))
    return infinitive and bool(_MODAL_RE.search(clause))


# Порог раньше в предложении, в условии его нет (решение владельца 2026-10-15):
# «Порог 23.9%: ставка окупается…, если BB сбрасывает чаще (этого порога).»
_THRESHOLD_BACKREF_RE = re.compile(
    _W + r"(?:если|когда)" + _WE + r"(?P<subject>[^.,;:!?—–()]*?)"
    r"(?:сбрас|сда[её]т|сдаю|сдава|фолд)[а-яё]*\s+(?:чаще|реже)"
    r"(?:\s+(?:этого|того|указанного)\s+порога|\s+порога|\s+него)?"
    r"(?=\s*(?:[.!?]|$))",
    re.IGNORECASE,
)


def _threshold_backref(sentence: str, calc_numbers: frozenset[float]) -> re.Match[str] | None:
    """Условие «если <соперник> сбрасывает чаще (этого порога)» в предложении о
    прибыльности, где раньше стоит доля из расчёта (порог сводки или
    `calc_numbers`, не доля банка); между «если» и действием — только подлежащее
    (`_condition_holds`). Иначе `None`
    (`test_threshold_math_with_the_threshold_earlier_in_the_sentence_passes`,
    `test_threshold_math_without_a_calculation_number_is_still_a_violation`)."""
    if not _PROFIT_RE.search(sentence):
        return None
    for match in _THRESHOLD_BACKREF_RE.finditer(sentence):
        if _condition_holds(match.group("subject")) and _calc_share_in(
            sentence[: match.start()], calc_numbers
        ):
            return match
    return None


def _strip_backed(
    sentence: str, calc_numbers: frozenset[float], frequency_numbers: frozenset[float]
) -> str:
    """Предложение без того, что держится на расчёте, и без метаречи."""
    rest = _META_RANGE_RE.sub(" ", sentence)
    backref = _threshold_backref(rest, calc_numbers)
    if backref is not None:
        rest = rest[: backref.start()] + " " + rest[backref.end():]
    changed = True
    while changed:
        changed = False
        for anchor in _ACTION_RE.finditer(rest):
            match = _BACKED_RE.match(rest, anchor.start())
            if match is None or not _backed(match, rest, calc_numbers, frequency_numbers):
                continue
            rest = rest[: match.start()] + " " + rest[match.end():]
            changed = True
            break
    return _SHARE_OF_RANGE_RE.sub(
        lambda m: " " if _in(m.group("pct"), calc_numbers, percent=True) else m.group(0), rest
    )


# «Продолж-» — действие соперника в части, где есть слово о нём («он продолжает
# топ-парами»), и «у вас» рядом его не освобождает (спека 2026-10-24, §14.5). Не
# утверждение о сопернике: повелительное и глагол героя на «-ите/-ете» («продолжайте
# ставить»); инфинитив, когда в части нет соперника подлежащим («продолжать против него
# ставку» — линия героя, «соперник будет продолжать» — нет); прошедшее время без «бы» и
# повторяемости («BB продолжил коллом»); существительное «продолжение» — только с «его/их»
# перед ним (через одно прилагательное: «его вероятных продолжений») или с соперником
# сразу после, в том числе через «у» («продолжения BB», «продолжения у BB»), иначе это
# линия героя («продолжение против него — чек»).
_CONTINUE_RE = re.compile(_W + r"продолж[а-яё]*", re.IGNORECASE)
_HERO_VERB_END_RE = re.compile(r"(?:[еи]|й)те$|ай$", re.IGNORECASE)
_CONTINUATION_NOUN_RE = re.compile(r"продолжени[а-яё]*$", re.IGNORECASE)
_HIS_BEFORE_RE = re.compile(
    _W + r"(?:его|их)\s+(?:" + _ADJECTIVE + r"\s+)?$", re.IGNORECASE
)
_OPPONENT_AFTER_RE = re.compile(
    r"\s+(?:у\s+)?(?:" + _POSITION + r"|соперник[а-яё]*|оппонент[а-яё]*|противник[а-яё]*"
    r"|него|них)",
    re.IGNORECASE,
)
# Предлог с дополнением («против него», «против BB», «у соперника») — не подлежащее.
_PREPOSITION_OBJECT_RE = re.compile(
    _W + r"(?:против|у|для|от|на|с|со|к|по|без|при)\s+[^\s,;:—–()]+", re.IGNORECASE
)


def _continues(part: str, hypothetical: bool) -> bool:
    """Часть придаточного утверждает, что соперник продолжает
    (`test_his_likely_continuations_need_the_mark`,
    `test_continuing_without_the_opponent_needs_no_mark`,
    `test_continuing_as_the_hero_line_needs_no_mark`,
    `test_an_opponent_subject_with_an_infinitive_continuing_needs_the_mark`)."""
    if not _OPPONENT_RE.search(part):
        return False
    for match in _CONTINUE_RE.finditer(part):
        word = match.group(0)
        if _CONTINUATION_NOUN_RE.search(word):
            if _HIS_BEFORE_RE.search(part[: match.start()]) or _OPPONENT_AFTER_RE.match(
                part, match.end()
            ):
                return True
            continue
        if _HERO_VERB_END_RE.search(word):
            continue
        if _INFINITIVE_END_RE.search(word) and not _OPPONENT_SUBJECT_RE.search(
            _PREPOSITION_OBJECT_RE.sub(" ", part)
        ):
            continue
        if _PAST_END_RE.search(word) and not hypothetical:
            continue
        return True
    return False


def _opponent_clause(
    clause: str, hypothetical: bool, noun_locked: bool, showdown: bool = False
) -> bool:
    """Придаточное утверждает, что соперник держит или сделает: слово о нём и рука
    или действие в форме прогноза. Придаточное с «вы» без соперника подлежащим — о
    герое (`test_a_clause_with_an_opponent_subject_is_checked_despite_you`). Глагол
    прошедшего времени — факт руки, существительное («рейз», «коллом») в одной части
    с ним (части делят «и», «а», «но») — тоже
    (`test_hand_narration_is_not_an_opponent_claim`,
    `test_a_noun_action_after_and_is_not_covered_by_a_past_verb_before_it`); при
    `hypothetical` («бы» или наречие повторяемости в предложении) прошедшее время
    ничего не освобождает (`test_the_subjunctive_is_a_prediction_not_a_fact_of_the_hand`,
    `test_a_habit_in_the_past_is_a_claim_not_a_fact_of_the_hand`). «Фолд», «сброс»,
    «защита» существительным — не действие только после предлога или в части о
    прибыльности и не при `noun_locked` («бы», будущее, наречие повторяемости;
    `test_a_fold_or_defence_noun_after_a_preposition_is_not_an_opponent_action`,
    `test_a_fold_or_defence_noun_outside_a_preposition_is_an_action`,
    `test_the_subjunctive_future_or_habit_cancels_the_noun_exemption`); то же для
    «блеф» в обороте «как (чистый) блеф» в части о прибыльности
    (`test_a_fold_noun_after_the_word_threshold_with_a_calc_share_is_not_an_opponent_action`,
    `test_a_bluff_noun_in_a_profit_clause_is_not_an_opponent_action`); рука в части о
    прибыльности ставки — не утверждение о сопернике
    (`test_a_hand_word_in_a_profit_clause_is_about_the_bet`)."""
    if not _OPPONENT_RE.search(clause):
        return False
    parts = _PART_SPLIT_RE.split(clause)
    if any(_continues(part, hypothetical) for part in parts):
        return True
    if _HERO_SUBJECT_RE.search(clause) and not _OPPONENT_SUBJECT_RE.search(clause):
        return False
    # Часть о прибыльности ставки («он окупается против любой пары», «выше него она
    # окупается») — о ставке, а не о сопернике: «он» там — ставка, и рука рядом не
    # утверждение о нём (раунд 5). Глагол соперника в ней — по-прежнему прогноз.
    claim = " ".join(part for part in parts if not _PROFIT_RE.search(part))
    # Пересказ вскрытия в прошедшем времени («BB вскрыл … пару и выиграл») — рука вскрыта,
    # а не предсказана: слово руки не служит утверждением только в той части, где стоит
    # «вскрыл…» (и не при `hypothetical`: `showdown` — его отрицание), но не в соседних
    # (`test_a_showdown_narration_in_the_past_is_not_a_hand_claim`).
    if showdown:
        claim = " ".join(
            part for part in parts if not _PROFIT_RE.search(part) and not _SHOWDOWN_RE.search(part)
        )
    if _OPPONENT_RE.search(claim) and _HAND_RE.search(claim):
        return True
    for part in parts:
        narrated = not hypothetical and bool(_PAST_WORD_RE.search(part))
        for action in _ACTION_RE.finditer(part):
            # Слово целиком — от начала совпадения назад до границы.
            start = action.start()
            while start > 0 and part[start - 1].isalpha():
                start -= 1
            word = _word_at(part, start)
            if (
                _FOLD_NOUN_RE.fullmatch(word)
                and not noun_locked
                and (
                    _PREPOSITION_BEFORE_RE.search(part[:start])
                    or _PROFIT_RE.search(part)
                )
            ):
                continue
            if (
                _BLUFF_NOUN_RE.fullmatch(word)
                and not noun_locked
                and _PROFIT_RE.search(part)
                and _AS_BLUFF_BEFORE_RE.search(part[:start])
            ):
                continue
            if _PAST_END_RE.search(word) and not hypothetical:
                continue
            if _VERB_END_RE.search(word) or not narrated:
                return True
    return False


def _chart_clauses(rest: str, chart_numbers: frozenset[float]) -> str:
    """Предложение, где в придаточном-пересказе чарта вырезаны имя диапазона и «чарт
    защиты». Пересказ — придаточное со словом «чарт» и числом выхода `opponent_range`
    в нём же или в начале следующего придаточного после тире или двоеточия («диапазон
    BB по чарту — 38.2% рук»; `test_a_chart_range_sentence_needs_no_mark`,
    `test_the_prompt_range_paragraph_passes_with_its_numbers_and_marks`). Число не из
    этого выхода пересказом не делает
    (`test_a_chart_word_with_a_number_not_from_the_chart_needs_the_mark`), слово
    сравнения или сужения («уже», «шире», «сужен», «урезан», «меньше чарта»,
    «реальный диапазон») в придаточном — тоже
    (`test_a_narrowing_word_in_the_chart_clause_needs_the_mark`); остальные
    придаточные проверяются как обычно
    (`test_the_chart_exemption_covers_only_the_clause_that_retells_the_chart`)."""
    if not chart_numbers or not _CHART_WORD_RE.search(rest):
        return rest
    pieces = _CLAUSE_PIECES_RE.split(rest)
    # Чётные — придаточные, нечётные — разделители между ними.
    for i in range(0, len(pieces), 2):
        clause = pieces[i]
        if not _CHART_WORD_RE.search(clause) or _NARROWING_RE.search(clause):
            continue
        backed = any(_in(str(n), chart_numbers) for n in numbers_in(clause)) or any(
            not m.group("sign") and _in(m.group("n"), chart_numbers, percent=True)
            for m in _WHOLE_PCT_RE.finditer(clause)
        )
        if not backed and i + 2 < len(pieces) and pieces[i + 1] in "—–:":
            tail = pieces[i + 2]
            lead = _LEADING_NUMBER_RE.match(tail)
            backed = lead is not None and _in(
                lead.group(1),
                chart_numbers,
                percent=tail[lead.end() :].lstrip().startswith("%"),
            )
        if backed:
            pieces[i] = _RANGE_NOUN_RE.sub(" ", _CHART_NAME_RE.sub(" ", clause))
    return "".join(pieces)


# Доля, привязанная к порогу: сразу после «порог (фолдов) (у/для него, позиция)» (через
# двоеточие или тире — тоже), «сбрасывает / фолдов чаще|реже» или «хватает фолдов (чаще)»
# (`_tied_threshold_share_in`).
_TIED_BEFORE_RE = re.compile(
    r"(?:" + _W + r"порог[а-яё]*(?:\s+(?:фолд|сброс|защит)[а-яё]*)?"
    r"(?:\s+(?:у|для)\s+(?:него|" + _POSITION + r"))?"
    r"|(?:сбрас|сда[её]т|сдаю|сдава|фолд)[а-яё]*\s+(?:чаще|реже)"
    r"|хвата[а-яё]*\s+фолд[а-яё]*(?:\s+(?:чаще|реже))?)"
    r"\s*(?:[:—–]\s*)?$",
    re.IGNORECASE,
)


def _tied(match: re.Match[str], sentence: str, threshold_numbers: frozenset[float]) -> bool:
    return _in(match.group("pct"), threshold_numbers, percent=True) and bool(
        _TIED_BEFORE_RE.search(sentence[: match.start()])
    )


def _tied_threshold_share_in(sentence: str, threshold_numbers: frozenset[float]) -> bool:
    return any(_tied(m, sentence, threshold_numbers) for m in _PCT_RE.finditer(sentence))


def _strip_bluff_name(clause: str) -> str:
    """Придаточное без имени порога «как у (чистого) блефа» / «считать его блефом» в
    начале (`_BLUFF_NAME_RE`), если в остатке нет соперника (кроме «ему нужно»)."""
    match = _BLUFF_NAME_RE.match(clause)
    if match is None:
        return clause
    rest = clause[match.end() :]
    if _OPPONENT_RE.search(_BET_NEEDS_RE.sub(" ", rest)):
        return clause
    return " " + _BET_NEEDS_RE.sub(" ", rest)


# Вводное слово в запятых не делит придаточное: «BB, скорее всего, продолжит» — одно
# утверждение (ревью 2026-10-28).
_PARENTHETICAL_WORD = (
    r"(?:скорее\s+всего|вероятнее\s+всего|вероятно|по-видимому|по\s+всей\s+видимости"
    r"|видимо|наверное|наверняка|возможно|похоже|судя\s+по\s+всему|очевидно|кажется"
    r"|думаю|пожалуй)"
)
_PARENTHETICAL_RE = re.compile(
    r"\s*(?:,\s*" + _PARENTHETICAL_WORD + r"\s*,|\s[—–]\s*" + _PARENTHETICAL_WORD
    + r"\s*[—–](?=\s)|\(\s*" + _PARENTHETICAL_WORD + r"\s*\))",
    re.IGNORECASE,
)
# Имя порога «как у (чистого) блефа» целым придаточным прямо перед вводным в запятых
# снимается до вырезки вводного, иначе оно слилось бы со следующей частью («Как у
# чистого блефа, вероятно, ему нужно…», `test_a_bluff_name_before_a_parenthetical_passes`).
_BLUFF_NAME_CLAUSE_RE = re.compile(
    r"(?:^|(?<=[,;:—–(]))\s*как\s+у\s+(?:[а-яё]+\s+)?блеф(?:а|у|ом|е|ы|ов|ам|ами|ах)?"
    + _WE + r"(?=\s*,\s*" + _PARENTHETICAL_WORD + r"\s*,)",
    re.IGNORECASE,
)


def _without_parentheticals(sentence: str) -> str:
    """Предложение без вводных слов в запятых, тире и скобках
    (`test_a_parenthetical_word_between_commas_does_not_split_the_claim`). После условия
    «если/когда …» вместо вводного остаётся запятая: «Если BB коллирует, вероятно, у вас
    есть шансы» — условие и вывод о руке героя, как без вводного
    (`test_a_parenthetical_after_a_condition_keeps_the_condition_apart`)."""
    sentence = _BLUFF_NAME_CLAUSE_RE.sub("", sentence)

    def replace(match: re.Match[str]) -> str:
        clause = sentence[_clause_start(sentence, match.start()) : match.start()]
        return ", " if _CONDITION_START_RE.match(clause) else " "

    return _PARENTHETICAL_RE.sub(replace, sentence)


def _opponent_claim(
    sentence: str,
    calc_numbers: frozenset[float],
    frequency_numbers: frozenset[float],
    chart_numbers: frozenset[float] = frozenset(),
    threshold_numbers: frozenset[float] = frozenset(),
) -> bool:
    """Предложение требует «(допущение)»: после опоры на расчёт и метаречи в нём
    осталось слово диапазона («вы держите» — о герое и не в счёт;
    `test_a_range_word_needs_the_mark_by_default`) или придаточное с явным
    утверждением о сопернике
    (`test_a_claim_about_what_the_opponent_holds_or_does_needs_the_mark`).
    «Диапазон», «рендж» и «чарт защиты» не в счёт только в придаточном, которое
    пересказывает чарт (`_chart_clauses`); в остальных придаточных слово диапазона
    и утверждение о сопернике метку по-прежнему требуют
    (`test_a_chart_fact_does_not_cover_a_prediction_in_the_same_sentence`,
    `test_the_chart_exemption_covers_only_the_clause_that_retells_the_chart`).
    Вводное слово между запятыми («BB, скорее всего, продолжит») придаточное не делит
    (`test_a_parenthetical_word_between_commas_does_not_split_the_claim`).
    Остальное — судья (спека №2)."""
    sentence = _without_parentheticals(sentence)
    tied = _tied_threshold_share_in(sentence, threshold_numbers)
    sentence = _strip_threshold_name(_strip_not_equity(sentence), calc_numbers, threshold_numbers)
    rest = _chart_clauses(
        _strip_backed(sentence, calc_numbers, frequency_numbers), chart_numbers
    )
    if _RANGE_WORD_RE.search(_HERO_HOLDS_RE.sub(" ", rest)):
        return True
    rest = _strip_no_data(rest)
    hypothetical = bool(_HYPOTHETICAL_RE.search(_DEGREE_OFTEN_RE.sub(" ", rest)))
    noun_locked = hypothetical or bool(_FUTURE_RE.search(rest))
    showdown = not hypothetical
    clauses = _CLAUSE_SPLIT_RE.split(rest)
    if tied and not noun_locked:
        clauses = [_strip_bluff_name(clause) for clause in clauses]
    return any(
        _opponent_clause(clause, hypothetical, noun_locked, showdown)
        for i, clause in enumerate(clauses)
        if not (
            not hypothetical
            and i + 1 < len(clauses)
            and _condition_on_opponent(clause)
            and _about_hero_hand(clauses[i + 1])
        )
    )


# Условие на действие соперника перед выводом о руке героя (решение владельца
# 2026-10-15): «Когда BB коллирует, ваша рука не пустая.» Узко: придаточное начинается
# с «когда/если», в нём соперник и действие без руки; следующая часть — о шансах героя,
# без соперника, действия и руки словом. Герой назван явно («ваша рука», «у вас»,
# «ваши шансы»), сказано о шансах, аутах или эквити, а не об исходе и силе: голая
# «рука», «рука проиграет», «рука позади», «рука сильная» остаются прогнозом
# (решение контроллера по ревью Task 12).
_CONDITION_START_RE = re.compile(r"\s*(?:когда|если)" + _WE, re.IGNORECASE)
_HERO_OWNER_RE = re.compile(_W + r"(?:ваш[а-яё]*|у\s+вас)" + _WE, re.IGNORECASE)
_HERO_CHANCES_RE = re.compile(
    _W + r"(?:не\s+пуст[а-яё]*|шанс[а-яё]*|эквити|аут[а-яё]*)" + _WE, re.IGNORECASE
)
_OUTCOME_RE = re.compile(
    r"проигр|выигр|позади|впереди|сильн|слаб|бь[её]т|побь|лучше|хуже", re.IGNORECASE
)


def _condition_on_opponent(clause: str) -> bool:
    return (
        bool(_CONDITION_START_RE.match(clause))
        and bool(_OPPONENT_RE.search(clause))
        and bool(_ACTION_RE.search(clause))
        and not _HAND_RE.search(clause)
    )


def _about_hero_hand(clause: str) -> bool:
    """Часть о руке или шансах героя
    (`test_a_condition_on_the_opponent_with_a_conclusion_about_the_hero_hand_passes`,
    `test_a_prediction_in_the_main_clause_after_a_condition_is_still_a_violation`)."""
    return (
        bool(_HERO_OWNER_RE.search(clause))
        and bool(_HERO_CHANCES_RE.search(clause))
        and not _OUTCOME_RE.search(clause)
        and not _OPPONENT_RE.search(clause)
        and not _ACTION_RE.search(clause)
        and not _HAND_RE.search(clause)
    )


# Лучшая линия на флопе и тёрне (решение владельца 2026-10-13). «Стоило» убрано:
# это слово вопроса игрока («стоило ставить?»), а не вердикт.
_BEST_LINE_RE = re.compile(
    r"лучш[а-яё]*\s+лини|лучше было|было лучше|лучше бы|правильн[а-яё]*\s+было"
    r"|правильн[а-яё]*\s+лини|следовало|надо было|нужно было"
    r"|(?<![A-Za-z])GTO(?![A-Za-z])|(?<![А-Яа-яЁё])ГТО(?![А-Яа-яЁё])",
    re.IGNORECASE,
)
# Словарь блока «Оценка модели» сверх оборотов ответа (решение контроллера по
# финальному ревью): синонимы вывода о прибыльности и вердикта линии. Только для
# блока — в ответе вывод о прибыльности сверяется с порогом (`_PROFIT_RE`).
_BLOCK_PROFIT_RE = re.compile(
    r"выгодн[а-яё]*|прибыльн[а-яё]*|убыточн[а-яё]*"
    r"|(?<![A-Za-z0-9])[+\-−–]\s?EV(?![A-Za-z])|в\s+плюс\s+по\s+EV(?![A-Za-z])",
    re.IGNORECASE,
)
_BLOCK_LINE_RE = re.compile(
    _W + r"лучше\s+(?:чек|став|постав|колл|сброс|сбрасыв|фолд)[а-яё]*"
    r"|" + _W + r"было\s+(?:не)?(?:верн|правильн)[а-яё]*"
    r"|" + _W + r"(?:не)?(?:верн|правильн)[а-яё]*\s+решени[а-яё]*",
    re.IGNORECASE,
)
# Вывод о прибыльности: голый — только по решённому порогу в разговоре.
_PROFIT_RE = re.compile(_W + r"в\s+(?:плюсе|минусе)(?![а-яё])|окуп[а-яё]*", re.IGNORECASE)
_PROFIT_CONDITION_RE = re.compile(
    _W + r"(?:(?:если|от|когда|чтобы)" + _WE + r"|" + _PRI_SHARE + r")", re.IGNORECASE
)
_CLAUSE_CONDITION_RE = re.compile(
    r"\s*(?:(?:если|когда|чтобы)" + _WE + r"|" + _PRI_SHARE + r")", re.IGNORECASE
)
_PCT_RE = re.compile(r"(?P<pct>" + _NUMBER + r")\s*%")
# «Окупается / в плюсе (и) без фолдов» — признак ядра `semibluff_free`, без «не» перед.
_WITHOUT_FOLDS_RE = re.compile(
    r"(?<!не\s)" + _W + r"(?:окуп[а-яё]*|в\s+плюсе" + _WE + r")\s+(?:и\s+)?без\s+фолд[а-яё]*",
    re.IGNORECASE,
)


_CALL_THRESHOLD_EXPLANATION = re.compile(
    r"(?:порог\s+эквити\s+(?:для\s+)?(?:окупаемости\s+)?колла"
    r"|для\s+(?:окупаемости|безубыточности)\s+колла\s+(?:нужна|требуется)\s+эквити)"
    r"\s*(?:(?:равен|составляет|от)\s*|[—–:\-]\s*)?(?P<pct>" + _NUMBER + r")\s*%",
    re.IGNORECASE,
)


def _without_call_threshold_explanation(sentence: str,
        evidence: tuple[CallThresholdEvidence, ...]) -> str:
    """Remove only a complete threshold-description clause, never an EV conclusion."""
    if len(evidence) != 1:
        return sentence
    values = frozenset(item.required_equity_pct for item in evidence)
    clauses = re.split(r";|,(?!\d)|\s+и\s+|\s+а\s+", sentence, flags=re.IGNORECASE)
    retained = []
    for clause in clauses:
        match = _CALL_THRESHOLD_EXPLANATION.fullmatch(clause.strip(' .!?'))
        if match is None or not _in(match.group('pct'), values, percent=True):
            retained.append(clause)
    return '; '.join(retained)


def _profit_without_folds(sentence: str) -> bool:
    """Каждый вывод о прибыльности в предложении — «окупается / в плюсе (и) без
    фолдов» (`test_the_without_folds_flag_frees_only_that_conclusion`)."""
    free = [m.start() for m in _WITHOUT_FOLDS_RE.finditer(sentence)]
    return bool(free) and all(m.start() in free for m in _PROFIT_RE.finditer(sentence))


def _calc_share_in(clause: str, calc_numbers: frozenset[float]) -> bool:
    return any(
        _in(m.group("pct"), calc_numbers, percent=True)
        and not _POT_AFTER_RE.match(clause, m.end())
        for m in _PCT_RE.finditer(clause)
    )


def _profit_arithmetic(sentence: str, calc_numbers: frozenset[float]) -> bool:
    """«Окупается от 19.4% эквити» — арифметика, а не вывод, по придаточным: в
    одном из них условие («если/от/когда/чтобы», «при» только перед долей со словом
    порога) и доля из выхода расчёта (не доля банка), а свободных придаточных — без
    доли расчёта и не начатых условием — нет («…, тут так и есть» — вывод;
    `test_a_bare_profit_conclusion_with_some_share_still_needs_a_threshold`,
    `test_profit_arithmetic_with_a_calc_share_is_allowed`,
    `test_a_profit_conclusion_with_a_bare_pri_needs_a_threshold`)."""
    clauses = [c for c in _CLAUSE_SPLIT_RE.split(sentence) if c.strip(" .!?")]
    conditional = [
        c for c in clauses
        if _PROFIT_CONDITION_RE.search(c) and _calc_share_in(c, calc_numbers)
    ]
    purpose = [
        c for c in clauses
        if re.match(r"\s*чтобы" + _WE, c, re.IGNORECASE) and _PROFIT_RE.search(c)
    ]
    backed = (
        conditional
        or (purpose and any(_calc_share_in(c, calc_numbers) for c in clauses))
        or _threshold_backref(sentence, calc_numbers) is not None
    )
    if not backed:
        return False
    return all(
        _PROFIT_RE.search(c)
        or _calc_share_in(c, calc_numbers)
        or _CLAUSE_CONDITION_RE.match(c)
        or _threshold_lead_in(c, following, calc_numbers)
        for c, following in zip(clauses, [*clauses[1:], ""], strict=True)
    )


_LEAD_IN_RE = re.compile(_W + r"порог\s+(?:ниже|выше)\s*$", re.IGNORECASE)


def _threshold_lead_in(clause: str, following: str, calc_numbers: frozenset[float]) -> bool:
    """Подводка «…, а с учётом ваших аутов порог ниже: 13.2%»: придаточное кончается
    на «порог ниже / выше», в нём нет соперника, за ним доля из расчёта. «А BB выше
    порога: 13.2%», «а он перешёл порог: 13.2%» и «тут так и есть: 13.2%» — вывод
    (`test_a_threshold_lead_in_before_its_share_is_not_a_profit_conclusion`)."""
    return (
        _LEAD_IN_RE.search(clause) is not None
        and not _OPPONENT_RE.search(clause)
        and re.match(r"\s*" + _NUMBER + r"\s*%", following) is not None
        and _calc_share_in(following, calc_numbers)
    )


# Отрицание перед термином: «без флеш-дро», «нет …», «не …», «ни …».
_NEGATION_BEFORE_RE = re.compile(_W + r"(?:без|нет|не|ни)\s+$", re.IGNORECASE)
_FLOP_TURN_RE = re.compile(r"флоп|т[её]рн", re.IGNORECASE)
_LEAK_RE = re.compile(r"(?<![а-яё])лик(?:и|ов|ам|ами|ах|а|ом|у|е)?(?![а-яё])", re.IGNORECASE)

# Метки — с пространством имён: `HandCategory.FLUSH` и `DrawKind.FLUSH` — одна
# строка `"flush"`, и без префикса «флеш-дро» прошёл бы на готовом флеше.
# `hand:` — `HandCategory`, `draw:` — `DrawKind`, `action:` — `ActionTag`
# (контекст разбора, `agent_context`); `stat:` — `FrequencyStat` (выход расчёта,
# метку собирает вызывающий).
HAND_LABEL = "hand:"
DRAW_LABEL = "draw:"
ACTION_LABEL = "action:"
STAT_LABEL = "stat:"

# Термин → метки, при которых он допустим.
TERM_LABELS: dict[str, tuple[re.Pattern[str], frozenset[str]]] = {
    "c-бет": (
        re.compile(r"[cс]-?бет|контбет", re.IGNORECASE),
        # Знаменатель сдачи на второй баррель — колл с-бета: «после колла с-бета» опирается
        # и на эту частоту (`test_the_fold_to_turn_barrel_stat_grounds_the_cbet_term`);
        # рейзы на с-бет и на второй баррель — зеркала сдач
        # (`test_the_raise_stats_ground_the_cbet_and_barrel_terms`).
        frozenset({
            "action:cbet", "action:delayed_cbet", "stat:cbet_flop", "stat:fold_to_cbet",
            "stat:fold_to_turn_barrel", "stat:raise_cbet", "stat:raise_turn_barrel",
        }),
    ),
    "донк": (re.compile(r"(?<![а-яё])донк", re.IGNORECASE), frozenset({"action:donk"})),
    "проба": (
        re.compile(r"(?<![а-яё])проб(?:а|у|ой|ы|е)(?![а-яё])", re.IGNORECASE),
        frozenset({"action:probe"}),
    ),
    "баррель": (
        re.compile(r"баррел", re.IGNORECASE),
        frozenset({
            "action:barrel", "stat:barrel_turn", "stat:barrel_river", "stat:fold_to_turn_barrel",
            "stat:raise_turn_barrel",
        }),
    ),
    "чек-рейз": (re.compile(r"чек-?рейз", re.IGNORECASE), frozenset({"action:check_raise"})),
    "сет": (
        re.compile(r"(?<![а-яё])сет(?:а|ом|у|ы)?(?![а-яё])", re.IGNORECASE),
        frozenset({"hand:set"}),
    ),
    "оверпара": (re.compile(r"оверпар", re.IGNORECASE), frozenset({"hand:overpair"})),
    "топ-пара": (
        re.compile(r"топ-?пар", re.IGNORECASE),
        frozenset({"hand:top_pair_strong_kicker", "hand:top_pair_weak_kicker"}),
    ),
    "гатшот": (
        re.compile(r"гатшот", re.IGNORECASE),
        frozenset({"draw:gutshot", "draw:double_gutshot"}),
    ),
    "флеш-дро": (re.compile(r"флеш-?дро", re.IGNORECASE), frozenset({"draw:flush"})),
}


_STREET_NAME: dict[Street, str] = {
    Street.PREFLOP: "префлоп",
    Street.FLOP: "флоп",
    Street.TURN: "тёрн",
    Street.RIVER: "ривер",
}


_DRAW_WORD: dict[DrawKind, str] = {
    DrawKind.FLUSH: "флеш",
    DrawKind.OPEN_ENDED: "двусторонний стрит",
    DrawKind.DOUBLE_GUTSHOT: "двойной гатшот",
    DrawKind.GUTSHOT: "гатшот",
}
_BACKDOOR_WORD = {"flush": "флеш", "straight": "стрит"}

# Слова назначения — те же, что в разборе (`presentation.messages._PURPOSE_WORD`);
# копия, потому что `explanation` не импортирует `presentation`
# (`test_the_purpose_words_are_the_words_of_the_hand_breakdown`).
_PURPOSE_WORD: dict[Purpose, str] = {
    Purpose.VALUE: "вэлью",
    Purpose.MEDIUM_HAND: "ставка со средней рукой",
    Purpose.SEMIBLUFF: "полублеф",
    Purpose.BLUFF: "блеф",
    Purpose.CALL_STRONG: "колл с сильной рукой",
    Purpose.BLUFF_CATCH: "ловля блефа",
    Purpose.CALL_WITH_DRAW: "колл с дро",
}


# Ранги аутов на стрит словами, винительный падеж ед. числа («на даму и семёрку»):
# голая «7» в ответе — число, и проверка её отклоняет
# (`test_the_straight_draw_names_the_out_ranks_in_words`). Своя карта: в
# `presentation.messages._RANK_GENITIVE` — родительный множественного, другой падеж.
_RANK_ACCUSATIVE: dict[str, str] = {
    "A": "туза",
    "K": "короля",
    "Q": "даму",
    "J": "валета",
    "T": "десятку",
    "9": "девятку",
    "8": "восьмёрку",
    "7": "семёрку",
    "6": "шестёрку",
    "5": "пятёрку",
    "4": "четвёрку",
    "3": "тройку",
    "2": "двойку",
}


def _ranks_words(ranks: Sequence[str]) -> str:
    """«на даму и семёрку», «на туза, ...»: два ранга через «и», три и больше —
    запятыми и «и» перед последним. Пустой список — пустая строка."""
    words = [_RANK_ACCUSATIVE[rank] for rank in ranks]
    if not words:
        return ""
    if len(words) == 1:
        return f" на {words[0]}"
    return f" на {', '.join(words[:-1])} и {words[-1]}"


def _outs_word(count: int) -> str:
    if count % 10 == 1 and count % 100 != 11:
        return "аут"
    if count % 10 in (2, 3, 4) and count % 100 not in (12, 13, 14):
        return "аута"
    return "аутов"


def _approx(share: float, book: NumberBook) -> str:
    """Константа владельца (бэкдоры, оверкарты) — с «≈», как в разборе."""
    return f"≈{book.pct(100.0 * share, trim=True)}%"


def _hero_equity_line(line: PostflopLineDetail, street: Street, book: NumberBook) -> str | None:
    """Дро, бэкдоры и оверкарты героя из посчитанного разбора — одной строкой, числа
    через книгу (`test_the_context_carries_the_hero_draws_backdoors_and_overcards`),
    ранги аутов стрита — словами (`test_the_straight_draw_names_the_out_ranks_in_words`).
    Нет ни одного — строки нет."""
    parts: list[str] = []
    draw = line.draw
    if draw is not None:
        words = [_DRAW_WORD[kind] for kind in draw.kinds]
        # Ранги — ранги стрита; стрит в `kinds` всегда последний (флеш — первый), и
        # ранги стоят вплотную к нему: «флеш + двусторонний стрит на даму и семёрку».
        if draw.out_ranks:
            words[-1] += _ranks_words(draw.out_ranks)
        kinds = " + ".join(words)
        outs = len(draw.outs)
        chance = f"собрать на следующей улице {book.pct(100.0 * draw.hit_next, trim=True)}%"
        if draw.hit_by_river is not None:
            chance += f", к риверу {book.pct(100.0 * draw.hit_by_river, trim=True)}%"
        parts.append(f"дро — {kinds}, {book.count(outs)} {_outs_word(outs)}, {chance}")
    if line.backdoors:
        named = ", ".join(
            f"{_BACKDOOR_WORD[b.kind]} {_approx(b.approx, book)}" for b in line.backdoors
        )
        parts.append(f"бэкдор — {named}")
    over = line.overcards
    if over is not None:
        chance = (
            f"{_approx(over.approx_by_river, book)} к риверу"
            if over.approx_by_river is not None
            else f"{_approx(over.approx_next, book)} на следующей улице"
        )
        parts.append(f"оверкарты — {cards_text(over.cards)}, {chance}, если пара будет лучшей")
    if not parts:
        return None
    return f"Рука героя, {_STREET_NAME[street]}: {'; '.join(parts)}."


def _purpose_line(
    line: PostflopLineDetail, street: Street, book: NumberBook, thresholds: NumberBook
) -> str | None:
    """Назначение и порог фолдов героя в точке — из ядра (`postflop_line`, §4.5–§4.6).
    Числа порога пишутся в обе книги: они числа сводки и опора арифметики порога
    (`AgentContext.threshold_numbers`;
    `test_the_context_names_the_purpose_and_the_fold_threshold_of_a_hero_bet`)."""
    played = line.line
    if played is None or played.purpose is None:
        return None
    text = f"Назначение, {_STREET_NAME[street]}: {_PURPOSE_WORD[played.purpose]}"
    fold = line.fold_threshold

    def pct(share: float) -> str:
        thresholds.pct(100.0 * share, trim=True)
        return book.pct(100.0 * share, trim=True)

    if fold is not None:
        if fold.semibluff_free:
            text += (
                f"; порог фолдов как у чистого блефа {pct(fold.bluff)}%, "
                "с учётом аутов ставка окупается и без фолдов"
            )
        elif fold.semibluff is not None:
            text += (
                f"; порог фолдов как у чистого блефа {pct(fold.bluff)}%, "
                f"с учётом аутов {pct(fold.semibluff)}%"
            )
        else:
            text += f"; ставка окупается, если соперник сбрасывает чаще {pct(fold.bluff)}%"
    return text + "."


@dataclass(frozen=True, slots=True)
class CallThresholdEvidence:
    """Required equity percentage from a trusted saved CALL decision point."""
    dp_index: int
    street: Street
    required_equity_pct: float


@dataclass(frozen=True, slots=True)
class AgentContext:
    """Сводка последнего разбора для агента: текст, разрешённые числа, метки
    классификатора, класс руки героя и ранги борда (для вырезания карт).
    `threshold_numbers` — числа порога фолдов из ядра, напечатанные в сводке:
    опора арифметики порога
    (`test_a_threshold_from_the_summary_backs_profit_arithmetic`).
    `profit_without_folds` — хоть у одной точки ядро дало `semibluff_free`: вывод
    «окупается без фолдов» — факт сводки
    (`test_a_semibluff_that_pays_without_folds_may_be_retold_from_the_summary`)."""

    text: str
    allowed: frozenset[float]
    labels: frozenset[str]
    hero_class: str | None
    board_ranks: tuple[str, ...]
    threshold_numbers: frozenset[float] = frozenset()
    profit_without_folds: bool = False
    call_thresholds: tuple[CallThresholdEvidence, ...] = ()


def select_call_thresholds(evidence: tuple[CallThresholdEvidence, ...],
                           question: str | None) -> tuple[CallThresholdEvidence, ...]:
    """Authority is the latest user question, not an amount or model draft.

    Only one explicitly named street with exactly one CALL point is supported.
    Unknown/multiple streets or multiple CALLs on that street require clarification.
    """
    if not question:
        return ()
    text = question.casefold().replace('ё', 'е')
    if not re.search(r"\b(?:колл[а-я]*|call)\b", text):
        return ()
    # Relative 'before the next street' is not an explicit action street.
    if re.search(r"\b(?:до|перед)\s+(?:флоп|терн|ривер)[а-я]*\b", text):
        return ()
    patterns = {
        Street.PREFLOP: r"\b(?:префлоп[а-я]*|preflop)\b",
        Street.FLOP: r"\b(?:флоп[а-я]*|flop)\b",
        Street.TURN: r"\b(?:терн[а-я]*|turn)\b",
        Street.RIVER: r"\b(?:ривер[а-я]*|river)\b",
    }
    streets = [street for street, pattern in patterns.items() if re.search(pattern, text)]
    if len(streets) != 1:
        return ()
    selected = tuple(item for item in evidence if item.street is streets[0])
    return selected if len(selected) == 1 else ()


def agent_context(result: AnalysisResult, enriched: EnrichedHand) -> AgentContext:
    """Сводка разбора: ход руки (реплей, код), судимые точки (выжимка вердикта),
    метки классификатора всех точек и дро, бэкдоры, оверкарты героя из них,
    назначение ставки героя и порог фолдов
    (`test_the_context_names_the_purpose_and_the_fold_threshold_of_a_hero_bet`).
    Разрешены числа реплея без обозначений
    карт: ранг карты героя или борда числом не становится
    (`test_a_card_rank_of_the_hand_is_not_an_allowed_number`). Идентификаторы в
    заголовке точки выжимки не разрешены, как в выжимке вердикта
    (`test_the_context_registers_every_number_it_prints`). Без судимых точек
    выжимки вердикта нет — только номер раздачи и это словами, без служебного
    «судимых точек 0» (`test_an_unjudged_hand_prints_no_service_count`)."""
    hand = enriched.hand
    cards = hand.dealt.get(hand.hero_label, [])
    hero_class = class_of(cards[0], cards[1]) if len(cards) == 2 else None
    # Порядок объявления `Street`, как у реплея: `sorted` по строке дал бы
    # «flop, river, turn».
    board = tuple(card[0] for street in Street for card in hand.boards.get(street, []))
    book = NumberBook()
    replay = hand_replay(enriched).plain
    # Регистрируется копия без карт; модели показывается реплей как есть.
    book.prose(strip_card_tokens(replay, hero_class=hero_class, board_ranks=board))
    if result.ranked:
        verdict = verdict_digest(result)
        verdict_text, verdict_allowed = verdict.text, verdict.allowed
    else:
        verdict_text = (
            f"Раздача {book.token(result.hand_no)}.\nРешений с вердиктом в этой раздаче нет."
        )
        verdict_allowed = frozenset()
    # Exact saved decision-point money, separate from rounded street replay.
    from harness.analysis.tools.pot_odds import required_equity
    call_lines = []
    call_thresholds = []
    for point in enriched.report.decision_points:
        if point.to_call <= 0 or point.action.kind.value != 'call':
            continue
        threshold = required_equity(point.to_call, point.pot_before)
        call_thresholds.append(CallThresholdEvidence(point.index, point.street, 100 * threshold))
        shown = book.pct(100 * threshold, trim=True)
        line = (f"Точный колл, {_STREET_NAME[point.street]}: "
            f"банк перед действием героя (ставка соперника уже включена) {point.pot_before} фишек "
            f"({point.pot_before / hand.bb:.8f} BB); доплата героя {point.to_call} фишек "
            f"({point.to_call / hand.bb:.8f} BB); банк после колла {point.pot_before + point.to_call} фишек; "
            f"порог эквити колла {100 * threshold:.8f}% (округлённо {shown}%).")
        call_lines.append(book.prose(line))
    labels: set[str] = set()
    label_lines: list[str] = []
    equity_lines: list[str] = []
    thresholds = NumberBook()
    purpose_lines: list[str] = []
    without_folds = False
    for point in result.points:
        line = postflop_line_detail(point)
        if line is None:
            continue
        found = []
        if line.hand is not None:
            found.append(HAND_LABEL + line.hand.category.value)
        if line.draw is not None:
            found.extend(DRAW_LABEL + kind.value for kind in line.draw.kinds)
        if line.line is not None:
            found.append(ACTION_LABEL + line.line.action.value)
        labels.update(found)
        label_lines.append(
            f"Метки классификатора, {_STREET_NAME[point.street]}: {', '.join(found)}."
        )
        equity = _hero_equity_line(line, point.street, book)
        if equity is not None:
            equity_lines.append(equity)
        purpose = _purpose_line(line, point.street, book, thresholds)
        without_folds |= line.fold_threshold is not None and line.fold_threshold.semibluff_free
        if purpose is not None:
            purpose_lines.append(purpose)
    # Две точки одной улицы с одной рукой дали бы одну строку дважды.
    equity_text = "\n".join(dict.fromkeys(equity_lines))
    text = "\n\n".join(
        part
        for part in (
            replay, "\n".join(call_lines), verdict_text, "\n".join(label_lines), "\n".join(purpose_lines), equity_text
        )
        if part
    )
    return AgentContext(
        text=text,
        allowed=book.allowed | verdict_allowed,
        labels=frozenset(labels),
        hero_class=hero_class,
        board_ranks=board,
        threshold_numbers=thresholds.allowed,
        profit_without_folds=without_folds,
        call_thresholds=tuple(call_thresholds),
    )


def strip_card_tokens(
    text: str, *, hero_class: str | None = None, board_ranks: Sequence[str] = ()
) -> str:
    """Текст без обозначений карт — то, что идёт в сверку чисел.

    Вырезается только однозначное: карта с мастью, класс с буквой (`A5s`,
    `T9o`, `KQ`, `98s`), ранги борда через дефис, имя позиции с цифрой (`UTG+1`,
    `UTG1`; `test_a_position_name_with_a_digit_is_not_a_number`), имя повышения с цифрой
    (`3-бет`, `3-бетит`, `4бет`; `test_a_raise_name_with_a_digit_is_not_a_number`). Две цифры без буквы и масти
    (`22`) остаются числом всегда. `hero_class` сохранён ради интерфейса
    (`AgentContext.hero_class`, `check_agent_answer`) и на вырезание не влияет.
    """
    text = _BET_TERM_RE.sub(" ", _POSITION_RE.sub(" ", _SUITED_CARD_RE.sub(" ", text)))
    board = Counter(board_ranks)

    def board_sub(match: re.Match[str]) -> str:
        ranks = ["T" if rank == "10" else rank for rank in re.findall(_RANK, match.group(0))]
        has_letter = any(rank in "TJQKA" for rank in ranks)
        if (board and not (Counter(ranks) - board)) or (has_letter and not board):
            return " "
        return match.group(0)

    def class_sub(match: re.Match[str]) -> str:
        return match.group(0) if _DIGITS_ONLY_RE.fullmatch(match.group(0)) else " "

    return _CLASS_RE.sub(class_sub, _BOARD_RE.sub(board_sub, text))


def _says_term(pattern: re.Pattern[str], text: str) -> bool:
    """Термин сказан хотя бы раз без отрицания перед ним."""
    return any(
        not _NEGATION_BEFORE_RE.search(text[: match.start()]) for match in pattern.finditer(text)
    )


# Имя категории раскладки в тексте (§14.11): основы имён `RANGE_CATEGORY_NAMES` с
# падежными окончаниями («топ-пар», «двух пар», «сетов», «гатшотам»); как категория
# засчитывается только после «против» (`_CATEGORY_OF_EQUITY_RE`).
_DASH = r"[-‐‑–—]?"
_CATEGORY_RE = re.compile(
    _W + r"(?:"
    + "|".join((
        r"фулл" + _DASH + r"хаус[а-яё]*",
        r"стрит[а-яё]*",
        r"флеш[а-яё]*(?:" + _DASH + r"дро)?",
        r"сет(?:ы|ов|ам|ами|ах|а|у|ом|е)?" + _WE,
        r"трипс[а-яё]*",
        r"дв(?:е|ух|умя)\s+пар[а-яё]*",
        r"оверпар[а-яё]*",
        r"топ" + _DASH + r"пар[а-яё]*",
        r"средн[а-яё]*\s+пар[а-яё]*",
        r"слаб[а-яё]*\s+пар[а-яё]*",
        r"комбо" + _DASH + r"дро",
        r"двусторонн[а-яё]*",
        r"двойн[а-яё]*\s+гатшот[а-яё]*",
        r"гатшот[а-яё]*",
        r"бэкдор[а-яё]*",
        r"старш[а-яё]*\s+карт[а-яё]*",
        r"ничего" + _WE,
    ))
    + r")",
    re.IGNORECASE,
)
# Часть предложения для правила эквити: её делят «,» и «;», тире — нет («против гатшотов
# — 61%»).
_EQUITY_PART_SPLIT_RE = re.compile(r"[,;]")
# Доля для правил эквити: число с «%» или словом «процент…» («45.3 процента»).
_EQUITY_SHARE_RE = re.compile(
    r"(?P<pct>" + _NUMBER + r")\s*(?:%|процент[а-яё]*)", re.IGNORECASE
)
# Имя категории, к которой относится число эквити, — только в обороте «против
# <категория>» (любой пробел после «против»); перечень «<категория> — N%» — место блока
# «Оценка модели»: в ответе он категорию не называет, а имя в нём — термин.
_CATEGORY_OF_EQUITY_RE = re.compile(
    r"(?P<before>" + _W + r"против\s+)(?P<a>" + _CATEGORY_RE.pattern + r")", re.IGNORECASE
)


def _equity_shares(
    part: str, numbers: frozenset[float], other_numbers: frozenset[float]
) -> list[str]:
    """Доли части, которые (с округлением до целого, как `_in`) совпадают с числом из
    `numbers` и ни с одним из `other_numbers` — только они подпадают под правило эквити
    (`test_a_share_that_equals_another_calculation_number_is_not_an_equity`)."""
    return [
        m.group("pct") for m in _EQUITY_SHARE_RE.finditer(part)
        if _in(m.group("pct"), numbers, percent=True)
        and not _in(m.group("pct"), other_numbers, percent=True)
    ]


def _equity_without_category(
    sentence: str, equity_numbers: frozenset[float], other_numbers: frozenset[float]
) -> bool:
    """Доля эквити категории в части, где категория не названа оборотом «против
    <категория>» (`test_an_equity_number_without_a_named_category_is_a_violation`)."""
    return any(
        _equity_shares(part, equity_numbers, other_numbers)
        and not _CATEGORY_OF_EQUITY_RE.search(part)
        for part in _EQUITY_PART_SPLIT_RE.split(sentence)
    )


def _without_category_names_beside_equity(text: str, equity_numbers: frozenset[float]) -> str:
    """Текст для проверки терминов: в частях с числом эквити категории вырезается только
    имя в обороте «против <категория>» — оно о руках соперника; остальные имена части,
    в том числе в «<категория> — N%», — термины, как раньше
    (`test_a_category_name_beside_its_equity_is_not_a_hero_term`,
    `test_a_category_with_a_dash_before_the_equity_is_still_a_hero_term`)."""
    if not equity_numbers:
        return text
    sentences: list[str] = []
    for sentence in _SENTENCE_RE.findall(text):
        pieces = re.split(r"([,;])", sentence)
        for i in range(0, len(pieces), 2):
            if any(
                _in(m.group("pct"), equity_numbers, percent=True)
                for m in _EQUITY_SHARE_RE.finditer(pieces[i])
            ):
                pieces[i] = _CATEGORY_OF_EQUITY_RE.sub(
                    lambda m: m.group("before") + " ", pieces[i]
                )
        sentences.append("".join(pieces))
    return "\n".join(sentences)


def check_agent_answer(
    answer: str,
    *,
    allowed: frozenset[float],
    labels: frozenset[str],
    leaks_called: bool,
    hero_class: str | None = None,
    board_ranks: Sequence[str] = (),
    threshold_decided: bool = False,
    profit_without_folds: bool = False,
    calc_numbers: frozenset[float],
    frequency_numbers: frozenset[float],
    chart_numbers: frozenset[float] = frozenset(),
    threshold_numbers: frozenset[float] = frozenset(),
    equity_numbers: frozenset[float] = frozenset(),
    preflop_equity_numbers: frozenset[float] = frozenset(),
    literal_equity_numbers: frozenset[float] = frozenset(),
    other_numbers: frozenset[float] = frozenset(),
    call_thresholds: tuple[CallThresholdEvidence, ...] = (),
) -> list[str]:
    """Нарушения ответа словами; пустой список — ответ прошёл (спека §6).

    `threshold_decided` — в разговоре есть `frequency_vs_threshold` с выводом выше
    или ниже порога: только тогда голый вывод «в плюсе» / «в минусе» допустим.
    `profit_without_folds` — `AgentContext.profit_without_folds`: тогда допустим и
    вывод «окупается / в плюсе (и) без фолдов», если других выводов в предложении нет.
    `calc_numbers` — числа из выходов расчётов разговора и числа порога сводки
    (`threshold_numbers` — их добавляет вызывающий), без прочих чисел сводки и
    слов игрока: опора арифметики порога и «окупается от N%». `frequency_numbers` —
    из них измеренные частоты (доля и «N из M» частоты и измеренной величины
    порога): только они служат опорой действию соперника вне арифметики порога.
    `chart_numbers` — числа выхода `opponent_range` (доля рук, комбо): предложение
    с «чарт» и таким числом пересказывает стартовый диапазон, слово диапазона в нём
    метки не требует (`test_a_chart_range_sentence_needs_no_mark`).
    `equity_numbers` — эквити по категориям выходов `opponent_range` и
    `equity_vs_range`: доля из них («N%» или «N процента»,
    `test_an_equity_in_words_of_percent_is_a_share_too`) проходит без метки, только если в
    той же части предложения (её делят «,» и «;») категория названа оборотом «против
    <категория>» (`test_a_category_equity_number_needs_no_mark`; перечень «топ-пары —
    22%» — не названа, это место блока «Оценка модели»; «ничего» — только «против
    ничего», `test_a_word_nothing_is_a_category_only_as_its_name`); иначе «эквити без
    названной категории» (`test_an_equity_number_without_a_named_category_is_a_violation`).
    Проверка лексическая: что число принадлежит именно названной категории, код не
    проверяет — это судья.
    `preflop_equity_numbers` — одно эквити против суженного до флопа;
    `literal_equity_numbers` — одно общее эквити против literal-диапазона на любой улице.
    Для обоих без «(допущение)» в предложении — нарушение
    (`test_the_preflop_equity_needs_the_mark`). Обоим правилам
    подлежит только доля, не совпавшая (с округлением до целого) ни с одним числом
    `other_numbers` — другими числами расчётов разговора, сводки разбора, порогов, частот
    и чарта; совпавшая проходит — принятая цена
    (`test_a_share_that_equals_another_calculation_number_is_not_an_equity`). Имя
    категории в обороте «против <категория>» — о руках соперника и терминами руки героя
    не сверяется
    (`test_a_category_name_beside_its_equity_is_not_a_hero_term`); другие имена той же
    части — сверяются
    (`test_only_the_category_the_equity_belongs_to_is_freed_from_the_term_check`).
    `threshold_numbers` — пороги: фолдов сводки (`AgentContext.threshold_numbers`) и
    выхода `frequency_vs_threshold` — от размера ставки (для сдачи или защиты) или поля
    (`test_the_threshold_of_frequency_vs_threshold_reaches_the_check`); только они
    опирают имя порога без двоеточия и «как у чистого блефа»
    (`test_the_threshold_name_with_the_opponent_before_its_share_without_a_colon`).

    Целый процент («24%») разрешён, если к нему половиной вверх округляется число
    набора (23.9 → 24) — в общей сверке чисел, в опоре арифметики порога и в измеренной
    частоте; дробное — только точным совпадением
    (`test_a_whole_percent_is_allowed_when_a_number_rounds_to_it`).
    """
    text = answer.strip()
    if not text:
        return ["пустой ответ"]

    def cleaned(part: str) -> str:
        return strip_card_tokens(part, hero_class=hero_class, board_ranks=board_ranks)

    violations: list[str] = []
    invented = unsupported_numbers(_without_whole_percents(cleaned(text), allowed), allowed)
    if invented:
        violations.append(f"числа не из расчёта и не из разбора — {invented}")
    for sentence in _SENTENCE_RE.findall(text):
        quoted = sentence.strip()
        if (
            _opponent_claim(
                sentence, calc_numbers, frequency_numbers, chart_numbers, threshold_numbers
            )
            and ASSUMPTION_MARK not in sentence
        ):
            violations.append(
                f"утверждение о том, что соперник держит или сделает, без метки "
                f"{ASSUMPTION_MARK} — «{quoted}»"
            )
        if ASSUMPTION_MARK not in sentence and _equity_without_category(
            sentence, equity_numbers, other_numbers
        ):
            violations.append(
                "эквити без названной категории: число эквити — против категории, назовите "
                f"её в той же части предложения или поставьте {ASSUMPTION_MARK} — «{quoted}»"
            )
        if ASSUMPTION_MARK not in sentence and _equity_shares(
            sentence, preflop_equity_numbers | literal_equity_numbers, other_numbers
        ):
            violations.append(
                f"эквити против суженного диапазона без метки {ASSUMPTION_MARK} — «{quoted}»"
            )
        if _BEST_LINE_RE.search(sentence) and _FLOP_TURN_RE.search(sentence):
            violations.append(f"лучшая линия на флопе или тёрне — «{quoted}»")
        # A call's required threshold cannot serve as measured equity of hero's hand.
        actual_equity_claim = re.search(
            r"эквити\s+(?:вашей\s+руки|у\s+вас)|(?:у\s+вашей\s+руки|ваша\s+рука)[^,;.!?]*эквити",
            sentence, re.IGNORECASE)
        if call_thresholds and actual_equity_claim and _equity_shares(sentence,
                frozenset(item.required_equity_pct for item in call_thresholds),
                equity_numbers | preflop_equity_numbers | literal_equity_numbers):
            violations.append(f"порог колла не является рассчитанным эквити вашей руки — «{quoted}»")
        profit_text = _without_call_threshold_explanation(_unquoted_for_profit(sentence), call_thresholds)
        call_conclusion = bool(call_thresholds and re.search(r"колл[а-яё]*", profit_text, re.IGNORECASE)
            and (_BLOCK_PROFIT_RE.search(profit_text)
                 or re.search(r"выгоден|(?:да[её]т|имеет)\s+EV", profit_text, re.IGNORECASE)))
        if (
            (_PROFIT_RE.search(profit_text) or call_conclusion)
            and not _profit_arithmetic(sentence, calc_numbers)
            and not threshold_decided
            and not (profit_without_folds and _profit_without_folds(sentence))
        ):
            violations.append(
                "«в плюсе», «в минусе» или «окупается» выводом без расчёта "
                f"frequency_vs_threshold с выводом против порога — «{quoted}»"
            )
    terms_text = _without_category_names_beside_equity(text, equity_numbers)
    for term, (pattern, needed) in TERM_LABELS.items():
        if _says_term(pattern, terms_text) and not (needed & labels):
            violations.append(f"термин «{term}» без такой метки классификатора")
    if _LEAK_RE.search(text) and not leaks_called:
        violations.append("слово «лик» без расчёта leaks")
    errors = error_words_in(text)
    if errors:
        violations.append(f"решение названо ошибкой — {errors}")
    return violations


ASSUMPTION_BLOCK = "блок «Оценка модели»"


def check_agent_assumption(
    assumption: str,
    *,
    allowed: frozenset[float],
    leaks_called: bool,
    hero_class: str | None = None,
    board_ranks: Sequence[str] = (),
) -> list[str]:
    """Нарушения блока «Оценка модели» — чтения диапазона соперника; пустой список —
    блок прошёл (решение владельца 2026-10-15).

    Блок — оценка модели, смысл в нём код не проверяет: метка «(допущение)»,
    утверждения о сопернике, слово диапазона, эквити без метки и термины к нему не
    применяются
    (`test_the_model_assessment_block_passes_claims_about_the_opponent_without_a_mark`).
    Проверяется только надёжное: числа — из того же `allowed`, что у ответа, после
    вырезки карт и позиций (`strip_card_tokens`;
    `test_an_invented_number_in_the_block_is_a_violation`,
    `test_card_and_position_tokens_in_the_block_are_not_numbers`); «лик» без расчёта
    `leaks`, лучшая линия теми же оборотами, что у ответа, но на любой улице
    («следовало», «надо было», GTO…), вывод о прибыльности («в плюсе», «в минусе»,
    «окупается») и слова ошибки (`test_word_bans_hold_in_the_block`); сверх оборотов
    ответа — «выгодн-», «прибыльн-», «убыточн-», «+EV», «-EV», «в плюс по EV», «лучше»
    с глаголом линии («чекать», «ставить», «коллировать», «сбросить», «фолдить»),
    «было верно / правильно», «верное / правильное решение»
    (`test_profit_and_line_verdict_synonyms_are_banned_in_the_block`). Словарь не полон:
    другие формулировки вердикта и число словами («тридцати процентов») проходят — их
    ловит судья (`test_a_number_written_in_words_is_a_known_gap_of_the_block`). Каждое
    нарушение начинается с «блок «Оценка модели»» (`test_the_block_violations_name_the_block`).
    """
    text = assumption.strip()
    found: list[str] = []
    invented = unsupported_numbers(
        _without_whole_percents(
            strip_card_tokens(text, hero_class=hero_class, board_ranks=board_ranks), allowed
        ),
        allowed,
    )
    if invented:
        found.append(f"числа не из расчёта и не из разбора — {invented}")
    for sentence in _SENTENCE_RE.findall(text):
        # Лучшая линия — `_BEST_LINE_RE` целиком и на любой улице: блок о диапазоне
        # соперника, не о линии героя (решение контроллера по ревью Task 12).
        if _BEST_LINE_RE.search(sentence) or _BLOCK_LINE_RE.search(sentence):
            found.append(f"лучшая линия — «{sentence.strip()}»")
        # Вердикт о прибыльности — в ответе, где он сверяется с порогом.
        if _PROFIT_RE.search(sentence) or _BLOCK_PROFIT_RE.search(sentence):
            found.append(
                "вывод о прибыльности («в плюсе», «окупается», «выгодно», «+EV»…) — его "
                f"место в ответе, где он сверяется с порогом — «{sentence.strip()}»"
            )
    if _LEAK_RE.search(text) and not leaks_called:
        found.append("слово «лик» без расчёта leaks")
    errors = error_words_in(text)
    if errors:
        found.append(f"решение названо ошибкой — {errors}")
    return [f"{ASSUMPTION_BLOCK}: {v}" for v in found]
