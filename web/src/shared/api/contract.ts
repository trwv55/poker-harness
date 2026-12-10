/**
 * Контракт реплеера (спека `docs/superpowers/specs/2026-12-09-replayer-web-spec.md`, §4).
 *
 * Это единственный источник правды о форме ответа: TS-типы выводятся из схем
 * (`z.infer`), поэтому расхождение «тип ↔ валидация» невозможно по построению.
 *
 * Денежная дисциплина: ни одна величина не хранится на клиенте в вычисляемом
 * виде. Всё, что показывает экран, приходит двумя формами — `*_chips` (int, для
 * `aria` и сортировки) и `*_bb` (готовая строка с типографским минусом). Клиент
 * не складывает, не делит и не округляет; единственное, что он делает со
 * значением — склеивает с подписью «BB» в вёрстке.
 */
import { z } from 'zod';

/* ------------------------------------------------------------------ */
/* Общие перечисления                                                  */
/* ------------------------------------------------------------------ */

/** `raw.Provenance`. */
export const provenanceSchema = z.enum(['hand_history', 'screenshot']);

/** `raw.Completeness`: рука целиком или незавершённая раздача. */
export const completenessSchema = z.enum(['hand', 'state']);

/** `enriched.ValidationStatus`. */
export const validationStatusSchema = z.enum(['pass', 'escalate', 'reject']);

/** `canonical.Street`. */
export const streetSchema = z.enum(['preflop', 'flop', 'turn', 'river']);

/** `raw.ActionKind`; олл-ин — это флаг, а не вид действия. */
export const actionKindSchema = z.enum(['fold', 'check', 'call', 'bet', 'raise']);

/** `analysis.Zone`. */
export const zoneSchema = z.enum(['strict', 'assuming']);

/** `analysis.SpotKind`. */
export const spotSchema = z.enum([
  'pushfold_unopened',
  'pushfold_facing_shove',
  'open_chart',
  'preflop_other',
  'postflop',
]);

/* ------------------------------------------------------------------ */
/* Денежные и текстовые поля                                            */
/* ------------------------------------------------------------------ */

/**
 * Готовая строка в BB. Формата не трогаем: его печатает Python-хелпер рядом с
 * `bb()`/`chips()`, один на весь экран (§4.2).
 */
const bbSchema = z.string().min(1);

/** Фишки — целое. */
const chipsSchema = z.number().int();

/**
 * Поле, которого может не быть: §4.2 — «если значения нет в выходе движка/ядра,
 * поля нет или `null`, а не `0`». На границе это нормализуется в `null`, чтобы
 * экран не различал «поле отсутствует» и «поле null».
 */
const nullableString = () =>
  z
    .string()
    .nullish()
    .transform((value) => value ?? null);

const nullableInt = () =>
  z
    .number()
    .int()
    .nullish()
    .transform((value) => value ?? null);

/** `spr` — отношение, не деньги; движок может отдать числом, а не строкой. */
const nullableRatio = () =>
  z
    .union([z.string(), z.number()])
    .nullish()
    .transform((value) => (value == null ? null : String(value)));

/** Карта как код (`As`, `Tc`). Кода не переизобретаем — только показываем. */
const cardSchema = z.string().min(2);

/* ------------------------------------------------------------------ */
/* §4.1 Список рук                                                      */
/* ------------------------------------------------------------------ */

export const handListItemSchema = z.object({
  hand_id: z.number().int(),
  hand_no: z.string(),
  /**
   * С нуля, как в базе; номер на экране — `hand_index + 1` (§2).
   * `null` — номер не проставлен (старые руки): экран не выдумывает «руку 1».
   */
  hand_index: z.number().int().nullish().transform((value) => value ?? null),
  tournament_id: nullableInt(),
  session_id: nullableInt(),
  provenance: provenanceSchema,
  level: nullableInt(),
  sb: nullableInt(),
  bb: nullableInt(),
  ante: nullableInt(),
  hero_position: nullableString(),
  hero_cards: z.array(cardSchema),
  street_reached: streetSchema.nullish().transform((value) => value ?? null),
  pot_bb: z
    .string()
    .nullish()
    .transform((value) => value ?? null),
  hero_delta_bb: z
    .string()
    .nullish()
    .transform((value) => value ?? null),
  validation: validationStatusSchema
    .nullish()
    .transform((value) => value ?? null),
  analyzed: z.boolean(),
  hero_decisions: z.number().int(),
  /** `true` для скрина: карты оппонентов неизвестны никогда. */
  hidden_opponent_cards: z.boolean(),
});

export const handListSchema = z.object({
  total: z.number().int(),
  items: z.array(handListItemSchema),
});

/** §5: турниры для входа в список без бота. */
export const tournamentItemSchema = z.object({
  id: z.number().int(),
  source_file: nullableString(),
  hands_total: z.number().int(),
  session_id: nullableInt(),
});

export const tournamentListSchema = z.object({
  total: z.number().int(),
  items: z.array(tournamentItemSchema),
});

/* ------------------------------------------------------------------ */
/* §4.2 Реплеер                                                         */
/* ------------------------------------------------------------------ */

export const replayHandSchema = z.object({
  hand_id: z.number().int(),
  hand_no: z.string(),
  /** `int | None` в контракте: у старых рук номер не проставлен. */
  hand_index: z.number().int().nullish().transform((value) => value ?? null),
  provenance: provenanceSchema,
  tournament_id: nullableInt(),
  /**
   * Скриншотная рука привязана к сессии, а не к турниру: `tournament_id` у неё
   * `null`, и контекст списка («рука k из M», соседи) даёт `session_id` —
   * `GET /api/hands?session_id=` (§5, `HandView` в `contracts/replay.py`).
   */
  session_id: nullableInt(),
  level: nullableInt(),
  sb: nullableInt(),
  bb: nullableInt(),
  ante: nullableInt(),
  ante_type: nullableString(),
  timestamp: nullableString(),
  hero_label: z
    .string()
    .nullish()
    .transform((value) => value ?? null),
});

export const replayStatusSchema = z.object({
  validation: validationStatusSchema,
  /**
   * Причина вердикта от `Verdict.reasons` — то, чем `reject`/`escalate`
   * объясняет себя на экране (§7.4). В §4.2 поле не названо, но фикстуры
   * генератора его содержат, а плашка без причины бессмысленна.
   */
  reasons: z.array(z.string()).default([]),
  not_checked: z.array(z.string()).default([]),
  illegal_actions: z.array(z.string()).default([]),
  forfeits: z.array(z.string()).default([]),
  completeness: completenessSchema.nullish().transform((value) => value ?? null),
  /** Служебный фрагмент статуса чтения со скрина; на экран не выводится. */
  vision: z.unknown().nullish().transform((value) => value ?? null),
});

export const replaySeatSchema = z.object({
  seat: z.number().int(),
  label: z.string(),
  position: nullableString(),
  identity: nullableString(),
  is_hero: z.boolean(),
  stack_start_bb: bbSchema,
  stack_start_chips: chipsSchema,
  cards: z.array(cardSchema),
  cards_hidden: z.boolean().default(false),
  result_bb: z
    .string()
    .nullish()
    .transform((value) => value ?? null),
});

export const replayActionSchema = z.object({
  label: z.string(),
  position: nullableString(),
  kind: actionKindSchema,
  /** «Сколько стало» (raise-to), а не «сколько добавил» (§4.2). */
  amount_bb: z
    .string()
    .nullish()
    .transform((value) => value ?? null),
  amount_chips: nullableInt(),
  is_all_in: z.boolean().default(false),
  is_hero: z.boolean(),
  /** Слово действия собирает код (`рейз 2.3`, `чек`, `фолд`). */
  text: z.string(),
});

export const betSchema = z.object({
  label: z.string(),
  chips: chipsSchema,
  bb: bbSchema,
});

export const stackSchema = z.object({
  label: z.string(),
  chips: chipsSchema,
  bb: bbSchema,
});

export const replayFrameSchema = z.object({
  step: z.number().int(),
  street: streetSchema,
  board: z.array(cardSchema),
  action: replayActionSchema
    .nullish()
    .transform((value) => value ?? null),
  pot_chips: chipsSchema,
  pot_bb: bbSchema,
  bets: z.array(betSchema),
  stacks: z.array(stackSchema),
  to_act: nullableString(),
  /** `null` — кадр не на решении героя. */
  hero_dp_index: nullableInt(),
});

export const replayPointSchema = z.object({
  dp_index: z.number().int(),
  street: streetSchema,
  spot: spotSchema,
  zone: zoneSchema,
  action_taken: z.string(),
  best_action: nullableString(),
  ev_diff_bb: z
    .string()
    .nullish()
    .transform((value) => value ?? null),
  interval: z.unknown().nullish().transform((value) => value ?? null),
  /** Допущение — готовая строка для показа (см. отчёт задачи: контракт §4.2). */
  assumption: z
    .string()
    .nullish()
    .transform((value) => value ?? null),
  tools: z.array(z.string()).default([]),
  /**
   * `PointVerdict.mismatch` — `bool | None`: `null` значит «расхождение выводится
   * из `ev_diff_bb`», а не «расхождения нет». Приводить `null` к `false` нельзя.
   */
  mismatch: z
    .boolean()
    .nullish()
    .transform((value) => value ?? null),
  conditions: z.object({
    position: nullableString(),
    to_call_bb: z
      .string()
      .nullish()
      .transform((value) => value ?? null),
    /** Значение движка «как есть», подпись «банк к решению» (§4.2). */
    pot_before_bb: z
      .string()
      .nullish()
      .transform((value) => value ?? null),
    eff_stack_bb: z
      .string()
      .nullish()
      .transform((value) => value ?? null),
    spr: nullableRatio(),
  }),
});

export const replayTotalsSchema = z.object({
  final_pot_bb: bbSchema,
  hero_delta_bb: z
    .string()
    .nullish()
    .transform((value) => value ?? null),
  side_pots: z
    .array(
      z.object({
        amount_chips: nullableInt(),
        amount_bb: nullableString(),
        eligible: z.array(z.string()).default([]),
      }),
    )
    .nullish()
    .transform((value) => value ?? []),
  stacks_end_bb: z
    .record(z.string(), z.string())
    .nullish()
    .transform((value) => value ?? {}),
});

export const replayAnalysisSchema = z.object({
  available: z.boolean(),
  zone: zoneSchema.nullish().transform((value) => value ?? null),
  total_ev_loss_bb: z
    .string()
    .nullish()
    .transform((value) => value ?? null),
});

export const replayViewSchema = z.object({
  hand: replayHandSchema,
  status: replayStatusSchema,
  seats: z.array(replaySeatSchema),
  frames: z.array(replayFrameSchema),
  points: z.array(replayPointSchema),
  totals: replayTotalsSchema,
  analysis: replayAnalysisSchema,
});

/* ------------------------------------------------------------------ */
/* §4.3 Ошибки                                                          */
/* ------------------------------------------------------------------ */

/** Коды ошибок API. `no_enriched`/`no_canonical` — «реплеера нет», а не сбой. */
export const apiErrorCodeSchema = z.enum([
  'not_found',
  'not_dev',
  'no_canonical',
  'no_enriched',
  'bad_request',
  'network',
  'contract',
  'unknown',
]);

export const apiErrorBodySchema = z.object({
  error: z.object({
    code: z.enum(['not_found', 'not_dev', 'no_canonical', 'no_enriched', 'bad_request']),
    message: z.string(),
  }),
});

/* ------------------------------------------------------------------ */
/* Типы                                                                 */
/* ------------------------------------------------------------------ */

export type Provenance = z.infer<typeof provenanceSchema>;
export type Completeness = z.infer<typeof completenessSchema>;
export type ValidationStatus = z.infer<typeof validationStatusSchema>;
export type Street = z.infer<typeof streetSchema>;
export type ActionKind = z.infer<typeof actionKindSchema>;
export type Zone = z.infer<typeof zoneSchema>;
export type SpotKind = z.infer<typeof spotSchema>;
export type ApiErrorCode = z.infer<typeof apiErrorCodeSchema>;
export type ApiErrorBody = z.infer<typeof apiErrorBodySchema>;

export type HandListItem = z.infer<typeof handListItemSchema>;
export type HandList = z.infer<typeof handListSchema>;
export type TournamentItem = z.infer<typeof tournamentItemSchema>;
export type TournamentList = z.infer<typeof tournamentListSchema>;

export type ReplayHand = z.infer<typeof replayHandSchema>;
export type ReplayStatus = z.infer<typeof replayStatusSchema>;
export type ReplaySeat = z.infer<typeof replaySeatSchema>;
export type ReplayAction = z.infer<typeof replayActionSchema>;
export type ReplayFrame = z.infer<typeof replayFrameSchema>;
export type ReplayPoint = z.infer<typeof replayPointSchema>;
export type ReplayTotals = z.infer<typeof replayTotalsSchema>;
export type ReplayAnalysis = z.infer<typeof replayAnalysisSchema>;
export type ReplayView = z.infer<typeof replayViewSchema>;
