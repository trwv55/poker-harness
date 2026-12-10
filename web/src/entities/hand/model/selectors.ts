import type {
  HandListItem,
  ReplayFrame,
  ReplayPoint,
  ReplaySeat,
  ReplayView,
  Street,
} from '@/shared/api';

/**
 * Селекторы сущности «рука». Только выбор готовых полей и сортировка мест:
 * ни одного арифметического действия над деньгами (спека §1).
 */

export const STREET_LABELS: Record<Street, string> = {
  preflop: 'префлоп',
  flop: 'флоп',
  turn: 'тёрн',
  river: 'ривер',
};

export function streetLabel(street: Street): string {
  return STREET_LABELS[street];
}

/**
 * Номер руки для экрана: `hand_index + 1` — единственная производная величина,
 * которую спека разрешает фронтенду (§2: «На экране номер руки — hand_index + 1»).
 * Это счётчик, а не деньги.
 *
 * `hand_index` в контракте — `int | None`: у старых рук номера нет, и тогда
 * счётчик говорит это словами, а не показывает «руку 1».
 */
export function displayHandNumber(item: { hand_index: number | null }): number | null {
  return item.hand_index === null ? null : item.hand_index + 1;
}

export function heroSeat(view: ReplayView): ReplaySeat | null {
  return view.seats.find((seat) => seat.is_hero) ?? null;
}

/** Места по номеру: раскладка обязана пережить 4–9 мест (§7). */
export function seatsByNumber(view: ReplayView): ReplaySeat[] {
  return [...view.seats].sort((left, right) => left.seat - right.seat);
}

export function lastStep(view: ReplayView): number {
  return Math.max(view.frames.length - 1, 0);
}

export function frameAt(view: ReplayView, step: number): ReplayFrame | null {
  return view.frames[step] ?? null;
}

export function clampStep(view: ReplayView, step: number): number {
  const last = lastStep(view);
  if (!Number.isFinite(step)) return 0;
  return Math.min(Math.max(Math.trunc(step), 0), last);
}

/** Кадры, на которых движок зафиксировал решение героя (§2). */
export function heroDecisionSteps(view: ReplayView): number[] {
  return view.frames
    .filter((frame) => frame.hero_dp_index !== null)
    .map((frame) => frame.step);
}

export function pointForFrame(view: ReplayView, frame: ReplayFrame | null): ReplayPoint | null {
  if (frame === null || frame.hero_dp_index === null) return null;
  return view.points.find((point) => point.dp_index === frame.hero_dp_index) ?? null;
}

export function stackForLabel(
  frame: ReplayFrame,
  label: string,
): { chips: number; bb: string } | null {
  return frame.stacks.find((stack) => stack.label === label) ?? null;
}

export function betForLabel(
  frame: ReplayFrame,
  label: string,
): { chips: number; bb: string } | null {
  return frame.bets.find((bet) => bet.label === label) ?? null;
}

/** Подпись места: позиция, для героя — «Вы» (§13.2: ники анонимны). */
export function seatTitle(seat: ReplaySeat): string {
  const position = seat.position ?? seat.label;
  return seat.is_hero ? `${position} · Вы` : position;
}

/**
 * Карты места для показа. Рубашка — всё, чего источник не показал (§7): и
 * скриншот, где карт оппонентов нет никогда (`cards_hidden`), и место, чьи
 * карты не дошли до вскрытия. Пустого места у места быть не должно — так в
 * макете, и так игрок понимает «карты не прочитаны», а не «карт нет».
 */
export function cardsState(seat: ReplaySeat): 'face_up' | 'hidden' {
  if (seat.cards.length > 0 && !seat.cards_hidden) return 'face_up';
  return 'hidden';
}

/** Есть ли на столе скрытые карты оппонентов — для подписи под столом. */
export function hasHiddenOpponentCards(view: ReplayView): boolean {
  return view.seats.some((seat) => !seat.is_hero && seat.cards_hidden);
}

export function isRejected(view: ReplayView): boolean {
  return view.status.validation === 'reject';
}

export function isEscalated(view: ReplayView): boolean {
  return view.status.validation === 'escalate';
}

export function hasAnalysis(view: ReplayView): boolean {
  return view.analysis.available && !isRejected(view);
}

/** Позиция руки в списке турнира — для счётчика «рука N из M». */
export function findHandListItem(
  items: readonly HandListItem[],
  handId: number,
): HandListItem | null {
  return items.find((item) => item.hand_id === handId) ?? null;
}

/** Следующая/предыдущая рука в турнире: контекст турнира не теряется (§7). */
export function neighbourHands(
  items: readonly HandListItem[],
  handId: number,
): { previous: HandListItem | null; next: HandListItem | null } {
  const index = items.findIndex((item) => item.hand_id === handId);
  if (index < 0) return { previous: null, next: null };
  return {
    previous: items[index - 1] ?? null,
    next: items[index + 1] ?? null,
  };
}
