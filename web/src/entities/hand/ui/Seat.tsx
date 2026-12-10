import type { ReplaySeat } from '@/shared/api';
import { cx } from '@/shared/lib';
import { Chip } from '@/shared/ui';

import { cardsState, seatTitle } from '../model/selectors';
import { Card } from './Card';

import styles from './Seat.module.css';

export interface SeatProps {
  seat: ReplaySeat;
  /** Текущий стек кадра; `null` — движок не отдал стек, и мы это говорим. */
  stack: { chips: number; bb: string } | null;
  bet: { chips: number; bb: string } | null;
  /** Ход за этим местом на кадре. */
  isActing: boolean;
  /** Сжатый режим — для узких раскладок вокруг стола. */
  compact?: boolean;
}

/**
 * Место за столом: позиция, стек, карты, ставка круга. Никаких вычислений:
 * стек и ставка — готовые значения кадра (§4.2).
 */
export function Seat({ seat, stack, bet, isActing, compact = false }: SeatProps) {
  const cards = cardsState(seat);

  return (
    <div
      className={cx(
        styles.seat,
        seat.is_hero && styles.hero,
        isActing && styles.acting,
        compact && styles.compact,
      )}
      data-seat={seat.seat}
    >
      <div className={styles.head}>
        <span className={styles.position}>{seat.position ?? seat.label}</span>
        {seat.is_hero ? <span className={styles.heroTag}>Вы</span> : null}
      </div>

      <div className={styles.stack}>
        {stack === null ? (
          <span className={styles.noStack}>стек не передан</span>
        ) : (
          <Chip chips={stack.chips} bb={stack.bb} size="sm" />
        )}
      </div>

      <div className={styles.cards} role="group" aria-label={`карты места ${seatTitle(seat)}`}>
        {cards === 'face_up'
          ? seat.cards.map((code) => <Card key={code} code={code} size="sm" />)
          : null}
        {cards === 'hidden' ? (
          <>
            <Card code="" hidden size="sm" />
            <Card code="" hidden size="sm" />
          </>
        ) : null}
        {cards === 'none' ? <span className={styles.noCards}>карты не показаны</span> : null}
      </div>

      {bet === null ? null : (
        <div className={styles.bet}>
          <Chip chips={bet.chips} bb={bet.bb} size="sm" tone="surface" />
        </div>
      )}
    </div>
  );
}
