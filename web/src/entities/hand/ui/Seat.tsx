import type { ReplaySeat } from '@/shared/api';
import { cx } from '@/shared/lib';
import { Chip } from '@/shared/ui';

import styles from './Seat.module.css';

export interface SeatProps {
  seat: ReplaySeat;
  /** Текущий стек кадра; `null` — движок не отдал стек, и мы это говорим. */
  stack: { chips: number; bb: string } | null;
  /** Ход за этим местом на кадре (в макете активного места нет — обводка ink). */
  isActing: boolean;
}

/**
 * Карточка места из макета: 168×52, белая, радиус 4, обводка #D8D6CF; сверху
 * позиция 13/700 с разрядкой 0.6, ниже стек 12/400 серым. Карты и фишки ставок
 * лежат вокруг места, их рисует стол, а не карточка.
 */
export function Seat({ seat, stack, isActing }: SeatProps) {
  const position = seat.position ?? seat.label;

  return (
    <div
      className={cx(styles.seat, seat.is_hero && styles.hero, isActing && styles.acting)}
      data-seat={seat.seat}
    >
      <div className={styles.head}>
        <span className={styles.position}>{position}</span>
        {seat.is_hero ? <span className={styles.heroTag}>Вы</span> : null}
      </div>
      <div className={styles.stack}>
        {stack === null ? (
          <span className={styles.noStack}>стек не передан</span>
        ) : (
          <Chip chips={stack.chips} bb={stack.bb} size="md" tone="muted" />
        )}
      </div>
    </div>
  );
}
