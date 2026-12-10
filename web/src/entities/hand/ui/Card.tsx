import { cx } from '@/shared/lib';

import styles from './Card.module.css';

const RANK_NAMES: Record<string, string> = {
  '2': 'двойка',
  '3': 'тройка',
  '4': 'четвёрка',
  '5': 'пятёрка',
  '6': 'шестёрка',
  '7': 'семёрка',
  '8': 'восьмёрка',
  '9': 'девятка',
  '10': 'десятка',
  T: 'десятка',
  J: 'валет',
  Q: 'дама',
  K: 'король',
  A: 'туз',
};

const SUIT_NAMES: Record<string, string> = {
  s: 'пик',
  h: 'червей',
  d: 'бубён',
  c: 'треф',
};

const SUIT_GLYPHS: Record<string, string> = {
  s: '♠',
  h: '♥',
  d: '♦',
  c: '♣',
};

const RED_SUITS = new Set(['h', 'd']);

export interface CardProps {
  /** Код карты как в контракте: `As`, `Tc`. */
  code: string;
  /** `true` — карта оппонента, известная только рубашкой. */
  hidden?: boolean;
  size?: 'sm' | 'md' | 'lg';
  className?: string | undefined;
}

/**
 * Карта. Размер и радиус из макета: 28×38, радиус 3, рубашка #C0392B без узора;
 * лицо — белое с обводкой, ранг 11/700, масть 11. Подпись карты уходит в
 * `aria-label` (§11: aria у карт) и собирается из кода, а не из иконок.
 */
export function Card({ code, hidden = false, size = 'md', className }: CardProps) {
  if (hidden) {
    return (
      <span
        className={cx(styles.card, styles.back, styles[size], className)}
        role="img"
        aria-label="карта рубашкой, карты не показаны"
      />
    );
  }

  const rank = code.slice(0, -1);
  const suit = code.slice(-1);
  const rankName = RANK_NAMES[rank] ?? rank;
  const suitName = SUIT_NAMES[suit] ?? suit;
  const isRed = RED_SUITS.has(suit);

  return (
    <span
      className={cx(styles.card, styles.face, styles[size], className)}
      role="img"
      aria-label={`${rankName} ${suitName}`}
    >
      <span aria-hidden="true" className={cx(styles.rank, isRed && styles.red)}>
        {rank === 'T' ? '10' : rank}
      </span>
      <span aria-hidden="true" className={cx(styles.suit, isRed && styles.red)}>
        {SUIT_GLYPHS[suit] ?? suit}
      </span>
    </span>
  );
}
