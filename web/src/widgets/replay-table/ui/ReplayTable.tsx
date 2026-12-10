import {
  ActionTag,
  Card,
  Seat,
  betForLabel,
  cardsState,
  hasHiddenOpponentCards,
  seatTitle,
  seatsByNumber,
  stackForLabel,
  streetLabel,
} from '@/entities/hand';
import type { CSSProperties } from 'react';

import type { ReplayFrame, ReplayView } from '@/shared/api';
import { cx } from '@/shared/lib';
import { Chip } from '@/shared/ui';

import styles from './ReplayTable.module.css';

/**
 * Кольцо мест по макету: центр стола — (50%, felt-top + 215), радиусы 422×288 px
 * — ровно те, на которых стоят места во фрейме (верхние центры 152, нижние 650).
 * Радиусы в пикселях, а не в процентах сцены: стол в макете 640×430 и при 1280
 * не сжимается, а кольцо в процентах подошло бы к нему вплотную и наехало.
 * Шаг — 360°/число мест, первый угол 60° у героя: «Вы» всегда внизу справа.
 */
const SEAT_RING_X = 422;
const SEAT_RING_Y = 288;
const BET_RING_FACTOR = 0.62; // фишки ставок — на 0.62 радиуса (сверено с макетом)
const HERO_ANGLE = 60;
const DEFAULT_START_ANGLE = -60;

interface Placement {
  left: string;
  top: string;
}

function placementFor(index: number, count: number, startAngle: number, factor: number): Placement {
  const centerTop = 'calc(var(--felt-top) + (var(--felt-height) / 2))';
  if (count <= 0) return { left: '50%', top: centerTop };
  const angle = ((startAngle + (360 / count) * index) * Math.PI) / 180;
  const dx = Math.round(SEAT_RING_X * factor * Math.cos(angle));
  const dy = Math.round(SEAT_RING_Y * factor * Math.sin(angle));
  return {
    left: `calc(50% + ${dx}px)`,
    top: `calc(${centerTop} + ${dy}px)`,
  };
}

/** Верх карт места: центр кольца (311) минус полвысоты места (26), зазор (8) и карта (38). */
const CARDS_TOP = 239;

function cardsOverflow(count: number, startAngle: number): number {
  if (count <= 0) return 0;
  let minTop = CARDS_TOP;
  for (let index = 0; index < count; index += 1) {
    const angle = ((startAngle + (360 / count) * index) * Math.PI) / 180;
    minTop = Math.min(minTop, CARDS_TOP + SEAT_RING_Y * Math.sin(angle));
  }
  return Math.max(0, Math.ceil(-minTop) + 4);
}

function tableCaption(view: ReplayView, frame: ReplayFrame): string {
  const parts = [`улица ${streetLabel(frame.street)}`, `банк ${frame.pot_bb} BB`];
  parts.push(frame.to_act === null ? 'ход не передан' : `ход за ${frame.to_act}`);
  parts.push(view.hand.hand_no);
  return parts.join(', ');
}

export interface ReplayTableProps {
  view: ReplayView;
  frame: ReplayFrame;
  className?: string | undefined;
  /**
   * Сжать стол, когда над ним стоит плашка статуса: весь экран 1440×900 должен
   * оставаться в границах вьюпорта без прокрутки. Сжимается только сцена
   * (стол, места, карты, теги), контролы остаются в своём размере.
   */
  compact?: boolean;
}

/**
 * Стол по фрейму «Реплеер · минимал»: песочная сцена, зелёный эллипс без рамки
 * и тени, подпись «POKER HARNESS» на столе, банк в центре, места с картами
 * рубашкой (у героя лицом — осознанное отличие §7) и теги действий под местами.
 * Борда в макете нет — карты борда стоят в центре между подписью и банком.
 */
export function ReplayTable({ view, frame, className, compact = false }: ReplayTableProps) {
  const seats = seatsByNumber(view);
  const heroIndex = seats.findIndex((seat) => seat.is_hero);
  const startAngle =
    heroIndex >= 0 ? HERO_ANGLE - heroIndex * (360 / Math.max(seats.length, 1)) : DEFAULT_START_ANGLE;
  const actingLabel = frame.action?.label ?? null;
  const hasBets = seats.some((seat) => betForLabel(frame, seat.label) !== null);
  // Плашка статуса стоит в потоке над столом, и карты верхних мест не должны
  // залезать на неё: страница сдвигает стол на эту величину (см. .tableWithBanner).
  const overflow = cardsOverflow(seats.length, startAngle);
  const style = { '--cards-overflow': `${overflow}px` } as CSSProperties;

  return (
    <section className={cx(styles.table, className)} style={style} aria-label="Стол раздачи">
      <div className={cx(styles.stageWrap, compact && styles.stageWrapCompact)}>
      <div className={cx(styles.stage, compact && styles.stageCompact)}>
        <div className={styles.felt} role="group" aria-label={tableCaption(view, frame)}>
          <span className={styles.brand} aria-hidden="true">
            POKER HARNESS
          </span>

          <div className={styles.board} role="group" aria-label="борд">
            {frame.board.length === 0 ? (
              <span className={styles.boardEmpty}>борд не открыт</span>
            ) : (
              frame.board.map((code) => <Card key={code} code={code} size="md" />)
            )}
          </div>

          <div className={styles.pot}>
            <span className={styles.potLabel}>Банк</span>
            <Chip chips={frame.pot_chips} bb={frame.pot_bb} size="lg" tone="felt" />
          </div>
        </div>

        <ul className={styles.seats} aria-label={`места за столом: ${seats.length}`}>
          {seats.map((seat, index) => {
            const placement = placementFor(index, seats.length, startAngle, 1);
            const state = cardsState(seat);
            const isActing = actingLabel !== null && seat.label === actingLabel;

            return (
              <li
                key={seat.seat}
                className={styles.seatSlot}
                style={{ left: placement.left, top: placement.top }}
              >
                <div
                  className={styles.cards}
                  role="group"
                  aria-label={`карты места ${seatTitle(seat)}`}
                >
                  {state === 'face_up'
                    ? seat.cards.map((code) => <Card key={code} code={code} size="md" />)
                    : null}
                  {state === 'hidden' ? (
                    <>
                      <Card hidden code="" size="md" />
                      <Card hidden code="" size="md" />
                    </>
                  ) : null}
                </div>

                <Seat seat={seat} stack={stackForLabel(frame, seat.label)} isActing={isActing} />

                {isActing && frame.action !== null ? (
                  <div className={styles.tag}>
                    <ActionTag action={frame.action} />
                  </div>
                ) : null}
              </li>
            );
          })}
        </ul>

        {hasBets ? (
          <ul className={styles.bets} aria-label="ставки текущего круга">
            {seats.map((seat, index) => {
              const bet = betForLabel(frame, seat.label);
              if (bet === null) return null;
              const placement = placementFor(index, seats.length, startAngle, BET_RING_FACTOR);
              return (
                <li
                  key={seat.seat}
                  className={styles.betSlot}
                  style={{ left: placement.left, top: placement.top }}
                >
                  <span className={styles.betChip} aria-hidden="true" />
                  <Chip chips={bet.chips} bb={bet.bb} size="sm" tone="felt" />
                </li>
              );
            })}
          </ul>
        ) : null}
      </div>
      </div>

      {hasHiddenOpponentCards(view) ? (
        <p className={styles.note}>карты оппонентов не показаны источником</p>
      ) : null}
    </section>
  );
}
