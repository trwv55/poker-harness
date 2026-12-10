import {
  ActionTag,
  Card,
  Seat,
  betForLabel,
  hasHiddenOpponentCards,
  seatsByNumber,
  stackForLabel,
  streetLabel,
} from '@/entities/hand';
import type { ReplayFrame, ReplayView } from '@/shared/api';
import { Chip } from '@/shared/ui';
import { cx } from '@/shared/lib';

import styles from './ReplayTable.module.css';

export interface ReplayTableProps {
  view: ReplayView;
  frame: ReplayFrame;
  className?: string | undefined;
}

interface SeatPlacement {
  left: string;
  top: string;
}

/**
 * Раскладка мест по эллипсу: число мест приходит из данных (в MTT 4–9), поэтому
 * позиция считается от количества, а не зашита под шесть мест макета (§7).
 * Это геометрия вёрстки, а не арифметика денег.
 */
function placementFor(index: number, count: number): SeatPlacement {
  if (count <= 0) return { left: '50%', top: '50%' };
  const angle = (-90 + (360 / count) * index) * (Math.PI / 180);
  const left = 50 + Math.cos(angle) * 44;
  const top = 50 + Math.sin(angle) * 40;
  return { left: `${left}%`, top: `${top}%` };
}

function tableCaption(view: ReplayView, frame: ReplayFrame): string {
  const parts: string[] = [`улица ${streetLabel(frame.street)}`];
  parts.push(`банк ${frame.pot_bb} BB`);
  if (frame.to_act === null) {
    parts.push('ход не передан');
  } else {
    parts.push(`ход за ${frame.to_act}`);
  }
  parts.push(view.hand.hand_no);
  return parts.join(', ');
}

/**
 * Стол: посадочный круг, борд, банк в центре, места с позициям, стеками,
 * картами и ставками круга. Композиция — черновая раскладка до получения макета
 * Penpot (см. отчёт: макет недоступен).
 */
export function ReplayTable({ view, frame, className }: ReplayTableProps) {
  const seats = seatsByNumber(view);
  const actingLabel = frame.action?.label ?? null;

  return (
    <section className={cx(styles.table, className)} aria-label="Стол раздачи">
      <header className={styles.meta}>
        <h2 className={styles.street}>{streetLabel(frame.street)}</h2>
        <p className={styles.handLine}>
          <span className={styles.handNo}>{view.hand.hand_no}</span>
          {view.hand.level === null ? null : (
            <span>
              уровень <span className={styles.numeric}>{view.hand.level}</span>
            </span>
          )}
          {view.hand.sb === null || view.hand.bb === null ? null : (
            <span>
              блайнды <span className={styles.numeric}>{view.hand.sb}</span> /{' '}
              <span className={styles.numeric}>{view.hand.bb}</span>
            </span>
          )}
          {view.hand.ante === null ? null : (
            <span>
              анте <span className={styles.numeric}>{view.hand.ante}</span>
            </span>
          )}
        </p>
      </header>

      <div className={styles.stage}>
        <div className={styles.felt} role="group" aria-label={tableCaption(view, frame)}>
          <div className={styles.board} role="group" aria-label="борд">
            {frame.board.length === 0 ? (
              <span className={styles.boardEmpty}>борд не открыт</span>
            ) : (
              frame.board.map((code) => <Card key={code} code={code} size="md" />)
            )}
          </div>

          <div className={styles.pot}>
            <span className={styles.potLabel}>банк</span>
            <Chip chips={frame.pot_chips} bb={frame.pot_bb} size="lg" tone="felt" />
          </div>
        </div>

        <ul className={styles.seats} aria-label={`места за столом: ${seats.length}`}>
          {seats.map((seat, index) => {
            const placement = placementFor(index, seats.length);
            const isActing = actingLabel !== null && seat.label === actingLabel;
            return (
              <li
                key={seat.seat}
                className={styles.seatSlot}
                style={{ left: placement.left, top: placement.top }}
              >
                <Seat
                  seat={seat}
                  stack={stackForLabel(frame, seat.label)}
                  bet={betForLabel(frame, seat.label)}
                  isActing={isActing}
                />
                {isActing && frame.action !== null ? (
                  <span className={styles.actingTag}>
                    <ActionTag action={frame.action} emphasis />
                  </span>
                ) : null}
              </li>
            );
          })}
        </ul>
      </div>

      {hasHiddenOpponentCards(view) ? (
        <p className={styles.note}>карты оппонентов не показаны источником</p>
      ) : null}
    </section>
  );
}
