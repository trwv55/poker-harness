import type { PlaybackSpeed } from '@/features/step-through';
import { Button, Progress } from '@/shared/ui';

import styles from './ControlBar.module.css';

export interface ControlBarProps {
  frameCount: number;
  step: number;
  playing: boolean;
  speed: PlaybackSpeed;
  street: string;
  /** Номер руки в турнире и всего рук; `null` — списка нет, счётчик молчит. */
  handNumber: number | null;
  handTotal: number | null;
  /** Обзор недоступен (загрузка/ошибка): контролы заблокированы (§7). */
  disabled?: boolean;
  canStepBack: boolean;
  canStepForward: boolean;
  onFirst: () => void;
  onPrev: () => void;
  onToggle: () => void;
  onNext: () => void;
  onLast: () => void;
  onSpeed: (speed: PlaybackSpeed) => void;
}

/**
 * Нижняя панель контролов (§7): в начало / шаг назад / play / шаг вперёд,
 * прогресс-бар турнира и два счётчика. `play` — единственный primary-акцент.
 *
 * Второй счётчик важен: прогресс-бар относится к рукам турнира, а «действие k из
 * N» — к кадрам внутри руки (§7.2).
 */
export function ControlBar({
  frameCount,
  step,
  playing,
  speed,
  street,
  handNumber,
  handTotal,
  disabled = false,
  canStepBack,
  canStepForward,
  onFirst,
  onPrev,
  onToggle,
  onNext,
  onLast,
  onSpeed,
}: ControlBarProps) {
  const actionNumber = frameCount === 0 ? 0 : step + 1;

  return (
    <section className={styles.bar} aria-label="управление реплеером">
      <div className={styles.counters}>
        {handNumber === null ? (
          <span className={styles.handCounterMuted}>номер руки неизвестен</span>
        ) : handTotal === null ? (
          // Список турнира ещё не пришёл: номер руки уже известен, «из M» — нет.
          <p className={styles.handCounter} aria-live="polite">
            рука <span className={styles.numeric}>{handNumber}</span>
          </p>
        ) : (
          <div className={styles.handBlock}>
            <p className={styles.handCounter} aria-live="polite">
              рука <span className={styles.numeric}>{handNumber}</span> из{' '}
              <span className={styles.numeric}>{handTotal}</span>
            </p>
            <Progress
              value={handNumber}
              max={handTotal}
              label={`рука ${handNumber} из ${handTotal}`}
            />
          </div>
        )}

        <p className={styles.stepCounter} aria-live="polite">
          <span className={styles.streetName}>{street}</span>
          <span className={styles.dot} aria-hidden="true">
            ·
          </span>
          <span>
            действие <span className={styles.numeric}>{actionNumber}</span> из{' '}
            <span className={styles.numeric}>{frameCount}</span>
          </span>
        </p>
      </div>

      <div className={styles.transport}>
        <Button variant="ghost" onClick={onFirst} disabled={disabled || !canStepBack}>
          в начало
        </Button>
        <Button variant="secondary" onClick={onPrev} disabled={disabled || !canStepBack}>
          шаг назад
        </Button>
        <Button
          variant="primary"
          size="lg"
          onClick={onToggle}
          disabled={disabled || frameCount <= 1}
          aria-pressed={playing}
        >
          {playing ? 'пауза' : 'play'}
        </Button>
        <Button variant="secondary" onClick={onNext} disabled={disabled || !canStepForward}>
          шаг вперёд
        </Button>
        <Button variant="ghost" onClick={onLast} disabled={disabled || !canStepForward}>
          в конец
        </Button>

        <div className={styles.speed} role="group" aria-label="скорость воспроизведения">
          {([1, 2] as const).map((value) => (
            <button
              key={value}
              type="button"
              className={styles.speedButton}
              aria-pressed={speed === value}
              onClick={() => {
                onSpeed(value);
              }}
              disabled={disabled}
            >
              {value}×
            </button>
          ))}
        </div>
      </div>
    </section>
  );
}
