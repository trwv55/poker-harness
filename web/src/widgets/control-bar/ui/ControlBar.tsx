import type { ReactNode } from 'react';

import type { PlaybackSpeed } from '@/features/step-through';
import { cx } from '@/shared/lib';
import { Progress } from '@/shared/ui';

import styles from './ControlBar.module.css';

export interface ControlBarProps {
  playing: boolean;
  speed: PlaybackSpeed;
  /** Число кадров руки: на руке из одного кадра play нечего играть. */
  frameCount: number;
  /** Номер руки в турнире и всего рук; `null` — значения нет, и мы это говорим. */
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
  /** Слева от транспорта: переходы между руками. */
  leading?: ReactNode;
}

/**
 * Нижняя панель из макета: ряд квадратных контролов 40×40 с иконками (радиус 4,
 * белые с обводкой, play — ink-заливка), под ним прогресс-бар турнира 320×3 и
 * счётчик «4 / 232». Скорость 1×/2× в макете отсутствует — оформлена теми же
 * квадратными кнопками справа, чтобы не заводить третий вид контрола.
 *
 * Иконки нарисованы по геометрии макета (треугольники 7–8 px и полоски 2 px),
 * а не взяты из набора: стоковых иконок в проекте нет.
 */
export function ControlBar({
  playing,
  speed,
  frameCount,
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
  leading,
}: ControlBarProps) {
  const counter =
    handNumber === null
      ? 'номер руки неизвестен'
      : handTotal === null
        ? `${handNumber}`
        : `${handNumber} / ${handTotal}`;

  return (
    <section className={styles.bar} aria-label="управление реплеером">
      <div className={styles.row}>
        <div className={styles.leading}>{leading}</div>

        <div className={styles.transport}>
          <button
            type="button"
            className={styles.button}
            aria-label="в начало"
            onClick={onFirst}
            disabled={disabled || !canStepBack}
          >
            <SkipStartIcon />
          </button>
          <button
            type="button"
            className={styles.button}
            aria-label="шаг назад"
            onClick={onPrev}
            disabled={disabled || !canStepBack}
          >
            <StepBackIcon />
          </button>
          <button
            type="button"
            className={cx(styles.button, styles.primary)}
            aria-label={playing ? 'пауза' : 'play'}
            aria-pressed={playing}
            onClick={onToggle}
            disabled={disabled || frameCount <= 1}
          >
            {playing ? <PauseIcon /> : <PlayIcon />}
          </button>
          <button
            type="button"
            className={styles.button}
            aria-label="шаг вперёд"
            onClick={onNext}
            disabled={disabled || !canStepForward}
          >
            <StepForwardIcon />
          </button>
          <button
            type="button"
            className={styles.button}
            aria-label="в конец"
            onClick={onLast}
            disabled={disabled || !canStepForward}
          >
            <SkipEndIcon />
          </button>
        </div>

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

      <div className={styles.progressRow}>
        {handNumber === null || handTotal === null ? null : (
          <Progress
            value={handNumber}
            max={handTotal}
            label={`рука ${handNumber} из ${handTotal}`}
          />
        )}
        <p className={styles.counter} aria-live="polite">
          {counter}
        </p>
      </div>
    </section>
  );
}

/* Иконки макета: треугольники 7–8 px и полоски 2 px в квадрате 16×16. */

function SkipStartIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true" focusable="false">
      <rect x="3" y="4" width="2" height="8" fill="currentColor" />
      <path d="M13 4v8L6 8z" fill="currentColor" />
    </svg>
  );
}

function StepBackIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true" focusable="false">
      <path d="M12 4v8L4 8z" fill="currentColor" />
    </svg>
  );
}

function PlayIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true" focusable="false">
      <path d="M5 4l7 4-7 4z" fill="currentColor" />
    </svg>
  );
}

function PauseIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true" focusable="false">
      <rect x="5" y="4" width="2" height="8" fill="currentColor" />
      <rect x="9" y="4" width="2" height="8" fill="currentColor" />
    </svg>
  );
}

function StepForwardIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true" focusable="false">
      <path d="M4 4v8l8-4z" fill="currentColor" />
    </svg>
  );
}

function SkipEndIcon() {
  return (
    <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true" focusable="false">
      <path d="M3 4v8l7-4z" fill="currentColor" />
      <rect x="11" y="4" width="2" height="8" fill="currentColor" />
    </svg>
  );
}
