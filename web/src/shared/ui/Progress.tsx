import { cx } from '@/shared/lib';

import styles from './Progress.module.css';

export interface ProgressProps {
  /** Текущее значение; приходит готовым числом, ничего не вычисляется. */
  value: number;
  max: number;
  label: string;
  className?: string | undefined;
}

/**
 * Полоса прогресса. Макет даёт одну полосу для «руки N из M»; шаг внутри руки
 * показывается отдельным счётчиком (§7.2), а не второй полосой того же вида.
 */
export function Progress({ value, max, label, className }: ProgressProps) {
  const safeMax = max > 0 ? max : 0;
  const clamped = Math.min(Math.max(value, 0), safeMax);
  const percent = safeMax === 0 ? 0 : (clamped / safeMax) * 100;

  return (
    <div
      className={cx(styles.track, className)}
      role="progressbar"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={safeMax}
      aria-valuenow={clamped}
      aria-valuetext={`${clamped} из ${safeMax}`}
    >
      <div className={styles.fill} style={{ width: `${percent}%` }} />
    </div>
  );
}
