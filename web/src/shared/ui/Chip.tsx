import { cx } from '@/shared/lib';

import styles from './Chip.module.css';

export interface ChipProps {
  /**
   * Фишки числом — для `aria` и сортировки (§4.2). Необязательны: у цены ошибки
   * `ev_diff_bb` в контракте нет парного `*_chips`, и придумывать его нельзя.
   */
  chips?: number;
  /** Готовая строка в BB, форматирована кодом; знак в ней уже стоит. */
  bb: string;
  size?: 'sm' | 'md' | 'lg';
  tone?: 'surface' | 'felt';
  className?: string | undefined;
}

/**
 * Денежная величина. Компонент НЕ считает: показывает `bb` как есть и
 * приписывает подпись «BB» отдельным элементом вёрстки. Фишки идут только в
 * доступный текст, чтобы скринридер слышал точное число.
 */
export function Chip({ chips, bb, size = 'md', tone = 'surface', className }: ChipProps) {
  const spoken = chips === undefined ? `${bb} BB` : `${bb} BB, ${chips} фишек`;

  return (
    <span className={cx(styles.chip, styles[size], styles[tone], className)}>
      <span className="visually-hidden">{spoken}</span>
      <span aria-hidden="true" className={styles.value}>
        {bb}
      </span>
      <span aria-hidden="true" className={styles.unit}>
        BB
      </span>
    </span>
  );
}
