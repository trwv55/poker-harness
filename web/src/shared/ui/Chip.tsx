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
  /** Размер роли: 11/700 — подписи фишек, 12/400 — стеки, 13/700 — банк. */
  size?: 'sm' | 'md' | 'lg';
  tone?: 'surface' | 'muted' | 'felt' | 'inverse';
  /** Крупнее по весу — для сумм в панели решения. */
  emphasis?: boolean;
  className?: string | undefined;
}

/**
 * Денежная величина. Компонент НЕ считает: показывает `bb` как есть и
 * приписывает подпись «BB» отдельным элементом вёрстки (спека §4.2). Фишки идут
 * только в доступный текст, чтобы скринридер слышал точное число.
 *
 * Размеры и цвета — из макета: подписи фишек 11/700 белым, стеки 12/400 серым,
 * банк 13/700 белым; цифры табличные.
 */
export function Chip({
  chips,
  bb,
  size = 'md',
  tone = 'surface',
  emphasis = false,
  className,
}: ChipProps) {
  const spoken = chips === undefined ? `${bb} BB` : `${bb} BB, ${chips} фишек`;

  return (
    <span
      className={cx(
        styles.chip,
        styles[size],
        styles[tone],
        emphasis && styles.emphasis,
        className,
      )}
    >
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
