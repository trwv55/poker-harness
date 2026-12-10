import type { ReactNode } from 'react';

import { cx } from '@/shared/lib';

import styles from './Banner.module.css';

type Tone = 'info' | 'warning' | 'danger';

export interface BannerProps {
  tone: Tone;
  title: string;
  children?: ReactNode;
  /** Список проверок/причин — строки от API как есть. */
  items?: readonly string[];
  className?: string | undefined;
}

/**
 * Плашка статуса над столом (§7). Текст берётся из контракта (`not_checked`,
 * `illegal_actions`, `forfeits`), ничего не переписывается и не досчитывается.
 */
export function Banner({ tone, title, children, items, className }: BannerProps) {
  return (
    <section className={cx(styles.banner, styles[tone], className)} role="status" aria-live="polite">
      <h2 className={styles.title}>{title}</h2>
      {children === undefined ? null : <div className={styles.text}>{children}</div>}
      {items === undefined || items.length === 0 ? null : (
        <ul className={styles.items}>
          {items.map((item) => (
            <li key={item} className={styles.item}>
              {item}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
