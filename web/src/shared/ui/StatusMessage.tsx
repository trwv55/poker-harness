import type { ReactNode } from 'react';

import { cx } from '@/shared/lib';

import styles from './StatusMessage.module.css';

export interface StatusMessageProps {
  title: string;
  text?: string;
  /** Действия: «повторить», ссылка к списку рук. */
  action?: ReactNode;
  tone?: 'neutral' | 'danger';
}

/** Крупное сообщение состояния: ошибка, пусто, нет кадров. */
export function StatusMessage({ title, text, action, tone = 'neutral' }: StatusMessageProps) {
  return (
    <section className={cx(styles.message, tone === 'danger' && styles.danger)} role="status">
      <h2 className={styles.title}>{title}</h2>
      {text === undefined ? null : <p className={styles.text}>{text}</p>}
      {action === undefined ? null : <div className={styles.action}>{action}</div>}
    </section>
  );
}
