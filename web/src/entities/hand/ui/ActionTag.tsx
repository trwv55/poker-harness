import type { ReplayAction } from '@/shared/api';
import { cx } from '@/shared/lib';

import styles from './ActionTag.module.css';

export interface ActionTagProps {
  action: ReplayAction;
  /** Крупнее — для тега текущего действия у места. */
  emphasis?: boolean;
}

/**
 * Тег действия. Текст приходит готовым словом из контракта
 * (`рейз 2.3`, `колл 1.4`, `чек`, `фолд`): слово зависит от вида действия и
 * улицы, поэтому его собирает код, а не интерфейс (§4.2).
 */
export function ActionTag({ action, emphasis = false }: ActionTagProps) {
  return (
    <span
      className={cx(styles.tag, emphasis && styles.emphasis)}
      data-kind={action.kind}
      data-all-in={action.is_all_in ? 'true' : undefined}
    >
      <span className="visually-hidden">действие: </span>
      {action.text}
    </span>
  );
}
