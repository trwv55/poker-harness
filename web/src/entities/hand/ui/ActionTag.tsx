import type { ReplayAction } from '@/shared/api';

import styles from './ActionTag.module.css';

export interface ActionTagProps {
  action: ReplayAction;
}

/**
 * Тег действия из макета: серая плашка #5E5E57, радиус 3, высота 20, текст
 * 10/400 белым. Слово приходит готовым из контракта (`рейз 6`, `колл 1.4`,
 * `фолд`, `чек`): его собирает код, а не интерфейс (§4.2).
 *
 * Олл-ин выделяем ink-заливкой — второго акцента в макете нет, а момент
 * важен; в макете такого тега не было.
 */
export function ActionTag({ action }: ActionTagProps) {
  return (
    <span className={styles.tag} data-kind={action.kind} data-all-in={action.is_all_in ? 'true' : undefined}>
      <span className="visually-hidden">действие: </span>
      {action.text}
    </span>
  );
}
