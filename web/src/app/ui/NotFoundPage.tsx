import { Link } from 'react-router-dom';

import { StatusMessage } from '@/shared/ui';

import styles from './NotFoundPage.module.css';

/** Роут вне экранов: адрес не наш — говорим это, а не показываем пустой стол. */
export function NotFoundPage() {
  return (
    <main className={styles.page} id="main">
      <h1 className={styles.title}>страница не найдена</h1>
      <StatusMessage
        title="такого адреса нет"
        text="Реплеер живёт на /hands/{id}, список рук — на /hands."
        action={<Link to="/hands">к списку рук</Link>}
      />
    </main>
  );
}
