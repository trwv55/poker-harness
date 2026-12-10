import { useCallback, useEffect, useRef, useState } from 'react';

import { asReplayApiError, type ReplayApiError } from '@/shared/api';

export type AsyncState<T> =
  | { status: 'loading' }
  | { status: 'success'; data: T }
  | { status: 'error'; error: ReplayApiError };

export interface AsyncResource<T> {
  state: AsyncState<T>;
  reload: () => void;
}

/**
 * Загрузка с повтором. `key` — идентичность запроса: меняется — начинаем заново.
 * Устаревший ответ после смены ключа игнорируется, иначе быстрый переход между
 * руками показывал бы чужой кадр.
 */
export function useAsyncResource<T>(load: () => Promise<T>, key: string): AsyncResource<T> {
  const [state, setState] = useState<AsyncState<T>>({ status: 'loading' });
  const [attempt, setAttempt] = useState(0);
  const loadRef = useRef(load);

  useEffect(() => {
    loadRef.current = load;
  });

  useEffect(() => {
    let cancelled = false;
    setState({ status: 'loading' });
    loadRef
      .current()
      .then((data) => {
        if (!cancelled) setState({ status: 'success', data });
      })
      .catch((error: unknown) => {
        if (!cancelled) setState({ status: 'error', error: asReplayApiError(error) });
      });
    return () => {
      cancelled = true;
    };
  }, [key, attempt]);

  const reload = useCallback(() => {
    setAttempt((value) => value + 1);
  }, []);

  return { state, reload };
}
