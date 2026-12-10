import type { ApiErrorCode } from './contract';

/**
 * Ошибка слоя данных. Одна на все режимы (живой API и фикстуры): у экрана не
 * должно быть отдельной ветки «ошибка фикстур».
 *
 * Коды `no_canonical`/`no_enriched` — не сбой сети, а честное «реплеера нет»:
 * рука сохранена, но до движка не дошла. Экран говорит это текстом, а не
 * притворяется пустым списком.
 */
export class ReplayApiError extends Error {
  readonly code: ApiErrorCode;
  readonly httpStatus: number | null;
  /** Подробность контрактной валидации — только для отладки, не для экрана. */
  readonly detail: string | null;

  constructor(
    code: ApiErrorCode,
    message: string,
    options: { httpStatus?: number | null; detail?: string | null; cause?: unknown } = {},
  ) {
    super(message, options.cause === undefined ? undefined : { cause: options.cause });
    this.name = 'ReplayApiError';
    this.code = code;
    this.httpStatus = options.httpStatus ?? null;
    this.detail = options.detail ?? null;
  }
}

export function isReplayApiError(value: unknown): value is ReplayApiError {
  return value instanceof ReplayApiError;
}

/** Ошибки «реплеера для этой руки нет» — отличаем от сбоя загрузки. */
export function isUnavailableHandError(error: ReplayApiError): boolean {
  return (
    error.code === 'no_enriched' ||
    error.code === 'no_canonical' ||
    error.code === 'not_found'
  );
}

export function asReplayApiError(value: unknown): ReplayApiError {
  if (isReplayApiError(value)) return value;
  if (value instanceof Error) {
    return new ReplayApiError('unknown', value.message, { cause: value });
  }
  return new ReplayApiError('unknown', 'неизвестная ошибка загрузки');
}
