import type { z } from 'zod';

import { apiErrorBodySchema } from './contract';
import { ReplayApiError } from './errors';

export type ApiMode = 'fixtures' | 'api';

/**
 * Режим данных — одна точка переключения (§8). Без флага работаем с живым API,
 * `VITE_USE_FIXTURES=1` читает фикстуры из бандла; прокси Vite в этом режиме не
 * участвует.
 */
export const DATA_MODE: ApiMode = import.meta.env.VITE_USE_FIXTURES === '1' ? 'fixtures' : 'api';

/** База API: в dev по умолчанию относительный `/api` (Vite-прокси, §5). */
const rawBaseUrl: unknown = import.meta.env['VITE_API_BASE_URL'];
export const API_BASE_URL: string =
  typeof rawBaseUrl === 'string' && rawBaseUrl.length > 0
    ? rawBaseUrl.replace(/\/$/, '')
    : '/api';

const HTTP_ERROR_CODES: Record<number, string> = {
  400: 'bad_request',
  403: 'not_dev',
  404: 'not_found',
  422: 'bad_request',
};

function httpCodeFor(status: number): string {
  return HTTP_ERROR_CODES[status] ?? 'unknown';
}

export interface HttpClientOptions {
  baseUrl?: string;
  fetchImpl?: typeof fetch;
}

/**
 * GET с валидацией `zod` на границе. Ровно здесь форма ответа перестаёт быть
 * предположением: несоответствие контракту — ошибка `contract`, а не «экран с
 * пустыми полями». `Cache-Control: no-store` — требование §5.
 */
export async function getJson<T extends z.ZodTypeAny>(
  path: string,
  schema: T,
  query: Record<string, string | number | null | undefined> = {},
  options: HttpClientOptions = {},
): Promise<z.infer<T>> {
  const baseUrl = options.baseUrl ?? API_BASE_URL;
  const fetchImpl = options.fetchImpl ?? globalThis.fetch.bind(globalThis);

  const search = new URLSearchParams();
  for (const [key, value] of Object.entries(query)) {
    if (value === null || value === undefined) continue;
    search.set(key, String(value));
  }
  const queryString = search.toString();
  const url = `${baseUrl}${path}${queryString === '' ? '' : `?${queryString}`}`;

  let response: Response;
  try {
    response = await fetchImpl(url, {
      method: 'GET',
      headers: { Accept: 'application/json' },
      cache: 'no-store',
    });
  } catch (cause) {
    throw new ReplayApiError('network', 'не удалось связаться с API', { cause });
  }

  if (!response.ok) {
    const parsedBody = await parseErrorBody(response);
    const code = parsedBody?.error.code ?? httpCodeFor(response.status);
    const message = parsedBody?.error.message ?? `API ответил ${response.status}`;
    throw new ReplayApiError(code as z.infer<typeof apiErrorBodySchema>['error']['code'], message, {
      httpStatus: response.status,
    });
  }

  let payload: unknown;
  try {
    payload = await response.json();
  } catch (cause) {
    throw new ReplayApiError('contract', 'API вернул не JSON', {
      httpStatus: response.status,
      cause,
    });
  }

  const parsed = schema.safeParse(payload);
  if (!parsed.success) {
    const detail = parsed.error.issues
      .slice(0, 5)
      .map((issue) => `${issue.path.join('.') || '<root>'}: ${issue.message}`)
      .join('; ');
    throw new ReplayApiError('contract', 'ответ API не соответствует контракту', {
      httpStatus: response.status,
      detail,
    });
  }
  return parsed.data as z.infer<T>;
}

async function parseErrorBody(response: Response) {
  try {
    const payload: unknown = await response.json();
    const parsed = apiErrorBodySchema.safeParse(payload);
    return parsed.success ? parsed.data : null;
  } catch {
    return null;
  }
}
