import type { z } from 'zod';

import {
  handListSchema,
  replayViewSchema,
  tournamentListSchema,
  type ApiErrorBody,
  type HandList,
  type ReplayView,
  type TournamentList,
} from './contract';
import {
  devEmptyHandList,
  devErrorFixtures,
  devHandList,
  devReplayFixtures,
  devTournamentList,
} from './dev-fixtures';

/**
 * Фикстуры: единственный источник данных в режиме `VITE_USE_FIXTURES=1`.
 *
 * Что читается:
 * - бандл `web/fixtures/*.json` — каталог генератора `scripts/replay_fixtures.py`
 *   (этот код в него не пишет);
 * - собственный пример `dev-fixtures.ts` — пока каталога нет или он пуст.
 *
 * Форма файлов распознаётся по содержимому, а не по имени: реплеер — объект с
 * `hand` и `frames`, список рук — с `items[].hand_id`, список турниров — с
 * `items[].hands_total`, кейс ошибки — с `hand_id` и `error`. Так генератор
 * фикстур не обязан угадывать соглашение об именах.
 */
export type FixtureSource = 'auto' | 'web-fixtures' | 'dev-fixtures';

/**
 * Переключение источника — одна константа (её же можно задать окружением
 * `VITE_FIXTURE_SOURCE`). `auto` берёт `web/fixtures`, если там есть хоть один
 * реплеер, иначе собственный пример; после появления фикстур генератора ничего
 * править не нужно.
 *
 * `dev-fixtures` нужен для состояний, которых генератор не выпускает: ошибки
 * API, «нет кадров», пустой турнир (см. web/README.md).
 */
const rawSource: unknown = import.meta.env['VITE_FIXTURE_SOURCE'];
export const FIXTURE_SOURCE: FixtureSource =
  rawSource === 'web-fixtures' || rawSource === 'dev-fixtures' ? rawSource : 'auto';

const DIR_FIXTURES: Record<string, unknown> = import.meta.glob('../../../fixtures/*.json', {
  eager: true,
  import: 'default',
});

export interface FixtureRegistry {
  source: 'web-fixtures' | 'dev-fixtures';
  replays: ReadonlyMap<number, ReplayView>;
  /** Список рук по `tournament_id`. */
  lists: ReadonlyMap<number, HandList>;
  tournaments: TournamentList;
  errors: ReadonlyMap<number, ApiErrorBody['error']>;
  /** Файлы, которые не удалось разобрать: не роняем весь режим, но говорим. */
  problems: readonly string[];
}

interface ListFixture {
  tournamentId: number | null;
  data: unknown;
}

function parseWith<T extends z.ZodTypeAny>(schema: T, data: unknown): z.output<T> | null {
  const parsed = schema.safeParse(data);
  if (!parsed.success) return null;
  // `safeParse` у generic-схемы отдаёт `any`; тип схемы уже проверен `zod`.
  return parsed.data as z.output<T>;
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

function tournamentIdFromFileName(fileName: string): number | null {
  const match = /(\d+)/.exec(fileName);
  if (match?.[1] === undefined) return null;
  const value = Number.parseInt(match[1], 10);
  return Number.isFinite(value) ? value : null;
}

function collectDirFixtures(): {
  replays: unknown[];
  lists: ListFixture[];
  tournaments: unknown[];
  errors: Array<{ handId: number; error: ApiErrorBody['error'] }>;
  problems: string[];
} {
  const replays: unknown[] = [];
  const lists: ListFixture[] = [];
  const tournaments: unknown[] = [];
  const errors: Array<{ handId: number; error: ApiErrorBody['error'] }> = [];
  const problems: string[] = [];

  for (const [fileName, data] of Object.entries(DIR_FIXTURES)) {
    const shortName = fileName.split('/').pop() ?? fileName;

    // Манифест генератора — метаданные кейсов, а не модель ответа API.
    if (shortName === 'manifest.json') continue;

    if (isRecord(data) && 'hand' in data && 'frames' in data) {
      replays.push(data);
      continue;
    }
    if (isRecord(data) && typeof data['hand_id'] === 'number' && isRecord(data['error'])) {
      const error = data['error'];
      if (typeof error['code'] === 'string' && typeof error['message'] === 'string') {
        errors.push({
          handId: data['hand_id'],
          error: { code: error['code'] as ApiErrorBody['error']['code'], message: error['message'] },
        });
        continue;
      }
    }
    if (isRecord(data) && Array.isArray(data['items'])) {
      const items: unknown[] = data['items'];
      const first = items[0];
      if (isRecord(first) && 'hands_total' in first) {
        tournaments.push(data);
        continue;
      }
      const tournamentId =
        isRecord(first) && typeof first['tournament_id'] === 'number'
          ? first['tournament_id']
          : tournamentIdFromFileName(shortName);
      lists.push({ tournamentId, data });
      continue;
    }
    problems.push(`${shortName}: форма не распознана`);
  }

  return { replays, lists, tournaments, errors, problems };
}

function buildDevFixtures(): {
  replays: unknown[];
  lists: ListFixture[];
  tournaments: unknown[];
  errors: Array<{ handId: number; error: ApiErrorBody['error'] }>;
  problems: string[];
} {
  return {
    replays: [...devReplayFixtures],
    lists: [
      { tournamentId: 17, data: devHandList },
      { tournamentId: 18, data: devEmptyHandList },
    ],
    tournaments: [devTournamentList],
    errors: devErrorFixtures.map(({ handId, error }) => ({ handId, error })),
    problems: [],
  };
}

function buildRegistry(source: 'web-fixtures' | 'dev-fixtures'): FixtureRegistry {
  const collected = source === 'web-fixtures' ? collectDirFixtures() : buildDevFixtures();
  const replays = new Map<number, ReplayView>();
  const lists = new Map<number, HandList>();
  const errors = new Map<number, ApiErrorBody['error']>();
  const problems = [...collected.problems];
  const owned = source === 'web-fixtures';

  for (const raw of collected.replays) {
    const view = parseWith(replayViewSchema, raw);
    if (view === null) {
      problems.push('реплеер не прошёл zod-валидацию контракта');
      continue;
    }
    replays.set(view.hand.hand_id, view);
  }

  for (const list of collected.lists) {
    const parsed = parseWith(handListSchema, list.data);
    if (parsed === null) {
      problems.push('список рук не прошёл zod-валидацию контракта');
      continue;
    }
    if (list.tournamentId === null) {
      problems.push('список рук без tournament_id: файл не привязан к турниру');
      continue;
    }
    lists.set(list.tournamentId, parsed);
  }

  let tournaments: TournamentList = { total: 0, items: [] };
  for (const raw of collected.tournaments) {
    const parsed = parseWith(tournamentListSchema, raw);
    if (parsed !== null && parsed.items.length > 0) tournaments = parsed;
  }

  for (const entry of collected.errors) {
    errors.set(entry.handId, entry.error);
  }

  // Свои фикстуры обязаны быть валидны: это контрактный пример, а не данные.
  if (!owned && problems.length > 0) {
    throw new Error(`dev-fixtures не проходят контракт: ${problems.join('; ')}`);
  }

  return { source, replays, lists, tournaments, errors, problems };
}

const cache = new Map<'web-fixtures' | 'dev-fixtures', FixtureRegistry>();

function getRegistry(kind: 'web-fixtures' | 'dev-fixtures'): FixtureRegistry {
  const cached = cache.get(kind);
  if (cached !== undefined) return cached;

  const registry = buildRegistry(kind);
  cache.set(kind, registry);

  if (kind === 'dev-fixtures' && FIXTURE_SOURCE === 'auto') {
    console.info('web/fixtures пуст: работаю на собственном примере shared/api/dev-fixtures.ts');
  }
  for (const problem of registry.problems) {
    console.error(`фикстуры (${registry.source}): ${problem}`);
  }
  return registry;
}

export function loadFixtures(source: FixtureSource = FIXTURE_SOURCE): FixtureRegistry {
  if (source !== 'auto') return getRegistry(source);
  return getRegistry(getRegistry('web-fixtures').replays.size > 0 ? 'web-fixtures' : 'dev-fixtures');
}

/** Только для тестов: сбросить мемоизацию между сценариями. */
export function resetFixturesCache(): void {
  cache.clear();
}
