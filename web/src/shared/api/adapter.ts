import type { HandList, HandListItem, ReplayView, TournamentList } from './contract';
import { handListSchema, replayViewSchema, tournamentListSchema } from './contract';
import { ReplayApiError } from './errors';
import { loadFixtures, type FixtureSource } from './fixtures';
import { DATA_MODE, getJson, type ApiMode, type HttpClientOptions } from './http';

/**
 * Один адаптер данных (§8): типы ответа, валидация и ошибки. Живой API и
 * фикстуры подменяются здесь, экран о разнице не знает.
 */
export interface HandQuery {
  tournamentId?: number | null;
  sessionId?: number | null;
  limit?: number;
  offset?: number;
}

export interface ReplayApi {
  listTournaments(): Promise<TournamentList>;
  listHands(query?: HandQuery): Promise<HandList>;
  getHand(handId: number): Promise<ReplayView>;
}

const DEFAULT_LIMIT = 50;

function slice<T>(items: readonly T[], query: HandQuery): T[] {
  const offset = query.offset ?? 0;
  const limit = query.limit ?? DEFAULT_LIMIT;
  return items.slice(offset, offset + limit);
}

/**
 * Фикстуры. Турнир без рук отдаёт `{ total: 0, items: [] }` — это состояние
 * «пусто», а не ошибка; неизвестный турнир — `not_found`, потому что путать эти
 * два случая экран права не имеет.
 */
export interface FixtureAdapterOptions {
  /** Каталог или собственный пример. По умолчанию — `FIXTURE_SOURCE`. */
  source?: FixtureSource;
}

export function createFixtureReplayApi(options: FixtureAdapterOptions = {}): ReplayApi {
  const source = options.source ?? 'auto';
  return {
    listTournaments: () => {
      const { tournaments, lists } = loadFixtures(source);
      if (tournaments.items.length > 0) return Promise.resolve(tournaments);
      const derived: TournamentList = {
        total: lists.size,
        items: [...lists.entries()].map(([id, list]) => ({
          id,
          source_file: null,
          hands_total: list.total,
          session_id: null,
        })),
      };
      return Promise.resolve(derived);
    },

    listHands: (query = {}) => {
      const { lists, tournaments } = loadFixtures(source);

      /**
       * Скриншотная рука не привязана к турниру: контекст списка несёт сессия
       * (§5 — `GET /api/hands?session_id=`). В фикстурах сессионные руки лежат в
       * общем `hand_list.json`, поэтому собираем их оттуда и дедуплицируем по
       * `hand_id`.
       */
      if (query.tournamentId == null && query.sessionId != null) {
        const sessionItems = new Map<number, HandListItem>();
        for (const list of lists.values()) {
          for (const item of list.items) {
            if (item.session_id === query.sessionId) sessionItems.set(item.hand_id, item);
          }
        }
        const items = [...sessionItems.values()];
        return Promise.resolve({ total: items.length, items: slice(items, query) });
      }

      const knownIds = new Set<number>(lists.keys());
      for (const item of tournaments.items) knownIds.add(item.id);

      const tournamentId =
        query.tournamentId ?? tournaments.items[0]?.id ?? lists.keys().next().value ?? null;

      if (tournamentId === null || (query.tournamentId != null && !knownIds.has(tournamentId))) {
        return Promise.reject(
          new ReplayApiError('not_found', 'турнир не найден', { httpStatus: 404 }),
        );
      }

      const list = lists.get(tournamentId) ?? { total: 0, items: [] };
      return Promise.resolve({ total: list.total, items: slice(list.items, query) });
    },

    getHand: (handId) => {
      const { replays, errors } = loadFixtures(source);
      const error = errors.get(handId);
      if (error !== undefined) {
        return Promise.reject(new ReplayApiError(error.code, error.message, { httpStatus: 404 }));
      }
      const view = replays.get(handId);
      if (view === undefined) {
        return Promise.reject(
          new ReplayApiError('not_found', 'рука не найдена', { httpStatus: 404 }),
        );
      }
      return Promise.resolve(view);
    },
  };
}

/** Живой API (§5). Относительные пути — чтобы работал Vite-прокси в dev. */
export function createHttpReplayApi(options: HttpClientOptions = {}): ReplayApi {
  return {
    listTournaments: () => getJson('/tournaments', tournamentListSchema, {}, options),
    listHands: (query = {}) =>
      getJson(
        '/hands',
        handListSchema,
        {
          tournament_id: query.tournamentId ?? null,
          session_id: query.sessionId ?? null,
          limit: query.limit ?? DEFAULT_LIMIT,
          offset: query.offset ?? 0,
        },
        options,
      ),
    getHand: (handId) => getJson(`/hands/${handId}`, replayViewSchema, {}, options),
  };
}

export function createReplayApi(
  mode: ApiMode = DATA_MODE,
  options: FixtureAdapterOptions = {},
): ReplayApi {
  return mode === 'fixtures' ? createFixtureReplayApi(options) : createHttpReplayApi();
}
