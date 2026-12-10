/**
 * Публичный API слоя данных.
 *
 * Наружу — только то, что нужно потребителям: адаптер, режим и типы контракта.
 * Схемы (`zod`) тоже экспортируются: тест контракта валидирует фикстуры тем же
 * кодом, которым валидируется живой ответ.
 */
export {
  apiErrorBodySchema,
  apiErrorCodeSchema,
  actionKindSchema,
  completenessSchema,
  handListItemSchema,
  handListSchema,
  provenanceSchema,
  replayViewSchema,
  spotSchema,
  streetSchema,
  tournamentItemSchema,
  tournamentListSchema,
  validationStatusSchema,
  zoneSchema,
} from './contract';

export type {
  ActionKind,
  ApiErrorBody,
  ApiErrorCode,
  Completeness,
  HandList,
  HandListItem,
  Provenance,
  ReplayAction,
  ReplayAnalysis,
  ReplayFrame,
  ReplayHand,
  ReplayPoint,
  ReplaySeat,
  ReplayStatus,
  ReplayTotals,
  ReplayView,
  SpotKind,
  Street,
  TournamentItem,
  TournamentList,
  ValidationStatus,
  Zone,
} from './contract';

export {
  createFixtureReplayApi,
  createHttpReplayApi,
  createReplayApi,
  type FixtureAdapterOptions,
  type HandQuery,
  type ReplayApi,
} from './adapter';
export {
  API_BASE_URL,
  DATA_MODE,
  getJson,
  type ApiMode,
  type HttpClientOptions,
} from './http';
export { FIXTURE_SOURCE, loadFixtures, type FixtureRegistry, type FixtureSource } from './fixtures';
export {
  ReplayApiError,
  asReplayApiError,
  isReplayApiError,
  isUnavailableHandError,
} from './errors';

import { createReplayApi } from './adapter';
import { DATA_MODE } from './http';

/** Единственный экземпляр адаптера для приложения. */
export const replayApi = createReplayApi(DATA_MODE);
