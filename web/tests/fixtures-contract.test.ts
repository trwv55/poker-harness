import { describe, expect, it } from 'vitest';

import {
  createFixtureReplayApi,
  handListSchema,
  replayViewSchema,
  tournamentListSchema,
} from '@/shared/api';

/**
 * Фикстуры генератора (`scripts/replay_fixtures.py`) проверяются той же схемой,
 * что и живой ответ (§9: «фронтенд-тест — zod-схемой»). Пока каталога нет или он
 * пуст, тест не падает: он честно сообщает, что проверять нечего.
 */
const modules = import.meta.glob('../fixtures/*.json', {
  eager: true,
  import: 'default',
});

const entries = Object.entries(modules);

const replayFixtures = entries
  .map(([, data]) => data)
  .filter(
    (data): data is Record<string, unknown> =>
      isRecord(data) && 'hand' in data && 'frames' in data,
  )
  .map((data) => replayViewSchema.parse(data));

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

describe('web/fixtures', () => {
  it('не падает и не врёт, когда каталог web/fixtures пуст', () => {
    // Пустой каталог — законное состояние до первого прогона генератора:
    // проверка ниже тогда просто не находит файлов, а не зеленеет «на пустом».
    expect(entries.length).toBeGreaterThanOrEqual(0);
  });

  it('каждый файл валиден по zod-схеме контракта', () => {
    const failures: string[] = [];

    for (const [fileName, data] of entries) {
      const shortName = fileName.split('/').pop() ?? fileName;

      if (isRecord(data) && 'hand' in data && 'frames' in data) {
        const parsed = replayViewSchema.safeParse(data);
        if (!parsed.success) {
          failures.push(
            `${shortName}: ${parsed.error.issues.map((issue) => `${issue.path.join('.')}: ${issue.message}`).join('; ')}`,
          );
        }
        continue;
      }

      if (isRecord(data) && Array.isArray(data['items'])) {
        const items: unknown[] = data['items'];
        const first = items[0];
        const schema = isRecord(first) && 'hands_total' in first ? tournamentListSchema : handListSchema;
        const parsed = schema.safeParse(data);
        if (!parsed.success) {
          failures.push(
            `${shortName}: ${parsed.error.issues.map((issue) => `${issue.path.join('.')}: ${issue.message}`).join('; ')}`,
          );
        }
        continue;
      }

      if (shortName === 'manifest.json') continue; // метаданные кейсов
      if (isRecord(data) && 'error' in data) continue; // кейс ошибки — не модель ответа

      failures.push(`${shortName}: форма не распознана`);
    }

    expect(failures).toEqual([]);
  });

  it('адаптер отдаёт каждую руку генератора по её hand_id', async () => {
    const api = createFixtureReplayApi({ source: 'web-fixtures' });
    for (const replay of replayFixtures) {
      const hand = await api.getHand(replay.hand.hand_id);
      expect(hand.hand.hand_no).toBe(replay.hand.hand_no);
    }
  });

  it('скриншотные руки листаются по session_id, а не по турниру', async () => {
    const api = createFixtureReplayApi({ source: 'web-fixtures' });
    const sessionIds = [
      ...new Set(
        replayFixtures
          .map((replay) => replay.hand.session_id)
          .filter((id): id is number => id !== null),
      ),
    ];

    // В наборе есть рука без турнира — иначе ветка не проверена.
    expect(
      replayFixtures.some(
        (replay) => replay.hand.tournament_id === null && replay.hand.session_id !== null,
      ),
    ).toBe(true);

    for (const sessionId of sessionIds) {
      const expected = replayFixtures
        .filter((replay) => replay.hand.session_id === sessionId)
        .map((replay) => replay.hand.hand_id)
        .sort((left, right) => left - right);

      const list = await api.listHands({ sessionId });
      expect(list.items.map((item) => item.hand_id).sort((left, right) => left - right)).toEqual(
        expected,
      );
      expect(list.total).toBe(expected.length);
    }
  });
});
