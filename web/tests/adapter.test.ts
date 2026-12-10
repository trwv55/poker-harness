// @vitest-environment node
import { describe, expect, it, vi } from 'vitest';

import {
  ReplayApiError,
  createFixtureReplayApi,
  createHttpReplayApi,
  handListSchema,
  replayViewSchema,
  type ReplayView,
} from '@/shared/api';
import { devReplayFixtures } from '@/shared/api/dev-fixtures';

// Каталог web/fixtures принадлежит генератору и может появиться/обновиться в
// любой момент: тест адаптера держится за собственный пример явно.
const api = createFixtureReplayApi({ source: 'dev-fixtures' });

const devViews = devReplayFixtures.map((raw) => replayViewSchema.parse(raw));

function view(handId: number): ReplayView {
  const found = devViews.find((candidate) => candidate.hand.hand_id === handId);
  if (found === undefined) throw new Error(`нет dev-фикстуры ${handId}`);
  return found;
}

describe('адаптер на фикстурах', () => {
  it('отдаёт турниры', async () => {
    const tournaments = await api.listTournaments();
    expect(tournaments.items.map((item) => item.id)).toEqual([17, 18]);
    expect(tournaments.items[0]?.hands_total).toBe(232);
  });

  it('отдаёт руку как есть: кадры, точки, строки BB', async () => {
    const hand = await api.getHand(1041);

    expect(hand.frames).toHaveLength(17);
    expect(hand.points.map((point) => point.dp_index)).toEqual([0, 1, 2, 3]);
    // Конец префлопа: банк кадра — готовое значение движка, не пересчёт.
    expect(hand.frames[6]?.pot_chips).toBe(20100);
    expect(hand.frames[6]?.pot_bb).toBe('20.1');
    expect(hand.frames[16]?.pot_bb).toBe('70.1');
    expect(hand.totals.final_pot_bb).toBe('70.1');
    expect(hand.analysis.available).toBe(true);
  });

  it('нормализует отсутствующее служебное поле в null', async () => {
    const hand = await api.getHand(1041);
    expect(hand.status.vision).toBeNull();
  });

  it('рука без разбора отдаёт available=false, а не нули', async () => {
    const hand = await api.getHand(1042);
    expect(hand.points).toEqual([]);
    expect(hand.analysis).toMatchObject({ available: false, zone: null, total_ev_loss_bb: null });
  });

  it('различает «нет кадров» и «руки нет»', async () => {
    const noEnriched = await api.getHand(999001).catch((error: unknown) => error);
    expect(noEnriched).toBeInstanceOf(ReplayApiError);
    expect((noEnriched as ReplayApiError).code).toBe('no_enriched');

    const missing = await api.getHand(999002).catch((error: unknown) => error);
    expect((missing as ReplayApiError).code).toBe('not_found');

    const unknown = await api.getHand(7).catch((error: unknown) => error);
    expect((unknown as ReplayApiError).code).toBe('not_found');
  });

  it('отдаёт пустой турнир пустым списком, а неизвестный — ошибкой', async () => {
    await expect(api.listHands({ tournamentId: 18 })).resolves.toEqual({ total: 0, items: [] });

    const unknown = await api.listHands({ tournamentId: 99 }).catch((error: unknown) => error);
    expect((unknown as ReplayApiError).code).toBe('not_found');
  });

  it('ограничивает страницу, не теряя total', async () => {
    const page = await api.listHands({ tournamentId: 17, limit: 2 });
    expect(page.items).toHaveLength(2);
    expect(page.total).toBe(232);
  });

  it('без tournament_id берёт первый доступный турнир', async () => {
    const list = await api.listHands();
    expect(list.total).toBe(232);
    expect(list.items[0]?.hand_id).toBe(1041);
  });

  it('держит формат BB из §4.2: не больше одного знака после точки', () => {
    const unsigned: string[] = [];
    const signed: string[] = [];
    for (const hand of devViews) {
      unsigned.push(hand.totals.final_pot_bb);
      if (hand.totals.hero_delta_bb !== null) signed.push(hand.totals.hero_delta_bb);
      for (const frame of hand.frames) {
        unsigned.push(frame.pot_bb);
        for (const bet of frame.bets) unsigned.push(bet.bb);
        for (const stack of frame.stacks) unsigned.push(stack.bb);
        if (frame.action?.amount_bb != null) unsigned.push(frame.action.amount_bb);
      }
      for (const point of hand.points) {
        if (point.ev_diff_bb !== null) signed.push(point.ev_diff_bb);
      }
    }

    for (const value of unsigned) {
      // Суммы без знака: целое или один знак после точки, без хвоста `.0`.
      expect(value).toMatch(/^\d+(\.\d)?$/);
      if (value.endsWith('.0')) expect(value).toBe('0.0');
    }
    for (const value of signed) {
      // Знаковые величины печатает `signed_bb()`: явный знак, всегда один знак
      // после точки, «0.0» без знака.
      expect(value).toMatch(/^[−+]?\d+(\.\d)?$/);
    }
  });

  it('список из фикстур проходит схему §4.1', async () => {
    const list = await api.listHands({ tournamentId: 17 });
    expect(() => handListSchema.parse(list)).not.toThrow();
    expect(list.items[0]?.hidden_opponent_cards).toBe(false);
  });
});

describe('HTTP-адаптер', () => {
  function jsonResponse(body: unknown, status = 200): Response {
    return new Response(JSON.stringify(body), {
      status,
      headers: { 'Content-Type': 'application/json' },
    });
  }

  it('валидирует живой ответ и ходит по относительному пути', async () => {
    const fetchImpl = vi.fn(() => Promise.resolve(jsonResponse(view(1041))));
    const http = createHttpReplayApi({ fetchImpl, baseUrl: '/api' });

    const hand = await http.getHand(1041);
    expect(hand.hand.hand_no).toBe('RC-123456789');
    expect(fetchImpl).toHaveBeenCalledWith(
      '/api/hands/1041',
      expect.objectContaining({ method: 'GET', cache: 'no-store' }),
    );
  });

  it('собирает query для списка', async () => {
    const fetchImpl = vi.fn((_url: RequestInfo | URL) =>
      Promise.resolve(jsonResponse({ total: 0, items: [] })),
    );
    const http = createHttpReplayApi({ fetchImpl, baseUrl: '/api' });
    await http.listHands({ tournamentId: 17 });

    expect(fetchImpl.mock.calls[0]?.[0]).toBe(
      '/api/hands?tournament_id=17&limit=50&offset=0',
    );
  });

  it('переводит тело ошибки API в код', async () => {
    const fetchImpl = vi.fn(() =>
      Promise.resolve(
        jsonResponse({ error: { code: 'not_dev', message: 'доступ только для роли dev' } }, 403),
      ),
    );
    const http = createHttpReplayApi({ fetchImpl, baseUrl: '/api' });

    const error = await http.getHand(1).catch((caught: unknown) => caught);
    expect(error).toBeInstanceOf(ReplayApiError);
    expect((error as ReplayApiError).code).toBe('not_dev');
    expect((error as ReplayApiError).message).toBe('доступ только для роли dev');
  });

  it('не пропускает ответ, не соответствующий контракту', async () => {
    const fetchImpl = vi.fn(() => Promise.resolve(jsonResponse({ hand: { hand_id: 'нет' } })));
    const http = createHttpReplayApi({ fetchImpl, baseUrl: '/api' });

    const error = await http.getHand(1).catch((caught: unknown) => caught);
    expect((error as ReplayApiError).code).toBe('contract');
    expect((error as ReplayApiError).detail).not.toBeNull();
  });

  it('сбой сети — отдельный код, а не «контракт»', async () => {
    const fetchImpl = vi.fn(() => Promise.reject(new Error('ECONNREFUSED')));
    const http = createHttpReplayApi({ fetchImpl, baseUrl: '/api' });

    const error = await http.getHand(1).catch((caught: unknown) => caught);
    expect((error as ReplayApiError).code).toBe('network');
  });
});
