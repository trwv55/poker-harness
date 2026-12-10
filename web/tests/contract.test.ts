import { describe, expect, it } from 'vitest';

import {
  apiErrorBodySchema,
  handListSchema,
  replayViewSchema,
  tournamentListSchema,
  type ReplayView,
} from '@/shared/api';

/**
 * Контракт §4 спеки: ровно тот ответ, что в примере, обязан проходить схему, а
 * испорченный — падать на границе, а не «показываться пустыми полями».
 */
const docReplay = {
  hand: {
    hand_id: 1041,
    hand_no: 'RC-123456789',
    hand_index: 3,
    provenance: 'hand_history',
    tournament_id: 17,
    level: 12,
    sb: 500,
    bb: 1000,
    ante: 100,
    ante_type: 'per_player',
    timestamp: '2026-12-01T19:42:11+00:00',
    hero_label: 'Hero',
  },
  status: {
    validation: 'pass',
    not_checked: [],
    illegal_actions: [],
    forfeits: [],
    completeness: 'hand',
    vision: null,
  },
  seats: [
    {
      seat: 3,
      label: 'Hero',
      position: 'UTG+1',
      identity: 'hero',
      is_hero: true,
      stack_start_bb: '97.4',
      stack_start_chips: 97400,
      cards: ['As', 'Tc'],
      cards_hidden: false,
      result_bb: '−12.3',
    },
  ],
  frames: [
    {
      step: 0,
      street: 'preflop',
      board: [],
      action: null,
      pot_chips: 2100,
      pot_bb: '2.1',
      bets: [
        { label: 'SB', chips: 500, bb: '0.5' },
        { label: 'BB', chips: 1000, bb: '1' },
      ],
      stacks: [{ label: 'Hero', chips: 97400, bb: '97.4' }],
      to_act: 'UTG',
      hero_dp_index: null,
    },
    {
      step: 2,
      street: 'preflop',
      board: [],
      action: {
        label: 'Hero',
        position: 'UTG+1',
        kind: 'raise',
        amount_bb: '6',
        amount_chips: 6000,
        is_all_in: false,
        is_hero: true,
        text: 'рейз 6',
      },
      pot_chips: 10400,
      pot_bb: '10.4',
      bets: [
        { label: 'SB', chips: 500, bb: '0.5' },
        { label: 'BB', chips: 1000, bb: '1' },
        { label: 'UTG', chips: 2300, bb: '2.3' },
        { label: 'Hero', chips: 6000, bb: '6' },
      ],
      stacks: [{ label: 'Hero', chips: 91300, bb: '91.3' }],
      to_act: 'HJ',
      hero_dp_index: 0,
    },
  ],
  points: [
    {
      dp_index: 0,
      street: 'preflop',
      spot: 'open_chart',
      zone: 'strict',
      action_taken: 'raise',
      best_action: 'raise',
      ev_diff_bb: '0.0',
      interval: null,
      assumption: null,
      tools: ['open_chart'],
      mismatch: false,
      conditions: {
        position: 'UTG+1',
        to_call_bb: '2.3',
        pot_before_bb: '4.4',
        eff_stack_bb: '88',
        spr: null,
      },
    },
  ],
  totals: {
    final_pot_bb: '48.6',
    hero_delta_bb: '−12.3',
    side_pots: [],
    stacks_end_bb: { Hero: '85.1' },
  },
  analysis: {
    available: true,
    zone: 'strict',
    total_ev_loss_bb: '0.0',
  },
};

describe('§4.2 реплеер', () => {
  it('принимает ответ из примера спеки и не меняет готовые строки', () => {
    const parsed: ReplayView = replayViewSchema.parse(docReplay);

    // Строки BB — данные, а не вход для арифметики: знак U+2212 сохраняется.
    expect(parsed.totals.hero_delta_bb).toBe('−12.3');
    expect(parsed.frames[1]?.pot_bb).toBe('10.4');
    expect(parsed.frames[1]?.action?.amount_bb).toBe('6');
    expect(parsed.seats[0]?.stack_start_bb).toBe('97.4');
    expect(parsed.points[0]?.ev_diff_bb).toBe('0.0');
    expect(parsed.hand.hand_index).toBe(3);
  });

  it('нормализует отсутствующее поле в null, а не в ноль', () => {
    const withoutOptional = structuredClone(docReplay) as Record<string, unknown>;
    const hand = withoutOptional['hand'] as Record<string, unknown>;
    delete hand['tournament_id'];
    delete hand['ante_type'];

    const parsed = replayViewSchema.parse(withoutOptional);
    expect(parsed.hand.tournament_id).toBeNull();
    expect(parsed.hand.ante_type).toBeNull();
  });

  it('падает, когда деньги пришли числом вместо готовой строки', () => {
    const broken = structuredClone(docReplay) as {
      frames: Array<Record<string, unknown>>;
    };
    broken.frames[0] = { ...broken.frames[0], pot_bb: 2.1 };

    const result = replayViewSchema.safeParse(broken);
    expect(result.success).toBe(false);
    if (!result.success) {
      expect(result.error.issues.map((issue) => issue.path.join('.'))).toContain('frames.0.pot_bb');
    }
  });

  it('падает на неизвестном статусе проверки и на кадрах без стека', () => {
    const broken = structuredClone(docReplay) as {
      status: Record<string, unknown>;
      frames: Array<Record<string, unknown>>;
    };
    broken.status['validation'] = 'ok';
    expect(replayViewSchema.safeParse(broken).success).toBe(false);

    const noStacks = structuredClone(docReplay) as { frames: Array<Record<string, unknown>> };
    delete noStacks.frames[0]?.['stacks'];
    expect(replayViewSchema.safeParse(noStacks).success).toBe(false);
  });

  it('принимает скриншотную руку: сессия вместо турнира, номер может отсутствовать', () => {
    const screenshot = structuredClone(docReplay) as { hand: Record<string, unknown> };
    screenshot.hand['provenance'] = 'screenshot';
    screenshot.hand['tournament_id'] = null;
    screenshot.hand['session_id'] = 5;
    screenshot.hand['hand_index'] = null;

    const parsed = replayViewSchema.parse(screenshot);
    expect(parsed.hand.session_id).toBe(5);
    expect(parsed.hand.tournament_id).toBeNull();
    expect(parsed.hand.hand_index).toBeNull();
  });

  it('сохраняет hand_index, когда он проставлен', () => {
    expect(replayViewSchema.parse(docReplay).hand.hand_index).toBe(3);
  });

  it('падает, когда sb/bb в руке пришли строками', () => {
    const broken = structuredClone(docReplay) as { hand: Record<string, unknown> };
    broken.hand['sb'] = '500';
    expect(replayViewSchema.safeParse(broken).success).toBe(false);
  });
});

describe('§4.1 список рук и §5 турниры', () => {
  it('принимает список из примера', () => {
    const parsed = handListSchema.parse({
      total: 232,
      items: [
        {
          hand_id: 1041,
          hand_no: 'RC-123456789',
          hand_index: 3,
          tournament_id: 17,
          session_id: 5,
          provenance: 'hand_history',
          level: 12,
          sb: 500,
          bb: 1000,
          ante: 100,
          hero_position: 'UTG+1',
          hero_cards: ['As', 'Tc'],
          street_reached: 'river',
          pot_bb: '48.6',
          hero_delta_bb: '−12.3',
          validation: 'pass',
          analyzed: true,
          hero_decisions: 3,
          hidden_opponent_cards: false,
        },
      ],
    });

    expect(parsed.items[0]?.hero_delta_bb).toBe('−12.3');
    expect(parsed.items[0]?.hand_index).toBe(3);
  });

  it('допускает пустой турнир', () => {
    expect(handListSchema.parse({ total: 0, items: [] }).items).toEqual([]);
  });

  it('допускает строку списка без hand_index и с сессией вместо турнира', () => {
    const parsed = handListSchema.parse({
      total: 1,
      items: [
        {
          hand_id: 1,
          hand_no: 'PD-1',
          hand_index: null,
          tournament_id: null,
          session_id: 5,
          provenance: 'screenshot',
          level: null,
          sb: null,
          bb: null,
          ante: null,
          hero_position: null,
          hero_cards: [],
          street_reached: 'river',
          pot_bb: '0',
          hero_delta_bb: null,
          validation: 'pass',
          analyzed: false,
          hero_decisions: 0,
          hidden_opponent_cards: true,
        },
      ],
    });

    expect(parsed.items[0]?.hand_index).toBeNull();
    expect(parsed.items[0]?.session_id).toBe(5);
  });

  it('принимает список турниров', () => {
    const parsed = tournamentListSchema.parse({
      total: 1,
      items: [{ id: 17, source_file: 'GG20261201-1900.txt', hands_total: 232, session_id: null }],
    });
    expect(parsed.items[0]?.hands_total).toBe(232);
  });
});

describe('§4.3 ошибки', () => {
  it('принимает коды ошибок', () => {
    expect(apiErrorBodySchema.parse({ error: { code: 'not_found', message: 'рука не найдена' } })).toEqual(
      { error: { code: 'not_found', message: 'рука не найдена' } },
    );
  });

  it('не принимает неизвестный код', () => {
    expect(
      apiErrorBodySchema.safeParse({ error: { code: 'teapot', message: 'нет' } }).success,
    ).toBe(false);
  });
});
