import { describe, expect, it } from 'vitest';

import {
  PLAYBACK_TICK_MS,
  createInitialPlaybackState,
  createPlaybackReducer,
  type PlaybackState,
} from '@/features/step-through';

const context = { frameCount: 5, heroDecisionSteps: [2] };
const reduce = createPlaybackReducer(context);

function run(actions: Parameters<typeof reduce>[1][]): PlaybackState {
  return actions.reduce<PlaybackState>((state, action) => reduce(state, action), createInitialPlaybackState());
}

describe('автомат шагов реплеера', () => {
  it('начинает с первого кадра и на паузе', () => {
    expect(createInitialPlaybackState()).toMatchObject({ step: 0, playing: false, speed: 1 });
  });

  it('не выходит за границы кадров', () => {
    expect(run([{ kind: 'goto', step: 99 }]).step).toBe(4);
    expect(run([{ kind: 'goto', step: -5 }]).step).toBe(0);
    expect(run([{ kind: 'last' }, { kind: 'step', delta: 1 }]).step).toBe(4);
    expect(run([{ kind: 'first' }, { kind: 'step', delta: -1 }]).step).toBe(0);
  });

  it('ручной шаг ставит на паузу', () => {
    expect(run([{ kind: 'toggle' }, { kind: 'step', delta: 1 }])).toMatchObject({
      step: 1,
      playing: false,
    });
  });

  it('тикает по кадрам и останавливается на последнем', () => {
    const state = run([
      { kind: 'toggle' },
      { kind: 'tick' },
      { kind: 'tick' },
    ]);
    // Кадр 2 — решение героя: автопауза.
    expect(state).toMatchObject({ step: 2, playing: false });

    const restarted = run([
      { kind: 'goto', step: 3 },
      { kind: 'toggle' },
      { kind: 'tick' },
      { kind: 'tick' },
    ]);
    expect(restarted).toMatchObject({ step: 4, playing: false });
  });

  it('автопауза срабатывает ровно на кадре решения героя', () => {
    const heroReduce = createPlaybackReducer({ frameCount: 4, heroDecisionSteps: [0, 3] });
    const state = heroReduce(
      { step: 2, playing: true, speed: 1, closedPanelStep: null },
      { kind: 'tick' },
    );
    expect(state).toMatchObject({ step: 3, playing: false });
  });

  it('после последнего кадра play начинает руку заново', () => {
    const state = run([{ kind: 'last' }, { kind: 'toggle' }]);
    expect(state).toMatchObject({ step: 0, playing: true });
  });

  it('не включает play на руке из одного кадра', () => {
    const single = createPlaybackReducer({ frameCount: 1, heroDecisionSteps: [] });
    expect(single(createInitialPlaybackState(), { kind: 'toggle' }).playing).toBe(false);
  });

  it('Esc закрывает панель на текущем кадре и не останавливает play', () => {
    const state = run([{ kind: 'goto', step: 2 }, { kind: 'toggle' }, { kind: 'closePanel' }]);
    expect(state).toMatchObject({ step: 2, playing: true, closedPanelStep: 2 });

    const reopened = reduce(state, { kind: 'openPanel' });
    expect(reopened.closedPanelStep).toBeNull();
  });

  it('пустая рука не двигается', () => {
    const emptyReduce = createPlaybackReducer({ frameCount: 0, heroDecisionSteps: [] });
    const state = emptyReduce(createInitialPlaybackState(), { kind: 'goto', step: 3 });
    expect(state.step).toBe(0);
  });

  it('скорость 2× вдвое короче', () => {
    expect(PLAYBACK_TICK_MS[2]).toBe(PLAYBACK_TICK_MS[1] / 2);
    expect(run([{ kind: 'speed', speed: 2 }]).speed).toBe(2);
  });
});
