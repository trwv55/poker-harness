/**
 * Конечный автомат пошагового просмотра (§7, §3): чистая функция, без DOM и без
 * данных о руке. Автопауза — не «магия» в компоненте, а правило перехода.
 */
export type PlaybackSpeed = 1 | 2;

export interface PlaybackContext {
  /** Число кадров руки; кадры нумеруются с 0. */
  frameCount: number;
  /** Кадры, на которых есть `hero_dp_index`. */
  heroDecisionSteps: readonly number[];
}

export interface PlaybackState {
  step: number;
  playing: boolean;
  speed: PlaybackSpeed;
  /**
   * Кадр, на котором пользователь закрыл панель разбора (`Esc`).
   * `null` — панель не закрывали.
   */
  closedPanelStep: number | null;
}

export type PlaybackAction =
  | { kind: 'goto'; step: number }
  | { kind: 'step'; delta: 1 | -1 }
  | { kind: 'first' }
  | { kind: 'last' }
  | { kind: 'toggle' }
  | { kind: 'tick' }
  | { kind: 'speed'; speed: PlaybackSpeed }
  | { kind: 'closePanel' }
  | { kind: 'openPanel' };

export const PLAYBACK_TICK_MS: Record<PlaybackSpeed, number> = { 1: 1000, 2: 500 };

export function createInitialPlaybackState(step = 0): PlaybackState {
  return { step, playing: false, speed: 1, closedPanelStep: null };
}

export function createPlaybackReducer(context: PlaybackContext) {
  const last = Math.max(context.frameCount - 1, 0);
  const isEmpty = context.frameCount === 0;
  const isHeroStep = (step: number): boolean => context.heroDecisionSteps.includes(step);

  const clamp = (step: number): number => Math.min(Math.max(step, 0), last);

  return (state: PlaybackState, action: PlaybackAction): PlaybackState => {
    switch (action.kind) {
      case 'goto':
        if (isEmpty) return state;
        return { ...state, step: clamp(action.step), playing: false };

      case 'step':
        if (isEmpty) return state;
        return { ...state, step: clamp(state.step + action.delta), playing: false };

      case 'first':
        if (isEmpty) return state;
        return { ...state, step: 0, playing: false };

      case 'last':
        if (isEmpty) return state;
        return { ...state, step: last, playing: false };

      case 'toggle':
        if (state.playing) return { ...state, playing: false };
        if (context.frameCount <= 1) return state;
        // Play с последнего кадра начинает руку заново — иначе кнопка молчит.
        if (state.step >= last) {
          return { ...state, step: 0, playing: true, closedPanelStep: null };
        }
        return { ...state, playing: true };

      case 'tick': {
        if (!state.playing || isEmpty) return state;
        if (state.step >= last) return { ...state, playing: false };
        const next = state.step + 1;
        // Автопауза на кадре решения героя: панель должна успеть прочитаться.
        return { ...state, step: next, playing: !isHeroStep(next) };
      }

      case 'speed':
        return { ...state, speed: action.speed };

      case 'closePanel':
        return { ...state, closedPanelStep: state.step };

      case 'openPanel':
        return { ...state, closedPanelStep: null };

      default: {
        const exhaustive: never = action;
        return exhaustive;
      }
    }
  };
}
