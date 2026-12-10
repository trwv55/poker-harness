import { useCallback, useEffect, useMemo, useReducer } from 'react';

import { clampStep, frameAt, heroDecisionSteps, pointForFrame } from '@/entities/hand';
import type { ReplayFrame, ReplayPoint, ReplayView } from '@/shared/api';

import { actionForCommand, commandForKey, isInteractiveTarget } from './keyboard';
import {
  PLAYBACK_TICK_MS,
  createInitialPlaybackState,
  createPlaybackReducer,
  type PlaybackSpeed,
  type PlaybackState,
} from './playbackMachine';

export interface ReplayPlayback {
  state: PlaybackState;
  frame: ReplayFrame | null;
  point: ReplayPoint | null;
  /** Панель разбора: есть точка решения и её не закрыли на этом кадре. */
  panelOpen: boolean;
  canStepBack: boolean;
  canStepForward: boolean;
  setSpeed: (speed: PlaybackSpeed) => void;
  toggle: () => void;
  stepBack: () => void;
  stepForward: () => void;
  goFirst: () => void;
  goLast: () => void;
  goTo: (step: number) => void;
  closePanel: () => void;
  openPanel: () => void;
}

/**
 * Состояние реплеера: шаг, play/pause, скорость, автопауза на решении героя,
 * клавиатура. Данные не считаются — только выбираются готовые кадры (§3, §4.2).
 */
export function useReplayPlayback(view: ReplayView, initialStep = 0): ReplayPlayback {
  const context = useMemo(
    () => ({
      frameCount: view.frames.length,
      heroDecisionSteps: heroDecisionSteps(view),
    }),
    [view],
  );
  const reducer = useMemo(() => createPlaybackReducer(context), [context]);
  const [state, dispatch] = useReducer(reducer, initialStep, (step) =>
    createInitialPlaybackState(clampStep(view, step)),
  );

  useEffect(() => {
    if (!state.playing) return undefined;
    const tick = window.setInterval(() => {
      dispatch({ kind: 'tick' });
    }, PLAYBACK_TICK_MS[state.speed]);
    return () => {
      window.clearInterval(tick);
    };
  }, [state.playing, state.speed]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (isInteractiveTarget(event.target)) return;
      const command = commandForKey(event);
      if (command === null) return;
      event.preventDefault();
      dispatch(actionForCommand(command));
    };
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
    };
  }, []);

  const frame = frameAt(view, state.step);
  const point = pointForFrame(view, frame);
  const lastIndex = Math.max(view.frames.length - 1, 0);

  const setSpeed = useCallback((speed: PlaybackSpeed) => {
    dispatch({ kind: 'speed', speed });
  }, []);
  const toggle = useCallback(() => {
    dispatch({ kind: 'toggle' });
  }, []);
  const stepBack = useCallback(() => {
    dispatch({ kind: 'step', delta: -1 });
  }, []);
  const stepForward = useCallback(() => {
    dispatch({ kind: 'step', delta: 1 });
  }, []);
  const goFirst = useCallback(() => {
    dispatch({ kind: 'first' });
  }, []);
  const goLast = useCallback(() => {
    dispatch({ kind: 'last' });
  }, []);
  const goTo = useCallback((step: number) => {
    dispatch({ kind: 'goto', step });
  }, []);
  const closePanel = useCallback(() => {
    dispatch({ kind: 'closePanel' });
  }, []);
  const openPanel = useCallback(() => {
    dispatch({ kind: 'openPanel' });
  }, []);

  return {
    state,
    frame,
    point,
    panelOpen: point !== null && state.closedPanelStep !== state.step,
    canStepBack: state.step > 0,
    canStepForward: state.step < lastIndex,
    setSpeed,
    toggle,
    stepBack,
    stepForward,
    goFirst,
    goLast,
    goTo,
    closePanel,
    openPanel,
  };
}
