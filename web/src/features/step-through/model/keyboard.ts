import type { PlaybackAction } from './playbackMachine';

/**
 * Клавиатура реплеера (§7): `Space` — play/pause, `←`/`→` — шаг,
 * `Home`/`End` — в начало/конец, `Esc` — закрыть панель.
 *
 * Правило одинаковое для всех раскладок: не перехватываем то, что нажали на
 * интерактивном элементе (кнопка, ссылка, поле) — там `Space`/`Enter` значат
 * «нажми меня», и перехват сломал бы нативную доступность.
 */
export type ReplayCommand = 'toggle' | 'prev' | 'next' | 'first' | 'last' | 'closePanel';

export interface KeyLike {
  key: string;
  ctrlKey?: boolean;
  metaKey?: boolean;
  altKey?: boolean;
}

const KEY_TO_COMMAND: Readonly<Record<string, ReplayCommand>> = {
  ' ': 'toggle',
  Spacebar: 'toggle',
  ArrowLeft: 'prev',
  ArrowRight: 'next',
  Home: 'first',
  End: 'last',
  Escape: 'closePanel',
};

export function commandForKey(event: KeyLike): ReplayCommand | null {
  if (event.ctrlKey === true || event.metaKey === true || event.altKey === true) return null;
  return KEY_TO_COMMAND[event.key] ?? null;
}

const INTERACTIVE_SELECTOR = [
  'button',
  'a',
  'input',
  'select',
  'textarea',
  'summary',
  '[contenteditable="true"]',
  '[role="textbox"]',
  '[role="button"]',
  '[role="link"]',
  '[role="slider"]',
].join(',');

export function isInteractiveTarget(target: EventTarget | null): boolean {
  if (!(target instanceof Element)) return false;
  return target.closest(INTERACTIVE_SELECTOR) !== null;
}

export function actionForCommand(command: ReplayCommand): PlaybackAction {
  switch (command) {
    case 'toggle':
      return { kind: 'toggle' };
    case 'prev':
      return { kind: 'step', delta: -1 };
    case 'next':
      return { kind: 'step', delta: 1 };
    case 'first':
      return { kind: 'first' };
    case 'last':
      return { kind: 'last' };
    case 'closePanel':
      return { kind: 'closePanel' };
    default: {
      const exhaustive: never = command;
      return exhaustive;
    }
  }
}
