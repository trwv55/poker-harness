import { afterEach, describe, expect, it } from 'vitest';

import { actionForCommand, commandForKey, isInteractiveTarget } from '@/features/step-through';

describe('клавиатура реплеера', () => {
  afterEach(() => {
    document.body.innerHTML = '';
  });

  it('знает все обязательные клавиши §7', () => {
    expect(commandForKey({ key: ' ' })).toBe('toggle');
    expect(commandForKey({ key: 'ArrowLeft' })).toBe('prev');
    expect(commandForKey({ key: 'ArrowRight' })).toBe('next');
    expect(commandForKey({ key: 'Home' })).toBe('first');
    expect(commandForKey({ key: 'End' })).toBe('last');
    expect(commandForKey({ key: 'Escape' })).toBe('closePanel');
  });

  it('не перехватывает сочетания с модификаторами', () => {
    expect(commandForKey({ key: 'ArrowRight', metaKey: true })).toBeNull();
    expect(commandForKey({ key: ' ', ctrlKey: true })).toBeNull();
    expect(commandForKey({ key: 'End', altKey: true })).toBeNull();
  });

  it('не перехватывает посторонние клавиши', () => {
    expect(commandForKey({ key: 'a' })).toBeNull();
    expect(commandForKey({ key: 'Enter' })).toBeNull();
  });

  it('превращает команду в действие автомата', () => {
    expect(actionForCommand('next')).toEqual({ kind: 'step', delta: 1 });
    expect(actionForCommand('prev')).toEqual({ kind: 'step', delta: -1 });
    expect(actionForCommand('toggle')).toEqual({ kind: 'toggle' });
    expect(actionForCommand('closePanel')).toEqual({ kind: 'closePanel' });
  });

  it('не считает интерактивными обычные элементы и пустую цель', () => {
    const span = document.createElement('span');
    document.body.append(span);
    expect(isInteractiveTarget(span)).toBe(false);
    expect(isInteractiveTarget(null)).toBe(false);
  });

  it('не ломает нативную доступность кнопок и полей', () => {
    const button = document.createElement('button');
    const nested = document.createElement('span');
    button.append(nested);
    document.body.append(button);

    const input = document.createElement('input');
    document.body.append(input);

    const editable = document.createElement('div');
    editable.setAttribute('contenteditable', 'true');
    document.body.append(editable);

    expect(isInteractiveTarget(button)).toBe(true);
    expect(isInteractiveTarget(nested)).toBe(true);
    expect(isInteractiveTarget(input)).toBe(true);
    expect(isInteractiveTarget(editable)).toBe(true);
  });
});
