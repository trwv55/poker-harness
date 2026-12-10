// @vitest-environment node
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import { describe, expect, it } from 'vitest';

/**
 * Контраст токенов — часть приёмки (§8, §11: «≥ 4.5:1»). Значения теперь из
 * фрейма Penpot «Реплеер · минимал»: тест держит их и не даёт тихо отклониться.
 * Пара «текст на столе» проверяется по `--color-felt` — зелёный макета #2E8B3D
 * давал 4.31:1, поэтому взят ближайший #2C863A (4.59:1), см. tokens.css.
 */
const TOKENS_CSS = fileURLToPath(new URL('../src/shared/ui/tokens.css', import.meta.url));
const css = readFileSync(TOKENS_CSS, 'utf8');

const colors: Record<string, string> = {};
for (const match of css.matchAll(/--color-([a-z0-9-]+):\s*(#[0-9a-fA-F]{6})/g)) {
  const [, name, hex] = match;
  if (name !== undefined && hex !== undefined) colors[name] = hex;
}

function channel(value: number): number {
  const normalized = value / 255;
  return normalized <= 0.03928 ? normalized / 12.92 : ((normalized + 0.055) / 1.055) ** 2.4;
}

function luminance(hex: string): number {
  const clean = hex.replace('#', '');
  const red = Number.parseInt(clean.slice(0, 2), 16);
  const green = Number.parseInt(clean.slice(2, 4), 16);
  const blue = Number.parseInt(clean.slice(4, 6), 16);
  return 0.2126 * channel(red) + 0.7152 * channel(green) + 0.0722 * channel(blue);
}

function contrast(foreground: string, background: string): number {
  const first = luminance(foreground);
  const second = luminance(background);
  const lighter = Math.max(first, second);
  const darker = Math.min(first, second);
  return (lighter + 0.05) / (darker + 0.05);
}

const PAIRS: ReadonlyArray<readonly [string, string]> = [
  ['text', 'bg-page'],
  ['text', 'surface'],
  ['text-muted', 'surface'],
  ['text-muted', 'surface-muted'],
  ['text-muted', 'bg-page'],
  ['text-on-felt', 'felt'],
  ['accent-text', 'accent'],
  ['accent-text', 'accent-hover'],
  ['tag-text', 'tag'],
  ['card-red', 'card-face'],
  ['card-black', 'card-face'],
];

describe('токены макета', () => {
  it('задают три типографические роли', () => {
    expect(css).toMatch(/--font-heading:/);
    expect(css).toMatch(/--font-text:/);
    expect(css).toMatch(/--font-numeric:/);
  });

  it('держат сетку 8pt', () => {
    for (const match of css.matchAll(/--space-(\d+):\s*(\d+)px/g)) {
      const size = Number(match[2]);
      expect(size % 8).toBe(0);
    }
  });

  it.each(PAIRS)('контраст %s на %s не ниже 4.5:1', (foreground, background) => {
    const fg = colors[foreground];
    const bg = colors[background];
    expect(fg, `нет токена --color-${foreground}`).toBeDefined();
    expect(bg, `нет токена --color-${background}`).toBeDefined();
    expect(contrast(fg as string, bg as string)).toBeGreaterThanOrEqual(4.5);
  });
});
