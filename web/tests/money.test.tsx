import { readdirSync, readFileSync, statSync } from 'node:fs';
import path from 'node:path';

import { render, screen, within } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import { ControlBar } from '@/widgets/control-bar';
import { Chip } from '@/shared/ui';

/**
 * Денежная дисциплина (§1, §11): значения BB приходят готовыми строками и
 * показываются как есть. Тест держит обе половины правила — и показ, и
 * отсутствие арифметики в коде.
 */
// jsdom-окружение не даёт file:// URL у import.meta.url, поэтому корень — cwd.
const SRC = path.resolve(process.cwd(), 'src');

/** `_bb`-идентификатор слева или справа от арифметического оператора. */
const MONEY_ARITHMETIC = /[_a-zA-Z0-9.]*\b\w+_bb\b\s*[-+*/]\s*(?!=)|[-+*/]\s*[_a-zA-Z0-9.]*\b\w+_bb\b/;

function walk(dir: string): string[] {
  return readdirSync(dir).flatMap((entry) => {
    const full = path.join(dir, entry);
    return statSync(full).isDirectory() ? walk(full) : [full];
  });
}

describe('деньги не считаются в интерфейсе', () => {
  it('в src нет арифметики над полями *_bb', () => {
    const violations: string[] = [];

    for (const file of walk(SRC).filter((candidate) => /\.(ts|tsx)$/.test(candidate))) {
      const lines = readFileSync(file, 'utf8').split('\n');
      lines.forEach((line, index) => {
        if (MONEY_ARITHMETIC.test(line)) {
          violations.push(`${path.relative(SRC, file)}:${index + 1}: ${line.trim()}`);
        }
      });
    }

    expect(violations).toEqual([]);
  });

  it('показывает строку BB и подпись «BB» ровно как пришло', () => {
    render(<Chip chips={12300} bb="−12.3" />);

    expect(screen.getByText('−12.3')).toBeInTheDocument();
    expect(screen.getByText('−12.3 BB, 12300 фишек')).toHaveClass('visually-hidden');
  });

  it('не придумывает фишки там, где контракт даёт только строку', () => {
    render(<Chip bb="1.4" />);
    expect(screen.getByText('1.4 BB')).toBeInTheDocument();
  });

  it('счётчик руки берёт числа из ответа, а не досчитывает их', () => {
    render(
      <ControlBar
        frameCount={17}
        step={3}
        playing={false}
        speed={1}
        street="флоп"
        handNumber={4}
        handTotal={232}
        canStepBack
        canStepForward
        onFirst={() => undefined}
        onPrev={() => undefined}
        onToggle={() => undefined}
        onNext={() => undefined}
        onLast={() => undefined}
        onSpeed={() => undefined}
      />,
    );

    const bar = within(screen.getByRole('region', { name: 'управление реплеером' }));
    expect(bar.getByText(/рука/)).toHaveTextContent('рука 4 из 232');
    expect(bar.getByText(/действие/)).toHaveTextContent('действие 4 из 17');
    expect(screen.getByRole('progressbar', { name: 'рука 4 из 232' })).toHaveAttribute(
      'aria-valuenow',
      '4',
    );
  });
});
