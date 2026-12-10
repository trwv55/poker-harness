// @vitest-environment node
import { readdirSync, readFileSync, statSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

import { describe, expect, it } from 'vitest';

/**
 * Границы FSD проверяются механически, а не глазами (§11): импорт из верхнего
 * слоя в нижний и импорт мимо публичного API ломают этот тест.
 */
const SRC = fileURLToPath(new URL('../src', import.meta.url));

const LAYER_RANK: Record<string, number> = {
  shared: 0,
  entities: 1,
  features: 2,
  widgets: 3,
  pages: 4,
  app: 5,
};

const SLICED_LAYERS = new Set(['entities', 'features', 'widgets', 'pages']);
const PUBLIC_SEGMENT_LAYERS = new Set(['shared']);

function walk(dir: string): string[] {
  return readdirSync(dir).flatMap((entry) => {
    const full = path.join(dir, entry);
    return statSync(full).isDirectory() ? walk(full) : [full];
  });
}

function importSpecifiers(source: string): string[] {
  const pattern =
    /(?:import|export)\s[^'"]*?from\s*['"]([^'"]+)['"]|import\s*\(\s*['"]([^'"]+)['"]\s*\)/g;
  const found: string[] = [];
  for (const match of source.matchAll(pattern)) {
    const specifier = match[1] ?? match[2];
    if (specifier !== undefined) found.push(specifier);
  }
  return found;
}

function layerOf(absolutePath: string): string | null {
  const relative = path.relative(SRC, absolutePath);
  if (relative.startsWith('..')) return null;
  const [first] = relative.split(path.sep);
  return first !== undefined && first in LAYER_RANK ? first : null;
}

const sourceFiles = walk(SRC).filter((file) => /\.(ts|tsx)$/.test(file) && !file.endsWith('.test.ts'));

describe('границы FSD', () => {
  it('не импортирует верхние слои из нижних', () => {
    const violations: string[] = [];

    for (const file of sourceFiles) {
      const importerLayer = layerOf(file);
      if (importerLayer === null) continue;
      const importerRank = LAYER_RANK[importerLayer] ?? 0;
      const source = readFileSync(file, 'utf8');

      for (const specifier of importSpecifiers(source)) {
        let targetFile: string | null = null;
        if (specifier.startsWith('@/')) {
          targetFile = path.join(SRC, specifier.slice(2));
        } else if (specifier.startsWith('.')) {
          targetFile = path.resolve(path.dirname(file), specifier);
        }
        if (targetFile === null) continue;

        const targetLayer = layerOf(targetFile);
        if (targetLayer === null) continue;
        const targetRank = LAYER_RANK[targetLayer] ?? 0;

        if (targetRank > importerRank) {
          violations.push(
            `${path.relative(SRC, file)}: ${importerLayer} импортирует ${targetLayer} (${specifier})`,
          );
        }
      }
    }

    expect(violations).toEqual([]);
  });

  it('импортирует только через публичный API слоя (не глубже, чем слой/слайс)', () => {
    const violations: string[] = [];

    for (const file of sourceFiles) {
      const source = readFileSync(file, 'utf8');
      for (const specifier of importSpecifiers(source)) {
        if (!specifier.startsWith('@/')) continue;
        const parts = specifier.slice(2).split('/');
        if (parts.length !== 2) {
          violations.push(`${path.relative(SRC, file)}: глубокий импорт ${specifier}`);
        }
      }
    }

    expect(violations).toEqual([]);
  });

  it('у каждого слайса и сегмента есть index.ts', () => {
    const missing: string[] = [];

    for (const layer of Object.keys(LAYER_RANK)) {
      const layerDir = path.join(SRC, layer);
      let entries: string[];
      try {
        entries = readdirSync(layerDir);
      } catch {
        continue;
      }
      for (const entry of entries) {
        const full = path.join(layerDir, entry);
        if (!statSync(full).isDirectory()) continue;
        const needsIndex = SLICED_LAYERS.has(layer) || PUBLIC_SEGMENT_LAYERS.has(layer);
        if (!needsIndex) continue;
        try {
          statSync(path.join(full, 'index.ts'));
        } catch {
          missing.push(`${layer}/${entry}`);
        }
      }
    }

    expect(missing).toEqual([]);
  });
});
