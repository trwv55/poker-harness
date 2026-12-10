import { render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import { AppRoutes } from '@/app/routes';
import {
  createFixtureReplayApi,
  replayApi,
  replayViewSchema,
  type ReplayView,
} from '@/shared/api';

/**
 * Экран против фикстур генератора `scripts/replay_fixtures.py`: тот же адаптер,
 * что в приложении, но с явным источником `web/fixtures`. Пока каталога нет —
 * сценарий пропускается, а не притворяется зелёным.
 */
const modules = import.meta.glob('../fixtures/*.json', { eager: true, import: 'default' });

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

const generatorViews: ReplayView[] = Object.values(modules)
  .filter((data): data is Record<string, unknown> => isRecord(data) && 'hand' in data && 'frames' in data)
  .map((data) => replayViewSchema.parse(data));

const generatorApi = createFixtureReplayApi({ source: 'web-fixtures' });

beforeEach(() => {
  vi.restoreAllMocks();
  vi.spyOn(replayApi, 'getHand').mockImplementation((handId) => generatorApi.getHand(handId));
  vi.spyOn(replayApi, 'listHands').mockImplementation((query) => generatorApi.listHands(query));
  vi.spyOn(replayApi, 'listTournaments').mockImplementation(() => generatorApi.listTournaments());
});

describe.skipIf(generatorViews.length === 0)('фикстуры генератора в интерфейсе', () => {
  it('каждая рука открывается на своём hand_no', async () => {
    for (const view of generatorViews) {
      const { unmount } = render(
        <MemoryRouter initialEntries={[`/hands/${view.hand.hand_id}`]}>
          <AppRoutes />
        </MemoryRouter>,
      );

      expect(await screen.findByText(view.hand.hand_no)).toBeInTheDocument();
      expect(screen.queryByText('не удалось загрузить руку')).not.toBeInTheDocument();
      unmount();
    }
  });

  it('reject показывает причину и прячет панель разбора', async () => {
    const rejected = generatorViews.filter((view) => view.status.validation === 'reject');
    for (const view of rejected) {
      const { unmount } = render(
        <MemoryRouter initialEntries={[`/hands/${view.hand.hand_id}`]}>
          <AppRoutes />
        </MemoryRouter>,
      );

      expect(await screen.findByText('раздача не прошла проверку')).toBeInTheDocument();
      for (const reason of view.status.reasons) {
        expect(screen.getByText(reason)).toBeInTheDocument();
      }
      expect(screen.queryByRole('complementary', { name: 'разбор решения героя' })).toBeNull();
      unmount();
    }
  });

  it('escalate показывает плашку и список непроверенных пунктов', async () => {
    const escalated = generatorViews.filter((view) => view.status.validation === 'escalate');
    for (const view of escalated) {
      const { unmount } = render(
        <MemoryRouter initialEntries={[`/hands/${view.hand.hand_id}`]}>
          <AppRoutes />
        </MemoryRouter>,
      );

      expect(
        (await screen.findAllByText('раздача проверена не полностью')).length,
      ).toBeGreaterThan(0);
      for (const item of view.status.not_checked) {
        expect(screen.getByText(item)).toBeInTheDocument();
      }
      unmount();
    }
  });

  it('рука без разбора честно говорит «разбора нет»', async () => {
    const withoutAnalysis = generatorViews.filter(
      (view) => !view.analysis.available && view.status.validation !== 'reject',
    );
    for (const view of withoutAnalysis) {
      const { unmount } = render(
        <MemoryRouter initialEntries={[`/hands/${view.hand.hand_id}`]}>
          <AppRoutes />
        </MemoryRouter>,
      );

      await screen.findByText(view.hand.hand_no);
      expect(screen.getByText('разбора нет')).toBeInTheDocument();
      unmount();
    }
  });

  it('скриншотная рука получает контекст списка из session_id', async () => {
    const view = generatorViews.find(
      (candidate) =>
        candidate.hand.tournament_id === null && candidate.hand.session_id !== null,
    );
    if (view === undefined) return;

    // Тест имеет смысл только на руке без турнира и с соседом по сессии.
    expect(view.hand.tournament_id).toBeNull();
    expect(view.hand.session_id).not.toBeNull();

    const sessionHands = generatorViews.filter(
      (candidate) => candidate.hand.session_id === view.hand.session_id,
    );
    expect(sessionHands.length).toBeGreaterThan(1);
    const number = view.hand.hand_index === null ? null : view.hand.hand_index + 1;

    render(
      <MemoryRouter initialEntries={[`/hands/${view.hand.hand_id}`]}>
        <AppRoutes />
      </MemoryRouter>,
    );

    await screen.findByText(view.hand.hand_no);
    const bar = screen.getByRole('region', { name: 'управление реплеером' });
    await waitFor(() => {
      expect(bar).toHaveTextContent(
        number === null ? 'номер руки неизвестен' : `${number} / ${sessionHands.length}`,
      );
    });

    // Сосед берётся из сессии, а не из турнира: турнира у руки нет.
    const neighbour = sessionHands.find(
      (candidate) => candidate.hand.hand_id !== view.hand.hand_id,
    );
    if (neighbour !== undefined) {
      expect(screen.getByRole('link', { name: /следующая рука|предыдущая рука/ })).toHaveAttribute(
        'href',
        `/hands/${neighbour.hand.hand_id}`,
      );
    }
  });

  it('счётчик кадров совпадает с числом кадров в ответе', async () => {
    const view = generatorViews[0];
    if (view === undefined) return;

    render(
      <MemoryRouter initialEntries={[`/hands/${view.hand.hand_id}`]}>
        <AppRoutes />
      </MemoryRouter>,
    );

    await screen.findByText(view.hand.hand_no);
    const stepCounter = screen.getByRole('group', { name: 'шаг реплеера' });
    await waitFor(() => {
      expect(stepCounter).toHaveTextContent(`из ${view.frames.length}`);
    });
  });
});
