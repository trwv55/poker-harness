import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { AppRoutes } from '@/app/routes';
import {
  ReplayApiError,
  handListSchema,
  replayApi,
  replayViewSchema,
  tournamentListSchema,
  type ReplayView,
} from '@/shared/api';
import {
  devEmptyHandList,
  devHandList,
  devReplayFixtures,
  devTournamentList,
} from '@/shared/api/dev-fixtures';

/**
 * Сквозные состояния экрана §7 на фикстурах. Адаптер подменяется шпионом на
 * границе API: экран проверяется целиком, но без сети.
 */
const list = handListSchema.parse(devHandList);
const emptyList = handListSchema.parse(devEmptyHandList);
const tournaments = tournamentListSchema.parse(devTournamentList);
const views = devReplayFixtures.map((raw) => replayViewSchema.parse(raw));

function viewOf(handId: number): ReplayView {
  const found = views.find((candidate) => candidate.hand.hand_id === handId);
  if (found === undefined) throw new Error(`нет dev-фикстуры ${handId}`);
  return found;
}

function renderAt(path: string) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <AppRoutes />
    </MemoryRouter>,
  );
}

beforeEach(() => {
  vi.restoreAllMocks();
  vi.spyOn(replayApi, 'listTournaments').mockResolvedValue(tournaments);
  vi.spyOn(replayApi, 'listHands').mockImplementation((query = {}) =>
    Promise.resolve(query.tournamentId === 18 ? emptyList : list),
  );
});

afterEach(() => {
  vi.useRealTimers();
});

describe('реплеер: состояния экрана', () => {
  it('загрузка: скелетон стола и заблокированные контролы', async () => {
    vi.spyOn(replayApi, 'getHand').mockReturnValue(new Promise<ReplayView>(() => undefined));

    renderAt('/hands/1041');

    expect(await screen.findByText('загружаем стол')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'play' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'шаг вперёд' })).toBeDisabled();
  });

  it('успех: кадры, два счётчика и честная панель без решения', async () => {
    vi.spyOn(replayApi, 'getHand').mockResolvedValue(viewOf(1041));

    renderAt('/hands/1041');

    expect(await screen.findByText('RC-123456789')).toBeInTheDocument();
    // Шаг внутри руки — отдельный счётчик в шапке (§7.2).
    expect(screen.getByRole('group', { name: 'шаг реплеера' })).toHaveTextContent(
      'действие 1 из 17',
    );
    // «M» приходит из списка турнира отдельным запросом.
    const bar = screen.getByRole('region', { name: 'управление реплеером' });
    await waitFor(() => {
      expect(bar).toHaveTextContent('4 / 232');
    });
    // На кадре без точки решения панель не рисуется — она не должна притворяться.
    expect(screen.queryByRole('complementary', { name: 'разбор решения героя' })).toBeNull();
    expect(screen.getByRole('button', { name: 'play' })).toBeEnabled();
    expect(screen.getByText('источник: файл HH', { exact: false })).toBeInTheDocument();
  });

  it('шаг вперёд открывает панель решения героя', async () => {
    vi.spyOn(replayApi, 'getHand').mockResolvedValue(viewOf(1041));

    renderAt('/hands/1041');
    await screen.findByText('RC-123456789');

    fireEvent.click(screen.getByRole('button', { name: 'шаг вперёд' }));
    fireEvent.click(screen.getByRole('button', { name: 'шаг вперёд' }));

    expect(screen.getByRole('group', { name: 'шаг реплеера' })).toHaveTextContent(
      'действие 3 из 17',
    );
    expect(screen.getByRole('complementary', { name: 'разбор решения героя' })).toBeInTheDocument();
    expect(screen.getByText('сыграно')).toBeInTheDocument();
    expect(screen.getByText('условия точки')).toBeInTheDocument();
  });

  it('deep link ?step= открывает кадр решения', async () => {
    vi.spyOn(replayApi, 'getHand').mockResolvedValue(viewOf(1041));

    renderAt('/hands/1041?step=9');

    expect(await screen.findByText('RC-123456789')).toBeInTheDocument();
    expect(screen.getByRole('group', { name: 'шаг реплеера' })).toHaveTextContent(
      'действие 10 из 17',
    );
    expect(screen.getByText('цена ошибки')).toBeInTheDocument();
  });

  it('рука без разбора: панель «разбора нет», цифрами не притворяется', async () => {
    vi.spyOn(replayApi, 'getHand').mockResolvedValue(viewOf(1042));

    renderAt('/hands/1042');

    expect(await screen.findByText('разбора нет')).toBeInTheDocument();
    expect(screen.queryByText('цена ошибки')).not.toBeInTheDocument();
  });

  it('reject: плашка с причиной, реплеер доступен, панели нет', async () => {
    vi.spyOn(replayApi, 'getHand').mockResolvedValue(viewOf(1044));

    renderAt('/hands/1044');

    expect(await screen.findByText('раздача не прошла проверку')).toBeInTheDocument();
    expect(screen.getByText('на тёрне игрок поставил вне очереди')).toBeInTheDocument();
    expect(screen.queryByRole('complementary', { name: 'разбор решения героя' })).toBeNull();
    expect(screen.getByRole('button', { name: 'шаг вперёд' })).toBeEnabled();
  });

  it('escalate: плашка с not_checked и скрытые карты оппонентов рубашкой', async () => {
    vi.spyOn(replayApi, 'getHand').mockResolvedValue(viewOf(1045));

    renderAt('/hands/1045');

    expect((await screen.findAllByText('раздача проверена не полностью')).length).toBeGreaterThan(0);
    expect(screen.getByText('карты оппонентов не показаны')).toBeInTheDocument();
    expect(screen.getByText('карты оппонентов не показаны источником')).toBeInTheDocument();
    expect(
      screen.getAllByRole('img', { name: 'карта рубашкой, карты не показаны' }).length,
    ).toBeGreaterThan(0);
  });

  it('без номера руки счётчик не выдумывает «руку 1»', async () => {
    const base = viewOf(1041);
    vi.spyOn(replayApi, 'getHand').mockResolvedValue({
      ...base,
      hand: { ...base.hand, hand_index: null },
    });
    vi.spyOn(replayApi, 'listHands').mockResolvedValue({ total: 0, items: [] });

    renderAt('/hands/1041');

    await screen.findByText('RC-123456789');
    const bar = screen.getByRole('region', { name: 'управление реплеером' });
    await waitFor(() => {
      expect(bar).toHaveTextContent('номер руки неизвестен');
    });
  });

  it('нет кадров: честный текст вместо пустого стола', async () => {
    vi.spyOn(replayApi, 'getHand').mockResolvedValue({ ...viewOf(1041), frames: [] });

    renderAt('/hands/1041');

    expect(await screen.findByText('кадров нет — реплеер недоступен')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'play' })).toBeNull();
  });

  it('ошибка загрузки: текст и повтор, который действительно повторяет', async () => {
    vi.spyOn(replayApi, 'getHand')
      .mockRejectedValueOnce(new ReplayApiError('network', 'нет сети'))
      .mockResolvedValue(viewOf(1041));

    renderAt('/hands/1041');
    expect(await screen.findByText('нет связи с API')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'повторить' }));
    expect(await screen.findByText('RC-123456789')).toBeInTheDocument();
  });

  it('no_enriched не предлагает «повторить»: это состояние данных', async () => {
    vi.spyOn(replayApi, 'getHand').mockRejectedValue(
      new ReplayApiError('no_enriched', 'чекпоинт не пройден'),
    );

    renderAt('/hands/999001');

    expect(await screen.findByText('реплеера нет: кадры не собраны')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'повторить' })).toBeNull();
  });
});

describe('реплеер: клавиатура', () => {
  it('Space, стрелки, Home и End управляют кадром', async () => {
    vi.spyOn(replayApi, 'getHand').mockResolvedValue(viewOf(1041));

    renderAt('/hands/1041');
    await screen.findByText('RC-123456789');

    const stepCounter = screen.getByRole('group', { name: 'шаг реплеера' });

    fireEvent.keyDown(window, { key: 'End' });
    expect(stepCounter).toHaveTextContent('действие 17 из 17');

    fireEvent.keyDown(window, { key: 'Home' });
    expect(stepCounter).toHaveTextContent('действие 1 из 17');

    fireEvent.keyDown(window, { key: 'ArrowRight' });
    expect(stepCounter).toHaveTextContent('действие 2 из 17');

    fireEvent.keyDown(window, { key: 'ArrowLeft' });
    expect(stepCounter).toHaveTextContent('действие 1 из 17');
  });

  it('Esc закрывает панель разбора, а не руку', async () => {
    vi.spyOn(replayApi, 'getHand').mockResolvedValue(viewOf(1041));

    renderAt('/hands/1041?step=2');
    await screen.findByText('RC-123456789');
    expect(screen.getByRole('complementary', { name: 'разбор решения героя' })).toBeInTheDocument();

    fireEvent.keyDown(window, { key: 'Escape' });
    expect(screen.queryByRole('complementary', { name: 'разбор решения героя' })).toBeNull();

    fireEvent.click(screen.getByRole('button', { name: 'открыть разбор' }));
    expect(screen.getByRole('complementary', { name: 'разбор решения героя' })).toBeInTheDocument();
  });

  it('автопауза останавливает play на кадре решения героя', async () => {
    vi.spyOn(replayApi, 'getHand').mockResolvedValue(viewOf(1041));

    renderAt('/hands/1041');
    await screen.findByText('RC-123456789');

    vi.useFakeTimers();
    fireEvent.keyDown(window, { key: ' ' });
    expect(screen.getByRole('button', { name: 'пауза' })).toBeInTheDocument();

    act(() => {
      vi.advanceTimersByTime(1000);
    });
    act(() => {
      vi.advanceTimersByTime(1000);
    });

    // Кадр 2 — точка решения (dp_index 0), поэтому play встал.
    expect(screen.getByRole('group', { name: 'шаг реплеера' })).toHaveTextContent(
      'действие 3 из 17',
    );
    // Автопауза вернула кнопку в состояние «play».
    expect(screen.getByRole('button', { name: 'play' })).toBeInTheDocument();
  });
});

describe('список рук', () => {
  it('показывает «рука N из M» и ведёт в реплеер', async () => {
    renderAt('/hands');

    const region = await screen.findByRole('region', { name: 'руки турнира' });
    expect(region).toHaveTextContent('рука 4 из 232');
    expect(region).toHaveTextContent('всего рук: 232');

    const link = screen.getByRole('link', { name: /рука 4 из 232/ });
    expect(link).toHaveAttribute('href', '/hands/1041');
  });

  it('строка списка без hand_index говорит «рука без номера»', async () => {
    const firstItem = list.items[0];
    if (firstItem === undefined) throw new Error('в dev-фикстуре нет строк списка');
    vi.spyOn(replayApi, 'listHands').mockResolvedValue({
      total: 1,
      items: [{ ...firstItem, hand_index: null }],
    });

    renderAt('/hands');

    expect(await screen.findByText('рука без номера')).toBeInTheDocument();
  });

  it('пустой турнир: «рук пока нет» и откуда они берутся', async () => {
    renderAt('/hands?tournament_id=18');

    expect(await screen.findByText('рук пока нет')).toBeInTheDocument();
    expect(screen.getByText(/Руки появляются после нормализации/)).toBeInTheDocument();
  });

  it('ошибка списка: текст и повтор', async () => {
    vi.spyOn(replayApi, 'listHands').mockRejectedValue(
      new ReplayApiError('network', 'нет сети'),
    );

    renderAt('/hands');

    expect(await screen.findByText('нет связи с API')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'повторить' })).toBeInTheDocument();
  });

  it('загрузка турниров: скелетон', async () => {
    vi.spyOn(replayApi, 'listTournaments').mockReturnValue(
      new Promise(() => undefined),
    );

    renderAt('/hands');

    expect(await screen.findByText('загружаем список турниров')).toBeInTheDocument();
  });
});
