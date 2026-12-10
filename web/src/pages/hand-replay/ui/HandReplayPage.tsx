import { useCallback, useEffect } from 'react';
import { Link, useParams, useSearchParams } from 'react-router-dom';

import {
  displayHandNumber,
  findHandListItem,
  isRejected,
  neighbourHands,
  streetLabel,
} from '@/entities/hand';
import { useReplayPlayback } from '@/features/step-through';
import {
  ReplayApiError,
  replayApi,
  type HandList,
  type ReplayView,
} from '@/shared/api';
import { errorCopy, useAsyncResource } from '@/shared/lib';
import { Banner, Button, Skeleton, StatusMessage } from '@/shared/ui';
import { ControlBar } from '@/widgets/control-bar';
import { DecisionPanel } from '@/widgets/decision-panel';
import { ReplayTable } from '@/widgets/replay-table';

import styles from './HandReplayPage.module.css';

/**
 * Список нужен для счётчика «рука N из M» и соседей по турниру (§7.5).
 * Пагинация в v1 не нужна — берём страницу с запасом и не притворяемся, что
 * видим весь турнир: `total` приходит из ответа.
 */
const LIST_LIMIT = 500;

function parseStepParam(value: string | null): number {
  if (value === null) return 0;
  const parsed = Number.parseInt(value, 10);
  return Number.isInteger(parsed) && parsed >= 0 ? parsed : 0;
}

const noop = () => {
  /* контролы заблокированы в состоянии загрузки */
};

/**
 * Экран реплеера: маршрут `/hands/:handId?step=`.
 * Deep link открывает конкретный кадр; смена кадра пишется в адрес (replace),
 * чтобы ссылку можно было скопировать.
 */
export function HandReplayPage() {
  const { handId: handIdParam } = useParams<{ handId: string }>();
  const handId = Number.parseInt(handIdParam ?? '', 10);
  const validHandId = Number.isInteger(handId) && handId > 0;

  const [searchParams, setSearchParams] = useSearchParams();

  const { state, reload } = useAsyncResource(
    () =>
      validHandId
        ? replayApi.getHand(handId)
        : Promise.reject(new ReplayApiError('bad_request', 'в адресе нет номера руки')),
    `hand:${handIdParam ?? ''}`,
  );

  const writeStep = useCallback(
    (step: number) => {
      setSearchParams(
        (previous) => {
          const next = new URLSearchParams(previous);
          if (next.get('step') === String(step)) return previous;
          next.set('step', String(step));
          return next;
        },
        { replace: true },
      );
    },
    [setSearchParams],
  );

  const tournamentLink =
    state.status === 'success' && state.data.hand.tournament_id !== null
      ? `/hands?tournament_id=${state.data.hand.tournament_id}`
      : '/hands';

  return (
    <main className={styles.page} id="main">
      <header className={styles.pageHeader}>
        <Link className={styles.backLink} to={tournamentLink}>
          ← к списку рук
        </Link>
        <h1 className={styles.pageTitle}>реплеер руки</h1>
      </header>

      {state.status === 'loading' ? (
        <div className={styles.layout}>
          <div className={styles.mainColumn}>
            <Skeleton label="загружаем стол" rows={4} />
            <ControlBar
              frameCount={0}
              step={0}
              playing={false}
              speed={1}
              street="—"
              handNumber={null}
              handTotal={null}
              disabled
              canStepBack={false}
              canStepForward={false}
              onFirst={noop}
              onPrev={noop}
              onToggle={noop}
              onNext={noop}
              onLast={noop}
              onSpeed={noop}
            />
          </div>
        </div>
      ) : state.status === 'error' ? (
        <ErrorState error={state.error} onRetry={reload} backTo={tournamentLink} />
      ) : state.data.frames.length === 0 ? (
        <NoFramesState backTo={tournamentLink} handNo={state.data.hand.hand_no} />
      ) : (
        <ReplayScreen
          view={state.data}
          initialStep={parseStepParam(searchParams.get('step'))}
          onStepChange={writeStep}
        />
      )}
    </main>
  );
}

interface ReplayScreenProps {
  view: ReplayView;
  initialStep: number;
  onStepChange: (step: number) => void;
}

function ReplayScreen({ view, initialStep, onStepChange }: ReplayScreenProps) {
  const playback = useReplayPlayback(view, initialStep);
  const tournamentId = view.hand.tournament_id;
  const sessionId = view.hand.session_id;

  /**
   * Контекст списка: турнир у руки из HH, сессия — у скриншота (§5,
   * `HandView`). Нет ни того, ни другого — руки нет в списке, и счётчик
   * говорит только известный номер.
   */
  const { state: listState } = useAsyncResource<HandList | null>(
    () => {
      if (tournamentId !== null) {
        return replayApi.listHands({ tournamentId, limit: LIST_LIMIT });
      }
      if (sessionId !== null) {
        return replayApi.listHands({ sessionId, limit: LIST_LIMIT });
      }
      return Promise.resolve(null);
    },
    `list:${tournamentId ?? '-'}:${sessionId ?? '-'}`,
  );

  const list = listState.status === 'success' ? listState.data : null;
  const items = list?.items ?? [];
  const item = findHandListItem(items, view.hand.hand_id);
  const handNumber = item !== null ? displayHandNumber(item) : displayHandNumber(view.hand);
  const handTotal = list?.total ?? null;
  const neighbours = neighbourHands(items, view.hand.hand_id);

  const currentStep = playback.state.step;
  useEffect(() => {
    onStepChange(currentStep);
  }, [currentStep, onStepChange]);

  const frame = playback.frame;
  if (frame === null) {
    return <NoFramesState backTo="/hands" handNo={view.hand.hand_no} />;
  }

  const rejected = isRejected(view);
  const escalated = view.status.validation === 'escalate';
  // Причина вердикта: `reasons` (проверка не сошлась) и структурные списки
  // `illegal_actions`/`forfeits`. Складываем только массивы строк, не деньги.
  const rejectReasons = [
    ...view.status.reasons,
    ...view.status.illegal_actions,
    ...view.status.forfeits,
  ];
  const unchecked = view.status.not_checked;
  const panelClosed = playback.point !== null && !playback.panelOpen;

  return (
    <div className={styles.layout}>
      <div className={styles.mainColumn}>
        {rejected ? (
          <Banner
            tone="danger"
            title="раздача не прошла проверку"
            items={rejectReasons}
            className={styles.banner}
          >
            Реплеер остаётся доступным, разбор решения не показывается.
          </Banner>
        ) : escalated ? (
          <Banner
            tone="warning"
            title="раздача проверена не полностью"
            items={[...unchecked, ...rejectReasons]}
            className={styles.banner}
          >
            Проверки, которые не из чего выполнить, названы поимённо — молчаливого «всё хорошо»
            здесь нет.
          </Banner>
        ) : unchecked.length > 0 ? (
          <Banner
            tone="info"
            title="есть непроверенные пункты"
            items={unchecked}
            className={styles.banner}
          >
            Карты оппонентов скрыты источником или вскрытие решено на доукомплектованных картах:
            эти проверки выполнить не из чего.
          </Banner>
        ) : null}

        <div className={styles.handNavRow}>
          <nav className={styles.handNav} aria-label="соседние руки турнира">
            {neighbours.previous === null ? (
              <span className={styles.handNavMuted}>предыдущей руки нет</span>
            ) : (
              <Link to={`/hands/${neighbours.previous.hand_id}`}>← предыдущая рука</Link>
            )}
            {neighbours.next === null ? (
              <span className={styles.handNavMuted}>следующей руки нет</span>
            ) : (
              <Link to={`/hands/${neighbours.next.hand_id}`}>следующая рука →</Link>
            )}
          </nav>
          <p className={styles.source}>
            {`источник: ${view.hand.provenance === 'hand_history' ? 'файл HH' : 'скриншот таблицы рук'}`}
          </p>
        </div>

        <ReplayTable view={view} frame={frame} />

        <ControlBar
          frameCount={view.frames.length}
          step={playback.state.step}
          playing={playback.state.playing}
          speed={playback.state.speed}
          street={streetLabel(frame.street)}
          handNumber={handNumber}
          handTotal={handTotal}
          canStepBack={playback.canStepBack}
          canStepForward={playback.canStepForward}
          onFirst={playback.goFirst}
          onPrev={playback.stepBack}
          onToggle={playback.toggle}
          onNext={playback.stepForward}
          onLast={playback.goLast}
          onSpeed={playback.setSpeed}
        />

        <p className={styles.hint}>
          клавиатура: <kbd>Space</kbd> play/pause, <kbd>←</kbd>/<kbd>→</kbd> шаг,{' '}
          <kbd>Home</kbd>/<kbd>End</kbd> начало и конец, <kbd>Esc</kbd> закрыть разбор
        </p>
      </div>

      <div className={styles.sideColumn}>
        {rejected ? null : panelClosed ? (
          <Button variant="secondary" onClick={playback.openPanel}>
            открыть разбор
          </Button>
        ) : (
          <DecisionPanel
            point={playback.point}
            analysis={view.analysis}
            validation={view.status.validation}
            onClose={playback.closePanel}
          />
        )}
      </div>
    </div>
  );
}

interface ErrorStateProps {
  error: ReplayApiError;
  onRetry: () => void;
  backTo: string;
}

function ErrorState({ error, onRetry, backTo }: ErrorStateProps) {
  const copy = errorCopy(error);
  const action = (
    <>
      {copy.retryable ? (
        <Button variant="secondary" onClick={onRetry}>
          повторить
        </Button>
      ) : null}
      <Link to={backTo}>к списку рук</Link>
    </>
  );

  return (
    <>
      <StatusMessage
        title={copy.title}
        text={copy.text}
        action={action}
        tone={copy.retryable ? 'danger' : 'neutral'}
      />
      {import.meta.env.DEV && error.detail !== null ? (
        <p className={styles.devDetail}>контракт: {error.detail}</p>
      ) : null}
    </>
  );
}

function NoFramesState({ backTo, handNo }: { backTo: string; handNo: string }) {
  return (
    <StatusMessage
      title="кадров нет — реплеер недоступен"
      text={`Рука ${handNo} сохранена, но кадры не собраны: enriched-чекпоинт не пройден. Это состояние данных, а не ошибка загрузки.`}
      action={<Link to={backTo}>к списку рук</Link>}
    />
  );
}
