import { useCallback, useEffect, useState } from 'react';
import { Link, useParams, useSearchParams } from 'react-router-dom';

import {
  displayHandNumber,
  findHandListItem,
  isRejected,
  neighbourHands,
  streetLabel,
} from '@/entities/hand';
import { useReplayPlayback } from '@/features/step-through';
import { ReplayApiError, replayApi, type HandList, type ReplayView } from '@/shared/api';
import { cx, errorCopy, useAsyncResource } from '@/shared/lib';
import { Banner, Button, Skeleton, StatusMessage } from '@/shared/ui';
import { ControlBar } from '@/widgets/control-bar';
import { DecisionPanel } from '@/widgets/decision-panel';
import { ReplayTable } from '@/widgets/replay-table';

import styles from './HandReplayPage.module.css';

/**
 * Список нужен для счётчика «рука N из M» и соседей по контуру руки (§7.5).
 * Пагинация в v1 не нужна — берём страницу с запасом и не притворяемся, что
 * видим весь турнир: `total` приходит из ответа.
 */
const LIST_LIMIT = 500;

function parseStepParam(value: string | null): number {
  if (value === null) return 0;
  const parsed = Number.parseInt(value, 10);
  return Number.isInteger(parsed) && parsed >= 0 ? parsed : 0;
}

function metaLine(view: ReplayView): string | null {
  const parts: string[] = [];
  if (view.hand.level !== null) parts.push(`уровень ${view.hand.level}`);
  if (view.hand.sb !== null && view.hand.bb !== null) {
    parts.push(`блайнды ${view.hand.sb} / ${view.hand.bb}`);
  }
  if (view.hand.ante !== null) parts.push(`анте ${view.hand.ante}`);
  return parts.length === 0 ? null : parts.join(' · ');
}

function sourceLine(view: ReplayView): string {
  return `источник: ${view.hand.provenance === 'hand_history' ? 'файл HH' : 'скриншот таблицы рук'}`;
}

const noop = () => {
  /* контролы заблокированы в состоянии загрузки */
};

interface PageHeaderProps {
  street: string;
  meta: string | null;
  stepNumber: number | null;
  stepTotal: number | null;
  source: string | null;
  handNo: string | null;
}

/**
 * Шапка из макета: улица 15/600 слева. Всё остальное — расширение того же
 * языка: метаданные раздачи 12/400 серым под улицей, справа счётчик шага
 * «действие k из N» (§7.2 — отдельно от «рука N из M»), источник и номер руки.
 */
function PageHeader({ street, meta, stepNumber, stepTotal, source, handNo }: PageHeaderProps) {
  return (
    <header className={styles.pageHeader}>
      <div className={styles.headerLeft}>
        <h1 className={styles.street}>{street}</h1>
        {meta === null ? null : <p className={styles.meta}>{meta}</p>}
      </div>

      <div className={styles.headerRight}>
        {stepNumber === null || stepTotal === null ? null : (
          <div className={styles.stepGroup} role="group" aria-label="шаг реплеера" aria-live="polite">
            <span>действие</span>{' '}
            <span className={styles.stepNumber}>{stepNumber}</span>{' '}
            <span>из</span>{' '}
            <span className={styles.stepNumber}>{stepTotal}</span>
          </div>
        )}
        {source === null && handNo === null ? null : (
          <p className={styles.source}>
            {handNo === null ? null : <span className={styles.sourceHand}>{handNo}</span>}
            {handNo !== null && source !== null ? ' · ' : null}
            {source}
          </p>
        )}
      </div>
    </header>
  );
}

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
      {state.status === 'loading' ? (
        <>
          <PageHeader
            street="реплеер"
            meta={null}
            stepNumber={null}
            stepTotal={null}
            source={null}
            handNo={null}
          />
          <Skeleton label="загружаем стол" rows={3} />
          <div className={styles.controls}>
            <ControlBar
              frameCount={0}
              playing={false}
              speed={1}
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
        </>
      ) : state.status === 'error' ? (
        <>
          <PageHeader
            street="реплеер"
            meta={null}
            stepNumber={null}
            stepTotal={null}
            source={null}
            handNo={null}
          />
          <div className={styles.stateBlock}>
            <ErrorState error={state.error} onRetry={reload} backTo={tournamentLink} />
          </div>
        </>
      ) : state.data.frames.length === 0 ? (
        <>
          <PageHeader
            street="реплеер"
            meta={null}
            stepNumber={null}
            stepTotal={null}
            source={sourceLine(state.data)}
            handNo={state.data.hand.hand_no}
          />
          <div className={styles.stateBlock}>
            <NoFramesState backTo={tournamentLink} handNo={state.data.hand.hand_no} />
          </div>
        </>
      ) : (
        <ReplayScreen
          key={state.data.hand.hand_id}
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

  const rejected = isRejected(view);
  const bannerShown = rejected || view.status.validation === 'escalate' || view.status.not_checked.length > 0;
  const decisionFrame = playback.point !== null;
  /**
   * Панель — нижний лист поверх сцены (спека §7.3: «справа/снизу»). Страница
   * при этом не растёт и не прокручивается: стол, места, контролы и прогресс
   * остаются на месте из фрейма, лист ложится поверх нижней части экрана и
   * прокручивается внутри себя. «Разбора нет» тоже лист, но закрываемый, чтобы
   * контролы были доступны.
   */
  const [panelDismissed, setPanelDismissed] = useState(false);
  const { closePanel: closeDecisionPanel, openPanel: openDecisionPanel } = playback;
  const panelVisible = !rejected && (decisionFrame ? playback.panelOpen : !panelDismissed && !view.analysis.available);
  const panelReopen = !rejected && (decisionFrame ? !playback.panelOpen : panelDismissed);
  const closePanel = useCallback(() => {
    if (decisionFrame) closeDecisionPanel();
    else setPanelDismissed(true);
  }, [decisionFrame, closeDecisionPanel]);
  const reopenPanel = useCallback(() => {
    if (decisionFrame) openDecisionPanel();
    else setPanelDismissed(false);
  }, [decisionFrame, openDecisionPanel]);

  const frame = playback.frame;
  if (frame === null) {
    return <NoFramesState backTo="/hands" handNo={view.hand.hand_no} />;
  }

  const escalated = view.status.validation === 'escalate';
  // Причина вердикта: `reasons` (проверка не сошлась) и структурные списки
  // `illegal_actions`/`forfeits`. Складываем только массивы строк, не деньги.
  const rejectReasons = [
    ...view.status.reasons,
    ...view.status.illegal_actions,
    ...view.status.forfeits,
  ];
  const unchecked = view.status.not_checked;

  return (
    <>
      <PageHeader
        street={streetLabel(frame.street)}
        meta={metaLine(view)}
        stepNumber={playback.state.step + 1}
        stepTotal={view.frames.length}
        source={sourceLine(view)}
        handNo={view.hand.hand_no}
      />

      {rejected ? (
        <div className={styles.bannerSlot}>
          <Banner
            tone="danger"
            title="раздача не прошла проверку"
            items={rejectReasons}
            className={styles.banner}
          />
        </div>
      ) : escalated ? (
        <div className={styles.bannerSlot}>
          <Banner
            tone="warning"
            title="раздача проверена не полностью"
            items={[...unchecked, ...rejectReasons]}
            className={styles.banner}
          />
        </div>
      ) : unchecked.length > 0 ? (
        <div className={styles.bannerSlot}>
          <Banner
            tone="info"
            title="есть непроверенные пункты"
            items={unchecked}
            className={styles.banner}
          />
        </div>
      ) : null}

      <ReplayTable
        view={view}
        frame={frame}
        compact={bannerShown}
        className={bannerShown ? styles.tableWithBanner : undefined}
      />

      <div className={styles.controls}>
        <ControlBar
          frameCount={view.frames.length}
          playing={playback.state.playing}
          speed={playback.state.speed}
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
          leading={
            <nav className={styles.handNav} aria-label="соседние руки турнира">
              <Link className={styles.navLink} to={tournamentLinkFor(view)}>
                к списку рук
              </Link>
              {neighbours.previous === null ? (
                <span className={styles.navMuted}>предыдущей руки нет</span>
              ) : (
                <Link className={styles.navLink} to={`/hands/${neighbours.previous.hand_id}`}>
                  ← предыдущая рука
                </Link>
              )}
              {neighbours.next === null ? (
                <span className={styles.navMuted}>следующей руки нет</span>
              ) : (
                <Link className={styles.navLink} to={`/hands/${neighbours.next.hand_id}`}>
                  следующая рука →
                </Link>
              )}
            </nav>
          }
        />
      </div>

      {panelReopen ? (
        <Button variant="secondary" className={styles.panelReopen} onClick={reopenPanel}>
          открыть разбор
        </Button>
      ) : null}

      {panelVisible ? (
        <div className={cx(styles.sheet, !view.analysis.available && styles.sheetCompact)}>
          <DecisionPanel
            point={playback.point}
            analysis={view.analysis}
            validation={view.status.validation}
            onClose={closePanel}
          />
        </div>
      ) : null}

      <p className={cx(styles.hint, bannerShown && styles.hintHidden)}>
        <kbd>Space</kbd> play/pause · <kbd>←</kbd>/<kbd>→</kbd> шаг · <kbd>Home</kbd>/<kbd>End</kbd>{' '}
        начало и конец · <kbd>Esc</kbd> закрыть разбор
      </p>
    </>
  );
}

function tournamentLinkFor(view: ReplayView): string {
  return view.hand.tournament_id === null ? '/hands' : `/hands?tournament_id=${view.hand.tournament_id}`;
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
      <StatusMessage title={copy.title} text={copy.text} action={action} tone={copy.retryable ? 'danger' : 'neutral'} />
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
