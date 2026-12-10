import { Link, useSearchParams } from 'react-router-dom';

import { Card, displayHandNumber, streetLabel } from '@/entities/hand';
import {
  replayApi,
  type HandList,
  type TournamentItem,
  type ValidationStatus,
} from '@/shared/api';
import { errorCopy, useAsyncResource } from '@/shared/lib';
import { Chip, Skeleton, StatusMessage, Button } from '@/shared/ui';

import styles from './HandListPage.module.css';

const LIST_LIMIT = 200;

const VALIDATION_LABEL: Record<ValidationStatus, string> = {
  pass: 'проверена',
  escalate: 'проверена не полностью',
  reject: 'не прошла проверку',
};

/**
 * Список рук турнира (§7.5): «рука N из M», карты героя, итог, есть ли разбор.
 * Нужен для входа без бота и для перехода между руками.
 */
export function HandListPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const tournamentsResource = useAsyncResource(() => replayApi.listTournaments(), 'tournaments');

  const tournaments =
    tournamentsResource.state.status === 'success' ? tournamentsResource.state.data.items : null;

  const requested = Number.parseInt(searchParams.get('tournament_id') ?? '', 10);
  /**
   * Без `tournament_id` открываем турнир с наибольшим числом рук, а не первый
   * из ответа: API отдаёт турниры по убыванию id, и самый новый часто содержит
   * одну-две руки — список выглядел бы пустым при 414 руках в базе.
   */
  const defaultTournament = tournaments?.reduce<TournamentItem | null>(
    (best, tournament) =>
      best === null || tournament.hands_total > best.hands_total ? tournament : best,
    null,
  );
  const selectedId =
    Number.isInteger(requested) && requested > 0
      ? requested
      : (defaultTournament?.id ?? tournaments?.[0]?.id ?? null);

  const handsResource = useAsyncResource<HandList>(
    () =>
      selectedId === null
        ? Promise.resolve({ total: 0, items: [] })
        : replayApi.listHands({ tournamentId: selectedId, limit: LIST_LIMIT }),
    `hands:${selectedId ?? 'none'}`,
  );

  const selectTournament = (id: number) => {
    setSearchParams(
      (previous) => {
        const next = new URLSearchParams(previous);
        next.set('tournament_id', String(id));
        return next;
      },
      { replace: true },
    );
  };

  return (
    <main className={styles.page} id="main">
      <header className={styles.pageHeader}>
        <h1 className={styles.pageTitle}>руки турнира</h1>
        <p className={styles.pageHint}>
          реплеер открывается по руке; вход без бота — этот список
        </p>
      </header>

      {tournamentsResource.state.status === 'loading' ? (
        <Skeleton label="загружаем список турниров" rows={3} />
      ) : tournamentsResource.state.status === 'error' ? (
        <StatusMessage
          title={errorCopy(tournamentsResource.state.error).title}
          text={errorCopy(tournamentsResource.state.error).text}
          tone="danger"
          action={
            <>
              <Button variant="secondary" onClick={tournamentsResource.reload}>
                повторить
              </Button>
              <Link to="/hands">к списку рук</Link>
            </>
          }
        />
      ) : (
        <>
          {tournaments === null || tournaments.length === 0 ? (
            <StatusMessage
              title="рук пока нет"
              text="Нет ни одного турнира: руки появляются после нормализации файла HH воркером; для скринов — через станцию чтения."
            />
          ) : (
            <>
              <TournamentPicker
                tournaments={tournaments}
                selectedId={selectedId}
                onSelect={selectTournament}
              />

              {handsResource.state.status === 'loading' ? (
                <Skeleton label="загружаем руки турнира" rows={4} />
              ) : handsResource.state.status === 'error' ? (
                <StatusMessage
                  title={errorCopy(handsResource.state.error).title}
                  text={errorCopy(handsResource.state.error).text}
                  tone="danger"
                  action={
                    <Button variant="secondary" onClick={handsResource.reload}>
                      повторить
                    </Button>
                  }
                />
              ) : handsResource.state.data.items.length === 0 ? (
                <StatusMessage
                  title="рук пока нет"
                  text="У этого турнира нет разобранных рук. Руки появляются после нормализации файла HH воркером; пустой список — состояние данных, не ошибка загрузки."
                />
              ) : (
                <HandListBlock list={handsResource.state.data} />
              )}
            </>
          )}
        </>
      )}
    </main>
  );
}

interface TournamentPickerProps {
  tournaments: readonly TournamentItem[];
  selectedId: number | null;
  onSelect: (id: number) => void;
}

function TournamentPicker({ tournaments, selectedId, onSelect }: TournamentPickerProps) {
  if (tournaments.length <= 1) return null;

  return (
    <nav className={styles.tournaments} aria-label="турниры">
      <h2 className={styles.sectionTitle}>турниры</h2>
      <ul className={styles.tournamentList}>
        {tournaments.map((tournament) => (
          <li key={tournament.id}>
            <button
              type="button"
              className={styles.tournamentButton}
              aria-pressed={tournament.id === selectedId}
              onClick={() => {
                onSelect(tournament.id);
              }}
            >
              турнир <span className={styles.numeric}>{tournament.id}</span>
              <span className={styles.tournamentMeta}>
                рук: <span className={styles.numeric}>{tournament.hands_total}</span>
              </span>
            </button>
          </li>
        ))}
      </ul>
    </nav>
  );
}

function HandListBlock({ list }: { list: HandList }) {
  return (
    <section className={styles.listSection} aria-label="руки турнира">
      <div className={styles.listHeader}>
        <h2 className={styles.sectionTitle}>руки</h2>
        <p className={styles.total}>
          всего рук: <span className={styles.numeric}>{list.total}</span>
        </p>
      </div>

      {list.items.length < list.total ? (
        <p className={styles.note}>
          показаны первые <span className={styles.numeric}>{list.items.length}</span> из{' '}
          <span className={styles.numeric}>{list.total}</span>: постраничный список вне v1
        </p>
      ) : null}

      <ol className={styles.handList}>
        {list.items.map((item) => {
          const number = displayHandNumber(item);
          return (
          <li key={item.hand_id} className={styles.handRow}>
            <Link className={styles.handLink} to={`/hands/${item.hand_id}`}>
              <span className={styles.handNumber}>
                {number === null ? (
                  'рука без номера'
                ) : (
                  <>
                    рука <span className={styles.numeric}>{number}</span> из{' '}
                    <span className={styles.numeric}>{list.total}</span>
                  </>
                )}
              </span>

              <span className={styles.handCards} role="group" aria-label="карты героя">
                {item.hero_cards.length === 0 ? (
                  <span className={styles.muted}>карты не переданы</span>
                ) : (
                  item.hero_cards.map((code) => <Card key={code} code={code} size="sm" />)
                )}
              </span>

              <span className={styles.handMeta}>
                <span>{item.hero_position ?? 'позиция неизвестна'}</span>
                {item.street_reached === null ? null : (
                  <span className={styles.muted}>до {streetLabel(item.street_reached)}</span>
                )}
                {item.pot_bb === null ? null : (
                  <span className={styles.amount}>
                    банк <Chip bb={item.pot_bb} size="sm" />
                  </span>
                )}
                {item.hero_delta_bb === null ? null : (
                  <span className={styles.amount}>
                    итог <Chip bb={item.hero_delta_bb} size="sm" />
                  </span>
                )}
              </span>

              <span className={styles.badges}>
                {item.validation === null ? (
                  <span className={styles.badgeMuted}>статус не передан</span>
                ) : (
                  <span className={styles.badge} data-validation={item.validation}>
                    {VALIDATION_LABEL[item.validation]}
                  </span>
                )}
                {item.analyzed ? (
                  <span className={styles.badge} data-analysis="yes">
                    разбор есть
                  </span>
                ) : (
                  <span className={styles.badgeMuted}>без разбора</span>
                )}
                {item.hidden_opponent_cards ? (
                  <span className={styles.badgeMuted}>карты оппонентов скрыты</span>
                ) : null}
                {item.provenance === 'screenshot' ? (
                  <span className={styles.badgeMuted}>скриншот</span>
                ) : null}
              </span>
            </Link>
          </li>
          );
        })}
      </ol>
    </section>
  );
}
