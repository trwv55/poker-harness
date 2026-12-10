import type {
  ReplayAnalysis,
  ReplayPoint,
  SpotKind,
  ValidationStatus,
  Zone,
} from '@/shared/api';
import { Button, Chip } from '@/shared/ui';

import styles from './DecisionPanel.module.css';

const ZONE_LABEL: Record<Zone, string> = {
  strict: 'строгая зона',
  assuming: 'зона с допущением',
};

const SPOT_LABEL: Record<SpotKind, string> = {
  pushfold_unopened: 'пуш-фолд, никто не открывал',
  pushfold_facing_shove: 'пуш-фолд против олл-ина',
  open_chart: 'открытие по чарту',
  preflop_other: 'префлоп вне чарта',
  postflop: 'постфлоп',
};

const VALIDATION_NOTE: Record<ValidationStatus, string | null> = {
  pass: null,
  escalate: 'раздача проверена не полностью',
  reject: 'раздача не прошла проверку',
};

export interface DecisionPanelProps {
  point: ReplayPoint | null;
  analysis: ReplayAnalysis;
  validation: ValidationStatus;
  onClose: () => void;
}

/**
 * Панель решения героя (§7.3). Открывается на кадре с `hero_dp_index`; если
 * разбора нет — говорит «разбора нет» и не притворяется цифрами. Все значения
 * берутся из `ReplayView.points` как есть.
 */
export function DecisionPanel({ point, analysis, validation, onClose }: DecisionPanelProps) {
  const validationNote = VALIDATION_NOTE[validation];

  return (
    <aside className={styles.panel} aria-label="разбор решения героя">
      <header className={styles.header}>
        <h2 className={styles.title}>решение героя</h2>
        {/* Закрывать нечего, когда панель — это честное «разбора нет». */}
        {point === null ? null : (
          <Button
            variant="ghost"
            onClick={onClose}
            aria-label="закрыть панель разбора"
            className={styles.close}
          >
            закрыть
          </Button>
        )}
      </header>

      {!analysis.available ? (
        <div className={styles.empty}>
          <p className={styles.emptyTitle}>разбора нет</p>
          <p className={styles.emptyText}>
            руку сохранили, но ядро её не разбирало. Реплеер доступен, оценки решения в BB нет.
          </p>
        </div>
      ) : point === null ? (
        <div className={styles.empty}>
          <p className={styles.emptyTitle}>на этом кадре решения героя нет</p>
          <p className={styles.emptyText}>
            панель открывается на кадре, для которого движок построил точку решения.
          </p>
        </div>
      ) : (
        <div className={styles.body}>
          <dl className={styles.rows}>
            <div className={styles.row}>
              <dt>сыграно</dt>
              <dd>{point.action_taken}</dd>
            </div>
            <div className={styles.row}>
              <dt>лучше</dt>
              <dd>{point.best_action ?? 'не названо'}</dd>
            </div>
            <div className={styles.row}>
              <dt>цена ошибки</dt>
              <dd>
                {point.ev_diff_bb === null ? (
                  <span className={styles.muted}>не измерена</span>
                ) : (
                  <Chip bb={point.ev_diff_bb} />
                )}
              </dd>
            </div>
            <div className={styles.row}>
              <dt>зона</dt>
              <dd>{ZONE_LABEL[point.zone]}</dd>
            </div>
            <div className={styles.row}>
              <dt>спот</dt>
              <dd>{SPOT_LABEL[point.spot]}</dd>
            </div>
          </dl>

          {point.assumption === null ? null : (
            <section className={styles.section} aria-label="допущение">
              <h3 className={styles.sectionTitle}>допущение</h3>
              <p className={styles.text}>{point.assumption}</p>
            </section>
          )}

          <section className={styles.section} aria-label="условия точки">
            <h3 className={styles.sectionTitle}>условия точки</h3>
            <dl className={styles.rows}>
              {point.conditions.position === null ? null : (
                <div className={styles.row}>
                  <dt>позиция</dt>
                  <dd>{point.conditions.position}</dd>
                </div>
              )}
              {point.conditions.pot_before_bb === null ? null : (
                <div className={styles.row}>
                  <dt>банк к решению</dt>
                  <dd>
                    <Chip bb={point.conditions.pot_before_bb} />
                  </dd>
                </div>
              )}
              {point.conditions.to_call_bb === null ? null : (
                <div className={styles.row}>
                  <dt>до колла</dt>
                  <dd>
                    <Chip bb={point.conditions.to_call_bb} />
                  </dd>
                </div>
              )}
              {point.conditions.eff_stack_bb === null ? null : (
                <div className={styles.row}>
                  <dt>эффективный стек</dt>
                  <dd>
                    <Chip bb={point.conditions.eff_stack_bb} />
                  </dd>
                </div>
              )}
              {point.conditions.spr === null ? null : (
                <div className={styles.row}>
                  <dt>SPR</dt>
                  <dd className={styles.mono}>{point.conditions.spr}</dd>
                </div>
              )}
            </dl>
          </section>

          {point.tools.length === 0 ? null : (
            <section className={styles.section} aria-label="инструменты расчёта">
              <h3 className={styles.sectionTitle}>инструменты</h3>
              <ul className={styles.tools}>
                {point.tools.map((tool) => (
                  <li key={tool} className={styles.tool}>
                    {tool}
                  </li>
                ))}
              </ul>
            </section>
          )}

          {point.mismatch === true ? (
            <p className={styles.mismatch}>вердикт по чарту расходится с линией руки</p>
          ) : null}

          {analysis.total_ev_loss_bb === null ? null : (
            <footer className={styles.footer}>
              <span>цена руки</span>
              <Chip bb={analysis.total_ev_loss_bb} />
            </footer>
          )}
        </div>
      )}

      {validationNote === null ? null : <p className={styles.validationNote}>{validationNote}</p>}
    </aside>
  );
}
