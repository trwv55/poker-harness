import styles from './Skeleton.module.css';

export interface SkeletonProps {
  /** Текст для скринридера: «загружаем стол», «загружаем список рук». */
  label: string;
  rows?: number;
}

/** Скелетон состояния «загрузка» (§7). Контролы в это время заблокированы. */
export function Skeleton({ label, rows = 3 }: SkeletonProps) {
  return (
    <div className={styles.wrapper} role="status" aria-live="polite">
      <span className="visually-hidden">{label}</span>
      {Array.from({ length: rows }, (_, index) => (
        <div key={index} className={styles.row} aria-hidden="true" />
      ))}
    </div>
  );
}
