import type { ButtonHTMLAttributes } from 'react';

import { cx } from '@/shared/lib';

import styles from './Button.module.css';

type Variant = 'primary' | 'secondary' | 'ghost';
type Size = 'md' | 'lg';

export interface ButtonProps extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: Variant;
  size?: Size;
}

/**
 * Кнопка. Язык макета: белая карточка с обводкой #D8D6CF и радиусом 4,
 * `primary` — ink-заливка (так в макете нарисован play). Высота 40 — как у
 * квадратных контролов фрейма.
 */
export function Button({
  variant = 'secondary',
  size = 'md',
  type = 'button',
  className,
  ...rest
}: ButtonProps) {
  return (
    <button
      {...rest}
      type={type}
      className={cx(styles.button, styles[variant], styles[size], className)}
    />
  );
}
