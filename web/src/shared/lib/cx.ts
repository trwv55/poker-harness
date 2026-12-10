/** Классы без зависимостей: строка из имён, пустые отбрасываются. */
export function cx(...values: ReadonlyArray<string | false | null | undefined>): string {
  return values.filter((value): value is string => typeof value === 'string' && value !== '').join(' ');
}
