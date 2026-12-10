# Реплеер рук — веб-экран

SPA по спеке [`docs/superpowers/specs/2026-12-09-replayer-web-spec.md`](../docs/superpowers/specs/2026-12-09-replayer-web-spec.md).
Показывает пошаговый реплей сыгранной руки и панель решения героя. **Ни одного
арифметического действия над деньгами:** BB приходят готовыми строками, фишки —
числами, «BB» — статичная подпись в вёрстке.

## Запуск

```bash
# из каталога web/
pnpm install
cp .env.example .env        # VITE_USE_FIXTURES=1 — режим фикстур
pnpm dev                    # http://localhost:5173/hands
```

Живой API (после появления `harness/api`):

```bash
VITE_USE_FIXTURES=0 pnpm dev   # /api проксируется на http://127.0.0.1:8017
```

Проверки:

```bash
pnpm typecheck   # tsc --noEmit, strict + noUncheckedIndexedAccess
pnpm lint        # eslint, включая jsx-a11y и react-hooks
pnpm test        # vitest: контракт, адаптер, автомат шагов, экран, FSD-границы, контраст
pnpm build       # tsc --noEmit && vite build
```

## Маршруты

| адрес | что это |
|---|---|
| `/` | редирект на `/hands` |
| `/hands` | список рук турнира: «рука N из M», карты героя, итог, есть ли разбор |
| `/hands/:handId` | реплеер руки |
| `/hands/:handId?step=4` | реплеер сразу на кадре 4 (нумерация кадров с 0, как `frames[].step`) |

Клавиатура: `Space` — play/pause, `←`/`→` — шаг, `Home`/`End` — начало/конец,
`Esc` — закрыть панель разбора. Фокус видимый, кадры-шаги не перехватывают
`Space` у сфокусированных кнопок.

## Данные и фикстуры

Один адаптер — `src/shared/api`. Режим задаётся `VITE_USE_FIXTURES`:

- `VITE_USE_FIXTURES=1` — фикстуры. Источник (`VITE_FIXTURE_SOURCE`):
  - `auto` (по умолчанию) — `web/fixtures/*.json`, если там есть хотя бы один
    реплеер, иначе `dev-fixtures`;
  - `web-fixtures` — только каталог генератора `scripts/replay_fixtures.py`
    (этот каталог принадлежит генератору, код фронтенда в него не пишет);
  - `dev-fixtures` — собственный пример `src/shared/api/dev-fixtures.ts`.
- иначе — живой API: `/api/hands`, `/api/hands/{id}`, `/api/tournaments` через
  Vite-прокси (§5), `VITE_API_BASE_URL` переопределяет базу.

Контекст списка на экране реплеера: у руки из HH — `tournament_id`, у
скриншотной руки `tournament_id = null`, и «рука k из M» с соседями даёт
`session_id` (`GET /api/hands?session_id=`). Если номера нет (`hand_index: null`,
старые руки), счётчик говорит «рука без номера», а не выдумывает «руку 1».

Форма файла фикстуры распознаётся по содержимому, а не по имени: реплеер —
объект с `hand` и `frames`, список рук — с `items[].hand_id`, список турниров — с
`items[].hands_total`, кейс ошибки — с `hand_id` и `error`. `manifest.json`
пропускается как метаданные.

### Какие состояния где смотреть

| состояние §7 | на чём открыть |
|---|---|
| успех, разбор есть | `web/fixtures`: `/hands/1041` (рука HH с панелью) |
| рука без разбора | `/hands/1042` |
| `escalate` (скриншот, скрытые карты) | `/hands/1043`, `/hands/1046` |
| `reject` | `/hands/1044` |
| пустой турнир | только `VITE_FIXTURE_SOURCE=dev-fixtures`: `/hands?tournament_id=18` |
| ошибка API + повтор | `dev-fixtures`: `/hands/999002` (not_found), сеть — отключив API |
| «нет кадров» (`no_enriched`) | `dev-fixtures`: `/hands/999001` |
| загрузка | любая рука при задержке сети (скелетон, контролы заблокированы) |

Генератор не выпускает ошибки и пустые турниры: это его набор кейсов, а не
пробел экрана. Тесты покрывают все состояния на обоих наборах
(`tests/screens.test.tsx`, `tests/generator-fixtures.test.tsx`).

## Структура (FSD)

```
src/
  app/          роуты, оболочка, глобальные стили
  pages/hand-list, pages/hand-replay
  widgets/replay-table, control-bar, decision-panel
  features/step-through   автомат шагов, клавиатура, автопауза
  entities/hand           карты, места, теги действий, селекторы
  shared/api              контракт (zod), адаптер, фикстуры, ошибки
  shared/ui               Button, Chip, Banner, Progress, Skeleton, StatusMessage
  shared/lib              загрузка с повтором, тексты ошибок, cx
```

Правила слоёв проверяются механически (`tests/boundaries.test.ts`): импорт из
верхнего слоя в нижний и глубокий импорт мимо публичного `index.ts` ломают тест.

## Деньги

- Все величины приходят двумя формами: `*_chips` (int) и `*_bb` (готовая
  строка, знак — типографский минус U+2212, плюс ставит код).
- Интерфейс не складывает, не делит и не округляет. Единственная производная
  величина — номер руки `hand_index + 1` (спека §2) и счётчики кадров.
- `tests/money.test.tsx` статически ищет арифметику над `*_bb` и проверяет, что
  `Chip` показывает строку как есть.

## Токены и макет

Токены — `src/shared/ui/tokens.css`. **Значения там не финальные:** фрейм Penpot
«Реплеер · минимал» (`5572cac0-dab2-804c-8009-120c531486e1`, страница `AB ·
v4-pro`) на момент этой итерации был недоступен (MCP-мост Penpot не
инициализирован). Имена переменных семантические, композиция черновая; замена
значений из макета не требует правок компонентов. Заглушки подобраны так, чтобы
контраст текста уже был ≥ 4.5:1 — это проверяет `tests/contrast.test.ts`.
