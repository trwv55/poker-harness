"""Зона доверия ВСЕЙ руки — одно правило на воркер и на API реплеера.

Правило жило приватной функцией `worker.pipeline._hand_zone`, но у него появился
второй читатель: `GET /api/hands/{id}` собирает `ReplayView` через чистый
`presentation.replay_view.replay_view`, а тот получает зону аргументом, чтобы не
завести вторую формулировку (спека `docs/superpowers/specs/2026-12-09-replayer-web-spec.md`,
§4.2 и открытый вопрос §13.4). Две копии правила развели бы две подписи одного
разбора: статус-строку бота и панель экрана.

Модуль чист по правилу зависимостей CLAUDE.md: вход — `AnalysisResult` (и список
непроверенных проверок), выход — `Zone | None`. Ни БД, ни HTTP, ни движка.
"""

from __future__ import annotations

from collections.abc import Sequence

from harness.contracts import AnalysisResult, Zone, is_judged

__all__ = ["hand_zone"]


def hand_zone(result: AnalysisResult, not_checked: Sequence[str] = ()) -> Zone | None:
    """Зона доверия ВСЕЙ руки — из всех точек с названной линией, консервативно.

    Два правила, оба из CLAUDE.md («`strict` — только когда вывод не опирается на
    угаданный диапазон»):

    * вывода нет вовсе — зоны нет, `None`. Иначе игрок получал бы самую
      уверенную подпись продукта под разбором, в котором вывода не было;
    * есть хоть одна точка `assuming` — вся рука `assuming`. Раньше зона бралась
      у ПЕРВОЙ точки `ranked`, поэтому шапка «зона: строго» могла стоять над
      строками, каждая из которых помечена «(по модели диапазонов)». Слабейшее
      звено определяет, чему можно верить, — не самое дорогое.

    Считаются точки, У КОТОРЫХ ЕСТЬ ВЫВОД: судимые (`is_judged` — они же
    `ranked`) плюс те, что цены не несут, но называют лучшую линию, — риверная
    точка с доказанным фолдом
    (`test_a_proven_river_fold_puts_its_zone_in_the_status_line`). Печатаются
    при этом ВСЕ точки раздачи: у точки без вывода зона и не показывается, и в
    подпись руки не идёт.

    Тот же ответ, что давала прежняя приватная функция воркера, держит
    `tests/test_api.py::test_the_worker_and_the_api_share_one_hand_zone_rule`.
    """
    shown = [result.points[idx] for idx in result.ranked]
    shown += [point for point in result.points if point.best_action and not is_judged(point)]
    zones = {point.zone for point in shown}
    if not zones:
        return None
    if not_checked:
        # Вход, часть которого проверить было нечем, не бывает «строгим»: под
        # этой подписью продукт обещает точный расчёт, а расчёт здесь опирается
        # на непроверенное чтение (реестр D1, ревью раунда 1, C).
        return Zone.ASSUMING
    return Zone.STRICT if zones == {Zone.STRICT} else Zone.ASSUMING
