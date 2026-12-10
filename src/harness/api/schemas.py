"""Формы ответов API, которых нет в `contracts.replay`.

Список турниров (`GET /api/tournaments`) и health — единственные ответы, не
описанные контрактом реплеера: реплеер и список рук объявлены в
`contracts/replay.py`, потому что те же формы лежат в фикстурах фронтенда. Здесь
только транспорт, поэтому модели короткие и без поведения.

`source_file` объявлен `str | None`: колонка в БД NOT NULL, но фронтенд
(`web/src/shared/api/contract.ts`) допускает `null` для турнира без файла, и
ответ, который строже клиентской схемы, безопаснее обратного.
"""

from __future__ import annotations

from pydantic import BaseModel

__all__ = ["HealthResponse", "TournamentItem", "TournamentList"]


class TournamentItem(BaseModel):
    """Строка списка турниров: вход в список рук без бота (спека §5)."""

    id: int
    source_file: str | None
    hands_total: int
    session_id: int | None


class TournamentList(BaseModel):
    """Страница турниров: `total` — сколько всего, `items` — запрошенная страница."""

    total: int
    items: list[TournamentItem]


class HealthResponse(BaseModel):
    """`GET /api/health`: жив ли процесс и какой контракт он отдаёт (спека §5)."""

    ok: bool
    schema_version: int
