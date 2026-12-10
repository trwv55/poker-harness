"""Зависимости FastAPI: сессия БД и единственная точка доступа `require_dev`.

Спека §6: вход в v1 — только роль `dev` (`players.is_dev`), фильтра по владельцу
нет, dev видит все руки всех игроков. Это ЕДИНСТВЕННАЯ точка подмены: когда
появится вход по ссылке, меняются `require_dev`/`current_player`, а контракт и
фронтенд не трогаются.

Зависимость проверяет ровно одного игрока с `is_dev = true`: ноль — «доступа
нет», двое — «доступ не определён» (в dev-базе владелец один, и молча выбрать
первого значило бы угадать, кто это). Оба случая отдают `not_dev` с понятным
текстом разработчику, а не 500.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Annotated

from fastapi import Depends, Request
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from harness.api.errors import ApiError
from harness.memory.models import Player

__all__ = ["DevDep", "SessionDep", "get_session", "require_dev"]


def _factory(request: Request) -> async_sessionmaker[AsyncSession]:
    factory: async_sessionmaker[AsyncSession] | None = request.app.state.db_factory
    if factory is None:
        raise RuntimeError(
            "DATABASE_URL не задан: API реплеера не может читать БД — "
            "заполните .env (образец — .env.example)"
        )
    return factory


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    """Сессия на запрос; коммитить API нечего — он только читает.

    Фабрика берётся из `app.state`, а не создаётся здесь: тесты подставляют
    `db_factory` на тестовый Postgres, и приложение не должно знать, откуда
    взялся движок.
    """
    async with _factory(request)() as session:
        yield session


SessionDep = Annotated[AsyncSession, Depends(get_session)]


async def require_dev(session: SessionDep) -> Player:
    """Единственный игрок с `players.is_dev = true` — или отказ `not_dev`.

    Здесь НЕТ фильтра по владельцу: спека §6 прямо говорит, что в v1 dev видит
    все руки. Добавлять сюда условие «только свои» значило бы сузить контракт
    молча — ровно та правка, которую будущая авторизация обязана сделать явно и
    в одном месте.
    """
    devs = (
        await session.scalars(select(Player).where(Player.is_dev.is_(True)))
    ).all()
    if not devs:
        raise ApiError(
            403,
            "not_dev",
            "доступ только для роли dev: в базе нет игрока с players.is_dev = true",
        )
    if len(devs) > 1:
        raise ApiError(
            403,
            "not_dev",
            "доступ не определён: в базе больше одного игрока с players.is_dev = true",
        )
    return devs[0]


DevDep = Annotated[Player, Depends(require_dev)]
