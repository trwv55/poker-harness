"""Точка входа API: `create_app` и `app` для `uvicorn harness.api.main:app`.

Спека §5: `uv run uvicorn harness.api.main:app --port 8017 --reload`. Спека §6:
сервер слушает `127.0.0.1` по умолчанию и наружу не выкатывается; в
docker-compose сервис не добавляется. Оба обещания держит `ApiSettings`
(`host`/`port`), а не строка запуска: `uvicorn` без `--host` тоже слушает
`127.0.0.1`.

Проводка и ничего больше: обработчики — `routes.py`, зависимости — `deps.py`,
ошибки — `errors.py`, статика — `static.py`. `create_app` принимает `db_factory`
аргументом, потому что тесты подставляют тестовый Postgres и не должны зависеть
от `DATABASE_URL` окружения.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from starlette.responses import Response

from harness.api.config import ApiSettings
from harness.api.errors import install_error_handlers
from harness.api.routes import router
from harness.api.static import mount_static
from harness.memory.models import async_session_factory

__all__ = ["app", "create_app", "main"]


@asynccontextmanager
async def _lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Отказать на старте, если БД нечем открыть: лучше, чем 500 на первом запросе."""
    if app.state.db_factory is None:
        raise RuntimeError(
            "DATABASE_URL не задан: API реплеера не может читать БД — "
            "заполните .env (образец — .env.example)"
        )
    yield


def create_app(
    settings: ApiSettings | None = None,
    *,
    db_factory: async_sessionmaker[AsyncSession] | None = None,
) -> FastAPI:
    """Собрать приложение: настройки, зависимости, маршруты, статика, CORS."""
    settings = settings or ApiSettings.from_env()
    app = FastAPI(
        title="poker-harness replay API",
        version="1",
        lifespan=_lifespan,
    )
    app.state.settings = settings
    app.state.db_factory = db_factory or (
        async_session_factory(settings.database_url) if settings.database_url else None
    )

    # CORS — только dev-ориджины из конфига (спека §5); GET достаточно, потому что
    # API read-only. Список не расширяется здесь и не зависит от заголовка
    # запроса: иначе первая же страница в браузере открыла бы API всем.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def no_store(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        """`Cache-Control: no-store` на КАЖДЫЙ ответ (спека §5).

        Данные реплеера — приватные руки игрока; браузерный кэш и промежуточные
        прокси не должны их сохранять. Ставится и на статику: собранный фронт
        дев-стенда тоже не кэшируется, зато после пересборки не нужен hard
        reload.
        """
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        return response

    install_error_handlers(app)
    app.include_router(router)
    # Статика — последней: маршруты API и документация зарегистрированы раньше и
    # выигрывают у catch-all `/{full_path:path}`.
    mount_static(app, settings.web_dist)
    return app


app = create_app()


def main() -> None:
    """Запуск как `python -m harness.api.main` — те же настройки, что у `app`."""
    settings = ApiSettings.from_env()
    uvicorn.run("harness.api.main:app", host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
