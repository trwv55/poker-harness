"""Статика собранного фронта и SPA-fallback (спека §5).

Если `web/dist` собран, приложение отдаёт его на `/`; любой GET не-API путь,
которого нет файлом, получает `index.html` — это и есть fallback для
`/hands/{id}`, по которому открывается deep link (`?step=4`, спека §7).

Если каталога нет, маршрут не регистрируется вовсе: API отвечает на `/` своим
конвертом 404, а не пустым `index.html`, которого не существует. В разработке
фронт ходит на API через Vite-прокси, и эта ветка не нужна.
"""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from harness.api.errors import ApiError

__all__ = ["mount_static"]


def mount_static(app: FastAPI, web_dist: Path | None) -> None:
    """Подключить `web_dist` на `/` с SPA-fallback — или не подключать ничего."""
    if web_dist is None:
        return
    dist = web_dist.resolve()
    index = dist / "index.html"
    if not index.is_file():
        return

    @app.get("/{full_path:path}", include_in_schema=False)
    async def spa(full_path: str) -> FileResponse:
        """Файл из `web/dist`, иначе `index.html` — но не для путей `/api/...`."""
        if full_path == "api" or full_path.startswith("api/"):
            # Неизвестный метод API не должен превращаться в HTML-страницу:
            # клиент ждёт конверт и разбирает его по коду (спека §4.3).
            raise ApiError(404, "not_found", "такого метода API нет")
        candidate = (dist / full_path).resolve() if full_path else dist
        if (
            full_path
            and candidate.is_file()
            and candidate.is_relative_to(dist)
        ):
            return FileResponse(candidate)
        return FileResponse(index)
