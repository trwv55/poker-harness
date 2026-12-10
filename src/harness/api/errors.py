"""Ошибки API — единственная форма отказа, кроме успешных ответов (спека §4.3).

Конверт `{"error": {"code", "message"}}` объявлен в `contracts.replay`
(`ErrorResponse`/`ErrorView`), а не здесь: его валидирует и Python-тест, и
`zod`-схема фронтенда. Этот модуль только поднимает и сериализует его.

Коды — закрытый список `ERROR_CODES`. `bad_request` получают ВСЕ неверные
параметры запроса, включая те, что FastAPI отверг бы своей схемой 422: клиент
разбирает конверт по коду (`not_dev` → «нет доступа», `not_found` → «рука не
найдена»), и ответ формы `{"detail": ...}` был бы для него неотличим от поломки
сети.
"""

from __future__ import annotations

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from harness.contracts.replay import ERROR_CODES, ErrorResponse, ErrorView

__all__ = ["ApiError", "install_error_handlers"]

# HTTP-статусы, которые сопоставляются коду конверта для ответов, поднятых не
# нами (неизвестный путь, метод): 404 — единственный штатный, остальное —
# bad_request. Спека §4.3 называет коды, а не статусы; 409 у `no_canonical`/
# `no_enriched` — «состояние данных не даёт собрать ответ», и это не 404.
_NOT_FOUND_STATUS = 404


class ApiError(Exception):
    """Отказ API: HTTP-статус плюс код из закрытого списка `ERROR_CODES`.

    `code` проверяется при создании, а не только подразумевается: опечатка в нём
    дожила бы до клиента как «неизвестная ошибка» вместо честного текста, а
    поймать её была бы нечем.
    """

    def __init__(self, status_code: int, code: str, message: str) -> None:
        if code not in ERROR_CODES:
            raise ValueError(f"неизвестный код ошибки API: {code!r}")
        super().__init__(message)
        self.status_code = status_code
        self.code = code
        self.message = message


def _envelope(status_code: int, code: str, message: str) -> JSONResponse:
    payload = ErrorResponse(error=ErrorView(code=code, message=message))
    return JSONResponse(status_code=status_code, content=payload.model_dump())


def install_error_handlers(app: FastAPI) -> None:
    """Подключить единый конверт ошибок к приложению.

    Три источника отказов, и все обязаны выглядеть одинаково:

    * `ApiError` — наши собственные отказы (`not_found`, `not_dev`,
      `no_canonical`, `no_enriched`);
    * `RequestValidationError` — параметр запроса не разобрался (`limit=abc`,
      `hand_id=-1`); это `bad_request`, а не 422 «не по контракту»;
    * `HTTPException` — неизвестный путь или метод; 404 становится `not_found`,
      остальное `bad_request`.
    """

    async def _api_error(request: Request, exc: Exception) -> JSONResponse:
        assert isinstance(exc, ApiError)
        return _envelope(exc.status_code, exc.code, exc.message)

    async def _bad_request(request: Request, exc: Exception) -> JSONResponse:
        assert isinstance(exc, RequestValidationError)
        return _envelope(400, "bad_request", "неверные параметры запроса")

    async def _http_error(request: Request, exc: Exception) -> JSONResponse:
        assert isinstance(exc, StarletteHTTPException)
        if exc.status_code == _NOT_FOUND_STATUS:
            return _envelope(404, "not_found", "не найдено")
        return _envelope(exc.status_code, "bad_request", "неверный запрос")

    app.add_exception_handler(ApiError, _api_error)
    app.add_exception_handler(RequestValidationError, _bad_request)
    app.add_exception_handler(StarletteHTTPException, _http_error)
