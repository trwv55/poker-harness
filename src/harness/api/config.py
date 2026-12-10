"""Настройки API: DSN, список dev-ориджинов CORS, каталог собранного фронта.

Спека §5–§6: CORS — только dev-ориджин Vite, список берётся из конфига; сервер
слушает `127.0.0.1` и наружу не выкатывается; статика отдаётся, только если
собран `web/dist`. Поэтому все три вещи — настройки процесса, а не константы
посреди обработчиков.

Окружение читается один раз в `from_env()` (тот же приём, что у
`platform.config.Config`): `api` — инфраструктура и может знать про окружение, но
обработчики получают уже готовое значение через `app.state.settings`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from harness.platform.config import optional_env, optional_int

__all__ = ["ApiSettings"]

# Единственный разрешённый dev-ориджин по умолчанию (спека §5): Vite-сервер
# фронтенда. Публичный контур без авторизации запрещён (спека §6), поэтому
# «*» здесь не появится ни при какой переменной окружения — список читается
# явно, строка в строку.
_DEFAULT_CORS_ORIGINS: tuple[str, ...] = ("http://localhost:5173",)

# Корень рабочего дерева: `src/harness/api/config.py` -> вверх на четыре уровня.
# Нужен только для дефолтного пути к `web/dist`: в колесе/контейнере каталога
# фронта нет, и `mount_static` просто не включится.
_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_WEB_DIST = _REPO_ROOT / "web" / "dist"


@dataclass(frozen=True, slots=True)
class ApiSettings:
    """Снимок настроек API на момент старта процесса.

    `database_url` — обязательная для работы переменная, но не для ИМПОРТА
    модуля: `app` на уровне модуля создаётся и без неё, а понятный отказ
    приходит из lifespan при старте сервера. Это нужно тестам: `tests/test_api.py`
    подставляет `db_factory` и не имеет права зависеть от окружения хоста.

    `cors_origins` — список из `REPLAYER_CORS_ORIGINS` (через запятую). Пустая
    строка = не задано = dev-ориджин Vite: `env_file` в Compose присылает пустое
    значение, и считать его «CORS запрещён» было бы ловушкой.

    `web_dist` — собранный фронт. `None` или несуществующий каталог означают
    «статики нет»: API работает сам по себе, `/` отвечает 404 конвертом.
    """

    database_url: str
    cors_origins: tuple[str, ...] = _DEFAULT_CORS_ORIGINS
    web_dist: Path | None = _DEFAULT_WEB_DIST
    # 127.0.0.1, а не 0.0.0.0: спека §6 запрещает выкатывать API наружу, и
    # дефолт обязан быть безопасным, а не удобным для контейнера.
    host: str = "127.0.0.1"
    port: int = 8017

    @classmethod
    def from_env(cls) -> ApiSettings:
        """Прочитать окружение ОДИН раз — дальше настройки идут значением."""
        raw_origins = optional_env("REPLAYER_CORS_ORIGINS", "")
        origins = tuple(
            origin.strip() for origin in raw_origins.split(",") if origin.strip()
        )
        raw_dist = optional_env("REPLAYER_WEB_DIST", "")
        return cls(
            database_url=os.environ.get("DATABASE_URL", ""),
            cors_origins=origins or _DEFAULT_CORS_ORIGINS,
            web_dist=Path(raw_dist) if raw_dist else _DEFAULT_WEB_DIST,
            host=optional_env("REPLAYER_HOST", "127.0.0.1"),
            port=optional_int("REPLAYER_PORT", 8017),
        )
