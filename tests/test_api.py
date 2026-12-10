"""HTTP API реплеера: контракт, доступ, проекция списка и статика (спека §5–§6).

Модуль держит приёмку задачи 5 спеки `2026-12-09-replayer-web-spec.md`:

* `GET /api/hands` отдаёт `HandList` в порядке `hands.id`, с пагинацией и только
  по рукам, дошедшим до чекпоинтов (`test_the_list_is_ordered_by_hand_id_and_
  pages_by_limit_and_offset`);
* `GET /api/hands/{id}` отдаёт `ReplayView`, валидный pydantic-моделью, и для
  руки с разбором, и без (`test_the_replayer_returns_a_valid_contract_with_and_
  without_analysis`);
* отказы приходят конвертом `ErrorResponse`: `not_found`, `not_dev`,
  `no_canonical`, `no_enriched` (тесты ниже названы по кодам);
* `require_dev` не пускает без `players.is_dev = true`
  (`test_without_a_dev_player_the_api_answers_not_dev`);
* список не десериализует полный JSONB: строка, не проходящая `RawHand`/
  `CanonicalHand`/`EnrichedHand.model_validate`, всё равно попадает в список
  (`test_the_list_is_read_without_deserializing_the_full_jsonb`);
* статика `web/dist` с SPA-fallback и CORS только для dev-ориджина Vite.

**Клиент — `httpx.AsyncClient` с `ASGITransport`, а не `fastapi.testclient.
TestClient`.** Причина не в удобстве: `TestClient` заводит собственный event loop
в отдельном потоке, а `db_factory` (asyncpg-движок) живёт в loop теста; первое
же соединение, созданное в чужом loop, — это ошибка не контракта, а стенда.
ASGI-транспорт гоняет приложение в том же loop, что и фикстура.

Синтетическая рука одна на все тесты — `hand_hero_opens_then_checks` из
`tests/test_replay_view.py` (`RawHand` -> `normalize` -> `enrich`). Реальных HH в
модуле нет: репозиторий публичный (политика публикации).
"""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI
from pydantic import ValidationError
from sqlalchemy import update

from harness.analysis import hand_zone
from harness.api.config import ApiSettings
from harness.api.main import create_app
from harness.contracts import (
    CanonicalHand,
    EnrichedHand,
    Provenance,
    RawHand,
    ValidationStatus,
    Zone,
)
from harness.contracts.analysis import AnalysisResult
from harness.contracts.enriched import stack_delta_bb
from harness.contracts.replay import ErrorResponse, HandList, ReplayView
from harness.explanation.hand_replay import signed_bb
from harness.memory.models import Hand, Player
from harness.memory.repos import AnalysesRepo, HandsRepo, SessionsRepo, TournamentsRepo
from harness.presentation.replay_view import bb_text, street_reached
from tests.test_replay_view import _analysis, _verdict, hand_hero_opens_then_checks

_DEV_ORIGIN = "http://localhost:5173"
_TEST_DSN = "unused-in-tests"


def _app(
    db_factory,
    *,
    web_dist: Path | None = None,
    origins: tuple[str, ...] = (_DEV_ORIGIN,),
) -> FastAPI:
    """Приложение на тестовом Postgres: движок подставлен, окружение не читается."""
    settings = ApiSettings(
        database_url=_TEST_DSN,
        cors_origins=origins,
        web_dist=web_dist,
    )
    return create_app(settings, db_factory=db_factory)


def _client(app: FastAPI) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://test",
    )


async def _seed(db_factory, *, is_dev: bool = True) -> tuple[int, int, int]:
    """Игрок, вечер и турнир — минимум, к чему можно привязать руки."""
    async with db_factory() as session:
        player = Player(tg_user_id=1_000_001, is_dev=is_dev)
        session.add(player)
        await session.flush()
        evening = await SessionsRepo(session).active_or_create(player.id)
        tournament_id = await TournamentsRepo(session).create(
            session_id=evening.id, source_file="synthetic-GG.txt"
        )
        await session.commit()
        return player.id, evening.id, tournament_id


def _with_index(en: EnrichedHand, index: int | None) -> EnrichedHand:
    """Рука с номером в файле: его проставляет воркер, тесты — явно."""
    return en.model_copy(
        update={"hand": en.hand.model_copy(update={"hand_index": index})}
    )


async def _save_hand(
    db_factory,
    en: EnrichedHand,
    *,
    session_id: int,
    tournament_id: int | None,
    index: int | None = None,
    canonical: bool = True,
    enriched: bool = True,
    analysis: AnalysisResult | None = None,
) -> int:
    """Разложить руку чекпоинтами, как это делает воркер, и вернуть `hands.id`."""
    if index is not None:
        en = _with_index(en, index)
    raw = RawHand(
        provenance=Provenance.HAND_HISTORY,
        hand_no=en.hand.hand_no,
        tournament_id=en.hand.tournament_id,
        level=en.hand.level,
        sb=en.hand.sb,
        bb=en.hand.bb,
        ante=en.hand.ante,
    )
    async with db_factory() as session:
        repo = HandsRepo(session)
        hand_id = await repo.save_raw(
            session_id=session_id, tournament_id=tournament_id, raw=raw
        )
        if canonical:
            await repo.save_canonical(hand_id, en.hand)
        if enriched:
            await repo.save_enriched(hand_id, en)
        if analysis is not None:
            await AnalysesRepo(session).save(
                hand_id=hand_id,
                result=analysis,
                decision_points=en.report.decision_points,
            )
        await session.commit()
        return hand_id


def _hero_start(en: EnrichedHand) -> int | None:
    return next(
        (player.stack for player in en.hand.players if player.label == en.hand.hero_label),
        None,
    )


async def test_the_list_is_ordered_by_hand_id_and_pages_by_limit_and_offset(db_factory):
    """Порядок — `hands.id` (порядок файла), `total` не зависит от страницы."""
    _, session_id, tournament_id = await _seed(db_factory)
    en = hand_hero_opens_then_checks()
    ids = [
        await _save_hand(
            db_factory,
            en,
            session_id=session_id,
            tournament_id=tournament_id,
            index=index,
        )
        for index in range(3)
    ]

    async with _client(_app(db_factory)) as client:
        response = await client.get(
            "/api/hands", params={"tournament_id": tournament_id}
        )
        assert response.status_code == 200
        page = HandList.model_validate(response.json())
        assert page.total == 3
        assert [item.hand_id for item in page.items] == ids

        first = page.items[0]
        assert first.hand_no == en.hand.hand_no
        assert first.hand_index == 0
        assert first.tournament_id == tournament_id
        assert first.session_id == session_id
        assert first.hero_position == "UTG"
        assert first.hero_cards == ["Kc", "Qc"]
        assert first.street_reached is street_reached(en.hand)
        assert first.pot_bb == bb_text(en.report.final_pot, en.hand.bb)
        assert first.hero_delta_bb == signed_bb(
            stack_delta_bb(
                _hero_start(en) or 0,
                en.report.stacks_end[en.hand.hero_label],
                en.hand.bb,
            )
        )
        assert first.validation is ValidationStatus.PASS
        assert first.analyzed is False
        assert first.hero_decisions == len(en.report.decision_points)
        assert first.hidden_opponent_cards is False

        sliced = await client.get(
            "/api/hands",
            params={"tournament_id": tournament_id, "limit": 1, "offset": 1},
        )
        assert sliced.status_code == 200
        one = HandList.model_validate(sliced.json())
        assert one.total == 3
        assert [item.hand_id for item in one.items] == ids[1:2]


async def test_the_list_can_be_read_by_session(db_factory):
    """Второй фильтр заведён сразу: у скриншотной руки турнира нет (спека §5)."""
    _, session_id, _ = await _seed(db_factory)
    en = hand_hero_opens_then_checks()
    hand_id = await _save_hand(
        db_factory, en, session_id=session_id, tournament_id=None, index=0
    )

    async with _client(_app(db_factory)) as client:
        response = await client.get("/api/hands", params={"session_id": session_id})

    assert response.status_code == 200
    page = HandList.model_validate(response.json())
    assert page.total == 1
    assert [item.hand_id for item in page.items] == [hand_id]
    assert page.items[0].tournament_id is None
    assert page.items[0].session_id == session_id


async def test_tournaments_count_only_replayable_hands_and_are_newest_first(db_factory):
    """`hands_total` — ровно те руки, что вернёт список; свежие турниры первыми."""
    _, session_id, tournament_id = await _seed(db_factory)
    en = hand_hero_opens_then_checks()
    await _save_hand(
        db_factory, en, session_id=session_id, tournament_id=tournament_id, index=0
    )
    await _save_hand(
        db_factory, en, session_id=session_id, tournament_id=tournament_id, index=1
    )
    # Незавершённая рука в счётчик не входит — иначе «рука k из M» соврало бы.
    await _save_hand(
        db_factory,
        en,
        session_id=session_id,
        tournament_id=tournament_id,
        canonical=False,
        enriched=False,
    )

    async with db_factory() as session:
        newer_id = await TournamentsRepo(session).create(
            session_id=session_id, source_file="synthetic-newer.txt"
        )
        await session.commit()

    async with _client(_app(db_factory)) as client:
        response = await client.get("/api/tournaments")

    assert response.status_code == 200
    payload = response.json()
    assert payload["total"] == 2
    newer, older = payload["items"]
    assert newer["id"] == newer_id
    assert newer["hands_total"] == 0
    assert older["id"] == tournament_id
    assert older["source_file"] == "synthetic-GG.txt"
    assert older["session_id"] == session_id
    assert older["hands_total"] == 2


async def test_the_replayer_returns_a_valid_contract_with_and_without_analysis(db_factory):
    """`GET /api/hands/{id}` валиден `ReplayView` и с панелями, и без разбора."""
    _, session_id, tournament_id = await _seed(db_factory)
    en = hand_hero_opens_then_checks()
    plain_id = await _save_hand(
        db_factory, en, session_id=session_id, tournament_id=tournament_id, index=0
    )
    analysis = _analysis(en, _verdict(0))
    analyzed_id = await _save_hand(
        db_factory,
        en,
        session_id=session_id,
        tournament_id=tournament_id,
        index=1,
        analysis=analysis,
    )

    async with _client(_app(db_factory)) as client:
        plain = await client.get(f"/api/hands/{plain_id}")
        analyzed = await client.get(f"/api/hands/{analyzed_id}")
        listing = await client.get(
            "/api/hands", params={"tournament_id": tournament_id}
        )

    assert plain.status_code == 200
    view = ReplayView.model_validate(plain.json())
    assert view.hand.hand_id == plain_id
    assert view.hand.tournament_id == tournament_id
    assert view.hand.session_id == session_id
    assert view.analysis.available is False
    assert view.analysis.zone is None
    assert view.points == []
    assert view.frames

    assert analyzed.status_code == 200
    view = ReplayView.model_validate(analyzed.json())
    assert view.analysis.available is True
    assert view.analysis.zone is Zone.STRICT
    assert view.analysis.total_ev_loss_bb == signed_bb(analysis.total_ev_loss_bb)
    assert [panel.dp_index for panel in view.points] == [0]
    assert view.frames

    items = {item["hand_id"]: item for item in listing.json()["items"]}
    assert items[plain_id]["analyzed"] is False
    assert items[analyzed_id]["analyzed"] is True


async def test_a_hand_without_the_enriched_checkpoint_answers_no_enriched(db_factory):
    """`no_enriched` — не 404: строка есть, кадров нет (спека §4.3)."""
    _, session_id, tournament_id = await _seed(db_factory)
    hand_id = await _save_hand(
        db_factory,
        hand_hero_opens_then_checks(),
        session_id=session_id,
        tournament_id=tournament_id,
        enriched=False,
    )

    async with _client(_app(db_factory)) as client:
        response = await client.get(f"/api/hands/{hand_id}")

    assert response.status_code == 409
    error = ErrorResponse.model_validate(response.json()).error
    assert error.code == "no_enriched"
    assert error.message


async def test_a_hand_without_the_canonical_checkpoint_answers_no_canonical(db_factory):
    """`no_canonical` называют САМУЮ раннюю недоделанную станцию, а не enriched."""
    _, session_id, tournament_id = await _seed(db_factory)
    hand_id = await _save_hand(
        db_factory,
        hand_hero_opens_then_checks(),
        session_id=session_id,
        tournament_id=tournament_id,
        canonical=False,
        enriched=False,
    )

    async with _client(_app(db_factory)) as client:
        response = await client.get(f"/api/hands/{hand_id}")

    assert response.status_code == 409
    error = ErrorResponse.model_validate(response.json()).error
    assert error.code == "no_canonical"
    assert error.message


async def test_an_unknown_hand_answers_not_found(db_factory):
    """Несуществующий номер — `not_found` в конверте, а не `detail` FastAPI."""
    await _seed(db_factory)
    async with _client(_app(db_factory)) as client:
        response = await client.get("/api/hands/999999999")

    assert response.status_code == 404
    error = ErrorResponse.model_validate(response.json()).error
    assert error.code == "not_found"


async def test_without_a_dev_player_the_api_answers_not_dev(db_factory):
    """`require_dev` не пускает ни список, ни руку, ни турниры без `is_dev`."""
    _, session_id, tournament_id = await _seed(db_factory, is_dev=False)
    hand_id = await _save_hand(
        db_factory,
        hand_hero_opens_then_checks(),
        session_id=session_id,
        tournament_id=tournament_id,
    )

    async with _client(_app(db_factory)) as client:
        for url in (
            "/api/tournaments",
            "/api/hands",
            f"/api/hands/{hand_id}",
        ):
            response = await client.get(url)
            assert response.status_code == 403
            error = ErrorResponse.model_validate(response.json()).error
            assert error.code == "not_dev"
            assert "players.is_dev" in error.message


async def test_the_list_is_read_without_deserializing_the_full_jsonb(db_factory):
    """Документ, который НЕ проходит `model_validate`, всё равно попадает в список.

    Это и есть проверка спеки §5: полный `raw`/`canonical`/`enriched` список не
    читает, а jsonb-пути. Порча положена в поля, которых проекция не касается
    (`raw.unknown_lines`, `canonical.showdowns`, `verdict.questions`).
    """
    _, session_id, tournament_id = await _seed(db_factory)
    en = hand_hero_opens_then_checks()
    hand_id = await _save_hand(
        db_factory, en, session_id=session_id, tournament_id=tournament_id, index=0
    )
    raw = {"hand_no": en.hand.hand_no, "unknown_lines": "broken"}
    canonical = en.hand.model_dump(mode="json")
    canonical["showdowns"] = "broken"
    enriched = en.model_dump(mode="json")
    enriched["verdict"]["questions"] = "broken"
    async with db_factory() as session:
        await session.execute(
            update(Hand)
            .where(Hand.id == hand_id)
            .values(raw=raw, canonical=canonical, enriched=enriched)
        )
        await session.commit()

    # Порча настоящая: документы больше не валидны как контракты.
    with pytest.raises(ValidationError):
        RawHand.model_validate(raw)
    with pytest.raises(ValidationError):
        CanonicalHand.model_validate(canonical)
    with pytest.raises(ValidationError):
        EnrichedHand.model_validate(enriched)

    async with _client(_app(db_factory)) as client:
        response = await client.get(
            "/api/hands", params={"tournament_id": tournament_id}
        )

    assert response.status_code == 200
    page = HandList.model_validate(response.json())
    assert page.total == 1
    assert page.items[0].hand_id == hand_id


async def test_the_spa_fallback_serves_dist_and_does_not_swallow_the_api(
    db_factory, tmp_path
):
    """`web/dist` отдаётся на `/`, `/hands/{id}` — `index.html`, API — по-прежнему API."""
    dist = tmp_path / "dist"
    assets = dist / "assets"
    assets.mkdir(parents=True)
    (dist / "index.html").write_text("<!doctype html><title>spa-index</title>")
    (assets / "app.js").write_text("console.log('spa-asset')")

    async with _client(_app(db_factory, web_dist=dist)) as client:
        root = await client.get("/")
        deep_link = await client.get("/hands/1")
        asset = await client.get("/assets/app.js")
        health = await client.get("/api/health")
        unknown_api = await client.get("/api/nope")

    assert root.status_code == 200
    assert "spa-index" in root.text
    assert deep_link.status_code == 200
    assert "spa-index" in deep_link.text
    assert asset.status_code == 200
    assert "spa-asset" in asset.text
    assert health.status_code == 200
    assert health.json() == {"ok": True, "schema_version": 1}
    assert unknown_api.status_code == 404
    error = ErrorResponse.model_validate(unknown_api.json()).error
    assert error.code == "not_found"


async def test_without_a_built_front_the_root_is_not_served(db_factory, tmp_path):
    """Нет `web/dist` — нет статики и fallback: `/` отвечает конвертом 404."""
    async with _client(_app(db_factory, web_dist=tmp_path / "missing")) as client:
        response = await client.get("/")

    assert response.status_code == 404
    error = ErrorResponse.model_validate(response.json()).error
    assert error.code == "not_found"


async def test_cors_allows_only_the_configured_origin_and_nothing_is_cached(db_factory):
    """CORS — один dev-ориджин из конфига; `Cache-Control: no-store` на ответе."""
    async with _client(_app(db_factory)) as client:
        allowed = await client.get("/api/health", headers={"Origin": _DEV_ORIGIN})
        foreign = await client.get(
            "/api/health", headers={"Origin": "http://evil.example"}
        )

    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == _DEV_ORIGIN
    assert allowed.headers["cache-control"] == "no-store"
    assert "access-control-allow-origin" not in foreign.headers


async def test_a_bad_query_parameter_answers_bad_request(db_factory):
    """`limit=0` — `bad_request` в конверте, а не 422 с `detail` FastAPI."""
    await _seed(db_factory)
    async with _client(_app(db_factory)) as client:
        response = await client.get("/api/hands", params={"limit": 0})

    assert response.status_code == 400
    error = ErrorResponse.model_validate(response.json()).error
    assert error.code == "bad_request"


async def test_two_dev_players_are_an_error_not_a_guess(db_factory):
    """Больше одного `is_dev` — `not_dev`: в dev-базе владелец один (спека §6)."""
    await _seed(db_factory)
    async with db_factory() as session:
        session.add(Player(tg_user_id=1_000_002, is_dev=True))
        await session.commit()

    async with _client(_app(db_factory)) as client:
        response = await client.get("/api/hands")

    assert response.status_code == 403
    error = ErrorResponse.model_validate(response.json()).error
    assert error.code == "not_dev"
    assert "больше одного" in error.message


def test_the_worker_and_the_api_share_one_hand_zone_rule():
    """Правило зоны — один объект у воркера и у `analysis`, без второго имени.

    Две копии правила развели бы подпись статус-строки бота и панель экрана
    (спека §13.4). Прежнее приватное имя `_hand_zone` было реэкспортом; после
    переноса его нет, и тест это пинит: воркер обязан звать ту же функцию.
    """
    from harness.worker import pipeline

    assert pipeline.hand_zone is hand_zone
    assert not hasattr(pipeline, "_hand_zone")
