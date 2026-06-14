"""Idempotency tests for POST /api/sessions/{id}/chat.

Regression cover for the HaR "03h Discord burst" incident: the watchdog hook
POSTs the Stop relay with a 120s client timeout shorter than the agent turn, so
every attempt times out client-side and retries with a *stable* Idempotency-Key
(``stop#<fire_id>``).  Without server-side dedup each retry re-ran the agent,
forked a new child session, and re-delivered Discord (5 near-identical messages).

These tests assert that a stable Idempotency-Key collapses retries to a single
agent run and a single delivery, while distinct keys / absent keys keep the
normal one-turn-per-request behaviour.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer

from gateway.config import PlatformConfig
from gateway.platforms.api_server import APIServerAdapter


@pytest.fixture
def session_db(tmp_path):
    from hermes_state import SessionDB

    db = SessionDB(tmp_path / "state.db")
    try:
        yield db
    finally:
        close = getattr(db, "close", None)
        if callable(close):
            close()


@pytest.fixture
def auth_adapter(session_db):
    adapter = APIServerAdapter(PlatformConfig(enabled=True, extra={"key": "sk-test"}))
    adapter._session_db = session_db
    return adapter


def _app(adapter: APIServerAdapter) -> web.Application:
    app = web.Application()
    app.router.add_post("/api/sessions/{session_id}/chat", adapter._handle_session_chat)
    return app


def _fake_runner_with_router():
    """A fake live GatewayRunner exposing a mock DeliveryRouter."""
    router = SimpleNamespace(
        adapters={"discord": object()},
        deliver=AsyncMock(return_value={
            "discord:111:222": {"success": True, "result": {"message_id": "m1"}},
        }),
    )
    return SimpleNamespace(delivery_router=router), router


@pytest.mark.asyncio
async def test_same_idempotency_key_runs_agent_and_delivers_once(auth_adapter, session_db):
    """5 retries with the SAME key → one _run_agent, one delivery (the burst fix)."""
    session_id = session_db.create_session("burst-session", "api_server")
    mock_run = AsyncMock(return_value=({"final_response": "🎺 rapport", "session_id": session_id}, {"total_tokens": 2}))
    runner, router = _fake_runner_with_router()

    app = _app(auth_adapter)
    with patch.object(auth_adapter, "_run_agent", mock_run), \
         patch("gateway.run._gateway_runner_ref", return_value=runner):
        async with TestClient(TestServer(app)) as cli:
            payloads = []
            for _ in range(5):  # the hook retries up to 5× with the same _tag
                resp = await cli.post(
                    f"/api/sessions/{session_id}/chat",
                    json={"message": "wake", "deliver_to": ["discord:111:222"]},
                    headers={"Authorization": "Bearer sk-test", "Idempotency-Key": "stop#7f1bc0"},
                )
                assert resp.status == 200, await resp.text()
                payloads.append(await resp.json())

    # The expensive work happened exactly once...
    mock_run.assert_awaited_once()
    router.deliver.assert_awaited_once()
    # ...yet every retry got the full, identical, delivery-bearing payload, so the
    # hook treats each as success (2xx → DONE) and skips its hermes-send fallback.
    assert all(p["message"]["content"] == "🎺 rapport" for p in payloads)
    assert all(p["delivery"]["results"]["discord:111:222"]["success"] is True for p in payloads)
    assert all(p == payloads[0] for p in payloads)


@pytest.mark.asyncio
async def test_concurrent_same_key_coalesces_inflight(auth_adapter, session_db):
    """Concurrent retries (client timed out, server still running) share one run."""
    session_id = session_db.create_session("inflight-session", "api_server")

    started = asyncio.Event()
    release = asyncio.Event()
    call_count = 0

    async def slow_run(**kwargs):
        nonlocal call_count
        call_count += 1
        started.set()
        await release.wait()  # hold the turn open while a 2nd request arrives
        return {"final_response": "answer", "session_id": session_id}, {"total_tokens": 1}

    app = _app(auth_adapter)
    with patch.object(auth_adapter, "_run_agent", side_effect=slow_run):
        async with TestClient(TestServer(app)) as cli:
            async def _post():
                return await cli.post(
                    f"/api/sessions/{session_id}/chat",
                    json={"message": "wake"},
                    headers={"Authorization": "Bearer sk-test", "Idempotency-Key": "stop#concurrent"},
                )

            first = asyncio.create_task(_post())
            await started.wait()              # first request is now inside _run_agent
            second = asyncio.create_task(_post())  # arrives while first is in-flight
            await asyncio.sleep(0.05)
            release.set()
            r1, r2 = await asyncio.gather(first, second)
            assert r1.status == 200 and r2.status == 200
            p1, p2 = await r1.json(), await r2.json()

    assert call_count == 1, "in-flight requests with the same key must coalesce"
    assert p1 == p2


@pytest.mark.asyncio
async def test_distinct_keys_run_twice(auth_adapter, session_db):
    """Two genuine Stop events (distinct FIRE_ID → distinct key) → two runs."""
    session_id = session_db.create_session("distinct-session", "api_server")
    mock_run = AsyncMock(return_value=({"final_response": "answer", "session_id": session_id}, {"total_tokens": 1}))

    app = _app(auth_adapter)
    with patch.object(auth_adapter, "_run_agent", mock_run):
        async with TestClient(TestServer(app)) as cli:
            for key in ("stop#aaaaaa", "stop#bbbbbb"):
                resp = await cli.post(
                    f"/api/sessions/{session_id}/chat",
                    json={"message": "wake"},
                    headers={"Authorization": "Bearer sk-test", "Idempotency-Key": key},
                )
                assert resp.status == 200

    assert mock_run.await_count == 2


@pytest.mark.asyncio
async def test_same_key_is_scoped_by_session_id(auth_adapter, session_db):
    """Same retry key on two different parent sessions must not cross-dedup."""
    first_session_id = session_db.create_session("first-session", "api_server")
    second_session_id = session_db.create_session("second-session", "api_server")
    responses = iter([
        ({"final_response": "first", "session_id": first_session_id}, {"total_tokens": 1}),
        ({"final_response": "second", "session_id": second_session_id}, {"total_tokens": 1}),
    ])
    mock_run = AsyncMock(side_effect=lambda **kwargs: next(responses))

    app = _app(auth_adapter)
    with patch.object(auth_adapter, "_run_agent", mock_run):
        async with TestClient(TestServer(app)) as cli:
            r1 = await cli.post(
                f"/api/sessions/{first_session_id}/chat",
                json={"message": "wake"},
                headers={"Authorization": "Bearer sk-test", "Idempotency-Key": "stop#samekey"},
            )
            r2 = await cli.post(
                f"/api/sessions/{second_session_id}/chat",
                json={"message": "wake"},
                headers={"Authorization": "Bearer sk-test", "Idempotency-Key": "stop#samekey"},
            )
            assert r1.status == 200 and r2.status == 200
            assert (await r1.json())["message"]["content"] == "first"
            assert (await r2.json())["message"]["content"] == "second"

    assert mock_run.await_count == 2


@pytest.mark.asyncio
async def test_same_key_different_instructions_runs_twice(auth_adapter, session_db):
    """The `instructions` alias affects the prompt, so it must be in the fingerprint."""
    session_id = session_db.create_session("instructions-session", "api_server")
    mock_run = AsyncMock(return_value=({"final_response": "answer", "session_id": session_id}, {"total_tokens": 1}))

    app = _app(auth_adapter)
    with patch.object(auth_adapter, "_run_agent", mock_run):
        async with TestClient(TestServer(app)) as cli:
            for instructions in ("first system prompt", "second system prompt"):
                resp = await cli.post(
                    f"/api/sessions/{session_id}/chat",
                    json={"message": "wake", "instructions": instructions},
                    headers={"Authorization": "Bearer sk-test", "Idempotency-Key": "stop#same-instructions-key"},
                )
                assert resp.status == 200

    assert mock_run.await_count == 2
    prompts = [call.kwargs["ephemeral_system_prompt"] for call in mock_run.await_args_list]
    assert prompts == ["first system prompt", "second system prompt"]


@pytest.mark.asyncio
async def test_same_key_different_gateway_session_key_runs_twice(auth_adapter, session_db):
    """Gateway session key can affect context/memory scope, so it is part of the fingerprint."""
    session_id = session_db.create_session("gateway-key-session", "api_server")
    mock_run = AsyncMock(return_value=({"final_response": "answer", "session_id": session_id}, {"total_tokens": 1}))

    app = _app(auth_adapter)
    with patch.object(auth_adapter, "_run_agent", mock_run):
        async with TestClient(TestServer(app)) as cli:
            for gateway_key in ("discord:111:thread-a", "discord:111:thread-b"):
                resp = await cli.post(
                    f"/api/sessions/{session_id}/chat",
                    json={"message": "wake"},
                    headers={
                        "Authorization": "Bearer sk-test",
                        "Idempotency-Key": "stop#same-gateway-key",
                        "X-Hermes-Session-Key": gateway_key,
                    },
                )
                assert resp.status == 200

    assert mock_run.await_count == 2
    keys = [call.kwargs["gateway_session_key"] for call in mock_run.await_args_list]
    assert keys == ["discord:111:thread-a", "discord:111:thread-b"]


@pytest.mark.asyncio
async def test_no_idempotency_key_unchanged_behaviour(auth_adapter, session_db):
    """Absent header → legacy path: every POST runs the agent (no dedup)."""
    session_id = session_db.create_session("nokey-session", "api_server")
    mock_run = AsyncMock(return_value=({"final_response": "answer", "session_id": session_id}, {"total_tokens": 1}))

    app = _app(auth_adapter)
    with patch.object(auth_adapter, "_run_agent", mock_run):
        async with TestClient(TestServer(app)) as cli:
            for _ in range(2):
                resp = await cli.post(
                    f"/api/sessions/{session_id}/chat",
                    json={"message": "wake"},
                    headers={"Authorization": "Bearer sk-test"},
                )
                assert resp.status == 200
                payload = await resp.json()
                assert payload["object"] == "hermes.session.chat.completion"

    assert mock_run.await_count == 2


@pytest.mark.asyncio
async def test_rewake_suffix_key_not_swallowed(auth_adapter, session_db):
    """The silent-gate re-wake uses ``<tag>:rewake`` so it is NOT deduped away."""
    session_id = session_db.create_session("rewake-session", "api_server")
    mock_run = AsyncMock(return_value=({"final_response": "answer", "session_id": session_id}, {"total_tokens": 1}))

    app = _app(auth_adapter)
    with patch.object(auth_adapter, "_run_agent", mock_run):
        async with TestClient(TestServer(app)) as cli:
            # Original Stop relay.
            r1 = await cli.post(
                f"/api/sessions/{session_id}/chat",
                json={"message": "wake"},
                headers={"Authorization": "Bearer sk-test", "Idempotency-Key": "stop#dedded"},
            )
            # Deliberate re-wake with the distinct suffixed key.
            r2 = await cli.post(
                f"/api/sessions/{session_id}/chat",
                json={"message": "wake"},
                headers={"Authorization": "Bearer sk-test", "Idempotency-Key": "stop#dedded:rewake"},
            )
            assert r1.status == 200 and r2.status == 200

    assert mock_run.await_count == 2, "re-wake must reach the agent, not be deduped"
