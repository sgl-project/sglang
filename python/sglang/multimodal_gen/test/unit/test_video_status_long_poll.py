"""Long-polled video status: GET /v1/videos/{id} with `Prefer: wait` and `If-None-Match`."""

import asyncio
import time

import httpx
import pytest
from fastapi import FastAPI

from sglang.multimodal_gen.runtime.entrypoints.openai import video_api
from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import VideoResponse
from sglang.multimodal_gen.runtime.entrypoints.openai.stores import (
    VideoJobStore,
    media_tenant,
)

JOB_ID = "video_test"
QUEUED = '"queued-0"'
# Held reads that must end early ask for this long and are given ANSWER_S to end.
LONG_WAIT_S = 30
ANSWER_S = 5


def _job(**fields):
    return {
        "id": JOB_ID,
        "model": "test",
        "status": "queued",
        "progress": 0,
        "created_at": 1,
        **fields,
    }


@pytest.fixture
def store(monkeypatch):
    store = VideoJobStore()
    monkeypatch.setattr(video_api, "VIDEO_STORE", store)
    return store


def _serve(test):
    app = FastAPI()
    app.include_router(video_api.router)

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            await test(client)

    asyncio.run(run())


async def _read(client, *, etag=None, wait=None, video_id=JOB_ID, **kwargs):
    headers = {}
    if wait is not None:
        headers["Prefer"] = f"wait={wait}"
    if etag is not None:
        headers["If-None-Match"] = etag
    return await client.get(f"/v1/videos/{video_id}", headers=headers, **kwargs)


async def _answer(read):
    return await asyncio.wait_for(read, ANSWER_S)


async def _held_read(client, etag):
    read = asyncio.create_task(_read(client, etag=etag, wait=LONG_WAIT_S))
    await asyncio.sleep(0.1)
    assert not read.done(), "the read did not wait on an unchanged tag"
    return read


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"If-None-Match": QUEUED},
        {"Prefer": f"wait={LONG_WAIT_S}"},
        {"Prefer": "wait=0", "If-None-Match": QUEUED},
        {"Prefer": "respond-async", "If-None-Match": QUEUED},
    ],
)
def test_read_without_both_headers_is_unchanged(store, headers):
    """Only `Prefer: wait` > 0 together with `If-None-Match` waits; any other read
    answers at once with the job as before, plus its ETag (never a 304)."""

    async def test(client):
        await store.upsert(JOB_ID, _job())
        response = await _answer(client.get(f"/v1/videos/{JOB_ID}", headers=headers))
        assert response.status_code == 200
        assert response.json() == VideoResponse(**_job()).model_dump(mode="json")
        assert response.headers["ETag"] == QUEUED
        assert "Preference-Applied" not in response.headers

        missing = await _answer(client.get("/v1/videos/video_missing", headers=headers))
        assert missing.status_code == 404
        assert missing.json() == {"detail": "Video not found"}
        assert "ETag" not in missing.headers

    _serve(test)


def test_held_read_waits_the_full_time_when_nothing_moves(store):
    async def test(client):
        await store.upsert(JOB_ID, _job())
        started = time.monotonic()
        response = await _read(client, etag=QUEUED, wait=0.3)
        assert time.monotonic() - started >= 0.25
        assert response.status_code == 200
        assert response.headers["ETag"] == QUEUED
        assert response.headers["Preference-Applied"] == "wait=0.3"
        assert response.json() == VideoResponse(**_job()).model_dump(mode="json")

    _serve(test)


def test_updates_that_keep_status_and_progress_do_not_end_the_wait(store):
    async def test(client):
        await store.upsert(JOB_ID, _job())
        await store.record_scheduler_progress(JOB_ID, 10)
        started = time.monotonic()
        read = asyncio.create_task(_read(client, etag='"in_progress-10"', wait=0.5))
        await asyncio.sleep(0.1)
        assert not read.done()
        await store.record_scheduler_progress(JOB_ID, 10)
        await store.record_scheduler_progress(JOB_ID, 5)
        await store.record_scheduler_preview(
            JOB_ID, 0, step=1, total=10, mime="image/webp", payload=b"preview"
        )
        await store.update_fields(JOB_ID, {"revised_prompt": "a revised prompt"})
        response = await _answer(read)
        assert time.monotonic() - started >= 0.45
        assert response.headers["ETag"] == '"in_progress-10"'
        assert response.json()["revised_prompt"] == "a revised prompt"

    _serve(test)


@pytest.mark.parametrize(
    "move, status, progress",
    [
        ("progress", "in_progress", 10),
        ("complete", "completed", 100),
        ("fail", "failed", 0),
        ("delete", None, None),
    ],
)
def test_held_read_wakes_when_the_job_moves(store, move, status, progress):
    async def test(client):
        await store.upsert(JOB_ID, _job())
        read = await _held_read(client, QUEUED)
        if move == "progress":
            await store.record_scheduler_progress(JOB_ID, 10)
        elif move == "complete":
            await store.update_fields(
                JOB_ID, {"status": "completed", "progress": 100, "completed_at": 2}
            )
        elif move == "fail":
            await store.update_fields(
                JOB_ID, {"status": "failed", "error": {"message": "failed"}}
            )
        else:
            await store.pop(JOB_ID)
        response = await _answer(read)
        if status is None:
            assert response.status_code == 404
            return
        assert response.status_code == 200
        assert response.headers["ETag"] == f'"{status}-{progress}"'
        assert response.headers["Preference-Applied"] == f"wait={LONG_WAIT_S}"
        assert (response.json()["status"], response.json()["progress"]) == (
            status,
            progress,
        )

    _serve(test)


def test_every_held_read_wakes(store):
    async def test(client):
        await store.upsert(JOB_ID, _job())
        reads = [await _held_read(client, QUEUED) for _ in range(3)]
        await store.record_scheduler_progress(JOB_ID, 40)
        responses = await _answer(asyncio.gather(*reads))
        assert [r.headers["ETag"] for r in responses] == ['"in_progress-40"'] * 3

    _serve(test)


def test_stale_tag_is_answered_at_once(store):
    async def test(client):
        await store.upsert(JOB_ID, _job())
        await store.record_scheduler_progress(JOB_ID, 25)
        response = await _answer(_read(client, etag=QUEUED, wait=LONG_WAIT_S))
        assert response.status_code == 200
        assert response.headers["ETag"] == '"in_progress-25"'
        assert response.json()["progress"] == 25

        unknown = await _answer(
            _read(client, etag=QUEUED, wait=LONG_WAIT_S, video_id="video_missing")
        )
        assert unknown.status_code == 404

    _serve(test)


def test_wait_is_read_from_headers_never_the_query_string(store):
    """The status URL stays the plain job URL, so access logs and routes see only the
    job; a wait in the query string is ignored."""
    app = FastAPI()
    app.include_router(video_api.router)
    parameters = app.openapi()["paths"]["/v1/videos/{video_id}"]["get"]["parameters"]
    assert {(p["in"], p["name"]) for p in parameters} == {
        ("path", "video_id"),
        ("header", "prefer"),
        ("header", "if-none-match"),
    }

    async def test(client):
        await store.upsert(JOB_ID, _job())
        query = {"wait": LONG_WAIT_S, "prefer": f"wait={LONG_WAIT_S}"}
        response = await _answer(_read(client, etag=QUEUED, params=query))
        assert response.status_code == 200
        assert "Preference-Applied" not in response.headers

    _serve(test)


@pytest.mark.parametrize(
    "prefer, wait_s",
    [
        (None, 0),
        ("", 0),
        ("wait=5", 5),
        ("respond-async, wait=2.5", 2.5),
        ("Wait = 7", 7),
        ('wait="3"', 3),
        ("wait=600", 60),
        ("wait=-1", 0),
        ("wait=soon", 0),
        ("return=minimal", 0),
    ],
)
def test_preferred_wait_is_capped_at_60_s(prefer, wait_s):
    assert video_api._preferred_wait_s(prefer) == wait_s


def test_held_read_sees_only_its_own_tenant():
    store = VideoJobStore()

    async def as_tenant(tenant, operation):
        token = media_tenant.set(tenant)
        try:
            return await operation()
        finally:
            media_tenant.reset(token)

    def wait():
        return store.wait_for_change(JOB_ID, etag=QUEUED, timeout_s=LONG_WAIT_S)

    async def run():
        await as_tenant("a", lambda: store.upsert(JOB_ID, _job()))
        # Outside the owner's scope there is no job to wait on.
        for tenant in ("b", None):
            assert await _answer(as_tenant(tenant, wait)) is None

        owner = asyncio.create_task(as_tenant("a", wait))
        await asyncio.sleep(0.1)
        assert not owner.done()
        # The scheduler reports progress outside any tenant scope.
        await store.record_scheduler_progress(JOB_ID, 10)
        assert (await _answer(owner))["progress"] == 10

    asyncio.run(run())
