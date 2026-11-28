"""Versioned opt-in HTTP surface for durable, tokenized text turns."""

from __future__ import annotations

import hashlib
import json
from contextlib import aclosing
from dataclasses import asdict
from functools import partial
from typing import Annotated, Any, Callable, Literal

import msgspec
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from sglang.srt.entrypoints.api_contract import generate_contract_error
from sglang.srt.runtime_context import get_disagg, get_model, get_serving
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.session.durable_coordinator import (
    DurableSessionCoordinator,
    DurableTurnContext,
)
from sglang.srt.session.durable_pd import (
    DurablePDCacheMiss,
    DurablePrefillPeer,
    DurablePrefillUnavailable,
    pd_cache_salt,
    prefill_room,
)
from sglang.srt.session.durable_service import DurableStoreClient
from sglang.srt.session.durable_types import (
    CheckpointAttempt,
    DurableSessionError,
    HistoryCorrupted,
    IdempotencyConflict,
    LeaseConflict,
    RequiredHistoryQuotaExceeded,
    SessionClosed,
    SessionKey,
    SessionNotFound,
    StoreUnavailable,
    TurnRequest,
    VersionConflict,
    canonical_json,
)
from sglang.srt.session.retention_gc import complete_checkpoint_groups

Identifier = Annotated[str, Field(min_length=1, pattern=r"^[^\x00]+$")]
TokenID = Annotated[int, Field(ge=0, lt=2**31)]


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class CreateSession(_Body):
    session_id: Identifier
    expires_at: float | None = None


class SessionScope(_Body):
    incarnation_id: Identifier


class CreateBranch(SessionScope):
    branch_id: Identifier
    source_branch_id: Identifier | None = None
    source_commit_id: Identifier | None = None
    checkpoint_boundary: Annotated[int, Field(gt=0)] | None = None


class GenerateTurn(SessionScope):
    session_id: Identifier
    branch_id: Identifier = "main"
    turn_id: Identifier
    expected_head_version: Annotated[int, Field(ge=0)]
    idempotency_key: Identifier
    input_ids: list[TokenID]
    input_revision: Identifier = "tokenized-v1"
    input_mode: Literal["append"] = "append"
    resume_policy: Literal["replay_allowed"] = "replay_allowed"
    sampling_params: dict[str, Any] = Field(default_factory=dict)
    prompt_metadata: dict[str, Any] = Field(default_factory=dict)
    interaction: dict[str, Any] = Field(default_factory=dict)
    stream: bool = False


class PrefillTurn(SessionScope):
    tenant_id: Identifier
    session_id: Identifier
    branch_id: Identifier
    idempotency_key: Identifier
    writer_epoch: Annotated[int, Field(ge=1)]
    attempt_id: Identifier
    model_identity: Identifier
    parent_commit_id: Identifier | None
    replay_without_cache: bool = False


class AppendEvent(SessionScope):
    branch_id: Identifier = "main"
    idempotency_key: Identifier
    kind: Identifier
    payload: dict[str, Any]


def _settings():
    serving = get_serving()
    if not serving.durable_session_store_socket:
        raise HTTPException(404, "Durable session API is not enabled")
    if not serving.durable_session_model_identity:
        raise HTTPException(503, "Durable replay requires an immutable model identity")
    return serving


def _key(serving, session_id, incarnation_id):
    return SessionKey(serving.durable_session_tenant_id, session_id, incarnation_id)


def _http_error(exc):
    if isinstance(exc, SessionNotFound):
        code = 404
    elif isinstance(exc, SessionClosed):
        code = 410
    elif isinstance(exc, (IdempotencyConflict, LeaseConflict, VersionConflict)):
        code = 409
    elif isinstance(exc, StoreUnavailable):
        code = 503
    elif isinstance(exc, RequiredHistoryQuotaExceeded):
        code = 507
    elif isinstance(exc, HistoryCorrupted):
        code = 500
    else:
        code = 400
    return HTTPException(code, str(exc))


async def _call(serving, method, *args, **kwargs):
    try:
        return await DurableStoreClient(serving.durable_session_store_socket).call(
            method, *args, **kwargs
        )
    except (DurableSessionError, ValueError, TypeError) as exc:
        raise _http_error(exc) from exc


def _effective_sampling(input_ids, params, manager):
    # Reuse the native sampling schema even though the durable envelope is a
    # separate API. Internal normalized fields must never become client input.
    contract_error = generate_contract_error(
        {"input_ids": list(input_ids), "sampling_params": params}
    )
    if contract_error is not None:
        raise ValueError(contract_error)
    sampling = SamplingParams(**params)
    sampling.normalize(manager.tokenizer)
    sampling.verify(manager.model_config.vocab_size)
    if sampling.n != 1 or sampling.beam_width is not None:
        raise ValueError("A durable turn requires one output sequence")
    effective = {
        name: msgspec.to_builtins(getattr(sampling, name))
        for name in sampling.__struct_fields__
    }
    if effective.get("stop_token_ids") is not None:
        effective["stop_token_ids"] = sorted(effective["stop_token_ids"])
    return effective


def _model_identity(serving):
    model = get_model()
    return hashlib.sha256(
        canonical_json(
            {
                "declared_identity": serving.durable_session_model_identity,
                "weight_version": serving.weight_version,
                "dtype": model.dtype,
                "quantization": model.quantization,
            }
        ).encode()
    ).hexdigest()


def _facts(body: GenerateTurn, serving, manager):
    params = {**(serving.preferred_sampling_params or {}), **body.sampling_params}
    effective = _effective_sampling(body.input_ids, params, manager)
    return TurnRequest(
        body.turn_id,
        body.idempotency_key,
        tuple(body.input_ids),
        _model_identity(serving),
        body.input_revision,
        canonical_json({"requested": params, "effective": effective}),
        canonical_json(body.prompt_metadata),
        canonical_json(body.interaction),
    ), params


def create_durable_router(get_manager: Callable) -> APIRouter:
    router = APIRouter(prefix="/v1/durable", tags=["durable sessions"])

    @router.post("/sessions")
    async def create_session(body: CreateSession):
        serving = _settings()
        result = await _call(
            serving,
            "create_session",
            serving.durable_session_tenant_id,
            body.session_id,
            expires_at=body.expires_at,
        )
        return asdict(result)

    @router.get("/sessions/{session_id}")
    async def inspect_session(
        session_id: str,
        branch_id: str = "main",
        include_tokens: bool = False,
        include_checkpoints: bool = False,
    ):
        serving = _settings()
        manifest = await _call(
            serving,
            "get_current_session",
            serving.durable_session_tenant_id,
            session_id,
        )
        head = await _call(serving, "get_head", manifest.key, branch_id)
        response = {"session": asdict(manifest), "head": asdict(head)}
        if include_tokens:
            response["token_ids"] = await _call(
                serving, "read_history", manifest.key, branch_id
            )
        if include_checkpoints:
            records = (
                await _call(
                    serving, "read_checkpoints", manifest.key, head.head_commit_id
                )
                if head.head_commit_id
                else ()
            )
            complete_ids = {
                checkpoint.checkpoint_id
                for group in complete_checkpoint_groups(
                    (0, checkpoint) for checkpoint in records
                ).values()
                for checkpoint in group
            }
            response["published_checkpoints"] = [
                {
                    "checkpoint_id": checkpoint.checkpoint_id,
                    "checkpoint_boundary": checkpoint.checkpoint_boundary,
                    "materialized_len": checkpoint.materialized_len,
                    "logical_committed_len": checkpoint.logical_committed_len,
                    "tp_rank": checkpoint.tp_rank,
                    "tp_size": checkpoint.tp_size,
                    "complete_rank_set": checkpoint.checkpoint_id in complete_ids,
                }
                for checkpoint in records
            ]
        return response

    @router.post("/sessions/{session_id}/close")
    async def close_session(session_id: str, body: SessionScope):
        serving = _settings()
        await _call(
            serving, "close_session", _key(serving, session_id, body.incarnation_id)
        )
        return {"closed": True}

    @router.post("/sessions/{session_id}/branches")
    async def create_branch(session_id: str, body: CreateBranch):
        serving = _settings()
        head = await _call(
            serving,
            "create_branch",
            _key(serving, session_id, body.incarnation_id),
            body.branch_id,
            source_branch_id=body.source_branch_id,
            source_commit_id=body.source_commit_id,
            checkpoint_boundary=body.checkpoint_boundary,
        )
        return asdict(head)

    @router.post("/sessions/{session_id}/branches/{branch_id:path}/close")
    async def close_branch(session_id: str, branch_id: str, body: SessionScope):
        serving = _settings()
        await _call(
            serving,
            "close_branch",
            _key(serving, session_id, body.incarnation_id),
            branch_id,
        )
        return {"closed": True}

    @router.get("/sessions/{session_id}/events")
    async def read_events(
        session_id: str,
        branch_id: str = "main",
        after_seq: int = 0,
        limit: int = 1000,
        through_commit_id: str | None = None,
    ):
        serving = _settings()
        manifest = await _call(
            serving,
            "get_current_session",
            serving.durable_session_tenant_id,
            session_id,
        )
        events = await _call(
            serving,
            "read_events",
            manifest.key,
            branch_id,
            after_seq=after_seq,
            limit=limit,
            through_commit_id=through_commit_id,
        )
        return {"events": [asdict(event) for event in events]}

    @router.post("/sessions/{session_id}/events")
    async def append_event(session_id: str, body: AppendEvent):
        serving = _settings()
        try:
            payload_json = canonical_json(body.payload)
        except (ValueError, TypeError) as exc:
            raise _http_error(exc) from exc
        event = await _call(
            serving,
            "append_event",
            _key(serving, session_id, body.incarnation_id),
            body.branch_id,
            idempotency_key=body.idempotency_key,
            kind=body.kind,
            payload_json=payload_json,
        )
        return asdict(event)

    @router.post("/prefill", status_code=204, include_in_schema=False)
    async def prefill_turn(body: PrefillTurn, raw_request: Request):
        serving = _settings()
        if get_disagg().disaggregation_mode != "prefill":
            raise HTTPException(404, "Durable Prefill is unavailable on this worker")
        if serving.allow_auto_truncate:
            raise HTTPException(400, "Durable Prefill requires exact input")
        if body.tenant_id != serving.durable_session_tenant_id:
            raise HTTPException(404, "Unknown durable Prefill tenant")
        if body.model_identity != _model_identity(serving):
            raise HTTPException(
                409, "Durable Prefill model identity differs from Decode"
            )
        key = _key(serving, body.session_id, body.incarnation_id)
        attempt = CheckpointAttempt(
            key,
            body.branch_id,
            body.idempotency_key,
            body.writer_epoch,
            body.attempt_id,
            body.model_identity,
            body.parent_commit_id,
        )
        input_ids, sampling_json = await _call(serving, "read_prefill_input", attempt)
        await _call(serving, "validate_restore_attempt", attempt)
        manager = get_manager()
        sampling = json.loads(sampling_json)
        params = {**(serving.preferred_sampling_params or {}), **sampling["requested"]}
        try:
            effective = _effective_sampling(input_ids, params, manager)
        except (ValueError, TypeError) as exc:
            raise _http_error(exc) from exc
        if canonical_json(effective) != canonical_json(sampling["effective"]):
            raise HTTPException(409, "Durable Prefill sampling differs from Decode")

        from sglang.srt.managers.io_struct import GenerateReqInput

        request = GenerateReqInput(
            rid=f"durable-prefill-{attempt.attempt_id}",
            input_ids=list(input_ids),
            sampling_params=params,
            bootstrap_room=prefill_room(attempt),
            cache_salt=pd_cache_salt(
                attempt, replay_without_cache=body.replay_without_cache
            ),
        )
        request.durable_checkpoint_attempt = attempt
        async with aclosing(manager.generate_request(request, raw_request)) as outputs:
            async for output in outputs:
                finish = output["meta_info"].get("finish_reason")
                if finish and finish["type"] == "length":
                    return Response(status_code=204)
                if finish:
                    break
        raise HTTPException(503, "Durable Prefill transfer did not complete")

    @router.post("/generate")
    async def generate_turn(body: GenerateTurn, raw_request: Request):
        serving = _settings()
        if serving.allow_auto_truncate:
            raise HTTPException(
                400, "Durable input must be exact; disable automatic truncation"
            )
        disagg = get_disagg()
        peer = None
        if (
            disagg.disaggregation_mode == "decode"
            and serving.durable_session_prefill_url
        ):
            try:
                peer = DurablePrefillPeer.from_config(serving, disagg)
            except ValueError as exc:
                raise HTTPException(503, str(exc)) from exc
        elif disagg.disaggregation_mode != "null":
            raise HTTPException(
                400,
                "Durable replay requires a colocated worker or Decode with a configured Prefill peer",
            )
        manager = get_manager()
        try:
            facts, params = _facts(body, serving, manager)
        except (ValueError, TypeError) as exc:
            raise _http_error(exc) from exc
        context = DurableTurnContext(
            _key(serving, body.session_id, body.incarnation_id),
            body.branch_id,
            body.expected_head_version,
        )
        coordinator = DurableSessionCoordinator(
            DurableStoreClient(serving.durable_session_store_socket)
        )

        async def infer(input_ids, attempt, *, replay_without_cache):
            from sglang.srt.managers.io_struct import GenerateReqInput

            request = GenerateReqInput(
                input_ids=list(input_ids),
                sampling_params=dict(params),
                stream=body.stream,
                cache_salt=pd_cache_salt(
                    attempt, replay_without_cache=replay_without_cache
                ),
            )
            if serving.durable_session_checkpoint_dir or peer is not None:
                request.durable_checkpoint_attempt = attempt
            if peer is not None:
                request.bootstrap_host = peer.host
                request.bootstrap_port = peer.bootstrap_port
                request.bootstrap_room = prefill_room(attempt)
            decode = manager.generate_request(request, raw_request)
            async with aclosing(
                peer.generate(
                    decode, attempt, replay_without_cache=replay_without_cache
                )
                if peer
                else decode
            ) as outputs:
                async for output in outputs:
                    yield output

        async def results():
            try:
                exposed = False
                for replay_without_cache in (False, True):
                    try:
                        async with aclosing(
                            coordinator.generate(
                                context,
                                facts,
                                partial(
                                    infer, replay_without_cache=replay_without_cache
                                ),
                                incremental=body.stream
                                and serving.incremental_streaming_output,
                            )
                        ) as outputs:
                            async for output in outputs:
                                exposed = True
                                yield output
                        return
                    except (DurablePDCacheMiss, DurablePrefillUnavailable):
                        # The coordinator releases the old writer before the
                        # next attempt acquires its own epoch and transfer room.
                        if peer is None or exposed or replay_without_cache:
                            raise
            except (DurableSessionError, ValueError, TypeError) as exc:
                raise _http_error(exc) from exc

        if body.stream:

            async def stream():
                try:
                    async with aclosing(results()) as outputs:
                        async for output in outputs:
                            yield b"data: " + canonical_json(output).encode() + b"\n\n"
                except HTTPException as exc:
                    yield (
                        b"data: "
                        + canonical_json(
                            {
                                "error": {
                                    "message": exc.detail,
                                    "code": exc.status_code,
                                },
                                "durable": False,
                            }
                        ).encode()
                        + b"\n\n"
                    )
                yield b"data: [DONE]\n\n"

            return StreamingResponse(stream(), media_type="text/event-stream")
        final = None
        async for output in results():
            final = output
        return JSONResponse(final)

    return router
