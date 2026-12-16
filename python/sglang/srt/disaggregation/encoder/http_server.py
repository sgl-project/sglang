"""HTTP API layer for the EPD encoder server.

This module is designed to be replaceable by a Rust implementation.
It contains the FastAPI application, HTTP route handlers, HTTP lifecycle, and
response conversion. Backend scheduling and process management are provided by
the protocol-neutral :mod:`runtime` module.

GPU tensor operations remain in :mod:`server.MMEncoder`.
"""

import asyncio
import contextlib
import logging
import threading
import time
import uuid
from http import HTTPStatus
from typing import Annotated, List, Optional

import requests as http_requests
import uvicorn
import zmq
from fastapi import Body, FastAPI
from fastapi.responses import ORJSONResponse, Response
from fastapi.routing import APIRoute

import sglang.srt.disaggregation.encoder.server as server_module
from sglang.srt.arg_groups.model_override_base import model_config_of
from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX
from sglang.srt.disaggregation.encoder.runtime import (
    MINIMUM_PNG_PICTURE_BASE64,
    DPDispatcher,
    EncoderRuntime,
    EncoderScheduler,
    execute_encode_pipeline,
    launch_dp_runtime,
    launch_local_runtime,
    send_staged_embedding,
    validate_encode_request,
)
from sglang.srt.disaggregation.encoder.server import (
    MMEncoder,
    MMError,
)
from sglang.srt.entrypoints.server_utils import add_prometheus_middleware
from sglang.srt.environ import envs
from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on, initialize_dsv41_sm90
from sglang.srt.managers.io_struct import (
    ProfileReq,
    ProfileReqType,
    sock_send,
    wrap_as_pickle,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.observability.trace import fastapi_telemetry_disabled_kwargs
from sglang.srt.runtime_context import (
    get_disagg,
    get_observability,
    get_parallel,
    get_serving,
    publish,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import configure_logger
from sglang.srt.utils.auth import add_api_key_middleware
from sglang.srt.utils.network import NetworkAddress, get_local_ip_auto

logger = logging.getLogger(__name__)

HEALTH_CHECK_TIMEOUT = 30

# Registration lives in each bootstrap's memory; a prefill/decode restart,
# or a bootstrap opened after the startup retries, needs encoder re-registration.
# The refresh interval is arbitrary.
_REGISTER_REFRESH_INTERVAL_S = 30.0

# Above aiohttp's 15 s client keep-alive, so clients always drop an idle
# connection first: a server-side close racing a client's reuse resets the
# request, and a starved event loop makes uvicorn's 5 s default fire early.
HTTP_KEEP_ALIVE_S = 75
# Minimal WAV: 16kHz mono 16-bit PCM, 160 samples (0.01s) of silence
MINIMUM_WAV_SILENCE_BASE64 = "UklGRmQBAABXQVZFZm10IBAAAAABAAEAgD4AAAB9AAACABAAZGF0YUABAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=="

encoder: Optional[MMEncoder] = None
send_sockets: List[zmq.Socket] = []
encoder_scheduler: Optional[EncoderScheduler] = None
local_runtime: Optional[EncoderRuntime] = None

# DP mode (--dp-size > 1): the protocol-neutral runtime owns worker processes
# and ZMQ; HTTP only keeps the dispatcher handle used by route handlers.
dp_dispatcher: Optional["DPDispatcher"] = None


@contextlib.asynccontextmanager
async def _lifespan(app: FastAPI):
    if dp_dispatcher is not None:
        dp_dispatcher.start()
        yield
        return
    if local_runtime is not None:
        local_runtime.start()
    try:
        yield
    finally:
        if local_runtime is not None:
            await local_runtime.stop()


app = FastAPI(lifespan=_lifespan, **fastapi_telemetry_disabled_kwargs())
# Peers call the data routes without a key, so only the admin levels are enforced here.
add_api_key_middleware(app, get_keys=lambda: (None, get_serving().admin_api_key))


def _register_encoder_url_with_bootstrap():
    """Asynchronously register this encoder with each bootstrap URL.

    Spawns a daemon thread that retries each URL independently with bounded
    backoff.  The encoder's own startup is not blocked: if some bootstrap
    server is slow or unreachable, only the background worker waits.

    Inspired by ``_ensure_prefill_info`` in disaggregation/decode.py: each
    target keeps its own retry count and is retried at a fixed interval
    instead of serialising sleeps in a single thread.
    """

    host = get_serving().host
    if not host or host in ("0.0.0.0", "::"):
        host = get_local_ip_auto(get_serving().host)
    scheme = "https" if get_serving().ssl_certfile else "http"
    encoder_url = NetworkAddress(host, get_serving().port).to_url(scheme)
    payload = {"url": encoder_url}
    bootstrap_urls = list(get_disagg().encoder_register_urls)
    if not bootstrap_urls:
        return

    max_retries = 30
    retry_interval = 5.0
    request_timeout = 5.0

    def _try_register_once(bootstrap_url: str) -> bool:
        try:
            resp = http_requests.post(
                f"{bootstrap_url}/register_encoder_url",
                json=payload,
                timeout=request_timeout,
            )
            if resp.status_code == 200:
                logger.info(
                    f"Registered encoder URL '{encoder_url}' with bootstrap "
                    f"at {bootstrap_url}"
                )
                return True
            logger.warning(
                f"Bootstrap {bootstrap_url} returned {resp.status_code}: {resp.text}"
            )
        except Exception as e:
            logger.debug(f"Register attempt to {bootstrap_url} failed: {e}")
        return False

    def _listed_by(bootstrap_url: str) -> Optional[bool]:
        # None: the bootstrap did not answer (down, restarting, not open yet).
        try:
            resp = http_requests.get(
                f"{bootstrap_url}/list_encoder_urls", timeout=request_timeout
            )
            if resp.status_code == 200:
                return encoder_url in resp.json().get("encoder_urls", [])
        except Exception as e:
            logger.debug(f"List encoders at {bootstrap_url} failed: {e}")
        return None

    def _healthy() -> bool:
        # The bootstrap health check's probe: an encoder it evicted as
        # unhealthy is not pushed back in by its own refresh.
        try:
            resp = http_requests.get(f"{encoder_url}/health", timeout=request_timeout)
            return resp.status_code == 200
        except Exception:
            return False

    def _refresh_once() -> None:
        missing = [url for url in bootstrap_urls if _listed_by(url) is False]
        if not missing or not _healthy():
            return
        for bootstrap_url in missing:
            if _try_register_once(bootstrap_url):
                logger.info(
                    f"Re-registered encoder URL '{encoder_url}' with {bootstrap_url}, "
                    "which did not list it (restarted or started after this encoder)."
                )

    refresh_registration = dsv41_sm90_on("epd")

    def _worker():
        pending = list(bootstrap_urls)
        retry_count = {url: 0 for url in pending}
        while pending:
            still_pending = []
            for bootstrap_url in pending:
                if _try_register_once(bootstrap_url):
                    continue
                retry_count[bootstrap_url] += 1
                if retry_count[bootstrap_url] >= max_retries:
                    if refresh_registration:
                        logger.error(
                            f"Giving up on bootstrap {bootstrap_url} after "
                            f"{max_retries} attempts; retrying every "
                            f"{_REGISTER_REFRESH_INTERVAL_S:.0f} s."
                        )
                    else:
                        logger.error(
                            f"Giving up on bootstrap {bootstrap_url} after "
                            f"{max_retries} attempts. Encoder discovery via this "
                            f"bootstrap will be incomplete."
                        )
                    continue
                still_pending.append(bootstrap_url)
            pending = still_pending
            if pending:
                time.sleep(retry_interval)
        while refresh_registration:
            time.sleep(_REGISTER_REFRESH_INTERVAL_S)
            try:
                _refresh_once()
            except Exception as e:
                logger.warning(f"Encoder registration refresh failed: {e}")

    threading.Thread(
        target=_worker, daemon=True, name="encoder-bootstrap-register"
    ).start()


def _unregister_encoder_url_from_bootstrap():
    host = get_serving().host
    if not host or host in ("0.0.0.0", "::"):
        host = get_local_ip_auto(get_serving().host)
    scheme = "https" if get_serving().ssl_certfile else "http"
    encoder_url = NetworkAddress(host, get_serving().port).to_url(scheme)
    payload = {"url": encoder_url}

    for bootstrap_url in get_disagg().encoder_register_urls:
        try:
            resp = http_requests.delete(
                f"{bootstrap_url}/unregister_encoder_url",
                json=payload,
                timeout=2.0,
            )
            if resp.status_code == 200:
                logger.info(
                    f"Unregistered encoder URL '{encoder_url}' from "
                    f"bootstrap at {bootstrap_url}"
                )
            else:
                logger.warning(
                    f"Bootstrap {bootstrap_url} returned "
                    f"{resp.status_code} on unregister: {resp.text}"
                )
        except Exception as e:
            logger.debug(f"Unregister from {bootstrap_url} failed: {e}")


def launch_server(server_args: ServerArgs):
    global dp_dispatcher, encoder, encoder_scheduler, local_runtime, send_sockets

    configure_logger(server_args, prefix=" encode_server")
    publish(server_args, role="encoder")
    # DP workers initialize their own flags, not this HTTP process's. Resolve
    # here too; an opt-out restart clears old flags without reading the model.
    initialize_dsv41_sm90(
        model_config=(
            model_config_of(server_args) if envs.SGLANG_OPT_DSV41_SM90.get() else None
        )
    )
    app.router.routes[:] = [
        route
        for route in app.router.routes
        if not (
            isinstance(route, APIRoute)
            and route.endpoint
            in (handle_preprocess_meta_request, handle_release_request_images)
        )
    ]
    app.openapi_schema = None
    if dsv41_sm90_on("epd"):
        app.post("/preprocess_meta")(handle_preprocess_meta_request)
        app.post("/release_request_images")(handle_release_request_images)
    if get_parallel().num_dp_ranks > 1:
        dp_dispatcher = launch_dp_runtime(server_args)
        # runtime initializes multiprocess metrics before spawning;
        # HTTP only exposes their endpoint.
        if get_observability().enable_metrics:
            add_prometheus_middleware(app)
    else:
        local_runtime = launch_local_runtime(server_args)
        # Compatibility aliases for the existing HTTP request path. Runtime is
        # now the sole constructor and lifecycle owner of these objects.
        encoder = local_runtime.encoder
        encoder_scheduler = local_runtime.scheduler
        send_sockets = local_runtime.send_sockets
        if get_observability().enable_metrics:
            add_prometheus_middleware(app)

    # Register this encoder's URL with prefill server(s) if configured.
    if get_disagg().encoder_register_urls:
        import atexit

        _register_encoder_url_with_bootstrap()
        atexit.register(_unregister_encoder_url_from_bootstrap)

    http_options = (
        {"timeout_keep_alive": HTTP_KEEP_ALIVE_S} if dsv41_sm90_on("epd") else {}
    )
    uvicorn.run(
        app,
        host=get_serving().host,
        port=get_serving().port,
        **http_options,
    )


def _summarise_dp_broadcast(results: List[dict]) -> Response:
    # Treat missing/None content as failure so a stuck rank doesn't hide
    # behind the others' "ok". Status = the most severe per-rank error code
    # (5xx beats 4xx) rather than a blanket 400, so a worker's 500/503/504
    # isn't misreported as a client error.
    msgs: List[str] = []
    error_codes: List[int] = []
    for r in results:
        content = r.get("content")
        if isinstance(content, dict):
            msgs.append(content.get("msg", ""))
            if not content.get("ok"):
                # Worker ran but reported a logical failure; no transport code,
                # so treat as a bad request (matches the non-DP profile path).
                error_codes.append(int(r.get("_error_code") or HTTPStatus.BAD_REQUEST))
        else:
            msgs.append(r.get("_error", "unknown error"))
            error_codes.append(
                int(r.get("_error_code") or HTTPStatus.INTERNAL_SERVER_ERROR)
            )
    status_code = 200 if not error_codes else max(error_codes)
    return Response(
        content="\n".join(msgs) + "\n",
        status_code=status_code,
    )


async def _drain_health_encode(
    health_encoder: MMEncoder, encode_task: asyncio.Task, req_id: str
):
    """Finish a dispatched TP probe before releasing its state and lock."""
    result = None
    cleanup_failed = False
    try:
        result = await asyncio.shield(encode_task)
    except Exception:
        logger.exception("Encoder health check failed for req_id=%s", req_id)
    finally:
        try:
            await asyncio.shield(health_encoder.release_request(req_id))
        except Exception:
            cleanup_failed = True
            logger.exception("Encoder health cleanup failed for req_id=%s", req_id)
        finally:
            health_encoder.encode_dispatch_lock.release()
    return None if cleanup_failed else result


@app.post("/encode")
async def handle_encode_request(request: dict):
    request = dict(request)
    if err := validate_encode_request(request):
        return ORJSONResponse(
            status_code=HTTPStatus.BAD_REQUEST,
            content={
                "status": "error",
                "message": err,
                "req_id": request.get("req_id"),
            },
        )
    request.pop("_prefetched_mm_items", None)
    req_id = request["req_id"]
    start_time = time.monotonic()
    time_stats_json = request.pop("time_stats_json", None)
    if dp_dispatcher is not None:
        if time_stats_json:
            request = dict(request)
            request["time_stats_json"] = time_stats_json
        try:
            result = await dp_dispatcher.dispatch(request)
        except MMError as e:
            # Surface MMError.code (503 when all workers dead) instead of
            # FastAPI's default 500.
            logger.error(f"DP dispatch refused req_id={req_id}: {e}")
            return ORJSONResponse(
                status_code=int(e.code),
                content={"status": "error", "message": str(e), "req_id": req_id},
            )
        if result.get("_error") is not None:
            error_type = result.get("_error_type", "")
            # `or` (not `dict.get(key, default)`) so explicit None falls back too.
            status_code = result.get("_error_code") or (
                HTTPStatus.BAD_REQUEST
                if error_type == "ValueError"
                else HTTPStatus.INTERNAL_SERVER_ERROR
            )
            error_msg = result["_error"] or error_type or "encoder DP worker error"
            logger.error(f"DP worker error for req_id={req_id}: {error_msg}")
            return ORJSONResponse(
                status_code=status_code,
                content={
                    "status": "error",
                    "message": error_msg,
                    "req_id": req_id,
                },
            )
        elapsed = time.monotonic() - start_time
        logger.info(
            f"[{req_id}] /encode completed in {elapsed:.3f}s, "
            f"modality={request.get('modality', 'image')}"
        )
        content = result.get("content")
        return ORJSONResponse(content=content)

    try:
        if time_stats_json:
            request["time_stats_json"] = time_stats_json
        content = await execute_encode_pipeline(
            encoder,
            encoder_scheduler,
            request,
            send_sockets=send_sockets,
        )
        elapsed = time.monotonic() - start_time
        logger.info(
            f"[{req_id}] /encode completed in {elapsed:.3f}s, "
            f"modality={request.get('modality', 'image')}"
        )
        return ORJSONResponse(content=content)
    except asyncio.TimeoutError:
        return ORJSONResponse(
            status_code=HTTPStatus.GATEWAY_TIMEOUT,
            content={
                "status": "error",
                "message": "encoder batch timed out",
                "req_id": req_id,
            },
        )
    except MMError as e:
        return ORJSONResponse(
            status_code=int(e.code),
            content={"status": "error", "message": str(e), "req_id": req_id},
        )
    except Exception as e:
        error_msg = str(e)
        logger.error(f"Unexpected error in encoder logic for {req_id}: {error_msg}")
        return ORJSONResponse(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            content={
                "status": "error",
                "message": error_msg,
                "req_id": req_id,
            },
        )


def _error_response(status_code, message: str, req_id: str) -> ORJSONResponse:
    return ORJSONResponse(
        status_code=int(status_code),
        content={"status": "error", "message": message, "req_id": req_id},
    )


@app.post("/release_request_images")
async def handle_release_request_images(request: dict):
    """Best-effort PD abort cleanup, independent of embedding send lifetime."""
    from sglang.srt.disaggregation.encoder.request_image_cache import RequestImageCache

    scope = request.get("scope")
    if not RequestImageCache.eligible(scope, "http://image"):
        return _error_response(400, "invalid request image scope", "")
    if dp_dispatcher is not None:
        results = await dp_dispatcher.broadcast(
            {"_dp_type": "release_request_images", "scope": scope}, timeout=5
        )
        if any(result.get("_error") for result in results):
            return _error_response(503, "encoder cache release failed", "")
        return ORJSONResponse(content={"workers": [r["content"] for r in results]})
    if encoder is None:
        return _error_response(HTTPStatus.SERVICE_UNAVAILABLE, "encoder not ready", "")
    cache = encoder.preprocessor.request_image_cache
    if cache is None:
        return _error_response(HTTPStatus.NOT_FOUND, "no request image cache", "")
    cache.release_scope(scope)
    return ORJSONResponse(content=cache.stats())


@app.post("/preprocess_meta")
async def handle_preprocess_meta_request(request: dict):
    """Preprocess-only metadata (grids, token counts, hashes, aux) for EPD
    decode workers, which never consume the embedding itself."""
    req_id = request["req_id"]
    if dp_dispatcher is not None:
        try:
            result = await dp_dispatcher.dispatch(
                {**request, "_dp_type": "preprocess_meta"}
            )
        except MMError as e:
            return _error_response(e.code, str(e), req_id)
        if result.get("_error") is not None:
            status_code = result.get("_error_code") or (
                HTTPStatus.BAD_REQUEST
                if result.get("_error_type") == "ValueError"
                else HTTPStatus.INTERNAL_SERVER_ERROR
            )
            return _error_response(
                status_code,
                result["_error"] or result.get("_error_type") or "preprocess_meta failed",
                req_id,
            )
        return ORJSONResponse(content=result.get("content"))
    if encoder is None:
        return _error_response(
            HTTPStatus.SERVICE_UNAVAILABLE, "encoder not ready", req_id
        )
    try:
        return ORJSONResponse(content=await encoder.preprocess_meta(request))
    except MMError as e:
        return _error_response(e.code, str(e), req_id)
    except Exception as e:
        logger.error(f"Unexpected error in preprocess_meta for {req_id}: {e}")
        return _error_response(HTTPStatus.INTERNAL_SERVER_ERROR, str(e), req_id)


@app.post("/send")
async def handle_send_request(request: dict):
    """Mooncake-only: drive the RDMA push of a staged embedding. The zmq
    backends deliver embeddings inline during /encode and never call /send."""
    req_id = request["req_id"]
    if dp_dispatcher is not None:
        try:
            result = await dp_dispatcher.dispatch_send(request)
        except MMError as e:
            logger.error(f"DP dispatch_send refused req_id={req_id}: {e}")
            return Response(
                content=f"Encoder DP worker send error: {e}",
                status_code=int(e.code),
            )
        if result.get("_error"):
            status_code = result.get("_error_code") or int(
                HTTPStatus.INTERNAL_SERVER_ERROR
            )
            logger.error(
                f"DP worker send error for req_id={req_id}: {result['_error']}"
            )
            return Response(
                content=f"Encoder DP worker send error: {result['_error']}",
                status_code=status_code,
            )
        return ORJSONResponse(content=result.get("content"))
    try:
        sent = await send_staged_embedding(
            encoder,
            request,
            # A pre-refcount decoder may have sibling ranks still to send.
            release_without_count=False,
        )
    except Exception as error:
        logger.error("Mooncake send failed for req_id=%s: %s", req_id, error)
        return ORJSONResponse(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            content={
                "status": "error",
                "message": str(error),
                "req_id": req_id,
            },
        )
    if not sent:
        # No transfer happened: fail fast rather than 200 + a phantom count.
        return ORJSONResponse(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            content={
                "status": "error",
                "message": f"no staged embedding for req_id={req_id} (already released)",
                "req_id": req_id,
            },
        )
    return ORJSONResponse(content=None)


@app.post("/scheduler_receive_meta_data")
async def handle_scheduler_receive_meta_data(request: dict):
    """Decoder pull endpoint for the per-part encode metadata. Blocks until the
    encode publishes its sizes, so a pull that beats the encode simply waits."""
    req_id = request["req_id"]
    if dp_dispatcher is not None:
        try:
            result = await dp_dispatcher.dispatch_wait_metadata(request)
        except MMError as e:
            return ORJSONResponse(
                status_code=int(e.code),
                content={"status": "error", "message": str(e), "req_id": req_id},
            )
        if result.get("_error"):
            return ORJSONResponse(
                status_code=result.get("_error_code")
                or int(HTTPStatus.INTERNAL_SERVER_ERROR),
                content={
                    "status": "error",
                    "message": result["_error"],
                    "req_id": req_id,
                },
            )
        meta = result.get("content")
    else:
        try:
            meta = await server_module.meta_registry.wait(req_id)
        except asyncio.TimeoutError:
            logger.error(f"[{req_id}] /scheduler_receive_meta_data timed out")
            return ORJSONResponse(
                status_code=HTTPStatus.GATEWAY_TIMEOUT,
                content={
                    "status": "error",
                    "message": "encode metadata not ready",
                    "req_id": req_id,
                },
            )
    if meta is None or meta.get("error") is not None:
        message = meta["error"] if meta else "encode metadata missing"
        return ORJSONResponse(
            status_code=(meta or {}).get(
                "error_code", HTTPStatus.INTERNAL_SERVER_ERROR
            ),
            content={"status": "error", "message": message, "req_id": req_id},
        )
    return ORJSONResponse(
        content={
            "req_id": req_id,
            "part_idx": request["part_idx"],
            "embedding_size": meta["embedding_size"],
            "embedding_len": meta["embedding_len"],
            "embedding_dim": meta["embedding_dim"],
        }
    )


@app.post("/scheduler_receive_url")
async def handle_scheduler_receive_url_request(request: dict):
    if dp_dispatcher is not None:
        try:
            result = await dp_dispatcher.dispatch_register_destinations(request)
        except MMError as e:
            return ORJSONResponse(
                status_code=int(e.code),
                content={
                    "status": "error",
                    "message": str(e),
                    "req_id": request["req_id"],
                },
            )
        if result.get("_error") is not None:
            return ORJSONResponse(
                status_code=result.get("_error_code")
                or int(HTTPStatus.INTERNAL_SERVER_ERROR),
                content={
                    "status": "error",
                    "message": result["_error"] or "encoder DP registration failed",
                    "req_id": request["req_id"],
                },
            )
        return ORJSONResponse(content=None)
    if encoder is None:
        return ORJSONResponse(
            status_code=HTTPStatus.SERVICE_UNAVAILABLE,
            content={
                "status": "error",
                "message": "encoder not ready",
                "req_id": request["req_id"],
            },
        )
    try:
        await encoder.register_embedding_destinations(
            request["req_id"],
            request["receive_count"],
            [request["receive_url"]],
        )
    except MMError as e:
        return ORJSONResponse(
            status_code=int(e.code),
            content={
                "status": "error",
                "message": str(e),
                "req_id": request["req_id"],
            },
        )
    return ORJSONResponse(content=None)


@app.get("/health")
@app.get("/health_generate")
async def health_generate():
    """
    Health check endpoint for the encoder server.
    Performs a dummy encode to verify the encoder is functional.
    Returns 200 if the encoder is healthy, 503 otherwise.
    """
    if dp_dispatcher is not None:
        # Strict: any dead (exited) rank fails health → orchestrator restarts.
        if not dp_dispatcher.all_ranks_alive:
            return Response(status_code=503)
        # Process-liveness (proc.sentinel) can't see a worker that's alive but
        # wedged (hung GPU / NCCL deadlock / stalled ZMQ). Probe every rank with
        # a tiny dummy encode; each worker runs it only when idle and otherwise
        # reports healthy at once, keeping the probe off the GPU under load.
        try:
            results = await dp_dispatcher.broadcast(
                {"_dp_type": "health_encode"},
                timeout=HEALTH_CHECK_TIMEOUT,
            )
        except MMError:
            return Response(status_code=503)
        if any(r.get("_error") for r in results):
            return Response(status_code=503)
        return Response(status_code=200)
    if encoder is None:
        return Response(status_code=503)

    # Pick the first available modality for the dummy encode
    if encoder.supports_modality(Modality.IMAGE):
        mm_items = [f"data:image/png;base64,{MINIMUM_PNG_PICTURE_BASE64}"]
        modality = Modality.IMAGE
    elif encoder.supports_modality(Modality.AUDIO):
        mm_items = [f"data:audio/wav;base64,{MINIMUM_WAV_SILENCE_BASE64}"]
        modality = Modality.AUDIO
    else:
        # No processor available, fall back to liveness check only
        return Response(status_code=200)

    # The dispatch lock spans V4.1 forwards; only recent completion can bypass it.
    if (
        encoder.dsv41_epd
        and encoder.has_pending_embeddings()
        and encoder.last_embedding_completed_at is not None
        and time.monotonic() - encoder.last_embedding_completed_at
        < HEALTH_CHECK_TIMEOUT
    ):
        return Response(status_code=200)

    # uuid keeps rids unique across workers; a bare time.time() can collide.
    req_id = f"{HEALTH_CHECK_RID_PREFIX}_{uuid.uuid4().hex}"
    owns_dispatch_lock = False
    try:
        dummy_request = {
            "mm_items": mm_items,
            "modality": modality.name,
            "req_id": req_id,
            "num_parts": 1,
            "part_idx": 0,
        }

        # A health encode participates in the same TP collectives as a real
        # request. Serialize its broadcast and rank-0 forward with every other
        # collective dispatch, then recheck whether traffic made the probe
        # unnecessary while it waited for the lock.
        await encoder.encode_dispatch_lock.acquire()
        owns_dispatch_lock = True
        if encoder.has_pending_embeddings():
            return Response(status_code=200)
        for socket in send_sockets:
            sock_send(socket, wrap_as_pickle(dummy_request))

        encode_task = asyncio.create_task(
            encoder.encode(
                mm_items=mm_items,
                modality=modality,
                req_id=req_id,
                num_parts=1,
                part_idx=0,
            )
        )
        drain_task = asyncio.create_task(
            _drain_health_encode(encoder, encode_task, req_id)
        )
        # The drain task now owns the lock and request state. A probe timeout or
        # client disconnect must not let a later request overtake its TP work.
        owns_dispatch_lock = False
        result = await asyncio.wait_for(
            asyncio.shield(drain_task),
            timeout=HEALTH_CHECK_TIMEOUT,
        )

        if result is None:
            return Response(status_code=503)
        _, _, _, error_msg, _ = result

        if error_msg:
            logger.error(f"Encoder health check failed: {error_msg}")
            return Response(status_code=503)

        return Response(status_code=200)

    except asyncio.TimeoutError:
        logger.error(f"Encoder health check timed out after {HEALTH_CHECK_TIMEOUT}s")
        return Response(status_code=503)
    except Exception as e:
        logger.error(f"Encoder health check failed: {e}")
        return Response(status_code=503)
    finally:
        if owns_dispatch_lock:
            encoder.encode_dispatch_lock.release()


@app.api_route("/start_profile", methods=["GET", "POST"])
async def start_profile_async(obj: Annotated[Optional[ProfileReq], Body()] = None):
    if dp_dispatcher is not None:
        if obj is not None:
            obj.req_type = ProfileReqType.START_PROFILE
        try:
            results = await dp_dispatcher.broadcast(
                {"_dp_type": "start_profile", "profile_req": obj}
            )
        except MMError as e:
            return Response(content=f"{e}\n", status_code=int(e.code))
        return _summarise_dp_broadcast(results)
    if encoder is None:
        return Response(content="encoder not ready\n", status_code=503)
    req = obj or ProfileReq()
    req.req_type = ProfileReqType.START_PROFILE
    for socket in send_sockets:
        sock_send(socket, req)
    ok, msg = encoder.profiler.start(req)
    if ok:
        detail = (
            f"Start profiling. output_dir={encoder.profiler.output_dir} "
            f"profile_id={encoder.profiler.profile_id}\n"
        )
        return Response(content=detail, status_code=200)
    return Response(
        content=(msg or "Start profiling failed.\n"), status_code=HTTPStatus.BAD_REQUEST
    )


@app.api_route("/stop_profile", methods=["GET", "POST"])
async def stop_profile_async():
    if dp_dispatcher is not None:
        try:
            results = await dp_dispatcher.broadcast({"_dp_type": "stop_profile"})
        except MMError as e:
            return Response(content=f"{e}\n", status_code=int(e.code))
        return _summarise_dp_broadcast(results)
    if encoder is None:
        return Response(content="encoder not ready\n", status_code=503)
    req = ProfileReq(req_type=ProfileReqType.STOP_PROFILE)
    for socket in send_sockets:
        sock_send(socket, req)
    ok, msg = encoder.profiler.stop()
    if ok:
        return Response(content="Stop profiling.\n", status_code=200)
    return Response(
        content=(msg or "Stop profiling failed.\n"), status_code=HTTPStatus.BAD_REQUEST
    )
