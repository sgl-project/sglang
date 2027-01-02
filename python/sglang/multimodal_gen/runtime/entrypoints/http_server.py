# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

import asyncio
import os
import signal
import uuid
from contextlib import asynccontextmanager, suppress
from typing import TYPE_CHECKING, Optional

import httpx
import psutil
import pybase64
import torch
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from sglang.multimodal_gen import envs as diffusion_envs
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.distributed.parallel_state import get_world_rank
from sglang.multimodal_gen.runtime.entrypoints.action import api as action_api
from sglang.multimodal_gen.runtime.entrypoints.action import openpi
from sglang.multimodal_gen.runtime.entrypoints.control_requests import (
    StartProfileReq,
    StopProfileReq,
)
from sglang.multimodal_gen.runtime.entrypoints.local_media import request_media_scope
from sglang.multimodal_gen.runtime.entrypoints.openai import image_api, video_api
from sglang.multimodal_gen.runtime.entrypoints.openai.media_privacy import (
    PRIVATE_CACHE_CONTROL,
    MediaGatewayMiddleware,
    read_gateway_key,
    validate_gateway_payload,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.prompt_enhancement import (
    PromptEnhancer,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.protocol import (
    VertexGenerateReqInput,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.realtime import (
    realtime_video_api,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.utils import build_sampling_params
from sglang.multimodal_gen.runtime.entrypoints.openai.video_cancel import (
    start_cancel_publisher,
    stop_cancel_publisher,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.video_progress import (
    run_progress_listener,
)
from sglang.multimodal_gen.runtime.entrypoints.post_training import (
    rollout_api,
    weights_api,
)
from sglang.multimodal_gen.runtime.entrypoints.scheduler_client import (
    async_scheduler_client,
    run_zeromq_broker,
)
from sglang.multimodal_gen.runtime.entrypoints.utils import (
    prepare_request,
    save_outputs,
)
from sglang.multimodal_gen.runtime.managers.scheduler_components.request_watchdog import (
    start_request_watchdog,
)
from sglang.multimodal_gen.runtime.observability.logging import (
    globally_suppress_loggers,
)
from sglang.multimodal_gen.runtime.observability.metrics import configure_metrics
from sglang.multimodal_gen.runtime.observability.perf_logger import RequestMetrics
from sglang.multimodal_gen.runtime.server_args import ServerArgs, get_global_server_args
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.warmup.server import (
    AutoResidencyProbeOOM,
    allows_explicit_warmup_residency_calibration,
    maybe_apply_auto_residency,
    run_async_client_warmup,
    should_run_synthetic_server_warmup,
)
from sglang.srt.entrypoints.server_utils import add_prometheus_middleware
from sglang.srt.environ import envs
from sglang.srt.multimodal.media_budget import media_budget
from sglang.srt.observability.http_request_metrics import (
    add_http_request_metrics_middleware,
    init_http_request_metrics,
)
from sglang.srt.observability.trace import fastapi_telemetry_disabled_kwargs
from sglang.srt.utils.auth import add_api_key_middleware
from sglang.srt.utils.json_response import orjson_response
from sglang.version import __version__

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.disaggregation.orchestrator import (
        DiffusionServer,
    )
    from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req

logger = init_logger(__name__)

VERTEX_ROUTE = os.environ.get("AIP_PREDICT_ROUTE", "/vertex_generate")
SERVER_WARMUP_BYPASS_PATHS = (
    "/metrics",
    "/liveness",
    "/health",
    "/health_generate",
    "/model_info",
    "/server_info",
)


async def _wait_until_http_live(server_args: ServerArgs) -> None:
    """for server warmup"""
    liveness_url = f"{server_args.url()}/liveness"
    # Probe the local server directly: a loopback liveness check must never be
    # routed through an HTTP proxy. trust_env=False also avoids crashing startup
    # on a malformed proxy env var, since httpx parses *_PROXY/NO_PROXY when the
    # client is constructed (raising httpx.InvalidURL before any request). See #28493.
    async with httpx.AsyncClient(trust_env=False) as client:
        # the first probe runs during the lifespan startup, before uvicorn
        # listens; it is live a few milliseconds later, so poll often (still
        # 120 s in all)
        for _ in range(2400):
            try:
                response = await client.get(liveness_url, timeout=5.0)
                if response.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            await asyncio.sleep(0.05)
    raise RuntimeError(f"HTTP server did not become live at {liveness_url}")


async def _run_server_warmup_after_http_live(app: FastAPI) -> None:
    server_args = app.state.server_args
    warmup_done = app.state.server_warmup_done

    def check_backend() -> None:
        error = async_scheduler_client.failure_reason or _backend_failure(app)
        if error is not None:
            async_scheduler_client.mark_failed(error)
            raise RuntimeError(error)

    try:
        check_backend()
        if not should_run_synthetic_server_warmup(server_args):
            warmup_done.set()
            return

        await _wait_until_http_live(server_args)

        forward = async_scheduler_client.forward
        try:
            await run_async_client_warmup(
                server_args,
                forward,
                check_backend=check_backend,
            )
        except AutoResidencyProbeOOM:
            if not allows_explicit_warmup_residency_calibration(server_args):
                raise
            logger.warning("Warmup hit an OOM; trying the calibrated residency plan")
            check_backend()
            await maybe_apply_auto_residency(server_args, forward)
            # The planner can skip an adjustment, roll it back, or validate only
            # minimum steps. Readiness requires the complete original warmup to
            # pass.
            await run_async_client_warmup(
                server_args,
                forward,
                rewarm=True,
                check_backend=check_backend,
            )
        else:
            check_backend()
            await maybe_apply_auto_residency(server_args, forward)
        # A worker can exit after replying, before the periodic monitor runs.
        check_backend()
        logger.info("The server is fired up and ready to roll!")
        warmup_done.set()
    except asyncio.CancelledError:
        raise
    except Exception as e:
        logger.error("Server warmup failed; aborting startup: %s", e, exc_info=True)
        if not async_scheduler_client.failure_reason:
            async_scheduler_client.mark_failed(f"Server warmup failed: {e}")
        warmup_done.set()
        os.kill(os.getpid(), signal.SIGTERM)


def build_route_request_models(app: FastAPI) -> None:
    """Build the routes' pydantic models now; FastAPI otherwise builds them on the
    first matching request (~17 ms). The OpenAPI schema resolves the same models."""
    try:
        app.openapi()
    except Exception:
        logger.debug("Route model prebuild failed", exc_info=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. Initialize the singleton client that connects to the backend Scheduler
    server_args = app.state.server_args
    build_route_request_models(app)
    async_scheduler_client.initialize(server_args)
    warmup_done = asyncio.Event()
    app.state.server_warmup_done = warmup_done

    # 2. Start the ZMQ Broker in the background to handle offline requests
    broker_task = asyncio.create_task(run_zeromq_broker(server_args))
    app.state.broker_task = broker_task
    backend_monitor = asyncio.create_task(_monitor_backend(app))
    request_watchdog = start_request_watchdog(
        server_args, app.state.worker_processes, async_scheduler_client.mark_failed
    )
    # 3. Receive per-step progress of video jobs from the replica drivers
    progress_task = None
    if server_args.progress_endpoint is not None:
        progress_task = asyncio.create_task(
            run_progress_listener(server_args.progress_endpoint)
        )
    # 4. Send the ids of deleted video jobs to the replica drivers
    if server_args.cancel_endpoint is not None:
        start_cancel_publisher(server_args.cancel_endpoint, server_args.dp_size)
    warmup_task = None
    if server_args.warmup_mode == "server":
        warmup_task = asyncio.create_task(_run_server_warmup_after_http_live(app))
    else:
        warmup_done.set()

    try:
        app.state.prompt_enhancer = (
            PromptEnhancer.from_file(server_args.prompt_enhancer_config)
            if server_args.prompt_enhancer_config is not None
            else None
        )
        yield
    finally:
        backend_monitor.cancel()
        with suppress(asyncio.CancelledError):
            await backend_monitor
        if request_watchdog is not None:
            request_watchdog.cancel()
            with suppress(asyncio.CancelledError):
                await request_watchdog
        if warmup_task is not None and not warmup_task.done():
            warmup_task.cancel()
            with suppress(asyncio.CancelledError):
                await warmup_task

        # On shutdown
        logger.info("FastAPI app is shutting down...")
        await video_api.shutdown_video_jobs()
        if app.state.prompt_enhancer is not None:
            await app.state.prompt_enhancer.close()
        broker_task.cancel()
        try:
            await broker_task
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.exception("Offline request broker failed")
        if progress_task is not None:
            progress_task.cancel()
            with suppress(asyncio.CancelledError):
                await progress_task
        stop_cancel_publisher()
        async_scheduler_client.close()


# Health router
health_router = APIRouter()


@health_router.get("/liveness")
async def liveness():
    """Report that the HTTP server is accepting requests."""
    return {"status": "ok"}


def _backend_failure(app: FastAPI) -> str | None:
    if app.state.disagg_server is not None and not app.state.disagg_server.is_alive:
        return "Disaggregation router exited; restart the server."
    if app.state.broker_task is not None and app.state.broker_task.done():
        return "Offline request broker exited; restart the server."
    for worker in app.state.worker_processes:
        try:
            # is_running also detects PID reuse; an unreaped child is still a zombie
            if worker.is_running() and worker.status() != psutil.STATUS_ZOMBIE:
                continue
        except psutil.NoSuchProcess:
            pass
        return (
            f"Scheduler worker exited (pid={worker.pid}); restart the server. "
            "Possible SIGKILL from a host/cgroup OOM: check memory.events "
            "(oom_kill) and kernel logs."
        )
    return None


async def _monitor_backend(app: FastAPI) -> None:
    # Do not probe through the scheduler: a dead non-output rank can leave
    # its peers blocked in collectives, unable to answer even a health RPC.
    while True:
        error = _backend_failure(app)
        if error is not None:
            logger.error(error)
            async_scheduler_client.mark_failed(error)
            return
        await asyncio.sleep(1)


@health_router.get("/health")
async def health(request: Request):
    """Report readiness for normal inference traffic."""
    error = async_scheduler_client.failure_reason or _backend_failure(request.app)
    if error is not None:
        return orjson_response({"status": "unhealthy"}, status_code=503)
    if not request.app.state.server_warmup_done.is_set():
        return Response(status_code=503)
    return {"status": "ok"}


@health_router.get("/models", deprecated=True)
async def get_models(request: Request):
    """
    Get information about the model served by this server.

    .. deprecated::
        Use /v1/models instead for OpenAI-compatible model discovery.
        This endpoint will be removed in a future version.
    """
    from sglang.multimodal_gen.runtime.entrypoints.openai.common_api import (
        get_served_pipeline_class,
    )

    server_args: ServerArgs = request.app.state.server_args
    pipeline_cls = get_served_pipeline_class(server_args)

    response = {
        "model_path": server_args.model_path,
        "num_gpus": server_args.num_gpus,
        "task_type": server_args.pipeline_config.task_type.name,
        "supported_task_types": [
            task.name for task in server_args.pipeline_config.get_supported_task_types()
        ],
        "dit_precision": server_args.pipeline_config.dit_precision,
        "vae_precision": server_args.pipeline_config.vae_precision,
        "vae_decode_precision": server_args.pipeline_config.vae_decode_precision,
    }

    if pipeline_cls:
        response["pipeline_name"] = pipeline_cls.pipeline_name
        response["pipeline_class"] = pipeline_cls.__name__

    return response


@health_router.get("/server_info")
async def server_info_endpoint(request: Request):
    """Get server information.

    Returns fields compatible with the LLM engine's /server_info, so a client
    that discovers LLM workers through it discovers diffusion workers too.
    """
    server_args: ServerArgs = request.app.state.server_args

    return {
        "model_path": server_args.model_path,
        "served_model_name": server_args.served_model_name,
        "tp_size": server_args.tp_size,
        "dp_size": server_args.dp_size,
        "version": __version__,
    }


@health_router.get("/model_info")
async def model_info_endpoint(request: Request):
    """Get model information.

    Returns fields compatible with the LLM engine's /model_info, so a client
    reads a diffusion worker's capabilities as it reads an LLM worker's.
    """
    from sglang.multimodal_gen.runtime.entrypoints.openai.common_api import (
        get_served_pipeline_class,
    )

    server_args: ServerArgs = request.app.state.server_args
    task_type = server_args.pipeline_config.task_type
    supported_tasks = server_args.pipeline_config.get_supported_task_types()

    try:
        pipeline_cls = get_served_pipeline_class(server_args)
    except Exception:
        logger.warning("Failed to resolve model info from registry", exc_info=True)
        pipeline_cls = None

    return {
        # Fields that identify the worker's model
        "model_path": server_args.model_path,
        "is_generation": True,
        "model_type": "diffusion",
        "architectures": [pipeline_cls.__name__] if pipeline_cls else None,
        # Fields matching the LLM engine's /model_info shape
        "has_image_understanding": any(
            task.accepts_image_input() for task in supported_tasks
        ),
        "has_audio_understanding": False,
        # Diffusion-specific fields
        "task_type": task_type.name,
        "supported_task_types": [task.name for task in supported_tasks],
        "output_types": sorted({task.data_type().name for task in supported_tasks}),
        "is_image_gen": task_type.is_image_gen(),
    }


@health_router.get("/health_generate")
async def health_generate(request: Request):
    """Compatibility readiness endpoint; no generation is issued."""
    return await health(request)


@health_router.get("/stats")
async def stats_endpoint(request: Request):
    """Get runtime statistics including disagg pipeline metrics.

    Returns queue depth, request counts, latency, throughput, etc.
    Sends a GetDisaggStatsReq to the scheduler via ZMQ and returns the result.
    """
    from sglang.multimodal_gen.runtime.entrypoints.control_requests import (
        GetDisaggStatsReq,
    )

    server_args: ServerArgs = request.app.state.server_args
    response: dict = {
        "status": "ok",
        "model_path": server_args.model_path,
    }

    # Query the scheduler for disagg metrics
    try:
        stats_response = await async_scheduler_client.forward(GetDisaggStatsReq())
        if hasattr(stats_response, "output") and stats_response.output is not None:
            response["disagg"] = stats_response.output
    except Exception as e:
        response["disagg"] = {"error": str(e)}

    return response


class ProfileReqInput(BaseModel):
    """
    Request input for profile endpoints.
    Similar to LLM's ProfileReqInput for consistency.
    """

    # Directory to save traces. Uses SGLANG_TORCH_PROFILER_DIR env var if not provided.
    output_dir: Optional[str] = None
    # Activities to profile: ["CPU", "GPU"]
    activities: Optional[list[str]] = None
    # Whether to record stack traces
    with_stack: Optional[bool] = None
    # Whether to record tensor shapes
    record_shapes: Optional[bool] = None


class ProfileReqOutput(BaseModel):
    """Response output for profile endpoints."""

    success: bool
    message: str


# Global profiler state for online serving
_global_profiler_state = {
    "profiler": None,
    "is_profiling": False,
    "profile_id": None,
}


@health_router.get("/start_profile", operation_id="start_profile_get")
@health_router.post("/start_profile", operation_id="start_profile_post")
async def start_profile(request: Request, obj: Optional[ProfileReqInput] = None):
    """Start profiling."""
    import time as time_module

    if _global_profiler_state["is_profiling"]:
        return Response(
            content="Profiling is already in progress. Call /stop_profile first.\n",
            status_code=400,
        )

    try:
        # Get parameters
        if obj is None:
            obj = ProfileReqInput()

        output_dir = obj.output_dir or envs.SGLANG_TORCH_PROFILER_DIR.get()

        profile_id = str(int(time_module.time()))

        with_stack = obj.with_stack or envs.SGLANG_PROFILE_WITH_STACK.get()
        record_shapes = obj.record_shapes or envs.SGLANG_PROFILE_RECORD_SHAPES.get()

        try:
            rank = get_world_rank()
        except Exception:
            logger.warning("Failed to get world rank, defaulting to 0")
            rank = 0

        # Lazy import to reduce import time (see issue #10492)
        from sglang.multimodal_gen.runtime.observability.profiler import (
            SGLDiffusionProfiler,
        )

        http_profiler = SGLDiffusionProfiler(
            request_id=profile_id,
            rank=rank,
            full_profile=True,
            activities=obj.activities,
            num_steps=-1,
            num_inference_steps=100,
            log_dir=output_dir,
            with_stack=with_stack,
            record_shapes=record_shapes,
            is_host=True,
        )
        _global_profiler_state["profiler"] = http_profiler
        _global_profiler_state["profile_id"] = profile_id

        start_req = StartProfileReq(
            output_dir=output_dir,
            profile_id=profile_id,
            activities=obj.activities,
            with_stack=with_stack,
            record_shapes=record_shapes,
        )
        try:
            response = await async_scheduler_client.forward(start_req)
            if response.error:
                logger.warning(f"GPU Worker profiler warning: {response.error}")
        except Exception as e:
            logger.warning(f"Could not start GPU Worker profiler: {e}")

        _global_profiler_state["is_profiling"] = True

        logger.info(
            f"Profilers started with profile_id={profile_id}. Output: {output_dir}"
        )

        return Response(
            content=f"Profiling started (profile_id={profile_id}). Traces will be saved to: {output_dir}\n",
            status_code=200,
        )

    except Exception as e:
        logger.error(f"Failed to start profiler: {e}")
        return Response(
            content=f"Failed to start profiler: {str(e)}\n",
            status_code=500,
        )


@health_router.get("/stop_profile", operation_id="stop_profile_get")
@health_router.post("/stop_profile", operation_id="stop_profile_post")
async def stop_profile():
    """Stop profiling and save traces."""
    if not _global_profiler_state["is_profiling"]:
        return Response(
            content="Profiling is not in progress. Call /start_profile first.\n",
            status_code=400,
        )

    errors = []
    profile_id = _global_profiler_state.get("profile_id", "unknown")

    host_failed = False
    try:
        profiler = _global_profiler_state["profiler"]
        if profiler is not None:
            profiler.stop(export_trace=True, dump_rank=None)
    except Exception as e:
        host_failed = True
        errors.append(f"HTTP Server: {e}")

    try:
        response = await async_scheduler_client.forward(
            StopProfileReq(export_trace=True)
        )
        if response.error:
            errors.append(f"GPU Worker: {response.error}")
    except Exception as e:
        errors.append(f"GPU Worker: {e}")
    finally:
        _global_profiler_state["profiler"] = None
        _global_profiler_state["is_profiling"] = False
        _global_profiler_state["profile_id"] = None

    if errors:
        details = "; ".join(errors)
        if host_failed:
            logger.error(
                "Failed to stop profiler (profile_id=%s): %s", profile_id, details
            )
            return Response(
                content=f"Failed to stop profiler: {details}\n", status_code=500
            )
        message = (
            f"Profiling stopped (profile_id={profile_id}) with warnings: {details}"
        )
        logger.warning(message)
        return Response(content=f"{message}\n", status_code=200)

    logger.info("Profilers stopped (profile_id=%s).", profile_id)
    return Response(
        content=f"Profiling stopped (profile_id={profile_id}). Traces saved to SGLANG_TORCH_PROFILER_DIR.\n",
        status_code=200,
    )


def make_serializable(obj):
    """Serialize output metadata without copying tensors back to the CPU."""
    if isinstance(obj, torch.Tensor):
        return None
    if isinstance(obj, RequestMetrics):
        return obj.to_dict()
    if isinstance(obj, dict):
        return {k: make_serializable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [make_serializable(v) for v in obj]
    return obj


def encode_video_to_base64(file_path: str):
    with open(file_path, "rb") as f:
        content = f.read()
    if not content:
        raise ValueError(f"Empty model output file: {file_path}")
    return pybase64.b64encode(content).decode("utf-8")


async def forward_to_scheduler(
    req_obj: "Req",
    sp: SamplingParams,
):
    """Forwards request to scheduler and processes the result."""
    try:
        response = await async_scheduler_client.forward(req_obj)
        if response.error:
            raise RuntimeError(response.error)
        if response.output is None and response.output_file_paths is None:
            raise RuntimeError("Model generation returned no output.")

        if response.output_file_paths:
            output_file_path = response.output_file_paths[0]
        else:
            output_file_path = sp.output_file_path()
            save_outputs(
                [response.output[0]],
                sp.data_type,
                sp.fps,
                True,
                lambda _idx: output_file_path,
                audio=response.audio,
                audio_sample_rate=response.audio_sample_rate,
                output_compression=sp.output_compression,
                x264_preset=sp.x264_preset,
                enable_frame_interpolation=sp.enable_frame_interpolation,
                frame_interpolation_exp=sp.frame_interpolation_exp,
                frame_interpolation_scale=sp.frame_interpolation_scale,
                frame_interpolation_model_path=sp.frame_interpolation_model_path,
                enable_upscaling=sp.enable_upscaling,
                upscaling_model_path=sp.upscaling_model_path,
                upscaling_scale=sp.upscaling_scale,
            )

        data = vars(response).copy()
        data["output"] = await asyncio.to_thread(
            encode_video_to_base64, output_file_path
        )

        return make_serializable(data)

    except Exception as e:
        logger.error("Error during generation: %s", e, exc_info=True)
        return {"error": str(e)}


vertex_router = APIRouter()


# Bounds for POST /vertex_generate (see #52345): every instance fans out to
# its own scheduler forward, each holding a ZMQ REQ socket open until the
# reply arrives. Without a cap, one request with thousands of instances
# exhausts the HTTP process's file descriptors ("Too many open files") and
# degrades /health and the other generation endpoints.
_vertex_forward_semaphore: asyncio.Semaphore | None = None


def _vertex_instance_limit() -> int:
    # A non-positive limit would reject every request (or deadlock the
    # semaphore); clamp to 1 so a misconfigured env var degrades to
    # one-instance-at-a-time instead of breaking the endpoint outright.
    return max(1, diffusion_envs.SGLANG_DIFFUSION_MAX_VERTEX_INSTANCES)


def _vertex_concurrency_limit() -> int:
    return max(1, diffusion_envs.SGLANG_DIFFUSION_VERTEX_MAX_CONCURRENCY)


def _get_vertex_forward_semaphore() -> asyncio.Semaphore:
    global _vertex_forward_semaphore
    if _vertex_forward_semaphore is None:
        _vertex_forward_semaphore = asyncio.Semaphore(_vertex_concurrency_limit())
    return _vertex_forward_semaphore


def _validate_vertex_instances(instances: list[dict]) -> None:
    limit = _vertex_instance_limit()
    if len(instances) > limit:
        raise HTTPException(
            status_code=413,
            detail=(
                f"Too many instances in /vertex_generate request: "
                f"{len(instances)} > {limit} "
                f"(SGLANG_DIFFUSION_MAX_VERTEX_INSTANCES={limit})."
            ),
        )


async def _forward_vertex_request(
    semaphore: asyncio.Semaphore, req_obj: "Req", sp: SamplingParams
):
    async with semaphore:
        return await forward_to_scheduler(req_obj, sp)


@vertex_router.post(VERTEX_ROUTE)
async def vertex_generate(vertex_req: VertexGenerateReqInput):
    if not vertex_req.instances:
        return orjson_response({"predictions": []})

    _validate_vertex_instances(vertex_req.instances)

    server_args = get_global_server_args()
    params = vertex_req.parameters or {}

    requests = []

    for inst in vertex_req.instances:
        rid = f"vertex_{uuid.uuid4()}"

        try:
            sp = build_sampling_params(
                rid,
                prompt=inst.get("prompt") or inst.get("text"),
                image_path=inst.get("image") or inst.get("image_url"),
                num_frames=params.get("num_frames"),
                fps=params.get("fps"),
                width=params.get("width"),
                height=params.get("height"),
                guidance_scale=params.get("guidance_scale"),
                save_output=params.get("save_output"),
            )
            requests.append(prepare_request(server_args, sampling_params=sp))
        except (TypeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # validate every instance before creating coroutines or dispatching work
    # Bound in-flight forwards: each one holds a ZMQ REQ socket open, so an
    # unbounded gather exhausts file descriptors (see _validate_vertex_instances).
    semaphore = _get_vertex_forward_semaphore()
    results = await asyncio.gather(
        *(
            _forward_vertex_request(semaphore, req, req.sampling_params)
            for req in requests
        )
    )

    return orjson_response({"predictions": results})


class _ServingHTTPMiddleware:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] == "websocket":
            with request_media_scope():
                return await self.app(scope, receive, send)
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def send_private(message: Message):
            # Attach before the response starts, including file streaming and metrics mode.
            if message["type"] == "http.response.start":
                MutableHeaders(scope=message)["Cache-Control"] = PRIVATE_CACHE_CONTROL
            await send(message)

        # completed results and diagnostics remain readable after a worker failure
        requires_backend = scope["method"] == "POST" or scope["path"] in (
            "/v1/models",
            "/models",
        )
        backend_failed = requires_backend and bool(
            async_scheduler_client.failure_reason
        )
        warmup_done = getattr(scope["app"].state, "server_warmup_done", None)
        if (
            not backend_failed
            and warmup_done is not None
            and not warmup_done.is_set()
            and scope["path"] not in SERVER_WARMUP_BYPASS_PATHS
            and not async_scheduler_client.failure_reason
        ):
            await warmup_done.wait()
            backend_failed = bool(async_scheduler_client.failure_reason)
        if backend_failed:
            response = orjson_response(
                {"error": "Inference backend unavailable"}, status_code=503
            )
            return await response(scope, receive, send_private)
        with media_budget(), request_media_scope():
            await self.app(scope, receive, send_private)


def create_app(
    server_args: ServerArgs,
    *,
    worker_pids: tuple[int, ...] = (),
    disagg_server: "DiffusionServer | None" = None,
):
    """
    Create and configure the FastAPI application instance.
    """
    globally_suppress_loggers()
    app = FastAPI(lifespan=lifespan, **fastapi_telemetry_disabled_kwargs())
    app.state.worker_processes = [psutil.Process(pid) for pid in worker_pids]
    app.state.disagg_server = disagg_server
    app.state.broker_task = None
    if server_args.enable_metrics:
        configure_metrics()
        add_prometheus_middleware(app)
        add_http_request_metrics_middleware(app)
        init_http_request_metrics()
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        # Auth is a bearer API key, not cookies; wildcard origins must not carry credentials.
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.add_middleware(_ServingHTTPMiddleware)
    gateway = server_args.media_gateway_key_file is not None
    if gateway:
        app.add_middleware(
            MediaGatewayMiddleware,
            key=read_gateway_key(server_args.media_gateway_key_file),
        )
        app.add_api_route("/liveness", liveness, methods=["GET"])
        app.add_api_route("/health", health, methods=["GET"])
    else:
        from sglang.multimodal_gen.runtime.entrypoints.openai import common_api

        app.include_router(health_router)
        app.include_router(vertex_router)
        app.include_router(common_api.router)
        app.include_router(realtime_video_api.router)
        from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig

        custom_action_router = (
            server_args.pipeline_config.custom_action_router()
            if isinstance(server_args.pipeline_config, PipelineConfig)
            else None
        )
        if custom_action_router is not None:
            app.include_router(custom_action_router)
        else:
            if server_args.pipeline_config.supports_action_endpoint():
                app.include_router(action_api.router)
            if server_args.pipeline_config.supports_openpi_endpoint():
                app.include_router(openpi.router)
        app.include_router(weights_api.router)
        app.include_router(rollout_api.router)

    from sglang.multimodal_gen.runtime.entrypoints.openai import mesh_api

    media_dependencies = [Depends(validate_gateway_payload)] if gateway else []
    app.include_router(image_api.router, dependencies=media_dependencies)
    app.include_router(video_api.router, dependencies=media_dependencies)
    app.include_router(mesh_api.router, dependencies=media_dependencies)
    # Outermost: route levels come from sglang/srt/utils/auth_levels.json.
    add_api_key_middleware(
        app, get_keys=lambda: (server_args.api_key, server_args.admin_api_key)
    )

    app.state.server_args = server_args
    app.state.prompt_enhancer = None
    return app
