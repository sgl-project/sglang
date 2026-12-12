# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""
The entry point of inference server. (SRT = SGLang Runtime)

This file implements HTTP APIs for the inference engine via fastapi.
"""

import asyncio
import base64
import copy
import dataclasses
import errno
import fcntl
import inspect
import io
import ipaddress
import logging
import os
import signal
import socket
import ssl
import tempfile
import threading
import time
import traceback
import uuid
import weakref
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from functools import partial
from http import HTTPStatus
from pathlib import Path
from typing import (
    Annotated,
    Any,
    AsyncGenerator,
    AsyncIterator,
    Callable,
    Dict,
    List,
    Literal,
    Optional,
    Union,
)

import aiohttp
import numpy as np
import orjson
import requests
import setproctitle
import torch
import uvicorn
import uvloop
from fastapi import (
    Body,
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    UploadFile,
    WebSocket,
)
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import ORJSONResponse, Response, StreamingResponse
from fastapi.routing import APIRoute
from PIL import Image
from pydantic import SkipValidation, ValidationError
from uvicorn.supervisors.multiprocess import Multiprocess

from sglang.srt.configs.model_config import load_joint_head_config, load_pointer_head
from sglang.srt.configs.nemotron_decision import is_nemotron_decision
from sglang.srt.constants import HEALTH_CHECK_RID_PREFIX
from sglang.srt.disaggregation.mode import FAKE_BOOTSTRAP_HOST, DisaggregationMode
from sglang.srt.entrypoints.anthropic.protocol import (
    AnthropicCountTokensRequest,
    AnthropicMessagesRequest,
)
from sglang.srt.entrypoints.anthropic.serving import AnthropicServing
from sglang.srt.entrypoints.api_contract import generate_contract_error
from sglang.srt.entrypoints.cohere.protocol import (
    CohereEmbedRequest,
    CohereEmbedResponse,
    CohereErrorResponse,
)
from sglang.srt.entrypoints.cohere.serving_embedding import (
    CohereServingEmbedding,
    render_request_errors,
)
from sglang.srt.entrypoints.engine import (
    Engine,
    init_tokenizer_manager,
    node_hosts_rust_server,
)
from sglang.srt.entrypoints.ollama.protocol import (
    OllamaChatRequest,
    OllamaGenerateRequest,
    OllamaShowRequest,
)
from sglang.srt.entrypoints.ollama.serving import OllamaServing
from sglang.srt.entrypoints.openai.chat_encoding_adapters import native_text_parser
from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    ClassifyRequest,
    CompletionRequest,
    DecisionRequest,
    DetokenizeRequest,
    EmbeddingRequest,
    ErrorResponse,
    ModelCard,
    ModelList,
    ResponsesRequest,
    ScoringRequest,
    TokenizeRequest,
    V1RerankReqInput,
)
from sglang.srt.entrypoints.openai.serving_classify import OpenAIServingClassify
from sglang.srt.entrypoints.openai.serving_completions import OpenAIServingCompletion
from sglang.srt.entrypoints.openai.serving_decisions import OpenAIServingDecisions
from sglang.srt.entrypoints.openai.serving_embedding import OpenAIServingEmbedding
from sglang.srt.entrypoints.openai.serving_rerank import OpenAIServingRerank
from sglang.srt.entrypoints.openai.serving_score import OpenAIServingScore
from sglang.srt.entrypoints.openai.serving_tokenize import (
    OpenAIServingDetokenize,
    OpenAIServingTokenize,
)
from sglang.srt.entrypoints.openai.serving_transcription import (
    OpenAIServingTranscription,
)
from sglang.srt.entrypoints.request_headers import apply_header_overrides
from sglang.srt.entrypoints.server_utils import (
    add_prometheus_middleware,
    build_model_info_fields,
    build_server_info,
    set_uvicorn_logging_configs,
)
from sglang.srt.entrypoints.sidecar import rust_server_sidecar
from sglang.srt.entrypoints.systemone.protocol import (
    NemotronDecisionRequest,
    NemotronDecisionsRequest,
    SystemOneRequest,
)
from sglang.srt.entrypoints.systemone.serving import SystemOneServing
from sglang.srt.entrypoints.uvicorn_worker_spawn import (
    skip_main_reimport_in_spawned_workers,
)
from sglang.srt.entrypoints.warmup import execute_warmups
from sglang.srt.environ import envs
from sglang.srt.function_call.function_call_parser import FunctionCallParser
from sglang.srt.managers.detokenizer_manager import run_detokenizer_process
from sglang.srt.managers.io_struct import (
    AbortReq,
    AttachHiCacheStorageReqInput,
    BeginWeightUpdateReqInput,
    CheckpointReqOutput,
    CheckpointState,
    CheckWeightsReqInput,
    CloseSessionReqInput,
    ConfigureLoggingReq,
    ContinueGenerationReqInput,
    DestroyWeightsUpdateGroupReqInput,
    DumperControlReqInput,
    EmbeddingReqInput,
    EndWeightUpdateReqInput,
    GenerateReqInput,
    GetWeightsByNameReqInput,
    InitWeightsSendGroupForRemoteInstanceReqInput,
    InitWeightsUpdateGroupReqInput,
    LoadLoRAAdapterFromTensorsReqInput,
    LoadLoRAAdapterReqInput,
    OpenSessionReqInput,
    ParseFunctionCallReq,
    PauseGenerationReqInput,
    PdRoleSwitchReqInput,
    PluginWeightUpdateReqInput,
    ProfileReq,
    ReleaseMemoryOccupationReqInput,
    ResumeMemoryOccupationReqInput,
    SendWeightsToRemoteInstanceReqInput,
    SeparateReasoningReqInput,
    SetInternalStateReq,
    ShutdownReq,
    SlowDownReqInput,
    UnloadLoRAAdapterReqInput,
    UpdateWeightFromDiskReqInput,
    UpdateWeightsFromDistributedReqInput,
    UpdateWeightsFromIPCReqInput,
    UpdateWeightsFromTensorReqInput,
    UpdateWeightVersionReqInput,
    VertexGenerateReqInput,
)
from sglang.srt.managers.load_snapshot import unlink_pushed_counts
from sglang.srt.managers.multi_tokenizer_mixin import (
    MultiTokenizerRouter,
    get_main_process_id,
    read_from_shared_memory,
    write_data_for_multi_tokenizer,
)
from sglang.srt.managers.scheduler import run_scheduler_process
from sglang.srt.managers.tokenizer_manager import (
    ServerStatus,
    TokenizerManager,
    get_tokenizer_worker_class,
    wait_for_schedulers_to_exit,
)
from sglang.srt.observability.func_timer import enable_func_timer
from sglang.srt.observability.http_request_metrics import (
    add_http_request_metrics_middleware,
    init_http_request_metrics,
)
from sglang.srt.observability.trace import (
    fastapi_telemetry_disabled_kwargs,
    process_tracing_init,
    set_global_trace_level,
    trace_set_thread_info,
)
from sglang.srt.parser.reasoning_parser import ReasoningParser
from sglang.srt.parser.template_manager import TemplateManager
from sglang.srt.plugins import load_plugins
from sglang.srt.sampling.watermarking.redaction import redact_watermark_secrets
from sglang.srt.server_args import PortArgs, ServerArgs
from sglang.srt.utils import (
    delete_directory,
    freeze_gc,
    get_bool_env_var,
    is_mps,
    kill_process_tree,
)
from sglang.srt.utils.auth import add_api_key_middleware, admin_auth_headers
from sglang.srt.utils.json_response import (
    SGLangORJSONResponse,
    dumps_json,
    model_json_response,
    orjson_response,
)
from sglang.srt.utils.log_utils import suppress_noisy_warnings
from sglang.srt.utils.msgspec_utils import msgspec_to_builtins
from sglang.srt.utils.process import available_cpu_count
from sglang.srt.utils.watchdog import SubprocessWatchdog
from sglang.version import __version__

logger = logging.getLogger(__name__)
asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())

# Global constants
HEALTH_CHECK_TIMEOUT = int(os.getenv("SGLANG_HEALTH_CHECK_TIMEOUT", 20))
WAIT_WEIGHTS_READY_TIMEOUT = int(os.getenv("SGLANG_WAIT_WEIGHTS_READY_TIMEOUT", 120))


# Store global states
@dataclasses.dataclass
class _GlobalState:
    tokenizer_manager: Union[TokenizerManager, MultiTokenizerRouter]
    template_manager: TemplateManager
    scheduler_info: Dict
    vlm_warmup_dir: Optional[str] = None


_global_state: Optional[_GlobalState] = None


def set_global_state(global_state: _GlobalState):
    global _global_state
    _global_state = global_state


def get_global_state() -> _GlobalState:
    return _global_state


async def init_multi_tokenizer() -> ServerArgs:
    """
    Initialization function for multi-process tokenizer mode.
    It read args information from shm and inits tokenizer manager for current process.
    """
    # Fresh HTTP workers do not re-run the launcher module.
    suppress_noisy_warnings()
    load_plugins()

    # Read configuration from shared memory
    main_pid = get_main_process_id()
    port_args, server_args, scheduler_info = read_from_shared_memory(
        f"multi_tokenizer_args_{main_pid}"
    )
    server_args: ServerArgs
    port_args: PortArgs

    publish(server_args, role="tokenizer")

    # Create a new ipc name for the current process
    port_args.tokenizer_ipc_name = (
        f"ipc://{tempfile.NamedTemporaryFile(delete=False).name}"
    )
    logger.info(
        f"Start multi-tokenizer worker process {os.getpid()}, "
        f"ipc_name={port_args.tokenizer_ipc_name}"
    )

    # Launch multi-tokenizer manager process
    setproctitle.setproctitle(f"sglang::tokenizer_worker:{os.getpid()}")
    torch.set_num_threads(1)
    tokenizer_worker_class = get_tokenizer_worker_class(server_args)
    tokenizer_manager = tokenizer_worker_class(server_args, port_args)
    template_manager = TemplateManager()
    template_manager.initialize_templates(
        tokenizer_manager=tokenizer_manager,
        model_path=get_model().model_path,
        chat_template=get_serving().chat_template,
        completion_template=get_serving().completion_template,
    )

    tokenizer_manager.max_req_len = scheduler_info["max_req_len"]
    tokenizer_manager.max_req_input_len = scheduler_info["max_req_input_len"]
    tokenizer_manager.set_startup_time(scheduler_info["startup_time"])

    set_global_state(
        _GlobalState(
            tokenizer_manager=tokenizer_manager,
            template_manager=template_manager,
            vlm_warmup_dir=scheduler_info.pop("vlm_warmup_dir", None),
            scheduler_info=scheduler_info,
        )
    )

    return server_args


@asynccontextmanager
async def lifespan(fast_api_app: FastAPI):
    warmup_thread = None
    metrics_renderer = None
    if getattr(fast_api_app, "is_single_tokenizer_mode", False):
        server_args = fast_api_app.server_args
        warmup_thread_kwargs = fast_api_app.warmup_thread_kwargs
        thread_label = "Tokenizer"
    else:
        # Initialize multi-tokenizer support for worker processes
        server_args = await init_multi_tokenizer()
        _set_uvicorn_worker_stop_hook(_global_state.tokenizer_manager)
        worker_id = os.getpid()
        warmup_thread_kwargs = _multi_tokenizer_warmup_kwargs(server_args, worker_id)
        thread_label = f"MultiTokenizer-{worker_id}"

    # Add prometheus middleware
    if get_observability().enable_metrics:
        metrics_renderer = add_prometheus_middleware(app)
        enable_func_timer()
        init_http_request_metrics()

    # Init tracing
    if get_observability().enable_trace:
        process_tracing_init(
            get_observability().otlp_traces_endpoint,
            get_observability().otlp_service_name,
            trace_modules=get_observability().trace_modules,
        )
        if get_disagg().disaggregation_mode == "prefill":
            thread_label = "Prefill" + thread_label
        elif get_disagg().disaggregation_mode == "decode":
            thread_label = "Decode" + thread_label
        trace_set_thread_info(thread_label)

    # Initialize OpenAI serving handlers
    fast_api_app.state.openai_serving_completion = OpenAIServingCompletion(
        _global_state.tokenizer_manager, _global_state.template_manager
    )
    fast_api_app.state.openai_serving_chat = (
        _global_state.tokenizer_manager.serving_chat_class(
            _global_state.tokenizer_manager, _global_state.template_manager
        )
    )
    fast_api_app.state.openai_serving_embedding = OpenAIServingEmbedding(
        _global_state.tokenizer_manager, _global_state.template_manager
    )
    fast_api_app.state.cohere_serving_embedding = CohereServingEmbedding(
        _global_state.tokenizer_manager, _global_state.template_manager
    )
    fast_api_app.state.openai_serving_classify = OpenAIServingClassify(
        _global_state.tokenizer_manager, _global_state.template_manager
    )
    fast_api_app.state.openai_serving_score = OpenAIServingScore(
        _global_state.tokenizer_manager
    )
    fast_api_app.state.openai_serving_decisions = OpenAIServingDecisions(
        fast_api_app.state.openai_serving_chat
    )
    fast_api_app.state.openai_serving_rerank = OpenAIServingRerank(
        _global_state.tokenizer_manager, _global_state.template_manager
    )
    fast_api_app.state.openai_serving_tokenize = OpenAIServingTokenize(
        _global_state.tokenizer_manager, _global_state.template_manager
    )
    fast_api_app.state.openai_serving_detokenize = OpenAIServingDetokenize(
        _global_state.tokenizer_manager
    )
    fast_api_app.state.openai_serving_transcription = OpenAIServingTranscription(
        _global_state.tokenizer_manager
    )

    # Initialize Ollama-compatible serving handler
    fast_api_app.state.ollama_serving = OllamaServing(_global_state.tokenizer_manager)

    # Initialize Anthropic-compatible serving handler
    fast_api_app.state.anthropic_serving = AnthropicServing(
        fast_api_app.state.openai_serving_chat
    )

    # Initialize System One compatible decision handler
    fast_api_app.state.systemone_serving = SystemOneServing(
        fast_api_app.state.openai_serving_chat,
        question_encoder=fast_api_app.state.openai_serving_decisions.question_encoder,
    )
    configure_decision_openapi_schemas(
        fast_api_app,
        fast_api_app.state.systemone_serving.question_encoder is not None,
    )

    # Launch tool server
    tool_server = None
    if get_serving().tool_server == "demo":
        from sglang.srt.entrypoints.openai.tool_server import DemoToolServer

        tool_server = DemoToolServer()
    elif get_serving().tool_server:
        from sglang.srt.entrypoints.openai.tool_server import MCPToolServer

        tool_server = MCPToolServer()
        await tool_server.add_tool_server(get_serving().tool_server)
    elif envs.EXA_API_KEY.get():
        from sglang.srt.entrypoints.openai.tool_server import NativeToolServer

        tool_server = NativeToolServer()

    try:
        from sglang.srt.entrypoints.openai.serving_responses import (
            OpenAIServingResponses,
        )

        fast_api_app.state.openai_serving_responses = OpenAIServingResponses(
            _global_state.tokenizer_manager,
            _global_state.template_manager,
            enable_prompt_tokens_details=True,
            tool_server=tool_server,
        )
    except Exception as e:
        # Optional endpoint; a load failure (e.g. the gpt-oss harmony vocab
        # download) must not look like a fatal error. One-line WARNING, full
        # traceback at DEBUG.
        logger.warning(
            f"OpenAI Responses API (/v1/responses) disabled: "
            f"OpenAIServingResponses init failed ({type(e).__name__}: {e})"
        )
        logger.debug(
            f"OpenAIServingResponses init traceback:\n{traceback.format_exc()}"
        )

    # Execute custom warmups
    if get_serving().warmups is not None:
        await execute_warmups(
            get_disagg().disaggregation_mode,
            get_serving().warmups.split(","),
            _global_state.tokenizer_manager,
        )
        logger.info("Warmup ended")

    # Start the warmup inside the try so a failure still runs the finally
    # cleanup below. Native gRPC (--grpc-port / SGLANG_GRPC_PORT) is served by
    # the Rust server only; __post_init__ rejects it without SGLANG_RUST_SERVER.
    try:
        # Execute the general warmup
        warmup_thread = threading.Thread(
            target=_wait_and_warmup,
            kwargs=warmup_thread_kwargs,
        )
        warmup_thread.start()

        # Start the HTTP server
        yield
    finally:
        if tool_server is not None and hasattr(tool_server, "aclose"):
            await tool_server.aclose()
        if warmup_thread is not None:
            warmup_thread.join()
        if metrics_renderer is not None:
            await metrics_renderer.aclose()


# Fast API
class ORJSONRequest(Request):
    """Request whose ``json()`` uses orjson, for the tens-of-MB multimodal
    bodies FastAPI would otherwise hand to stdlib json. Stricter than stdlib
    on bare NaN/Infinity and >64-bit ints: those now 400 instead of parsing.
    """

    async def json(self) -> Any:
        if not hasattr(self, "_json"):
            self._json = orjson.loads(await self.body())
        return self._json


class ORJSONRoute(APIRoute):
    def get_route_handler(self):
        original_handler = super().get_route_handler()

        async def custom_handler(request: Request):
            return await original_handler(ORJSONRequest(request.scope, request.receive))

        return custom_handler


app = FastAPI(
    lifespan=lifespan,
    openapi_url=None if get_bool_env_var("DISABLE_OPENAPI_DOC") else "/openapi.json",
    **fastapi_telemetry_disabled_kwargs(),
)
app.router.route_class = ORJSONRoute
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if envs.SGLANG_ENABLE_REQUEST_DECOMPRESSION.get():
    from sglang.srt.entrypoints.http_request_decompression import (
        RequestDecompressionMiddleware,
    )

    app.add_middleware(RequestDecompressionMiddleware)

# Registered at import so that tokenizer workers, which re-import this module, get it too.
add_http_request_metrics_middleware(app)

# Include routers
from sglang.srt.entrypoints.v1_loads import router as v1_loads_router

# route_class is per-router, so included routers need it set too.
v1_loads_router.route_class = ORJSONRoute
app.include_router(v1_loads_router)

from sglang.srt.arg_groups.serving_hook import ssl_verify_of
from sglang.srt.entrypoints.elastic_ep import router as elastic_ep_router
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_lora,
    get_mm,
    get_model,
    get_observability,
    get_parallel,
    get_serving,
    publish,
)

elastic_ep_router.route_class = ORJSONRoute
app.include_router(elastic_ep_router)

# Outermost, and registered at import so that tokenizer workers get it too.
add_api_key_middleware(
    app, get_keys=lambda: (get_serving().api_key, get_serving().admin_api_key)
)


def _anthropic_validation_message(raw_errors) -> str:
    """Render Pydantic-style errors for an Anthropic /v1/messages route.

    Builds a short ``loc: msg`` digest that names the offending fields without
    leaking file paths or Python internals (the default ``str(exc)`` includes
    the dispatcher's ``File "/.../http_server.py"`` line).
    """
    parts: list[str] = []
    for err in raw_errors or []:
        loc = err.get("loc") or ()
        if loc:
            loc_str = ".".join(str(p) for p in loc if p not in ("body",))
        else:
            loc_str = ""
        msg = (err.get("msg") or "").strip()
        if loc_str and msg:
            parts.append(f"{loc_str}: {msg}")
        elif msg:
            parts.append(msg)
    text = "; ".join(parts) or "Invalid request"
    if len(text) > 500:
        text = text[:500] + "…"
    return text


def _anthropic_error_response(*, status_code: int, error_type: str, message: str):
    """Anthropic-format error envelope: {"type":"error","error":{"type":...,"message":...}}."""
    return ORJSONResponse(
        status_code=status_code,
        content={
            "type": "error",
            "error": {"type": error_type, "message": message},
        },
    )


def _chat_route_error_response(
    request: Request, message: str, err_type: str, status_code: int
) -> Optional[ORJSONResponse]:
    """A chat error raised before the handler runs, in its wire's envelope;
    None when the wire keeps the stock body."""
    route_path = request.url.path.removeprefix(request.scope.get("root_path", ""))
    if route_path != "/v1/chat/completions":
        return None
    error = ErrorResponse(
        object="error",
        message=message,
        type=err_type,
        param=None,
        code=status_code,
    )
    body = request.app.state.openai_serving_chat.chat_wire.error_body(error)
    if body is None:
        return None
    return ORJSONResponse(content=body, status_code=status_code)


@app.exception_handler(HTTPException)
async def validation_exception_handler(request: Request, exc: HTTPException):
    """Enrich HTTP exception with status code and other details.

    For /v1/responses, emit OpenAI-style nested error envelope:
    {"error": {"message": "...", "type": "...", "param": null, "code": <status>}}
    For /v1/messages, emit Anthropic-style envelope so SDK clients can parse it.
    """
    if request.url.path.startswith("/v1/messages"):
        # Map HTTP status to Anthropic error.type; fall back to api_error.
        anthropic_type = {
            400: "invalid_request_error",
            401: "authentication_error",
            403: "permission_error",
            404: "not_found_error",
            413: "request_too_large",
            422: "invalid_request_error",
            429: "rate_limit_error",
            500: "api_error",
            502: "api_error",
            503: "overloaded_error",
            504: "api_error",
        }.get(exc.status_code, "api_error")
        # 5xx must never echo upstream detail (may contain stack/PII).
        message = (
            "Internal server error"
            if exc.status_code >= 500
            else (str(exc.detail) if exc.detail else "Request failed")
        )
        return _anthropic_error_response(
            status_code=exc.status_code,
            error_type=anthropic_type,
            message=message,
        )

    # adjust fmt for responses api
    if request.url.path.startswith("/v1/responses"):
        nested_error = {
            "message": exc.detail,
            "type": HTTPStatus(exc.status_code).phrase,
            "param": None,
            "code": exc.status_code,
        }
        return ORJSONResponse(
            content={"error": nested_error}, status_code=exc.status_code
        )

    chat_error = _chat_route_error_response(
        request, str(exc.detail), str(exc.status_code), exc.status_code
    )
    if chat_error is not None:
        return chat_error

    error = ErrorResponse(
        object="error",
        message=exc.detail,
        type=str(exc.status_code),
        code=exc.status_code,
    )
    return ORJSONResponse(content=error.model_dump(), status_code=exc.status_code)


# Custom exception handlers to change validation error status codes
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Override FastAPI's default 422 validation error with 400.

    For /v1/messages, emit Anthropic-style envelope and scrub the message so
    file paths or Python internals from the default ``str(exc)`` representation
    never reach the client. For /v1/responses, keep OpenAI-style. For
    /v1/systemone, keep the 422 detail list that the System One API documents.
    Otherwise use the legacy ErrorResponse shape.
    """
    if request.url.path.startswith("/v1/messages"):
        return _anthropic_error_response(
            status_code=HTTPStatus.BAD_REQUEST.value,
            error_type="invalid_request_error",
            message=_anthropic_validation_message(exc.errors()),
        )

    route_path = request.url.path.removeprefix(request.scope.get("root_path", ""))
    if route_path == "/v1/systemone":
        # The System One API documents FastAPI's default 422 detail list. The
        # optional input echo is left out, since it can be any client value.
        detail = [
            {key: value for key, value in error.items() if key != "input"}
            for error in exc.errors()
        ]
        return ORJSONResponse(
            status_code=HTTPStatus.UNPROCESSABLE_ENTITY.value,
            content={"detail": jsonable_encoder(detail)},
        )

    exc_str = str(exc)
    errors_str = str(exc.errors())

    if errors_str and errors_str != exc_str:
        message = f"{exc_str} {errors_str}"
    else:
        message = exc_str

    if request.url.path.startswith("/v1/responses"):
        # adapt specially, for v1/responses API only (notice the error key is different)
        nested_error = {
            "message": message,
            "type": HTTPStatus.BAD_REQUEST.phrase,
            "param": None,
            "code": HTTPStatus.BAD_REQUEST.value,
        }
        return ORJSONResponse(status_code=400, content={"error": nested_error})

    chat_error = _chat_route_error_response(
        request, message, "BadRequest", HTTPStatus.BAD_REQUEST.value
    )
    if chat_error is not None:
        return chat_error

    err = ErrorResponse(
        message=message,
        type=HTTPStatus.BAD_REQUEST.phrase,
        code=HTTPStatus.BAD_REQUEST.value,
    )

    return ORJSONResponse(
        status_code=400,
        content=err.model_dump(),
    )


async def validate_json_request(raw_request: Request):
    """Validate that the request content-type is application/json."""
    content_type = raw_request.headers.get("content-type", "").lower()
    media_type = content_type.split(";", maxsplit=1)[0]
    if media_type != "application/json":
        raise RequestValidationError(
            errors=[
                {
                    "loc": ["header", "content-type"],
                    "msg": "Unsupported Media Type: Only 'application/json' is allowed",
                    "type": "value_error",
                }
            ]
        )


##### Native API endpoints #####


@app.get("/ready")
async def ready() -> Response:
    """Report whether the server is ready to receive new requests."""
    status_code = 200 if _global_state.tokenizer_manager.is_ready() else 503
    return Response(status_code=status_code)


@app.get("/health")
@app.get("/health_generate")
async def health_generate(request: Request) -> Response:
    """
    Check the health of the inference server by sending a special request to generate one token.

    If the server is running something, this request will be ignored, so it creates zero overhead.
    If the server is not running anything, this request will be run, so we know whether the server is healthy.
    """

    if _global_state.tokenizer_manager.gracefully_exit:
        logger.info("Health check request received during shutdown. Returning 503.")
        return Response(status_code=503)

    if _global_state.tokenizer_manager.server_status == ServerStatus.Starting:
        return Response(status_code=503)

    # Let an external E2E driver establish a balanced DP batch before health traffic.
    if envs.SGLANG_DIAG_BYPASS_HEALTH_GENERATE.get() and request.url.path in (
        "/health",
        "/health_generate",
    ):
        return Response(status_code=200)

    if (
        not envs.SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION.get()
        and request.url.path == "/health"
    ):
        return Response(status_code=200)

    sampling_params = {"max_new_tokens": 1, "temperature": 0.0}
    # uuid keeps rids unique across tokenizer workers (a bare time.time() can
    # collide, and colliding rids overwrite each other's detokenize state).
    rid = f"{HEALTH_CHECK_RID_PREFIX}_{uuid.uuid4().hex}"

    if _global_state.tokenizer_manager.is_generation:
        gri = GenerateReqInput(
            rid=rid,
            input_ids=[0],
            sampling_params=sampling_params,
            log_metrics=False,
        )
        if get_disagg().disaggregation_mode != DisaggregationMode.NULL.value:
            gri.bootstrap_host = FAKE_BOOTSTRAP_HOST
            gri.bootstrap_room = 0
    else:
        gri = EmbeddingReqInput(
            rid=rid, input_ids=[0], sampling_params=sampling_params, log_metrics=False
        )

    async def gen():
        async for _ in _global_state.tokenizer_manager.generate_request(gri, request):
            break

    task = asyncio.create_task(gen())

    # As long as we receive any response from the detokenizer/scheduler, we consider the server is healthy.
    tic = time.time()
    while time.time() < tic + HEALTH_CHECK_TIMEOUT:
        await asyncio.sleep(1)
        if _global_state.tokenizer_manager.last_receive_tstamp > tic:
            task.cancel()
            _global_state.tokenizer_manager.rid_to_state.pop(rid, None)
            _global_state.tokenizer_manager.server_status = ServerStatus.Up
            return Response(status_code=200)

    task.cancel()
    tic_time = time.strftime("%H:%M:%S", time.localtime(tic))
    last_receive_time = time.strftime(
        "%H:%M:%S", time.localtime(_global_state.tokenizer_manager.last_receive_tstamp)
    )
    logger.error(
        f"Health check failed. Server couldn't get a response from detokenizer for last "
        f"{HEALTH_CHECK_TIMEOUT} seconds. tic start time: {tic_time}. "
        f"last_heartbeat time: {last_receive_time}"
    )
    _global_state.tokenizer_manager.rid_to_state.pop(rid, None)
    _global_state.tokenizer_manager.server_status = ServerStatus.UnHealthy
    return Response(status_code=503)


@app.get("/get_model_info")
async def get_model_info():
    """Get the model information (deprecated - use /model_info instead)."""
    logger.warning(
        "Endpoint '/get_model_info' is deprecated and will be removed in a future version. "
        "Please use '/model_info' instead."
    )
    return await model_info()


@app.get("/model_info")
async def model_info():
    """Get the model information."""
    result = {
        "model_path": _global_state.tokenizer_manager.model_path,
        # Manager-owned, and moved by a weight update alongside `model_path`:
        # this is where a client reads the identity the server answers under.
        "served_model_name": _global_state.tokenizer_manager.served_model_name,
        "tokenizer_path": get_serving().tokenizer_path,
        "is_generation": _global_state.tokenizer_manager.is_generation,
        "preferred_sampling_params": get_serving().preferred_sampling_params,
        "weight_version": _global_state.tokenizer_manager.config_value(
            "weight_version"
        ),
        "load_format": _global_state.tokenizer_manager.config_value("load_format"),
        "reasoning_parser": _global_state.tokenizer_manager.config_value(
            "reasoning_parser"
        ),
        "tool_call_parser": _global_state.tokenizer_manager.config_value(
            "tool_call_parser"
        ),
        "disaggregation_mode": _global_state.tokenizer_manager.config_value(
            "disaggregation_mode"
        ),
        **build_model_info_fields(
            _global_state.tokenizer_manager.model_config,
            _global_state.tokenizer_manager.server_args,
        ),
    }
    return msgspec_to_builtins(result)


@app.get("/get_server_info")
async def get_server_info(request: Request):
    """Get the server information (deprecated - use /server_info instead)."""
    logger.warning(
        "Endpoint '/get_server_info' is deprecated and will be removed in a future version. "
        "Please use '/server_info' instead."
    )
    return await server_info(request)


@app.get("/server_info")
async def server_info(request: Request):
    """The startup configuration, plus live scheduler state.

    Two surfaces, deliberately both: the field values are the resolution
    result -- what the launcher was given with every decision resolution made
    applied over it -- and `launch_command` is what was actually asked for,
    which no amount of reading the resolved values recovers. Fields the control plane changes
    after publication -- the model a weight update swapped in, its load format,
    an operator-set weight version -- are reported by `/model_info`, and the
    HiCache mirror by `GET /hicache/storage-backend`.
    """
    # Returns internal states per DP.
    internal_states: List[
        Dict[Any, Any]
    ] = await _global_state.tokenizer_manager.get_internal_state()

    server_args = _global_state.tokenizer_manager.server_args

    return msgspec_to_builtins(
        redact_watermark_secrets(
            {
                **build_server_info(server_args, _global_state.scheduler_info),
                "startup_time": _global_state.tokenizer_manager.startup_time,
                "internal_states": internal_states,
                "version": __version__,
                "frontend": "python",
                # sgl-router's /v1/messages reads it to place inline system turns.
                "supports_inline_system": request.app.state.openai_serving_chat.supports_inline_system,
            }
        )
    )


# example usage:
# curl -s -X POST http://localhost:30000/set_internal_state -H "Content-Type: application/json" -H "Authorization: Bearer ${SGLANG_ADMIN_API_KEY}" -d '{"server_args": {"pp_max_micro_batch_size": 8}}'
@app.api_route("/set_internal_state", methods=["POST", "PUT"])
async def set_internal_state(
    obj: Annotated[SetInternalStateReq, Body()], request: Request
):
    res = await _global_state.tokenizer_manager.set_internal_state(obj)
    return res


# Do not import `dumper.py` to avoid dependency
if os.environ.get("DUMPER_SERVER_PORT") == "reuse":

    @app.api_route("/dumper/{method}", methods=["POST"])
    async def _dumper_control_handler(method: str, request: Request):
        body_bytes = await request.body()
        body = await request.json() if body_bytes else {}
        if not isinstance(body, dict):
            return ORJSONResponse(
                status_code=400,
                content={"error": "Request body must be a JSON object."},
            )
        obj = DumperControlReqInput(method=method, body=body)
        results = await _global_state.tokenizer_manager.dumper_control(obj)
        if any(not r.success for r in results):
            errors = [r.error for r in results if not r.success]
            return ORJSONResponse(status_code=400, content={"error": errors})
        return [x for result in results for x in result.response]


# fastapi implicitly converts json in the request to obj (dataclass)
@app.api_route(
    "/generate",
    methods=["POST", "PUT"],
    response_class=SGLangORJSONResponse,
)
async def generate_request(obj: GenerateReqInput, request: Request):
    """Handle a generate request."""
    # Starlette caches the parsed body, so this is the schema check, not a
    # second decode.
    contract_error = generate_contract_error(await request.json())
    if contract_error is not None:
        return ORJSONResponse(status_code=400, content={"error": contract_error})
    # The streaming response holds `request` until the request finishes.
    request.__dict__.pop("_json", None)
    return await serve_generate_request(obj, request)


async def serve_generate_request(obj: GenerateReqInput, request: Request):
    """Serve an admitted generate request: `generate_request` after its
    contract check. A route that admits requests with its own parser calls
    this directly, so the body is not decoded and checked a second time."""
    if envs.SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES.get():
        apply_header_overrides(obj, request.headers)
    if obj.stream:

        async def stream_results() -> AsyncIterator[bytes]:
            # A client may stop reading at a request's finishing event; a proxy
            # that has not read [DONE] by then sees a cancelled stream. So a
            # single request's last event, and an error event, go out in one
            # write with [DONE]. A batch (several prompts, or n > 1) still
            # writes [DONE] on its own. The tokenizer manager sets is_single
            # when it normalizes obj, before the first output; one that
            # normalizes a copy leaves it unset, which reads as a batch.
            done_sent = False
            try:
                async for out in _global_state.tokenizer_manager.generate_request(
                    obj, request
                ):
                    event = b"data: " + dumps_json(out) + b"\n\n"
                    if (
                        getattr(obj, "is_single", False)
                        and out["meta_info"]["finish_reason"] is not None
                    ):
                        event += b"data: [DONE]\n\n"
                        done_sent = True
                    yield event
            except ValueError as e:
                # A client disconnect also surfaces here. It's a client-side
                # cancellation, not a server error or bad input -- log it and
                # stop (the request was already aborted upstream) instead of
                # emitting a 400.
                if request is not None and await request.is_disconnected():
                    logger.info(f"[http_server] Client disconnected: {e}")
                    return
                out = {
                    "error": {
                        "message": str(e),
                        "type": "invalid_request_error",
                        "code": getattr(e, "status_code", 400),
                        "retryable": False,
                    }
                }
                logger.error(f"[http_server] Error: {e}")
                yield b"data: " + dumps_json(out) + b"\n\ndata: [DONE]\n\n"
                done_sent = True
            if not done_sent:
                yield b"data: [DONE]\n\n"

        return StreamingResponse(
            stream_results(),
            media_type="text/event-stream",
            background=_global_state.tokenizer_manager.create_abort_task(obj),
        )
    else:
        try:
            ret = await _global_state.tokenizer_manager.generate_request(
                obj, request
            ).__anext__()
            return orjson_response(ret)
        except ValueError as e:
            logger.error(f"[http_server] Error: {e}")
            return _create_error_response(e)


@app.api_route("/encode", methods=["POST", "PUT"])
async def encode_request(obj: EmbeddingReqInput, request: Request):
    """Handle an embedding request."""
    try:
        _refuse_decision_layout(obj)
        ret = await _global_state.tokenizer_manager.generate_request(
            obj, request
        ).__anext__()
        return ret
    except ValueError as e:
        return _create_error_response(e)


@app.api_route("/classify", methods=["POST", "PUT"])
async def classify_request(obj: EmbeddingReqInput, request: Request):
    """Handle a reward model request. Now the arguments and return values are the same as embedding models."""
    try:
        _refuse_decision_layout(obj)
        ret = await _global_state.tokenizer_manager.generate_request(
            obj, request
        ).__anext__()
        return ret
    except ValueError as e:
        return _create_error_response(e)


def _refuse_decision_layout(obj: EmbeddingReqInput) -> None:
    # Only /v1/systemone builds a decision layout, from the prompt it compiles.
    if obj.decision_layout is not None:
        raise ValueError("decision_layout is set only by /v1/systemone")


@app.api_route("/flush_cache", methods=["GET", "POST"])
async def flush_cache(timeout: float = Query(0.0, ge=0.0)):
    """Flush the radix cache."""
    ret = await _global_state.tokenizer_manager.flush_cache(timeout_s=timeout)
    if ret.success:
        content = (
            "Cache flushed.\nPlease check backend logs for more details. "
            "(When there are running or waiting requests, the operation will not be performed.)\n"
        )
    else:
        content = ret.message or "Flush cache failed.\n"
    return Response(
        content=content,
        status_code=200 if ret.success else HTTPStatus.BAD_REQUEST,
    )


@app.post("/add_external_corpus")
async def add_external_corpus(request: Request):
    """Add an external corpus for ngram speculative decoding."""
    from sglang.srt.managers.io_struct import AddExternalCorpusReqInput

    try:
        obj = AddExternalCorpusReqInput(**(await request.json()))
    except TypeError as e:
        return ORJSONResponse(
            {"success": False, "message": str(e)},
            status_code=HTTPStatus.BAD_REQUEST,
        )
    result = await _global_state.tokenizer_manager.add_external_corpus(obj)
    return ORJSONResponse(
        {
            "success": result.success,
            "corpus_id": result.corpus_id,
            "message": result.message,
            "loaded_token_count": result.loaded_token_count,
        },
        status_code=200 if result.success else HTTPStatus.BAD_REQUEST,
    )


@app.post("/remove_external_corpus")
async def remove_external_corpus(request: Request):
    """Remove an external corpus by ID."""
    body = await request.json()
    corpus_id = body.get("corpus_id")
    if not corpus_id:
        return ORJSONResponse(
            {"success": False, "message": "corpus_id is required."},
            status_code=HTTPStatus.BAD_REQUEST,
        )
    result = await _global_state.tokenizer_manager.remove_external_corpus(corpus_id)
    return ORJSONResponse(
        {"success": result.success, "message": result.message},
        status_code=200 if result.success else HTTPStatus.BAD_REQUEST,
    )


@app.get("/list_external_corpora")
async def list_external_corpora():
    """List all active external corpora."""
    result = await _global_state.tokenizer_manager.list_external_corpora()
    return ORJSONResponse(
        {
            "success": result.success,
            "corpus_token_counts": result.corpus_token_counts,
            "message": result.message,
        },
        status_code=200 if result.success else HTTPStatus.BAD_REQUEST,
    )


# example usage:
# curl -s -X POST http://127.0.0.1:30000/hicache/storage-backend/clear
@app.api_route("/hicache/storage-backend/clear", methods=["POST"])
async def clear_hicache_storage_backend():
    """Clear the hierarchical cache storage backend."""
    ret = await _global_state.tokenizer_manager.clear_hicache_storage()
    return Response(
        content="Hierarchical cache storage backend cleared.\n",
        status_code=200 if ret.success else HTTPStatus.BAD_REQUEST,
    )


# example usage:
# curl -s -X PUT http://127.0.0.1:30000/hicache/storage-backend \
#  -H 'Content-Type: application/json' \
#  -H "Authorization: Bearer ${SGLANG_ADMIN_API_KEY}" \
#   -d '{
#     "hicache_storage_backend": "file",
#     "hicache_storage_backend_extra_config_json": "{}",
#     "hicache_storage_prefetch_policy": "timeout",
#     "hicache_write_policy": "write_through"
#   }'
@app.api_route("/hicache/storage-backend", methods=["PUT"])
async def attach_hicache_storage_backend(
    obj: Annotated[AttachHiCacheStorageReqInput, Body()],
):
    """Attach (enable) HiCache storage backend at runtime.

    Only allowed when there are NO running / queued requests.
    """
    ret = await _global_state.tokenizer_manager.attach_hicache_storage(
        hicache_storage_backend=obj.hicache_storage_backend,
        hicache_storage_backend_extra_config_json=obj.hicache_storage_backend_extra_config_json,
        hicache_storage_prefetch_policy=obj.hicache_storage_prefetch_policy,
        hicache_write_policy=obj.hicache_write_policy,
    )
    msg = ret.message
    return Response(
        content=(
            (
                "HiCache storage backend attached.\n"
                if ret.success
                else "Failed to attach HiCache storage backend.\n"
            )
            + (msg + "\n" if msg else "")
        ),
        status_code=200 if ret.success else HTTPStatus.BAD_REQUEST,
    )


# example usage:
# curl -s -X DELETE http://127.0.0.1:30000/hicache/storage-backend
@app.api_route("/hicache/storage-backend", methods=["DELETE"])
async def detach_hicache_storage_backend():
    """Detach (disable) HiCache storage backend at runtime.

    Only allowed when there are NO running / queued requests.
    """
    ret = await _global_state.tokenizer_manager.detach_hicache_storage()
    msg = ret.message
    return Response(
        content=(
            (
                "HiCache storage backend detached.\n"
                if ret.success
                else "Failed to detach HiCache storage backend.\n"
            )
            + (msg + "\n" if msg else "")
        ),
        status_code=200 if ret.success else HTTPStatus.BAD_REQUEST,
    )


# example usage:
# curl -s http://127.0.0.1:30000/hicache/storage-backend
@app.get("/hicache/storage-backend")
async def hicache_storage_backend_status():
    """Get current HiCache storage backend status (tokenizer-side view)."""
    return {
        name: _global_state.tokenizer_manager.config_value(name)
        for name in (
            "hicache_storage_backend",
            "hicache_storage_backend_extra_config",
            "hicache_storage_prefetch_policy",
            "hicache_write_policy",
        )
    }


@app.api_route("/unified-cache/external-linker", methods=["PUT", "DELETE"])
async def update_cache_linker(request: Request):
    """Re-attach (PUT) or detach (DELETE) the launch-time external linker while all schedulers are idle."""
    ret = await _global_state.tokenizer_manager.update_cache_linker(
        attach=request.method == "PUT"
    )
    return ORJSONResponse(
        msgspec_to_builtins(ret),
        status_code=200 if ret.success else HTTPStatus.BAD_REQUEST,
    )


# example usage:
# curl -s http://127.0.0.1:30000/get_hicache_l3_cache_layout
@app.get("/get_hicache_l3_cache_layout")
async def get_hicache_l3_cache_layout():
    """Get the HiCache L3 (mooncake) object-key layout for external KV routers."""
    from sglang.srt.mem_cache.hicache_storage import (
        disabled_l3_layout,
        merge_l3_layouts,
    )

    layouts = await _global_state.tokenizer_manager.get_hicache_l3_cache_layout()
    merged = merge_l3_layouts(layouts)
    if ((merged or {}).get("hicache_object_layout") or {}).get("pp_size", 1) > 1:
        # Only pp rank 0 replies here; the startup info already merged every stage.
        info = getattr(_global_state, "scheduler_info", None) or {}
        merged = info.get("hicache_object_layout", merged)
    return merged or disabled_l3_layout("No scheduler layout replies")


@app.api_route("/start_profile", methods=["GET", "POST"])
async def start_profile_async(obj: Annotated[Optional[ProfileReq], Body()] = None):
    """Start profiling."""
    await _global_state.tokenizer_manager.start_profile(obj or ProfileReq())
    return Response(
        content="Start profiling.\n",
        status_code=200,
    )


@app.api_route("/stop_profile", methods=["GET", "POST"])
async def stop_profile_async():
    """Stop profiling."""
    await _global_state.tokenizer_manager.stop_profile()
    return Response(
        content="Stop profiling. This will take some time.\n",
        status_code=200,
    )


@app.api_route("/set_trace_level", methods=["GET", "POST"])
def set_trace_level(level: int = Query(..., ge=0)):
    set_global_trace_level(level)

    return Response(
        content="success",
        status_code=200,
    )


@app.api_route("/freeze_gc", methods=["GET", "POST"])
async def freeze_gc_async():
    """
    See engine.freeze_gc for more details.
    """
    await _global_state.tokenizer_manager.freeze_gc()
    return Response(
        content="Garbage collection frozen.\n",
        status_code=200,
    )


@app.api_route("/start_expert_distribution_record", methods=["GET", "POST"])
async def start_expert_distribution_record_async():
    """Start recording the expert distribution. Clear the previous record if any."""
    await _global_state.tokenizer_manager.start_expert_distribution_record()
    return Response(
        content="Start recording the expert distribution.\n",
        status_code=200,
    )


@app.api_route("/stop_expert_distribution_record", methods=["GET", "POST"])
async def stop_expert_distribution_record_async():
    """Stop recording the expert distribution."""
    await _global_state.tokenizer_manager.stop_expert_distribution_record()
    return Response(
        content="Stop recording the expert distribution.\n",
        status_code=200,
    )


@app.api_route("/dump_expert_distribution_record", methods=["GET", "POST"])
async def dump_expert_distribution_record_async():
    """Dump expert distribution record."""
    await _global_state.tokenizer_manager.dump_expert_distribution_record()
    return Response(
        content="Dump expert distribution record.\n",
        status_code=200,
    )


@app.post("/update_weights_from_disk")
async def update_weights_from_disk(
    obj: Annotated[UpdateWeightFromDiskReqInput, Body()], request: Request
):
    """Update the weights from disk inplace without re-launching the server."""
    (
        success,
        message,
        num_paused_requests,
    ) = await _global_state.tokenizer_manager.update_weights_from_disk(obj, request)

    content = {
        "success": success,
        "message": message,
        "num_paused_requests": num_paused_requests,
    }
    if success:
        return ORJSONResponse(
            content,
            status_code=HTTPStatus.OK,
        )
    else:
        return ORJSONResponse(
            content,
            status_code=HTTPStatus.BAD_REQUEST,
        )


@app.post("/init_weights_send_group_for_remote_instance")
async def init_weights_send_group_for_remote_instance(
    obj: Annotated[InitWeightsSendGroupForRemoteInstanceReqInput, Body()],
    request: Request,
):
    (
        success,
        message,
    ) = await _global_state.tokenizer_manager.init_weights_send_group_for_remote_instance(
        obj, request
    )
    content = {"success": success, "message": message}
    if success:
        return ORJSONResponse(content, status_code=200)
    else:
        return ORJSONResponse(content, status_code=HTTPStatus.BAD_REQUEST)


@app.post("/send_weights_to_remote_instance")
async def send_weights_to_remote_instance(
    obj: Annotated[SendWeightsToRemoteInstanceReqInput, Body()], request: Request
):
    (
        success,
        message,
    ) = await _global_state.tokenizer_manager.send_weights_to_remote_instance(
        obj, request
    )
    content = {"success": success, "message": message}
    if success:
        return ORJSONResponse(content, status_code=200)
    else:
        return ORJSONResponse(content, status_code=HTTPStatus.BAD_REQUEST)


@app.get("/get_remote_instance_transfer_engine_info")
async def get_remote_instance_transfer_engine_info(rank: int = None):
    """Get the server information (deprecated - use /remote_instance_transfer_engine_info instead)."""
    logger.warning(
        "Endpoint '/get_remote_instance_transfer_engine_info' is deprecated and will be removed in a future version. "
        "Please use '/remote_instance_transfer_engine_info' instead."
    )
    return await remote_instance_transfer_engine_info(rank=rank)


@app.get("/remote_instance_transfer_engine_info")
async def remote_instance_transfer_engine_info(rank: int = None):
    if rank is None or rank < 0:
        return ORJSONResponse(
            {"error": {"message": "Missing or invalid rank parameter"}},
            status_code=HTTPStatus.BAD_REQUEST,
        )

    server_args = _global_state.tokenizer_manager.server_args
    try:
        resp = requests.get(
            f"{server_args.engine_info_bootstrap_url}/get_transfer_engine_info",
            params={"rank": rank},
            timeout=5,
        )
        if resp.status_code == 200:
            return resp.json()
    except (requests.exceptions.RequestException, ValueError) as e:
        logger.warning(f"Failed to get transfer engine info for rank {rank}: {e}")

    return ORJSONResponse(
        {"error": {"message": f"Failed to get transfer engine info for rank {rank}"}},
        status_code=HTTPStatus.BAD_REQUEST,
    )


@app.post("/init_weights_update_group")
async def init_weights_update_group(
    obj: Annotated[InitWeightsUpdateGroupReqInput, Body()], request: Request
):
    """Initialize the parameter update group."""
    success, message = await _global_state.tokenizer_manager.init_weights_update_group(
        obj, request
    )
    content = {"success": success, "message": message}
    if success:
        return ORJSONResponse(content, status_code=200)
    else:
        return ORJSONResponse(content, status_code=HTTPStatus.BAD_REQUEST)


@app.post("/destroy_weights_update_group")
async def destroy_weights_update_group(
    obj: Annotated[DestroyWeightsUpdateGroupReqInput, Body()], request: Request
):
    """Destroy the parameter update group."""
    (
        success,
        message,
    ) = await _global_state.tokenizer_manager.destroy_weights_update_group(obj, request)
    content = {"success": success, "message": message}
    return ORJSONResponse(
        content, status_code=200 if success else HTTPStatus.BAD_REQUEST
    )


@app.post("/update_weights_from_tensor")
async def update_weights_from_tensor(
    obj: Annotated[UpdateWeightsFromTensorReqInput, Body()], request: Request
):
    """Update the weights from tensor inplace without re-launching the server.
    Notes:
    1. Ensure that the model is on the correct device (e.g., GPU) before calling this endpoint. If the model is moved to the CPU unexpectedly, it may cause performance issues or runtime errors.
    2. HTTP will transmit only the metadata of the tensor, while the tensor itself will be directly copied to the model.
    3. Any binary data in the named tensors should be base64 encoded.
    """

    success, message = await _global_state.tokenizer_manager.update_weights_from_tensor(
        obj, request
    )

    content = {"success": success, "message": message}
    return ORJSONResponse(
        content, status_code=200 if success else HTTPStatus.BAD_REQUEST
    )


@app.post("/begin_weight_update")
async def begin_weight_update(
    obj: Annotated[BeginWeightUpdateReqInput, Body()], request: Request
):
    """Open a weight-update session so in-place-quantized weights become loadable."""
    success, message = await _global_state.tokenizer_manager.begin_weight_update(
        obj, request
    )
    return ORJSONResponse(
        {"success": success, "message": message},
        status_code=HTTPStatus.OK if success else HTTPStatus.BAD_REQUEST,
    )


@app.post("/end_weight_update")
async def end_weight_update(
    obj: Annotated[EndWeightUpdateReqInput, Body()], request: Request
):
    """Close the weight-update session and finalize quantized weights."""
    success, message = await _global_state.tokenizer_manager.end_weight_update(
        obj, request
    )
    return ORJSONResponse(
        {"success": success, "message": message},
        status_code=HTTPStatus.OK if success else HTTPStatus.BAD_REQUEST,
    )


@app.post("/plugin_weight_update")
async def plugin_weight_update(
    obj: Annotated[PluginWeightUpdateReqInput, Body()], request: Request
):
    """Receive weights through a platform transport and load them, as /update_weights_from_distributed does."""
    reply = await _global_state.tokenizer_manager.plugin_weight_update(obj, request)
    content = {
        "success": reply.success,
        "message": reply.message,
        "received_tensor_counts": reply.received_tensor_counts,
    }
    if reply.success:
        return ORJSONResponse(content, status_code=200)
    else:
        return ORJSONResponse(content, status_code=HTTPStatus.BAD_REQUEST)


@app.post("/update_weights_from_distributed")
async def update_weights_from_distributed(
    obj: Annotated[UpdateWeightsFromDistributedReqInput, Body()], request: Request
):
    """Update model parameter from distributed online."""
    (
        success,
        message,
    ) = await _global_state.tokenizer_manager.update_weights_from_distributed(
        obj, request
    )

    content = {"success": success, "message": message}
    if success:
        return ORJSONResponse(content, status_code=200)
    else:
        return ORJSONResponse(content, status_code=HTTPStatus.BAD_REQUEST)


@app.post("/update_weights_from_ipc")
async def update_weights_from_ipc(
    obj: Annotated[UpdateWeightsFromIPCReqInput, Body()], request: Request
):
    """Update the weights from IPC (Inter-Process Communication) for checkpoint-engine integration."""
    success, message = await _global_state.tokenizer_manager.update_weights_from_ipc(
        obj, request
    )

    content = {"success": success, "message": message}
    if success:
        if _global_state.tokenizer_manager.initial_weights_loaded is False:
            _global_state.tokenizer_manager.initial_weights_loaded = True
        return ORJSONResponse(content)
    else:
        return ORJSONResponse(content, status_code=HTTPStatus.BAD_REQUEST)


@app.post("/update_weight_version")
async def update_weight_version(
    obj: Annotated[UpdateWeightVersionReqInput, Body()], request: Request
):
    """Update the weight version. This operation requires no active requests."""
    if obj.abort_all_requests:
        _global_state.tokenizer_manager.abort_request(abort_all=True)

    # Use a simple approach without the complex lock mechanism for now
    # since weight_version update is a simple operation that doesn't affect model weights
    try:
        await _global_state.tokenizer_manager.update_weight_version(obj)

        return ORJSONResponse(
            {
                "success": True,
                "message": f"Weight version updated to {obj.new_version}",
                "new_version": obj.new_version,
            },
            status_code=HTTPStatus.OK,
        )
    except Exception as e:
        return ORJSONResponse(
            {
                "success": False,
                "message": f"Failed to update weight version: {str(e)}",
            },
            status_code=HTTPStatus.BAD_REQUEST,
        )


@app.api_route("/get_weights_by_name", methods=["GET", "POST"])
async def get_weights_by_name(
    obj: Annotated[GetWeightsByNameReqInput, Body()], request: Request
):
    """Get model parameter by name."""
    try:
        ret = await _global_state.tokenizer_manager.get_weights_by_name(obj, request)
        if ret is None:
            return _create_error_response("Get parameter by name failed")
        else:
            return ORJSONResponse(ret, status_code=200)
    except Exception as e:
        return _create_error_response(e)


@app.api_route("/release_memory_occupation", methods=["GET", "POST"])
async def release_memory_occupation(
    obj: Annotated[ReleaseMemoryOccupationReqInput, Body()], request: Request
):
    """Release GPU memory occupation temporarily."""
    try:
        await _global_state.tokenizer_manager.release_memory_occupation(obj, request)
    except Exception as e:
        return _create_error_response(e)


@app.api_route("/resume_memory_occupation", methods=["GET", "POST"])
async def resume_memory_occupation(
    obj: Annotated[ResumeMemoryOccupationReqInput, Body()], request: Request
):
    """Resume GPU memory occupation."""
    try:
        await _global_state.tokenizer_manager.resume_memory_occupation(obj, request)
    except Exception as e:
        return _create_error_response(e)


@app.api_route("/weights_checker", methods=["GET", "POST"])
async def check_weights(
    obj: Annotated[Optional[CheckWeightsReqInput], Body()] = None,
    request: Request = None,
):
    if obj is None:
        obj = CheckWeightsReqInput()
    (
        success,
        message,
        ranks,
        per_engine_checksum,
    ) = await _global_state.tokenizer_manager.check_weights(obj, request)
    body = {"success": success, "message": message}
    if ranks is not None:
        body["ranks"] = ranks
    if per_engine_checksum is not None:
        body["per_engine_checksum"] = per_engine_checksum
    return ORJSONResponse(body, status_code=200 if success else HTTPStatus.BAD_REQUEST)


@app.api_route("/slow_down", methods=["GET", "POST"])
async def slow_down(obj: Annotated[SlowDownReqInput, Body()], request: Request):
    """Slow down the system deliberately. Only for testing. Example scenario:
    when we want to test performance of D in large-scale PD disaggregation and have no enough nodes for P,
    we can use this to slow down D to let it have enough running sequences, and then disable slowdown
    to let it run in full batch size.
    """
    try:
        await _global_state.tokenizer_manager.slow_down(obj, request)
    except Exception as e:
        return _create_error_response(e)


@app.api_route("/pd_role_switch", methods=["POST"])
async def pd_role_switch(
    obj: Annotated[PdRoleSwitchReqInput, Body()], request: Request
):
    """Switch this instance's PD disaggregation role (prefill<->decode) at runtime.
    Requires --enable-pd-role-switch; the instance must be idle."""
    try:
        result = await _global_state.tokenizer_manager.pd_role_switch(obj, request)
    except Exception as e:
        return _create_error_response(e)
    return ORJSONResponse(
        msgspec_to_builtins(result),
        status_code=HTTPStatus.OK if result.success else HTTPStatus.BAD_REQUEST,
    )


@app.api_route("/load_lora_adapter", methods=["POST"])
async def load_lora_adapter(
    obj: Annotated[LoadLoRAAdapterReqInput, Body()], request: Request
):
    """Load a new LoRA adapter without re-launching the server."""
    result = await _global_state.tokenizer_manager.load_lora_adapter(obj, request)
    status_code = HTTPStatus.OK if result.success else HTTPStatus.BAD_REQUEST
    return ORJSONResponse(msgspec_to_builtins(result), status_code=status_code)


@app.api_route("/load_lora_adapter_from_tensors", methods=["POST"])
async def load_lora_adapter_from_tensors(
    obj: Annotated[LoadLoRAAdapterFromTensorsReqInput, Body()], request: Request
):
    """Load a new LoRA adapter from tensors without re-launching the server."""
    result = await _global_state.tokenizer_manager.load_lora_adapter_from_tensors(
        obj, request
    )
    status_code = HTTPStatus.OK if result.success else HTTPStatus.BAD_REQUEST
    return ORJSONResponse(msgspec_to_builtins(result), status_code=status_code)


@app.api_route("/unload_lora_adapter", methods=["POST"])
async def unload_lora_adapter(
    obj: Annotated[UnloadLoRAAdapterReqInput, Body()], request: Request
):
    """Load a new LoRA adapter without re-launching the server."""
    result = await _global_state.tokenizer_manager.unload_lora_adapter(obj, request)
    status_code = HTTPStatus.OK if result.success else HTTPStatus.BAD_REQUEST
    return ORJSONResponse(msgspec_to_builtins(result), status_code=status_code)


@app.api_route("/open_session", methods=["GET", "POST"])
async def open_session(obj: Annotated[OpenSessionReqInput, Body()], request: Request):
    """Open a session, and return its unique session id."""
    try:
        session_id = await _global_state.tokenizer_manager.open_session(obj, request)
        if session_id is None:
            raise Exception(
                "Failed to open the session. Check if a session with the same id is still open."
            )
        return session_id
    except Exception as e:
        return _create_error_response(e)


@app.api_route("/close_session", methods=["GET", "POST"])
async def close_session(obj: Annotated[CloseSessionReqInput, Body()], request: Request):
    """Close the session."""
    try:
        await _global_state.tokenizer_manager.close_session(obj, request)
        return Response(status_code=200)
    except Exception as e:
        return _create_error_response(e)


@app.api_route("/configure_logging", methods=["GET", "POST"])
async def configure_logging(
    obj: Annotated[ConfigureLoggingReq, Body()], request: Request
):
    """Configure the request logging options."""
    _global_state.tokenizer_manager.configure_logging(obj)
    return Response(status_code=200)


@app.post("/abort_request")
async def abort_request(obj: Annotated[AbortReq, Body()], request: Request):
    """Abort a request."""
    try:
        _global_state.tokenizer_manager.abort_request(
            rid=obj.rid, abort_all=obj.abort_all
        )
        return Response(status_code=200)
    except Exception as e:
        return _create_error_response(e)


@app.post("/parse_function_call")
async def parse_function_call_request(
    obj: Annotated[ParseFunctionCallReq, Body()], request: Request
):
    """
    A native API endpoint to parse function calls from a text.
    """
    chat = request.app.state.openai_serving_chat
    try:
        text_parser = native_text_parser(
            obj.tool_call_parser,
            chat_encoding_spec=chat.chat_encoding_spec,
            adapter=chat.encoding_adapter,
        )
        if text_parser is None:
            # 1) Initialize the parser based on the request body
            parser = FunctionCallParser(
                tools=obj.tools,
                tool_call_parser=obj.tool_call_parser,
                tokenizer=get_global_state().tokenizer_manager.tokenizer,
            )
    except ValueError as error:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST, detail=str(error))
    if text_parser is not None:
        normal_text, calls = text_parser.parse_function_call_text(obj.text, obj.tools)
    else:
        # 2) Call the non-stream parsing method (non-stream)
        normal_text, calls = parser.parse_non_stream(obj.text)

    # 3) Organize the response content
    response_data = {
        "normal_text": normal_text,
        "calls": [
            call.model_dump() for call in calls
        ],  # Convert pydantic objects to dictionaries
    }

    return ORJSONResponse(content=response_data, status_code=200)


@app.post("/separate_reasoning")
async def separate_reasoning_request(
    obj: Annotated[SeparateReasoningReqInput, Body()], request: Request
):
    """
    A native API endpoint to separate reasoning from a text.
    """
    chat = request.app.state.openai_serving_chat
    try:
        text_parser = native_text_parser(
            obj.reasoning_parser,
            chat_encoding_spec=chat.chat_encoding_spec,
            adapter=chat.encoding_adapter,
        )
    except ValueError as error:
        raise HTTPException(status_code=HTTPStatus.BAD_REQUEST, detail=str(error))
    if text_parser is not None:
        reasoning_text, normal_text = text_parser.separate_reasoning_text(obj.text)
        blocks = (
            [{"type": "reasoning", "text": reasoning_text}] if reasoning_text else []
        )
        blocks.append({"type": "text", "text": normal_text})
    else:
        # 1) Initialize the parser based on the request body
        parser = ReasoningParser(
            model_type=obj.reasoning_parser,
            request=request,
            tokenizer=get_global_state().tokenizer_manager.tokenizer,
        )

        # 2) Call the non-stream parsing method (non-stream)
        if obj.return_blocks:
            blocks = parser.parse_non_stream_blocks(obj.text)
            reasoning_text = "".join(
                b["text"] for b in blocks if b["type"] == "reasoning"
            )
            normal_text = "".join(b["text"] for b in blocks if b["type"] == "text")
        else:
            reasoning_text, normal_text = parser.parse_non_stream(obj.text)

    # 3) Organize the response content
    response_data = {
        "reasoning_text": reasoning_text,
        "text": normal_text,
    }
    if obj.return_blocks:
        response_data["reasoning_blocks"] = [
            b["text"] for b in blocks if b["type"] == "reasoning"
        ]
        response_data["text_blocks"] = [
            b["text"] for b in blocks if b["type"] == "text"
        ]
        response_data["blocks"] = blocks

    return ORJSONResponse(content=response_data, status_code=200)


@app.post("/pause_generation")
async def pause_generation(
    obj: Annotated[PauseGenerationReqInput, Body()], request: Request
):
    """Pause generation."""
    await _global_state.tokenizer_manager.pause_generation(obj)
    return ORJSONResponse(
        content={"message": "Generation paused successfully.", "status": "ok"},
        status_code=200,
    )


@app.post("/continue_generation")
async def continue_generation(
    obj: Annotated[ContinueGenerationReqInput, Body()], request: Request
):
    """Continue generation."""
    try:
        await _global_state.tokenizer_manager.continue_generation(obj)
    except ValueError as e:
        return _create_error_response(e)
    return ORJSONResponse(
        content={"message": "Generation continued successfully.", "status": "ok"},
        status_code=200,
    )


@app.post("/checkpoint/prepare")
async def checkpoint_prepare(mode: Literal["abort", "retract"] = "abort"):
    """Pause generation with `mode` and release the KV cache for an external
    process checkpoint. Returns once started. Poll /checkpoint/status."""
    out = await _global_state.tokenizer_manager.checkpoint_prepare(mode)
    return _checkpoint_response(out)


@app.post("/checkpoint/restore")
async def checkpoint_restore():
    """Bring the KV cache back and continue generation, in a process started
    from the capture or in place. Orchestrators redeliver it, so a restore
    already done returns 200."""
    out = await _global_state.tokenizer_manager.checkpoint_restore()
    return _checkpoint_response(out)


@app.get("/checkpoint/status")
async def checkpoint_status():
    """200 once safe to capture, 503 until then and 500 if that cannot happen."""
    out = await _global_state.tokenizer_manager.checkpoint_state()
    status_code = HTTPStatus.SERVICE_UNAVAILABLE
    if out.state == CheckpointState.PREPARED:
        status_code = HTTPStatus.OK
    elif out.state == CheckpointState.FAILED:
        status_code = HTTPStatus.INTERNAL_SERVER_ERROR
    return _checkpoint_response(out, status_code)


def _checkpoint_response(
    out: CheckpointReqOutput, status_code: Optional[HTTPStatus] = None
) -> ORJSONResponse:
    if status_code is None:
        status_code = HTTPStatus.OK
        if not out.success:
            status_code = HTTPStatus.BAD_REQUEST
        elif out.state == CheckpointState.FAILED:
            status_code = HTTPStatus.INTERNAL_SERVER_ERROR
    return ORJSONResponse(
        content={"state": out.state.value, "message": out.message},
        status_code=status_code,
    )


##### OpenAI-compatible API endpoints #####


@app.post("/v1/completions", dependencies=[Depends(validate_json_request)])
async def openai_v1_completions(request: CompletionRequest, raw_request: Request):
    """OpenAI-compatible text completion endpoint."""
    return model_json_response(
        await raw_request.app.state.openai_serving_completion.handle_request(
            request, raw_request
        )
    )


@app.post("/v1/chat/completions", dependencies=[Depends(validate_json_request)])
async def openai_v1_chat_completions(
    request: ChatCompletionRequest, raw_request: Request
):
    """OpenAI-compatible chat completion endpoint."""
    return model_json_response(
        await raw_request.app.state.openai_serving_chat.handle_request(
            request, raw_request
        )
    )


@app.post(
    "/v1/embeddings",
    response_class=ORJSONResponse,
    dependencies=[Depends(validate_json_request)],
)
async def openai_v1_embeddings(request: EmbeddingRequest, raw_request: Request):
    """OpenAI-compatible embeddings endpoint."""
    return model_json_response(
        await raw_request.app.state.openai_serving_embedding.handle_request(
            request, raw_request
        )
    )


class CohereRoute(ORJSONRoute):
    """Keeps /v2/embed failures in the Cohere error envelope at the route itself,
    so the app-wide exception handlers need no knowledge of this endpoint."""

    def get_route_handler(self):
        return render_request_errors(super().get_route_handler())


async def cohere_v2_embed(request: CohereEmbedRequest, raw_request: Request):
    """Cohere-compatible embeddings endpoint."""
    return await raw_request.app.state.cohere_serving_embedding.handle_request(
        request, raw_request
    )


app.router.add_api_route(
    "/v2/embed",
    cohere_v2_embed,
    methods=["POST"],
    route_class_override=CohereRoute,
    dependencies=[Depends(validate_json_request)],
    response_model=CohereEmbedResponse,
    response_model_exclude_none=True,
    responses={
        400: {"model": CohereErrorResponse},
        404: {"model": CohereErrorResponse},
        500: {"model": CohereErrorResponse},
    },
)


@app.post(
    "/v1/classify",
    response_class=ORJSONResponse,
    dependencies=[Depends(validate_json_request)],
)
async def openai_v1_classify(request: ClassifyRequest, raw_request: Request):
    """OpenAI-compatible classification endpoint."""
    return await raw_request.app.state.openai_serving_classify.handle_request(
        request, raw_request
    )


@app.post(
    "/v1/tokenize",
    response_class=ORJSONResponse,
    dependencies=[Depends(validate_json_request)],
)
@app.post(
    "/tokenize",
    response_class=ORJSONResponse,
    dependencies=[Depends(validate_json_request)],
    include_in_schema=False,
)
async def openai_v1_tokenize(request: TokenizeRequest, raw_request: Request):
    """OpenAI-compatible tokenization endpoint."""
    return await raw_request.app.state.openai_serving_tokenize.handle_request(
        request, raw_request
    )


@app.post(
    "/v1/detokenize",
    response_class=ORJSONResponse,
    dependencies=[Depends(validate_json_request)],
)
@app.post(
    "/detokenize",
    response_class=ORJSONResponse,
    dependencies=[Depends(validate_json_request)],
    include_in_schema=False,
)
async def openai_v1_detokenize(request: DetokenizeRequest, raw_request: Request):
    """OpenAI-compatible detokenization endpoint."""
    return await raw_request.app.state.openai_serving_detokenize.handle_request(
        request, raw_request
    )


@app.post("/v1/audio/transcriptions")
async def openai_v1_audio_transcriptions(
    raw_request: Request,
    file: UploadFile = File(...),
    model: str = Form(default="default"),
    language: Optional[str] = Form(default=None),
    response_format: str = Form(default="json"),
    temperature: float = Form(default=0.0),
    stream: bool = Form(default=False),
    timestamp_granularities: Optional[List[str]] = Form(
        default=None, alias="timestamp_granularities[]"
    ),
):
    """OpenAI-compatible audio transcription endpoint."""
    if response_format not in ["json", "text", "verbose_json"]:
        return ORJSONResponse(
            content={
                "error": {
                    "message": "Only 'json', 'text', and 'verbose_json' formats supported"
                }
            },
            status_code=400,
        )

    audio_data = await file.read()

    return (
        await raw_request.app.state.openai_serving_transcription.create_transcription(
            audio_data=audio_data,
            model=model,
            language=language,
            response_format=response_format,
            temperature=temperature,
            stream=stream,
            timestamp_granularities=timestamp_granularities,
            raw_request=raw_request,
        )
    )


@app.websocket("/v1/realtime")
async def openai_v1_realtime_transcription(ws: WebSocket):
    """OpenAI Realtime transcription WebSocket endpoint."""
    # /v1/realtime is OpenAI's unified Realtime URL covering transcription +
    # chat modes. This handler implements the transcription subset only;
    # chat-mode session.update payloads are rejected by the
    # `Literal["transcription"]` constraint on TranscriptionSessionConfig.type
    # (see realtime/protocol.py).
    await ws.app.state.openai_serving_transcription.handle_websocket(ws)


@app.get("/v1/models", response_class=ORJSONResponse)
async def available_models():
    """Show available models. OpenAI-compatible endpoint."""
    served_model_names = [_global_state.tokenizer_manager.served_model_name]
    model_cards = []

    # Add base model
    for served_model_name in served_model_names:
        model_cards.append(
            ModelCard(
                id=served_model_name,
                root=served_model_name,
                max_model_len=_global_state.tokenizer_manager.model_config.context_len,
            )
        )

    # Add loaded LoRA adapters
    if get_lora().enable_lora:
        lora_registry = _global_state.tokenizer_manager.lora_registry
        for _, lora_ref in lora_registry.get_all_adapters().items():
            model_cards.append(
                ModelCard(
                    id=lora_ref.lora_name,
                    root=lora_ref.lora_path,
                    parent=served_model_names[0],
                    max_model_len=None,
                )
            )

    return ModelList(data=model_cards)


@app.get("/v1/models/{model:path}", response_class=ORJSONResponse)
async def retrieve_model(model: str):
    """Retrieves a model instance, providing basic information about the model."""
    served_model_names = [_global_state.tokenizer_manager.served_model_name]

    if model not in served_model_names:
        return ORJSONResponse(
            status_code=404,
            content={
                "error": {
                    "message": f"The model '{model}' does not exist",
                    "type": "invalid_request_error",
                    "param": "model",
                    "code": "model_not_found",
                }
            },
        )

    return ModelCard(
        id=model,
        root=model,
        max_model_len=_global_state.tokenizer_manager.model_config.context_len,
    )


@app.post("/v1/score", dependencies=[Depends(validate_json_request)])
async def v1_score_request(request: ScoringRequest, raw_request: Request):
    """Endpoint for the scoring API. Supports CausalLM (logprob-based) and SequenceClassification (class logit-based) models. See Engine.score() for documentation."""
    return await raw_request.app.state.openai_serving_score.handle_request(
        request, raw_request
    )


@app.post("/v1/decisions", dependencies=[Depends(validate_json_request)])
async def v1_decisions_request(
    request: SkipValidation[DecisionRequest], raw_request: Request
):
    """Answer typed choice, score, and yes or no questions about an input by scoring single-token answer labels through the scoring API, without generation."""
    serving = raw_request.app.state.openai_serving_decisions
    request_type = (
        DecisionRequest
        if serving.question_encoder is None
        else NemotronDecisionsRequest
    )
    return await serving.handle_request(
        _validate_decision_body(request, request_type), raw_request
    )


@app.post("/v1/responses", dependencies=[Depends(validate_json_request)])
async def v1_responses_request(request: ResponsesRequest, raw_request: Request):
    """Endpoint for the responses API with reasoning support."""

    result = await raw_request.app.state.openai_serving_responses.create_responses(
        request, raw_request
    )

    # Handle streaming responses
    if isinstance(result, AsyncGenerator):
        return StreamingResponse(
            result,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
        )

    return result


@app.get("/v1/responses/{response_id}")
async def v1_retrieve_responses(response_id: str, raw_request: Request):
    """Retrieve a response by ID."""
    return await raw_request.app.state.openai_serving_responses.retrieve_responses(
        response_id
    )


@app.post("/v1/responses/{response_id}/cancel")
async def v1_cancel_responses(response_id: str, raw_request: Request):
    """Cancel a background response."""
    return await raw_request.app.state.openai_serving_responses.cancel_responses(
        response_id
    )


@app.api_route(
    "/v1/rerank", methods=["POST", "PUT"], dependencies=[Depends(validate_json_request)]
)
async def v1_rerank_request(request: V1RerankReqInput, raw_request: Request):
    """Endpoint for reranking documents based on query relevance."""
    return await raw_request.app.state.openai_serving_rerank.handle_request(
        request, raw_request
    )


##### Ollama-compatible API endpoints #####

_ollama_root_route = os.environ.get("SGLANG_OLLAMA_ROOT_ROUTE")
if _ollama_root_route is not None:

    @app.get(_ollama_root_route)
    @app.head(_ollama_root_route)
    async def ollama_root():
        """Ollama-compatible root endpoint."""
        return "Ollama is running"

else:

    @app.get("/")
    @app.head("/")
    async def sglang_root():
        """Default root endpoint."""
        return "SGLang is running"


@app.post(os.environ.get("SGLANG_OLLAMA_CHAT_ROUTE", "/api/chat"))
async def ollama_chat(request: OllamaChatRequest, raw_request: Request):
    """Ollama-compatible chat endpoint."""
    return await raw_request.app.state.ollama_serving.handle_chat(request, raw_request)


@app.post(os.environ.get("SGLANG_OLLAMA_GENERATE_ROUTE", "/api/generate"))
async def ollama_generate(request: OllamaGenerateRequest, raw_request: Request):
    """Ollama-compatible generate endpoint."""
    return await raw_request.app.state.ollama_serving.handle_generate(
        request, raw_request
    )


@app.get(os.environ.get("SGLANG_OLLAMA_TAGS_ROUTE", "/api/tags"))
async def ollama_tags(raw_request: Request):
    """Ollama-compatible list models endpoint."""
    return raw_request.app.state.ollama_serving.get_tags()


@app.post(os.environ.get("SGLANG_OLLAMA_SHOW_ROUTE", "/api/show"))
async def ollama_show(request: OllamaShowRequest, raw_request: Request):
    """Ollama-compatible show model info endpoint."""
    return raw_request.app.state.ollama_serving.get_show(request.model)


##### Anthropic-compatible API endpoints #####


@app.post("/v1/messages", dependencies=[Depends(validate_json_request)])
async def anthropic_v1_messages(
    request: AnthropicMessagesRequest, raw_request: Request
):
    """Anthropic-compatible Messages API endpoint."""
    return await raw_request.app.state.anthropic_serving.handle_messages(
        request, raw_request
    )


@app.post("/v1/messages/count_tokens", dependencies=[Depends(validate_json_request)])
async def anthropic_v1_count_tokens(
    request: AnthropicCountTokensRequest, raw_request: Request
):
    """Anthropic-compatible token counting endpoint."""
    return await raw_request.app.state.anthropic_serving.handle_count_tokens(
        request, raw_request
    )


_BASE_DECISION_OPENAPI: weakref.WeakKeyDictionary[FastAPI, Any] = (
    weakref.WeakKeyDictionary()
)


def configure_decision_openapi_schemas(fast_api_app: FastAPI, native: bool) -> None:
    base_openapi = _BASE_DECISION_OPENAPI.setdefault(fast_api_app, fast_api_app.openapi)
    fast_api_app.openapi_schema = None
    if not native:
        fast_api_app.openapi = base_openapi
        return

    def _nemotron_decision_openapi():
        if fast_api_app.openapi_schema is not None:
            return fast_api_app.openapi_schema
        schema = copy.deepcopy(base_openapi())
        components = schema.setdefault("components", {}).setdefault("schemas", {})
        paths = schema.get("paths", {})
        for route_path, model_cls in (
            ("/v1/systemone", NemotronDecisionRequest),
            ("/v1/decisions", NemotronDecisionsRequest),
        ):
            post = paths.get(route_path, {}).get("post")
            if not post or "requestBody" not in post:
                continue
            model_schema = model_cls.model_json_schema(
                ref_template="#/components/schemas/{model}"
            )
            components.update(model_schema.pop("$defs", {}))
            components[model_cls.__name__] = model_schema
            post["requestBody"]["content"]["application/json"]["schema"] = {
                "$ref": f"#/components/schemas/{model_cls.__name__}"
            }
        fast_api_app.openapi_schema = schema
        return schema

    fast_api_app.openapi = _nemotron_decision_openapi


def _validate_decision_body(body, request_type):
    # Choose the checkpoint schema before validation, without an OpenAPI union.
    try:
        return request_type.model_validate(body)
    except ValidationError as error:
        raise RequestValidationError(
            errors=[
                {**item, "loc": ("body", *item["loc"])}
                for item in error.errors(include_url=False)
            ]
        ) from error


## System One compatible decision API
@app.post("/v1/systemone", dependencies=[Depends(validate_json_request)])
async def systemone_decisions(
    request: SkipValidation[SystemOneRequest], raw_request: Request
):
    """System One compatible decisions, answered by candidate scoring without generation."""
    serving = raw_request.app.state.systemone_serving
    request_type = (
        SystemOneRequest
        if serving.question_encoder is None
        else NemotronDecisionRequest
    )
    return await serving.handle_request(
        _validate_decision_body(request, request_type), raw_request
    )


## SageMaker API
@app.get("/ping")
async def sagemaker_health() -> Response:
    """SageMaker health check: 200 when is_healthy(), else 503.

    Unlike /ready, a paused server still reports 200, so an intentional pause
    (e.g. a weight sync) does not get the instance replaced. Stays a flag check
    because SageMaker times out /ping after 2 seconds.
    """
    status_code = 200 if _global_state.tokenizer_manager.is_healthy() else 503
    return Response(status_code=status_code)


# Checked in order, so a body with `messages` always reaches chat. Dispatch is by key
# rather than by trying each model, because `input` is shared by
# embeddings/classify/responses and ScoringRequest accepts any body.
_SAGEMAKER_INVOCATION_ROUTES = (
    ("messages", ChatCompletionRequest, openai_v1_chat_completions),
    ("prompt", CompletionRequest, openai_v1_completions),
    ("input", EmbeddingRequest, openai_v1_embeddings),
)
_SAGEMAKER_NO_MATCH_MSG = (
    "Cannot determine the request type: expected one of 'messages' "
    "(chat completions), 'prompt' (completions) or 'input' (embeddings)"
)


@app.post("/invocations")
async def sagemaker_invocations(
    body: Annotated[Dict[str, Any], Body()], raw_request: Request
):
    """SageMaker's only inference route: dispatch by body key to the matching OpenAI route."""
    for key, request_cls, route in _SAGEMAKER_INVOCATION_ROUTES:
        if key in body:
            break
    else:
        # The body is not echoed back: SageMaker request bodies can be up to 6 MB.
        raise RequestValidationError(
            errors=[
                {
                    "type": "value_error",
                    "loc": ("body",),
                    "msg": _SAGEMAKER_NO_MATCH_MSG,
                }
            ]
        )
    try:
        request = request_cls.model_validate(body)
    except ValidationError as e:
        raise RequestValidationError(
            errors=[
                {**err, "loc": ("body", *err["loc"])}
                for err in e.errors(include_url=False)
            ]
        ) from e
    # Route functions are called directly, so their route-level Depends (e.g.
    # validate_json_request) and response_class do not apply; the wrapper replaces
    # the ORJSONResponse that /v1/embeddings would otherwise get.
    return model_json_response(await route(request, raw_request))


## Vertex AI API
@app.post(os.environ.get("AIP_PREDICT_ROUTE", "/vertex_generate"))
async def vertex_generate(
    vertex_req: Annotated[VertexGenerateReqInput, Body()], raw_request: Request
):
    if not vertex_req.instances:
        return []
    inputs = {}
    for input_key in ("text", "input_ids", "input_embeds"):
        if vertex_req.instances[0].get(input_key):
            inputs[input_key] = [
                instance.get(input_key) for instance in vertex_req.instances
            ]
            break
    image_data = [
        instance.get("image_data")
        for instance in vertex_req.instances
        if instance.get("image_data") is not None
    ] or None
    req = GenerateReqInput(
        **inputs,
        image_data=image_data,
        **(vertex_req.parameters or {}),
    )
    ret = await generate_request(req, raw_request)
    if isinstance(ret, Response) and ret.status_code == 200 and hasattr(ret, "body"):
        return ORJSONResponse({"predictions": orjson.loads(ret.body)})
    return ret


def _create_error_response(e):
    return ORJSONResponse(
        {"error": {"message": str(e)}},
        status_code=getattr(e, "status_code", HTTPStatus.BAD_REQUEST),
    )


# Minimal 32x32 black PNG (base64, GLM4v requires at least 32x32 sized image)
MINIMUM_PNG_PICTURE_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAYAAABzenr0AAAACXBIWXMAAA7EAAAOxAGVKw4bAAAAbUlEQVRYhe3VsQ2AMAxE0Y/lIgNQULD/OqyCMgCihCKSG4yRuKuiNH6JLsoEbMACOGBcua9HOR7Y6w6swBwMy0qLTpkeI77qdEBpBFAHBBDAGH8WrwJKI4AAegUCfAKgEgpQDvh3CR3oQCuav58qlAw73kKCSgAAAABJRU5ErkJggg=="

# Kimi K2.5/K2.7 runs its MoonViT position interpolation through torch.compile.
# The minimal image above does not exercise a representative image shape and
# leaves the first client request paying the compilation cost. Keep this
# narrowly scoped: a larger default warmup image would unnecessarily lengthen
# startup for VLMs whose encoders do not have this behavior.
KIMI_VLM_WARMUP_PNG_PICTURE_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAAgAAAAIACAIAAAB7GkOtAAADEUlEQVR42u3BgQAAAADDoPlTX+EAVQEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAMBvArQAAf/YBFAAAAAASUVORK5CYII="

# Kimi K3's native vision preprocessing uses a 14x14 spatial patch size. A
# 448x448 image exercises a representative 32x32 patch grid without padding.
KIMI_K3_VLM_WARMUP_PNG_PICTURE_BASE64 = "iVBORw0KGgoAAAANSUhEUgAAAcAAAAHACAIAAAC6Ry8kAAACX0lEQVR42u3BMQEAAADCoPVPbQwfoAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAACAtwEyRwAB32QPDQAAAABJRU5ErkJggg=="


def _get_vlm_warmup_image_base64(model_info: dict) -> str:
    """Choose the VLM image used by the startup warmup request.

    A 512x512 image triggers Kimi K2.5/K2.7's representative compiled
    position-interpolation path during startup. Kimi K3 uses a 448x448 image
    matching its native vision patch grid. This keeps one-time vision setup
    work out of the first external image request.
    Other VLMs retain the minimal image to avoid changing their startup cost.
    """

    architectures = model_info.get("architectures") or []
    if (
        "KimiK3ForConditionalGeneration" in architectures
        or "KimiK31ForConditionalGeneration" in architectures
        or model_info.get("model_type") in ("kimi_k3", "kimi_k31")
    ):
        logger.info(
            "Using a 448x448 image for Kimi K3 VLM startup warmup to exercise "
            "its native 32x32 vision patch grid."
        )
        return KIMI_K3_VLM_WARMUP_PNG_PICTURE_BASE64
    if "KimiK25ForConditionalGeneration" in architectures:
        logger.info(
            "Using a 512x512 image for Kimi VLM startup warmup to compile "
            "MoonViT position interpolation."
        )
        return KIMI_VLM_WARMUP_PNG_PICTURE_BASE64
    return MINIMUM_PNG_PICTURE_BASE64


def _vlm_warmup_generate_request(
    model_info: dict, max_new_tokens: int, image_urls: List[str]
) -> Dict[str, Any]:
    """A VLM warmup as a ``/generate`` request: its images, and the prompt the
    chat path renders for a user message with those images and "Describe the
    image.". A P/D prefill server adds its fake bootstrap."""
    tokenizer_manager = _global_state.tokenizer_manager
    serving_chat = tokenizer_manager.serving_chat_class(
        tokenizer_manager, _global_state.template_manager
    )
    chat_request = ChatCompletionRequest(
        model=tokenizer_manager.served_model_name,
        messages=[
            {
                "role": "user",
                "content": [
                    *(
                        {"type": "image_url", "image_url": {"url": url}}
                        for url in image_urls
                    ),
                    {"type": "text", "text": "Describe the image."},
                ],
            }
        ],
    )
    rendered, _ = serving_chat._convert_to_internal_request(chat_request)
    prompt = (
        {"text": rendered.text}
        if rendered.text is not None
        else {"input_ids": rendered.input_ids}
    )
    return {
        **prompt,
        "image_data": image_urls,
        "sampling_params": {"temperature": 0, "max_new_tokens": max_new_tokens},
    }


def _vlm_warmup_image_count() -> int:
    """One warmup image, or one per rank of a data-parallel vision encoder.

    That encoder spreads a request's images over its attention-TP ranks, so a
    single image would leave every rank but one to set up its vision tower on
    a live request. Ranks past the images one prefill chunk holds still do.
    """
    if not _global_state.scheduler_info["mm_encoder_data_parallel"]:
        return 1
    count = get_parallel().attn_tp_size
    image_limit = (get_mm().limit_mm_data_per_request or {}).get("image")
    if image_limit is not None:
        count = max(1, min(count, image_limit))
    return count


def _vlm_startup_warmup_image_urls(model_info: dict) -> List[str]:
    return [f"data:image/png;base64,{_get_vlm_warmup_image_base64(model_info)}"]


def _vlm_coverage_warmup_image_urls(model_info: dict, image_count: int) -> List[str]:
    """Images of the startup warmup's size that it did not send: the prefix
    cache serves an image it sent, and identical images are encoded once."""
    image_base64 = _get_vlm_warmup_image_base64(model_info)
    with Image.open(io.BytesIO(base64.b64decode(image_base64))) as image:
        size = image.size
    urls = []
    for index in range(1, image_count + 1):
        buffer = io.BytesIO()
        Image.new("RGB", size, color=(index * 61 % 256, 128, 255 - index)).save(
            buffer, format="PNG"
        )
        urls.append(
            f"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}"
        )
    return urls


def _is_vlm_warmup_model(model_info: dict) -> bool:
    # A language-only worker may advertise VLM capability for encoder
    # disaggregation, but its local warmup must stay on the text path.
    return (
        bool(model_info.get("has_image_understanding", False))
        and not get_disagg().language_only
        and not get_disagg().language_model_only
        and not get_exec().features.enable_encoder_swa_bounded_replay
        and not is_mps()
    )


async def _send_disaggregation_warmup_requests(
    url: str,
    headers: Dict[str, str],
    ssl_verify: Union[bool, str],
    timeout: int,
    vlm_warmup: Optional[Dict[str, Any]] = None,
) -> List[int]:
    ssl_context = (
        ssl_verify
        if isinstance(ssl_verify, bool)
        else ssl.create_default_context(cafile=ssl_verify)
    )

    async def send_request(session: aiohttp.ClientSession, dp_rank: int) -> int:
        json_data = {
            "sampling_params": {
                "temperature": 0.0,
                "max_new_tokens": 8,
                "ignore_eos": True,
            },
            "bootstrap_host": FAKE_BOOTSTRAP_HOST,
            "bootstrap_room": dp_rank,
            "input_ids": [10, 11, 12, 13],
            "routed_dp_rank": dp_rank,
        }
        if vlm_warmup is not None:
            json_data = {
                **vlm_warmup,
                "bootstrap_host": FAKE_BOOTSTRAP_HOST,
                "bootstrap_room": dp_rank,
                "routed_dp_rank": dp_rank,
            }
        async with session.post(
            url + "/generate", json=json_data, ssl=ssl_context
        ) as response:
            await response.read()
            return response.status

    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=timeout),
        headers=headers,
    ) as session:
        return await asyncio.gather(
            *(
                send_request(session, dp_rank)
                for dp_rank in range(get_parallel().num_dp_ranks)
            )
        )


def _vlm_warmup_dp_ranks() -> List[Optional[int]]:
    """DP ranks to pin one VLM warmup each to; ``None`` leaves routing to the server.

    Each DP replica encodes its own requests' images, and a request reaches one.
    Attention-DP ranks step in lockstep: their warmups would run one after another,
    each adding a cold forward to the startup.
    """
    parallel = get_parallel()
    if parallel.num_dp_ranks > 1 and not parallel.attn_dp_enabled:
        return list(range(parallel.num_dp_ranks))
    return [None]


@contextmanager
def _vlm_coverage_turn(timeout: float):
    """Run optional coverage once, between mandatory warmup and readiness."""
    workers = get_serving().tokenizer_worker_num
    if workers == 1:
        yield True
        return

    directory = Path(_global_state.vlm_warmup_dir)
    done = directory / "done"
    deadline = time.monotonic() + timeout
    # Arriving here means this worker's mandatory request has succeeded.
    (directory / f"ready-{uuid.uuid4().hex}").touch()
    # The lock disappears with the sender, even when it cannot run finally.
    # A claim left behind without its lock means coverage was interrupted.
    with (directory / "coverage.lock").open("a") as lock:
        while not done.exists():
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline + timeout:
                    raise TimeoutError("Waiting for VLM coverage warmup to finish")
                time.sleep(0.05)

        if done.exists():
            yield False
            return
        try:
            claimed = directory / "claimed"
            if claimed.exists():
                yield False
                return
            claimed.touch()
            # A coverage request could otherwise fill a worker's last queue slot.
            while not done.exists() and len(list(directory.glob("ready-*"))) < workers:
                if time.monotonic() >= deadline:
                    raise TimeoutError("Waiting for mandatory VLM warmups")
                time.sleep(0.05)
            yield not done.exists()
        finally:
            done.touch()


def _skip_vlm_coverage_warmup() -> None:
    """Release healthy peers when a mandatory request fails on another worker."""
    if get_serving().tokenizer_worker_num > 1:
        try:
            (Path(_global_state.vlm_warmup_dir) / "done").touch()
        except OSError:
            logger.warning("Could not signal VLM warmup peers", exc_info=True)


def _post_vlm_coverage_warmup(
    *,
    url: str,
    json_data: Dict[str, Any],
    dp_ranks: List[Optional[int]],
    headers: Dict[str, str],
    timeout: int,
    verify: Union[bool, str],
) -> List[str]:
    """Post the warmup concurrently, pinned to each of ``dp_ranks`` (``None`` leaves
    the routing to the server); one message per replica it failed on."""

    def post(dp_rank: Optional[int]) -> Optional[str]:
        target = "the server" if dp_rank is None else f"DP replica {dp_rank}"
        body = (
            json_data if dp_rank is None else {**json_data, "routed_dp_rank": dp_rank}
        )
        try:
            res = requests.post(
                url, json=body, headers=headers, timeout=timeout, verify=verify
            )
        except requests.exceptions.RequestException as e:
            return f"{target}: {e!r}"
        if res.status_code != 200:
            return f"{target}: HTTP {res.status_code} {res.text[:200]}"
        return None

    with ThreadPoolExecutor(max_workers=len(dp_ranks)) as pool:
        return [failure for failure in pool.map(post, dp_ranks) if failure]


def _send_vlm_coverage_warmup(
    *,
    model_info: dict,
    url: str,
    headers: Dict[str, str],
    ssl_verify: Union[bool, str],
    timeout: int,
) -> None:
    """Best effort, after the one-image warmup: warm the vision encoder on the DP
    replicas and data-parallel encoder ranks that warmup missed.

    Any failure is logged, and the ranks it missed warm up on their first request,
    as without this step. It never fails the startup.
    """
    image_count = 1
    try:
        image_count = _vlm_warmup_image_count()
        pd_prefill = get_disagg().disaggregation_mode != "null"
        # The P/D prefill warmup already reaches every DP rank.
        dp_ranks = [None] if pd_prefill else _vlm_warmup_dp_ranks()
        if image_count == 1 and dp_ranks == [None]:
            return
        with _vlm_coverage_turn(timeout) as send:
            if not send:
                return
            vlm_warmup = _vlm_warmup_generate_request(
                model_info,
                max_new_tokens=1,
                image_urls=_vlm_coverage_warmup_image_urls(model_info, image_count),
            )
            if pd_prefill:
                status_codes = asyncio.run(
                    _send_disaggregation_warmup_requests(
                        url=url,
                        headers=headers,
                        ssl_verify=ssl_verify,
                        timeout=timeout,
                        vlm_warmup=vlm_warmup,
                    )
                )
                failures = [
                    f"DP rank {dp_rank}: HTTP {code}"
                    for dp_rank, code in enumerate(status_codes)
                    if code != 200
                ]
            else:
                failures = _post_vlm_coverage_warmup(
                    url=url + "/generate",
                    json_data=vlm_warmup,
                    dp_ranks=dp_ranks,
                    headers=headers,
                    timeout=timeout,
                    verify=ssl_verify,
                )
    except Exception as e:
        failures = [repr(e)]
    if failures:
        logger.warning(
            "The VLM warmup of every encoder rank (%d image(s) per DP replica) "
            "failed. A rank it missed sets up its vision tower on its first "
            "request, about 0.2-1.6 s on H200. %s",
            image_count,
            "; ".join(failures),
        )


def _execute_server_warmup(server_args: ServerArgs):
    headers = {}
    url = server_args.url()
    if get_serving().api_key:
        headers["Authorization"] = f"Bearer {get_serving().api_key}"

    ssl_verify = ssl_verify_of(server_args)

    # Wait until the server is launched
    success = False
    for _ in range(120):
        time.sleep(1)
        try:
            res = requests.get(
                url + "/model_info", timeout=5, headers=headers, verify=ssl_verify
            )
            assert res.status_code == 200, f"{res=}, {res.text=}"
            success = True
            break
        except (AssertionError, requests.exceptions.RequestException):
            last_traceback = traceback.format_exc()
            pass

    if not success:
        logger.error(f"Initialization failed. warmup error: {last_traceback}")
        kill_process_tree(os.getpid())
        return success

    model_info = res.json()

    # Construct a warmup request (MLX: text warmup for VLM-advertising models; TODO: enable image warmup).
    is_vlm = _is_vlm_warmup_model(model_info)
    request_name = "/generate" if model_info["is_generation"] else "/encode"
    max_new_tokens = 8 if model_info["is_generation"] else 1
    if is_nemotron_decision(_global_state.tokenizer_manager.model_config.hf_config):
        max_new_tokens = 1
    # A P/D decode server never runs the vision encoder.
    vlm_warmup = None
    if (
        is_vlm
        and model_info["is_generation"]
        and not get_serving().skip_tokenizer_init
        and get_disagg().disaggregation_mode != "decode"
    ):
        try:
            vlm_warmup = _vlm_warmup_generate_request(
                model_info,
                max_new_tokens,
                image_urls=_vlm_startup_warmup_image_urls(model_info),
            )
        except Exception:
            # A warmup prompt the chat template cannot render fails the
            # startup, P/D included: the server is misconfigured.
            logger.error(
                f"Initialization failed. warmup error: {traceback.format_exc()}"
            )
            kill_process_tree(os.getpid())
            return False
    json_data = {
        "sampling_params": {
            "temperature": 0,
            "max_new_tokens": max_new_tokens,
        },
    }
    if get_serving().skip_tokenizer_init:
        json_data["input_ids"] = [
            [10, 11, 12] for _ in range(get_parallel().num_dp_ranks)
        ]
        # TODO Workaround the bug that embedding errors for list of size 1
        if get_parallel().num_dp_ranks == 1:
            json_data["input_ids"] = json_data["input_ids"][0]
    elif vlm_warmup is not None and get_disagg().disaggregation_mode == "null":
        json_data = vlm_warmup
    else:
        json_data["text"] = [
            "The capital city of France is"
        ] * get_parallel().num_dp_ranks
        # TODO Workaround the bug that embedding errors for list of size 1
        if get_parallel().num_dp_ranks == 1:
            json_data["text"] = json_data["text"][0]

    # Config debug dumping
    if get_observability().debug_tensor_dump_input_file:
        json_data.pop("text", None)
        json_data["input_ids"] = np.load(
            get_observability().debug_tensor_dump_input_file
        ).tolist()
        json_data["sampling_params"]["max_new_tokens"] = 0
    warm_encoder_ranks = (
        vlm_warmup is not None and not get_observability().debug_tensor_dump_input_file
    )

    model = get_model()
    if not model_info["is_generation"] and (
        (
            model_info.get("architectures") == ["Qwen3_5ForConditionalGeneration"]
            and load_joint_head_config(model.model_path, model.revision) is not None
        )
        or (
            model_info.get("architectures") == ["Qwen3_5ForCausalLM"]
            and load_pointer_head(model.model_path, model.revision) is not None
        )
    ):
        # A Clef or Kev checkpoint answers /v1/systemone decisions only.
        request_name = "/v1/systemone"
        json_data = {
            "model": "warmup",
            "state": "The capital city of France is Paris.",
            "questions": {
                "warmup": {"type": "noul", "instructions": "Is the state true?"}
            },
        }

    # Send a warmup request
    warmup_timeout = envs.SGLANG_WARMUP_TIMEOUT.get()
    try:
        if get_disagg().disaggregation_mode == "null":
            res = requests.post(
                url + request_name,
                json=json_data,
                headers=headers,
                timeout=warmup_timeout if warmup_timeout > 0 else 600,
                verify=ssl_verify,
            )
            assert res.status_code == 200, f"{res.text}"
            if warm_encoder_ranks:
                _send_vlm_coverage_warmup(
                    model_info=model_info,
                    url=url,
                    headers=headers,
                    ssl_verify=ssl_verify,
                    timeout=warmup_timeout if warmup_timeout > 0 else 600,
                )
            _mark_server_up(server_args)

        else:
            logger.info(f"Start of pd disaggregation warmup ...")
            status_codes = asyncio.run(
                _send_disaggregation_warmup_requests(
                    url=url,
                    headers=headers,
                    ssl_verify=ssl_verify,
                    timeout=warmup_timeout if warmup_timeout > 0 else 1800,
                    vlm_warmup=vlm_warmup,
                )
            )
            failed_status_codes = [code for code in status_codes if code != 200]
            if not failed_status_codes:
                logger.info(
                    "Disaggregation warmup requests completed for all %s DP ranks",
                    get_parallel().num_dp_ranks,
                )
                logger.info("End of disaggregation warmup")
            else:
                logger.info(
                    "Disaggregation warmup failed (mode=%s), status codes: %s",
                    get_disagg().disaggregation_mode,
                    failed_status_codes,
                )
            if failed_status_codes:
                _global_state.tokenizer_manager.server_status = ServerStatus.UnHealthy
                if warm_encoder_ranks:
                    _skip_vlm_coverage_warmup()
            else:
                if warm_encoder_ranks:
                    _send_vlm_coverage_warmup(
                        model_info=model_info,
                        url=url,
                        headers=headers,
                        ssl_verify=ssl_verify,
                        timeout=warmup_timeout if warmup_timeout > 0 else 1800,
                    )
                _mark_server_up(server_args)

    except Exception:
        last_traceback = traceback.format_exc()
        logger.error(f"Initialization failed. warmup error: {last_traceback}")
        kill_process_tree(os.getpid())
        return False

    return success


def _tokenizer_worker_gc_callback(worker_id: int, gc_threshold) -> Callable[[], None]:
    return partial(freeze_gc, f"Tokenizer worker {worker_id}", gc_threshold)


def _multi_tokenizer_warmup_kwargs(server_args: ServerArgs, worker_id: int):
    return dict(
        server_args=server_args,
        post_warmup_callback=_tokenizer_worker_gc_callback(
            worker_id, server_args.gc_threshold
        ),
    )


def _freeze_gc_after_server_warmup(server_args: ServerArgs):
    # Freeze GC after server warmup so static objects skip future GC gen2 collection.
    # Use /freeze_gc to freeze scheduler and detokenizer as well.
    freeze_key = get_serving().admin_api_key or get_serving().api_key
    freeze_headers = {}
    if freeze_key:
        freeze_headers["Authorization"] = f"Bearer {freeze_key}"
    try:
        res = requests.post(
            server_args.url() + "/freeze_gc",
            headers=freeze_headers,
            timeout=10,
            verify=ssl_verify_of(server_args),
        )
        res.raise_for_status()
    except requests.exceptions.RequestException:
        logger.warning("post-warmup freeze_gc failed", exc_info=True)


def _mark_server_up(server_args: ServerArgs):
    # Prepare before marking the server Up, so no request starts in between.
    if get_serving().checkpoint_prepare_on_startup and not _prepare_on_startup(
        server_args
    ):
        kill_process_tree(os.getpid())
        return
    _global_state.tokenizer_manager.server_status = ServerStatus.Up


def _prepare_on_startup(server_args: ServerArgs) -> bool:
    # Without warmup this runs before the server listens, so retry like warmup.
    for _ in range(120):
        try:
            res = requests.post(
                server_args.url() + "/checkpoint/prepare",
                headers=admin_auth_headers(get_serving().admin_api_key),
                timeout=60,
                verify=ssl_verify_of(server_args),
            )
        except requests.exceptions.ConnectionError:
            time.sleep(1)
            continue
        except requests.exceptions.RequestException as e:
            logger.error(f"Checkpoint prepare on startup failed: {e}")
            return False
        if res.status_code != 200:
            logger.error(f"Checkpoint prepare on startup failed: {res.text}")
        return res.status_code == 200
    logger.error("Checkpoint prepare on startup could not reach the server")
    return False


def _wait_and_warmup(
    server_args: ServerArgs,
    launch_callback: Optional[Callable[[], None]] = None,
    execute_warmup_func: Callable = _execute_server_warmup,
    post_warmup_callback: Optional[Callable[[], None]] = None,
):
    if get_model().checkpoint_engine_wait_weights_before_ready:
        _wait_weights_ready()

    # Joiner schedulers are served through the primary after adoption.
    skip_elastic_joiner_warmup = get_exec().moe.is_ep_offset_joiner
    if skip_elastic_joiner_warmup:
        logger.debug(
            "[Elastic EP] Skipping server warmup for elastic joiner (ep_join_mode=%s)",
            get_exec().moe.ep_join_mode,
        )

    if not get_serving().skip_server_warmup and not skip_elastic_joiner_warmup:
        if not execute_warmup_func(server_args):
            return
    else:
        _mark_server_up(server_args)

    if post_warmup_callback is not None:
        post_warmup_callback()
    _freeze_gc_after_server_warmup(server_args)

    # The server is ready for requests
    logger.info("The server is fired up and ready to roll!")

    if get_model().delete_ckpt_after_loading:
        delete_directory(get_model().model_path)

    if get_observability().debug_tensor_dump_input_file:
        kill_process_tree(os.getpid())

    if launch_callback is not None:
        launch_callback()


def _wait_weights_ready():
    """Wait for weights to be ready within the specified timeout."""
    timeout = WAIT_WEIGHTS_READY_TIMEOUT
    start_time = time.time()

    for _ in range(timeout):
        if _global_state.tokenizer_manager.initial_weights_loaded:
            logger.info(
                f"Weights are ready after {time.time() - start_time:.2f} seconds"
            )
            return
        time.sleep(1)

    # Timeout reached without weights being ready
    logger.error(
        f"Weights are not ready after waiting {timeout} seconds. "
        f"Consider increasing SGLANG_WAIT_WEIGHTS_READY_TIMEOUT environment variable. "
        f"Current status: initial_weights_loaded={_global_state.tokenizer_manager.initial_weights_loaded}"
    )


class _SigquitForwardingMultiprocess(Multiprocess):
    """uvicorn supervisor that keeps SIGQUIT meaning "a child failed".

    ``Multiprocess.__init__`` replaces the SIGQUIT handler with a queue that has
    no ``handle_quit``, so a scheduler's SIGQUIT to this process is dropped and
    the server outlives its schedulers. The handler installed before uvicorn
    took over is called from the supervisor loop instead.
    """

    def __init__(self, *args, **kwargs):
        self._sigquit_handler = signal.getsignal(signal.SIGQUIT)
        super().__init__(*args, **kwargs)

    def handle_quit(self) -> None:
        if callable(self._sigquit_handler):
            self._sigquit_handler(signal.SIGQUIT, None)
        else:
            logger.error("Received SIGQUIT from a child process; exiting.")
            kill_process_tree(os.getpid())


def _run_uvicorn_workers(
    app_path: str, reserved_socket: Optional[socket.socket] = None, **uvicorn_options
) -> None:
    """What ``uvicorn.run()`` does for workers > 1, minus its SIGQUIT trap."""
    config = uvicorn.Config(app_path, **uvicorn_options)
    if reserved_socket is None:
        sockets = [config.bind_socket()]
    else:
        # The workers take the listener as bind_socket() leaves it.
        reserved_socket.set_inheritable(True)
        sockets = _reserved_sockets(config, reserved_socket)
    if "target" in inspect.signature(Multiprocess.__init__).parameters:
        # uvicorn < 0.51 (not pinned on every platform): the supervisor is
        # given the server's run().
        supervisor = _SigquitForwardingMultiprocess(
            config, target=uvicorn.Server(config=config).run, sockets=sockets
        )
    else:
        supervisor = _SigquitForwardingMultiprocess(config, sockets=sockets)
    supervisor.run()


def _set_uvicorn_worker_stop_hook(tokenizer_manager: TokenizerManager) -> None:
    handler = signal.getsignal(signal.SIGTERM)
    if inspect.ismethod(handler) and isinstance(handler.__self__, uvicorn.Server):
        server = handler.__self__
        tokenizer_manager.set_server_stop_hook(
            lambda: setattr(server, "should_exit", True)
        )
    else:
        logger.warning(
            "SIGTERM handler %r is not a uvicorn.Server method; this tokenizer "
            "worker will exit on SIGTERM without the lifespan shutdown.",
            handler,
        )


def _shutdown_schedulers_after_http_workers(
    *,
    router: MultiTokenizerRouter,
    subprocess_watchdog: Optional[SubprocessWatchdog],
) -> None:
    if subprocess_watchdog is not None:
        subprocess_watchdog.stop()
    router.dispatch_to_scheduler(ShutdownReq())
    wait_for_schedulers_to_exit()
    kill_process_tree(os.getpid(), include_parent=False, wait_timeout=60)


class _ReusePortMultiprocess(_SigquitForwardingMultiprocess):
    """Give each uvicorn worker a private SO_REUSEPORT listener.

    uvicorn's supervisor reads ``self.sockets`` once per worker it spawns, so a
    fresh listener is handed out on every read and the parent's copy is closed
    once the child holds it; the lifecycle (health checks, restarts, SIGTTIN)
    stays uvicorn's own. Requires uvicorn >= 0.51, whose Process builds its
    own Server.
    """

    def __init__(self, config: uvicorn.Config):
        self._handed_out: List[socket.socket] = []
        self._reserved_socket: Optional[socket.socket] = _reserve_reuseport_socket(
            config
        )
        self._socket_family = self._reserved_socket.family
        self._socket_address = self._reserved_socket.getsockname()
        super().__init__(config, sockets=[])

    @property
    def sockets(self) -> List[socket.socket]:
        self._close_handed_out()
        sock = self._reserved_socket
        self._reserved_socket = None
        if sock is None:
            sock = _bind_reuseport_socket(
                self.config, self._socket_family, self._socket_address
            )
        self._handed_out.append(sock)
        return [sock]

    @sockets.setter
    def sockets(self, value: List[socket.socket]) -> None:
        if value:
            raise ValueError("_ReusePortMultiprocess binds its own listeners")

    def _close_handed_out(self) -> None:
        # Each spawn site starts its Process before the next read, so every
        # listener handed out so far is already held by its child.
        for sock in self._handed_out:
            sock.close()
        self._handed_out.clear()

    def init_processes(self) -> None:
        try:
            super().init_processes()
        except BaseException:
            self.terminate_all()
            self.join_all()
            raise
        finally:
            self._close_handed_out()

    def restart_all(self) -> None:
        try:
            super().restart_all()
        finally:
            self._close_handed_out()

    def keep_subprocess_alive(self) -> None:
        try:
            super().keep_subprocess_alive()
        finally:
            self._close_handed_out()

    def handle_ttin(self) -> None:
        try:
            super().handle_ttin()
        finally:
            self._close_handed_out()


def _bind_reuseport_socket(config: uvicorn.Config, family, address) -> socket.socket:
    sock = socket.socket(family=family)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    sock.bind(address)
    sock.listen(config.backlog)
    sock.set_inheritable(True)
    return sock


def _reserve_reuseport_socket(config: uvicorn.Config) -> socket.socket:
    try:
        family = socket.AF_INET6 if ":" in config.host else socket.AF_INET
        address = socket.getaddrinfo(config.host, config.port, family)[0][4]
        if config.port == 0:
            sock = _bind_reuseport_socket(config, family, address)
            config.port = sock.getsockname()[1]
            return sock
        name = f"\0sglang-reuseport-{os.geteuid()}-{config.port}"
        with socket.socket(socket.AF_UNIX) as reservation:
            while True:
                try:
                    reservation.bind(name)
                    break
                except OSError as error:
                    if error.errno != errno.EADDRINUSE:
                        raise
                    time.sleep(0.01)
            with socket.socket(family=family) as probe:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind(address)
            return _bind_reuseport_socket(config, family, address)
    except OSError as error:
        logger.error(error)
        raise SystemExit(1) from error


def _granian_http1_settings():
    from granian.http import HTTP1Settings

    if not envs.SGLANG_TIMEOUT_KEEP_ALIVE.is_set():
        return HTTP1Settings()
    timeout_s = envs.SGLANG_TIMEOUT_KEEP_ALIVE.get()
    if timeout_s <= 0:
        raise ValueError(
            f"SGLANG_TIMEOUT_KEEP_ALIVE must be a positive number of seconds, got {timeout_s}"
        )
    return HTTP1Settings(header_read_timeout=timeout_s * 1000)


def _run_granian_server(
    host,
    port,
    log_level,
    http2_max_concurrent_streams,
    http2_initial_connection_window_size,
    tokenizer_manager=None,
    tokenizer_worker_num=1,
    ssl_certfile=None,
    ssl_keyfile=None,
    ssl_ca_certs=None,
    ssl_keyfile_password=None,
    ssl_verify=False,  # MTls is not supported
    backlog=2048,
    backpressure=2048,
):
    """Serve the in-process ASGI app with Granian (embedded mode) over HTTP/2.

    Unlike Granian's default multi-process server, the embedded server runs a
    single worker as an asyncio task inside the current process. It therefore
    serves the live ``app`` object directly and reuses the already-initialized
    global state (tokenizer manager, templates, ...) through the normal
    single-tokenizer lifespan path -- no shared memory or worker re-init needed.
    The event loop is uvloop. The default backlog and backpressure values are set
    exactly like uvicorn's defaults.
    """
    from granian import Granian
    from granian.constants import HTTPModes, Interfaces, Loops
    from granian.http import HTTP2Settings
    from granian.server.embed import Server as GranianEmbeddedServer

    Server = GranianEmbeddedServer if tokenizer_worker_num == 1 else Granian
    target = (
        app if tokenizer_worker_num == 1 else envs.SGLANG_HTTP_SERVER_APP_PATH.get()
    )
    granian_kwargs = dict(
        target=target,
        address=host,
        port=port,
        interface=Interfaces.ASGI,
        http=HTTPModes.auto,
        http1_settings=_granian_http1_settings(),
        http2_settings=HTTP2Settings(
            initial_connection_window_size=http2_initial_connection_window_size,
            max_concurrent_streams=http2_max_concurrent_streams,
        ),
        log_level=log_level,
        ssl_cert=ssl_certfile,
        ssl_key=ssl_keyfile,
        ssl_key_password=ssl_keyfile_password,
        ssl_ca=ssl_ca_certs,
        ssl_client_verify=ssl_verify,
        backlog=backlog,
        backpressure=backpressure,
    )

    if tokenizer_worker_num > 1:
        granian_kwargs["workers"] = tokenizer_worker_num
        granian_kwargs["loop"] = Loops.uvloop

    server = Server(**granian_kwargs)

    if tokenizer_worker_num == 1:
        if tokenizer_manager is not None:
            # auto_create_handle_loop replaces the signal handler wired below,
            # so shutdown can only reach this server through the hook.
            tokenizer_manager.set_server_stop_hook(server.stop)

        async def serve():
            # The embedded server does not install its own signal handlers, so wire
            # SIGINT/SIGTERM to a graceful stop, mirroring uvicorn's behavior.
            loop = asyncio.get_running_loop()
            for sig in (signal.SIGINT, signal.SIGTERM):
                try:
                    loop.add_signal_handler(sig, server.stop)
                except (NotImplementedError, ValueError):
                    pass
            await server.serve()

        uvloop.run(serve())
    else:
        server.serve()


# Measured on Qwen3-VL preprocessing of one 1080p to 8K image with 64-128 CPUs:
# 48 threads are at least as fast as torch's default; 24 are up to 7% slower on 4K.
_MAX_TOKENIZER_INTRA_OP_THREADS = 48


def _tokenizer_intra_op_threads(*, default: int, cpus: int) -> int:
    return min(default, cpus, _MAX_TOKENIZER_INTRA_OP_THREADS)


def _limit_tokenizer_intra_op_threads() -> None:
    """Cap torch's intra-op thread pool in the process that runs the tokenizer.

    torch defaults to one OpenMP thread per CPU, and after every parallel op
    each of them spins before it sleeps, so on a large host the tokenizer's
    feature copies and preprocessing burn many cores. Every thread that runs a
    parallel op gets its own pool of this size, including processor and I/O
    worker threads. The cap is 48 threads and the CPU quota on the process's own
    cgroup; below both, torch's default stays. Both HTTP launchers call this
    before starting the engine; Engine leaves the caller's setting.
    Multi-tokenizer workers already run one thread each. OMP_NUM_THREADS or
    MKL_NUM_THREADS, when set, still decide.
    """
    if "OMP_NUM_THREADS" in os.environ or "MKL_NUM_THREADS" in os.environ:
        return
    default = torch.get_num_threads()
    threads = _tokenizer_intra_op_threads(default=default, cpus=available_cpu_count())
    if threads == default:
        return
    torch.set_num_threads(threads)
    logger.info("Tokenizer process: %d torch intra-op threads.", threads)


def _reserve_http_socket(server_args: ServerArgs) -> Optional[socket.socket]:
    """Bind host:port before the model load, for the HTTP server to listen on.

    connect() never picks an explicitly bound port as its source port, so the
    load cannot take it; until uvicorn listens, clients are refused at once.
    """
    if server_args.node_rank >= 1 or envs.SGLANG_RUST_SERVER.get():
        # Those serve host:port from another process.
        return None
    try:
        version = ipaddress.ip_address(server_args.host).version
    except ValueError:
        # uvicorn binds every address a host name resolves to.
        return None

    family = socket.AF_INET6 if version == 6 else socket.AF_INET
    sock = socket.socket(family=family)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if family == socket.AF_INET6 and server_args.tokenizer_worker_num == 1:
            # uvloop's create_server sets it; uvicorn's worker listener does not.
            sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        sock.bind((server_args.host, server_args.port))
    except OSError as error:
        sock.close()
        # The port may still free up during the load, so the server's own bind
        # decides, as before.
        logger.warning(
            f"Could not reserve {server_args.host}:{server_args.port} for the HTTP "
            f"server: {error}"
        )
        return None
    return sock


def _reserved_sockets(
    config: uvicorn.Config, reserved_socket: Optional[socket.socket]
) -> Optional[List[socket.socket]]:
    if reserved_socket is None:
        return None
    # uvicorn logs this only for a listener it binds itself.
    address = f"[{config.host}]" if ":" in config.host else config.host
    logging.getLogger("uvicorn.error").info(
        "Uvicorn running on %s://%s:%d (Press CTRL+C to quit)",
        "https" if config.is_ssl else "http",
        address,
        config.port,
    )
    return [reserved_socket]


def _setup_and_run_http_server(
    server_args: ServerArgs,
    tokenizer_manager,
    template_manager,
    port_args: PortArgs,
    scheduler_infos: List[Dict],
    subprocess_watchdog: Optional[SubprocessWatchdog],
    execute_warmup_func: Callable = _execute_server_warmup,
    launch_callback: Optional[Callable[[], None]] = None,
    reserved_socket: Optional[socket.socket] = None,
):
    """Set up global state, configure middleware, and run uvicorn.

    Called by launch_server after subprocesses have been launched. reserved_socket,
    if any, is bound to host:port; servers that bind host:port themselves get it
    closed first.
    """
    # Set global states
    set_global_state(
        _GlobalState(
            tokenizer_manager=tokenizer_manager,
            template_manager=template_manager,
            scheduler_info=scheduler_infos[0],
        )
    )

    # Store watchdog on tokenizer_manager (single source of truth for SIGQUIT handler)
    if tokenizer_manager is not None:
        tokenizer_manager._subprocess_watchdog = subprocess_watchdog

    # Pass additional arguments to the lifespan function.
    # They will be used for additional initialization setups.
    if get_serving().tokenizer_worker_num == 1:
        # If it is single tokenizer mode, we can pass the arguments by attributes of the app object.
        app.is_single_tokenizer_mode = True
        app.server_args = server_args
        app.warmup_thread_kwargs = dict(
            server_args=server_args,
            launch_callback=launch_callback,
            execute_warmup_func=execute_warmup_func,
        )
    else:
        # If it is multi-tokenizer mode, we need to write the arguments to shared memory
        # for other worker processes to read.
        app.is_single_tokenizer_mode = False
        # These workers are spawned independently. Give only this server's
        # workers a shared place to coordinate startup, including on port reuse.
        warmup_dir = tempfile.TemporaryDirectory(prefix="sglang-vlm-warmup-")
        multi_tokenizer_args_shm = write_data_for_multi_tokenizer(
            port_args,
            server_args,
            {
                **scheduler_infos[0],
                "startup_time": tokenizer_manager.startup_time,
                "vlm_warmup_dir": warmup_dir.name,
            },
        )

    try:
        # Update logging configs
        set_uvicorn_logging_configs(server_args)

        if get_serving().ssl_certfile:
            logger.info(
                f"SSL enabled: certfile={get_serving().ssl_certfile}, "
                f"keyfile={get_serving().ssl_keyfile}"
            )

        # Listen for HTTP requests
        if get_serving().tokenizer_worker_num == 1:
            if get_serving().enable_http2:
                logger.info(
                    f"Starting embedded Granian HTTP/2 server on "
                    f"{get_serving().host}:{get_serving().port}"
                )
                if reserved_socket is not None:
                    reserved_socket.close()
                _run_granian_server(
                    host=get_serving().host,
                    port=get_serving().port,
                    log_level=get_observability().log_level_http
                    or get_observability().log_level,
                    http2_max_concurrent_streams=(
                        get_serving().http2_max_concurrent_streams
                    ),
                    http2_initial_connection_window_size=(
                        get_serving().http2_initial_connection_window_size
                    ),
                    ssl_certfile=get_serving().ssl_certfile,
                    ssl_keyfile=get_serving().ssl_keyfile,
                    ssl_ca_certs=get_serving().ssl_ca_certs,
                    ssl_keyfile_password=get_serving().ssl_keyfile_password,
                    ssl_verify=False,  # No MTLS supported for now.
                    tokenizer_manager=tokenizer_manager,
                )
            elif get_serving().enable_ssl_refresh:
                # Use Config/Server API for access to the SSLContext.
                config = uvicorn.Config(
                    app,
                    host=get_serving().host,
                    port=get_serving().port,
                    root_path=get_serving().fastapi_root_path,
                    log_level=get_observability().log_level_http
                    or get_observability().log_level,
                    timeout_keep_alive=envs.SGLANG_TIMEOUT_KEEP_ALIVE.get(),
                    loop="uvloop",
                    ssl_keyfile=get_serving().ssl_keyfile,
                    ssl_certfile=get_serving().ssl_certfile,
                    ssl_ca_certs=get_serving().ssl_ca_certs,
                    ssl_keyfile_password=get_serving().ssl_keyfile_password,
                )
                config.load()  # Creates the SSLContext

                from sglang.srt.entrypoints.ssl_utils import SSLCertRefresher

                server = uvicorn.Server(config)
                tokenizer_manager.set_server_stop_hook(
                    lambda: setattr(server, "should_exit", True)
                )

                async def _run_with_ssl_refresh():
                    refresher = SSLCertRefresher(
                        config.ssl,
                        get_serving().ssl_keyfile,
                        get_serving().ssl_certfile,
                        get_serving().ssl_ca_certs,
                    )
                    logger.info("SSL certificate auto-refresh enabled.")
                    try:
                        await server.serve(
                            sockets=_reserved_sockets(config, reserved_socket)
                        )
                    finally:
                        refresher.stop()

                import asyncio

                asyncio.run(_run_with_ssl_refresh())
            else:
                # Default case, one tokenizer process.
                # A Server rather than uvicorn.run(), so shutdown can ask it to stop.
                server = uvicorn.Server(
                    uvicorn.Config(
                        app,
                        host=get_serving().host,
                        port=get_serving().port,
                        root_path=get_serving().fastapi_root_path,
                        log_level=get_observability().log_level_http
                        or get_observability().log_level,
                        timeout_keep_alive=envs.SGLANG_TIMEOUT_KEEP_ALIVE.get(),
                        loop="uvloop",
                        ssl_keyfile=get_serving().ssl_keyfile,
                        ssl_certfile=get_serving().ssl_certfile,
                        ssl_ca_certs=get_serving().ssl_ca_certs,
                        ssl_keyfile_password=get_serving().ssl_keyfile_password,
                    )
                )
                tokenizer_manager.set_server_stop_hook(
                    lambda: setattr(server, "should_exit", True)
                )
                server.run(sockets=_reserved_sockets(server.config, reserved_socket))
        else:
            # Multiple tokenizer and http processes.
            # Child processes re-import the app, so no stop hook here.
            from uvicorn.config import LOGGING_CONFIG

            LOGGING_CONFIG["loggers"]["sglang.srt.entrypoints.http_server"] = {
                "handlers": ["default"],
                "level": "INFO",
                "propagate": False,
            }

            if get_serving().enable_ssl_refresh:
                logger.warning(
                    "--enable-ssl-refresh is not supported with multiple "
                    "tokenizer workers (--tokenizer-worker-num > 1). "
                    "SSL refresh will be disabled."
                )

            if get_serving().enable_http2:
                logger.info(
                    f"Starting embedded Granian HTTP/2 server on "
                    f"{get_serving().host}:{get_serving().port}"
                )
                if reserved_socket is not None:
                    reserved_socket.close()
                _run_granian_server(
                    host=get_serving().host,
                    port=get_serving().port,
                    log_level=get_observability().log_level_http
                    or get_observability().log_level,
                    http2_max_concurrent_streams=(
                        get_serving().http2_max_concurrent_streams
                    ),
                    http2_initial_connection_window_size=(
                        get_serving().http2_initial_connection_window_size
                    ),
                    tokenizer_worker_num=get_serving().tokenizer_worker_num,
                    ssl_certfile=get_serving().ssl_certfile,
                    ssl_keyfile=get_serving().ssl_keyfile,
                    ssl_ca_certs=get_serving().ssl_ca_certs,
                    ssl_keyfile_password=get_serving().ssl_keyfile_password,
                )
            else:
                app_path = envs.SGLANG_HTTP_SERVER_APP_PATH.get()
                uvicorn_options = {
                    "host": get_serving().host,
                    "port": get_serving().port,
                    "root_path": get_serving().fastapi_root_path,
                    "log_level": get_observability().log_level_http
                    or get_observability().log_level,
                    "timeout_keep_alive": envs.SGLANG_TIMEOUT_KEEP_ALIVE.get(),
                    "timeout_worker_healthcheck": envs.SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT.get(),
                    "loop": "uvloop",
                    "workers": get_serving().tokenizer_worker_num,
                    "ssl_keyfile": get_serving().ssl_keyfile,
                    "ssl_certfile": get_serving().ssl_certfile,
                    "ssl_ca_certs": get_serving().ssl_ca_certs,
                    "ssl_keyfile_password": get_serving().ssl_keyfile_password,
                }
                with skip_main_reimport_in_spawned_workers():
                    if get_serving().enable_http_worker_reuseport:
                        if reserved_socket is not None:
                            reserved_socket.close()
                        config = uvicorn.Config(app_path, **uvicorn_options)
                        supervisor = _ReusePortMultiprocess(config)
                        logger.info(
                            f"Uvicorn running on {config.host}:{config.port} "
                            f"with {config.workers} SO_REUSEPORT workers"
                        )
                        supervisor.run()
                    else:
                        _run_uvicorn_workers(
                            app_path, reserved_socket=reserved_socket, **uvicorn_options
                        )
            _shutdown_schedulers_after_http_workers(
                router=tokenizer_manager, subprocess_watchdog=subprocess_watchdog
            )
    finally:
        if get_serving().tokenizer_worker_num > 1:
            warmup_dir.cleanup()
            if multi_tokenizer_args_shm is not None:
                multi_tokenizer_args_shm.unlink()
            unlink_pushed_counts(port_args.instance_id)
            if _global_state is not None:
                _global_state.tokenizer_manager.socket_mapping.clear_all_sockets()


def launch_server(
    server_args: ServerArgs,
    init_tokenizer_manager_func: Callable = init_tokenizer_manager,
    run_scheduler_process_func: Callable = run_scheduler_process,
    run_detokenizer_process_func: Callable = run_detokenizer_process,
    execute_warmup_func: Callable = _execute_server_warmup,
    launch_callback: Optional[Callable[[], None]] = None,
):
    """
    Launch SRT (SGLang Runtime) Server.

    The SRT server consists of an HTTP server and an SRT engine.

    - HTTP server: A FastAPI server that routes requests to the engine.
    - The engine consists of three components:
        1. TokenizerManager: Tokenizes the requests and sends them to the scheduler.
        2. Scheduler (subprocess): Receives requests from the Tokenizer Manager, schedules batches, forwards them, and sends the output tokens to the Detokenizer Manager.
        3. DetokenizerManager (subprocess): Detokenizes the output tokens and sends the result back to the Tokenizer Manager.

    Note:
    1. The HTTP server, Engine, and TokenizerManager all run in the main process.
    2. Inter-process communication is done through IPC (each process uses a different port) via the ZMQ library.
    """
    reserved_socket = _reserve_http_socket(server_args)
    _limit_tokenizer_intra_op_threads()
    try:
        # Launch subprocesses
        (
            tokenizer_manager,
            template_manager,
            port_args,
            scheduler_init_result,
            subprocess_watchdog,
            _weight_cache_daemon_procs,
        ) = Engine._launch_subprocesses(
            server_args=server_args,
            init_tokenizer_manager_func=init_tokenizer_manager_func,
            run_scheduler_process_func=run_scheduler_process_func,
            run_detokenizer_process_func=run_detokenizer_process_func,
        )

        if get_parallel().node_rank >= 1:
            # _launch_subprocesses already blocked until the schedulers exited.
            return

        if envs.SGLANG_RUST_SERVER.get():
            # The Rust server serves api-server, tokenizer, and detokenizer, so the
            # main process has no Python HTTP server / tokenizer manager to run.
            # Each Rust listener runs its own startup warmup and keeps /health at
            # 503 until it succeeds, so the main process does not warm up here. A
            # failed warmup signals this process as a crashed scheduler does.
            from sglang.srt.rust_server.server import drain_notify_name
            from sglang.srt.rust_server.shutdown import RustServerSigtermDrain

            drain = None
            # Without a local listener (the DP controller starts the schedulers),
            # SIGTERM keeps its previous effect. Installed before the sidecar
            # block, so SIGTERM stops the sidecar first and then reaches the drain.
            if scheduler_init_result.rust_listener_procs:
                drain = RustServerSigtermDrain(
                    scheduler_init_result.scheduler_procs,
                    scheduler_init_result.rust_listener_procs,
                    subprocess_watchdog,
                    drain_notify_name(port_args.instance_id),
                )
                drain.install()
            # Every listener is bound before its scheduler reports ready, so the
            # sidecar can connect at once.
            with rust_server_sidecar(node_hosts_rust_server()):
                if launch_callback is not None:
                    launch_callback()
                if drain is not None:
                    drain.wait()
                else:
                    scheduler_init_result.block_until_scheduler_exits()
        else:
            _setup_and_run_http_server(
                server_args,
                tokenizer_manager,
                template_manager,
                port_args,
                scheduler_init_result.scheduler_infos,
                subprocess_watchdog,
                execute_warmup_func=execute_warmup_func,
                launch_callback=launch_callback,
                reserved_socket=reserved_socket,
            )
    finally:
        if reserved_socket is not None:
            reserved_socket.close()
