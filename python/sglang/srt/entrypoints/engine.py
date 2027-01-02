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

This file implements python APIs for the inference engine.
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import copy
import dataclasses
import gc
import logging
import multiprocessing as mp
import multiprocessing.connection
import os
import random
import signal
import socket
import tempfile
import threading
import time
import types
from contextlib import ExitStack
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Dict,
    Iterator,
    List,
    Literal,
    Optional,
    Tuple,
    Union,
    cast,
)

import msgspec
import torch
import uvloop

from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    resolved_view,
    resolving_view,
)
from sglang.srt.elastic_ep.expert_backup_manager import run_expert_backup_manager
from sglang.srt.entrypoints.engine_info_bootstrap_server import (
    EngineInfoBootstrapServer,
)
from sglang.srt.entrypoints.engine_score_mixin import EngineScoreMixin
from sglang.srt.entrypoints.EngineBase import EngineBase
from sglang.srt.entrypoints.server_utils import (
    dedicated_metrics_server,
    launch_dummy_health_check_server,
    reserve_metrics_socket,
    set_prometheus_multiproc_dir,
)
from sglang.srt.entrypoints.sidecar import rust_server_sidecar
from sglang.srt.environ import envs
from sglang.srt.managers.data_parallel_controller import (
    SCHEDULER_PIDS_ARG,
    run_data_parallel_controller_process,
    run_scheduler_process_with_init_pipe,
)
from sglang.srt.managers.detokenizer_manager import run_detokenizer_process
from sglang.srt.managers.disagg_service import start_disagg_service_for_rust_server
from sglang.srt.managers.io_struct import (
    BeginWeightUpdateReqInput,
    CheckpointReqOutput,
    CloseSessionReqInput,
    DestroyWeightsUpdateGroupReqInput,
    EmbeddingReqInput,
    EndWeightUpdateReqInput,
    GenerateReqInput,
    GetWeightsByNameReqInput,
    InitWeightsUpdateGroupReqInput,
    LoadLoRAAdapterFromTensorsReqInput,
    LoadLoRAAdapterReqInput,
    MultimodalDataInputFormat,
    OpenSessionReqInput,
    ProfileReq,
    ProfileReqType,
    ReleaseMemoryOccupationReqInput,
    ResumeMemoryOccupationReqInput,
    RpcReqInput,
    UnloadLoRAAdapterReqInput,
    UpdateWeightFromDiskReqInput,
    UpdateWeightsFromDistributedReqInput,
    UpdateWeightsFromIPCReqInput,
    UpdateWeightsFromTensorReqInput,
)
from sglang.srt.managers.load_snapshot import unlink_pushed_counts
from sglang.srt.managers.multi_tokenizer_mixin import (
    MultiTokenizerRouter,
    get_main_process_id,
    read_from_shared_memory,
    run_multi_detokenizer_router_process,
    write_data_for_multi_tokenizer,
)
from sglang.srt.managers.req_types import ReturnHiddenStatesMode
from sglang.srt.managers.scheduler import run_scheduler_process
from sglang.srt.managers.tokenizer_manager import (
    TokenizerManager,
    get_tokenizer_worker_class,
)
from sglang.srt.mem_cache.hicache_storage import merge_scheduler_info_layouts
from sglang.srt.observability import metrics_collector
from sglang.srt.observability.metrics_collector import (
    STAT_LOGGER_ROLE_TOKENIZER,
    resolve_collector_class,
    tokenizer_metric_labels,
)
from sglang.srt.observability.request_dump import CrashDumpGrace
from sglang.srt.observability.startup_time import build_engine_startup_time
from sglang.srt.observability.trace import process_tracing_init, trace_set_thread_info
from sglang.srt.parser.template_detection import resolve_auto_parsers
from sglang.srt.parser.template_manager import TemplateManager
from sglang.srt.platforms import current_platform
from sglang.srt.plugins import load_plugins
from sglang.srt.runtime_context import (
    get_device,
    get_disagg,
    get_exec,
    get_model,
    get_observability,
    get_parallel,
    get_serving,
    get_spec,
    publish,
    restore_context,
    snapshot_context,
)
from sglang.srt.sampling.watermarking.redaction import redact_watermark_secrets
from sglang.srt.server_args import (
    PortArgs,
    ServerArgs,
    redact_server_args_secrets,
    reject_removed_kwargs,
    translate_renamed_kwargs,
)
from sglang.srt.utils import (
    MultiprocessingSerializer,
    SerializedTensorPayload,
    assert_pkg_version,
    configure_logger,
    configure_torch_cuda_env,
    get_bool_env_var,
    is_cuda,
    is_mnnvl_fabric_device,
    kill_process_tree,
    maybe_reindex_device_id,
    normalize_serialized_named_tensor_payloads,
    numa_utils,
    set_ulimit,
    warn_if_torch_cuda_untested,
)
from sglang.srt.utils.device import local_worker_rank_ranges
from sglang.srt.utils.foundry_adapter import activate_foundry
from sglang.srt.utils.msgspec_utils import msgspec_to_builtins
from sglang.srt.utils.network import (
    NetworkAddress,
    get_free_port,
    is_port_available,
)
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
from sglang.srt.utils.watchdog import SubprocessWatchdog, is_expected_drain_exit
from sglang.srt.weight_cache.daemon import spawn_weight_cache_daemon
from sglang.srt.weight_cache.protocol import compute_local_gpu_id, get_ready_path
from sglang.srt.weight_cache.utils import cleanup_stale_daemon_files
from sglang.version import __version__

logger = logging.getLogger(__name__)
asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())

_is_cuda = is_cuda()


def _server_args_for_logging(server_args: ServerArgs) -> Dict[str, Any]:
    return redact_server_args_secrets(server_args.resolved_dict())


@dataclasses.dataclass
class SchedulerInitResult:
    """Result from launching schedulers."""

    scheduler_infos: List[Dict[str, Any]]
    all_child_pids: List[int] = dataclasses.field(default_factory=list)
    wait_for_ready: Callable[[], None] = lambda: None
    block_until_scheduler_exits: Callable[..., None] = lambda *_args, **_kwargs: None
    engine_info_bootstrap_server: Optional[Any] = None
    # Rust-server mode only: a KV bootstrap server the Rust server cannot serve.
    kv_bootstrap_server: Optional[Any] = None
    # Rust-server mode only, for the SIGTERM drain (see
    # `sglang.srt.rust_server.shutdown`): the scheduler processes this process
    # started (not a data parallel controller), and those hosting a Rust
    # listener.
    scheduler_procs: List[Any] = dataclasses.field(default_factory=list)
    rust_listener_procs: List[Any] = dataclasses.field(default_factory=list)
    # Pre-bound listening socket for --metrics-server-port (leader handoff to
    # launch_server; non-inheritable and unbound until uvicorn serves on it).
    reserved_metrics_socket: Optional[socket.socket] = None


def init_tokenizer_manager(
    server_args: ServerArgs,
    port_args: PortArgs,
    TokenizerManagerClass: Optional[TokenizerManager] = None,
) -> Tuple[TokenizerManager, TemplateManager]:
    # Launch tokenizer process
    TokenizerManagerClass = TokenizerManagerClass or TokenizerManager
    tokenizer_manager = TokenizerManagerClass(server_args, port_args)

    # Initialize templates
    template_manager = TemplateManager()
    template_manager.initialize_templates(
        tokenizer_manager=tokenizer_manager,
        model_path=get_model().model_path,
        chat_template=get_serving().chat_template,
        completion_template=get_serving().completion_template,
    )

    # Resolve any remaining auto parsers using template manager's detection results
    for attr, suggested, label in (
        (
            "reasoning_parser",
            template_manager.suggested_reasoning_parser,
            "reasoning parser",
        ),
        (
            "tool_call_parser",
            template_manager.suggested_tool_call_parser,
            "tool-call parser",
        ),
    ):
        if tokenizer_manager.config_value(attr) != "auto":
            continue
        if suggested is not None:
            tokenizer_manager.record_config_updates(
                "template-detection", **{attr: suggested}
            )
            logger.info(
                f"Auto-detected --{attr.replace('_', '-')} as '{suggested}' from chat template"
            )
        else:
            logger.warning(
                f"--{attr.replace('_', '-')}=auto specified but could not detect "
                f"{label} from chat template. Disabling {label}."
            )
            tokenizer_manager.record_config_updates(
                "template-detection", **{attr: None}
            )

    return tokenizer_manager, template_manager


class Engine(EngineScoreMixin, EngineBase):
    """
    The entry point to the inference engine.

    - The engine consists of three components:
        1. TokenizerManager: Tokenizes the requests and sends them to the scheduler.
        2. Scheduler (subprocess): Receives requests from the Tokenizer Manager, schedules batches, forwards them, and sends the output tokens to the Detokenizer Manager.
        3. DetokenizerManager (subprocess): Detokenizes the output tokens and sends the result back to the Tokenizer Manager.

    Note:
    1. The HTTP server, Engine, and TokenizerManager all run in the main process.
    2. Inter-process communication is done through IPC (each process uses a different port) via the ZMQ library.
    """

    # Some fields to allow people to override the server args
    # and launch processes for their private forks.
    server_args_class: ServerArgs = ServerArgs
    init_tokenizer_manager_func: Callable = staticmethod(init_tokenizer_manager)
    run_scheduler_process_func: Callable = staticmethod(run_scheduler_process)
    run_detokenizer_process_func: Callable = staticmethod(run_detokenizer_process)

    # Backend-specific launch handle: the Ray engine schedules its actors onto a
    # placement group. Not config — a live cluster object.
    _placement_group = None
    # Set by attach_tokenizer_worker(): this instance only owns a tokenizer worker,
    # the engine subprocesses belong to the parent Engine.
    _attached = False
    tokenizer_router: Optional[MultiTokenizerRouter] = None
    _multi_tokenizer_shm = None

    def __init__(self, **kwargs):
        """
        The arguments of this function is the same as `sglang/srt/server_args.py::ServerArgs`.
        Please refer to `ServerArgs` for the documentation.
        """

        # Ensure plugins are loaded before ServerArgs construction,
        # so hooks on ServerArgs.__post_init__ fire correctly.
        load_plugins()

        # Parse server_args
        if "server_args" in kwargs:
            # Directly load server_args
            server_args = kwargs["server_args"]
        else:
            # Construct server_args from kwargs
            if "log_level" not in kwargs:
                # Do not print logs by default
                kwargs["log_level"] = "error"
            translate_renamed_kwargs(kwargs)
            reject_removed_kwargs(self.server_args_class, kwargs)
            server_args = self.server_args_class(**kwargs)
            # There was no command line, so the call is what the operator
            # asked for. `log_level` is filled in above when absent, so it
            # shows here even when the caller did not pass it.
            msgspec.Struct.__setattr__(
                server_args,
                "_launch_command",
                "Engine("
                + ", ".join(
                    f"{k}={v!r}" for k, v in redact_server_args_secrets(kwargs).items()
                )
                + ")",
            )
        self.server_args = server_args
        logger.info(f"server_args={_server_args_for_logging(server_args)}")

        # Rust Server is not supported with the offline Engine API
        if envs.SGLANG_RUST_SERVER.get():
            raise ValueError(
                "SGLANG_RUST_SERVER is not supported with the offline Engine "
                "API; it only replaces the HTTP server path (`sglang serve`). "
                "Unset SGLANG_RUST_SERVER to use sgl.Engine."
            )

        # Pre-initialize tokenizer_manager so the atexit handler in
        # shutdown() won't hit AttributeError.
        self.tokenizer_manager = None

        # Shutdown the subprocesses automatically when the program exits
        atexit.register(self.shutdown)

        # Launch subprocesses
        (
            tokenizer_manager,
            template_manager,
            port_args,
            scheduler_init_result,
            subprocess_watchdog,
            weight_cache_daemon_procs,
        ) = self._launch_subprocesses(
            server_args=server_args,
            init_tokenizer_manager_func=self.init_tokenizer_manager_func,
            run_scheduler_process_func=self.run_scheduler_process_func,
            run_detokenizer_process_func=self.run_detokenizer_process_func,
            placement_group=self._placement_group,
        )
        self.tokenizer_manager = tokenizer_manager
        self.template_manager = template_manager
        self._scheduler_init_result = scheduler_init_result
        if scheduler_init_result.reserved_metrics_socket is not None:
            # Python API Engine() runs no HTTP server; release any reserved FD.
            scheduler_init_result.reserved_metrics_socket.close()
            scheduler_init_result.reserved_metrics_socket = None
        if get_spec().speculative_token_map_record and isinstance(
            tokenizer_manager, TokenizerManager
        ):
            # Engine runs no warm-up request, so the profiling run dumps from here.
            tokenizer_manager.start_token_map_record_dumps()
        # Engine-spawned weight cache daemons owned by *this* instance (empty
        # unless --weight-cache-mode daemon), so shutdown() reaps exactly what
        # this Engine spawned.
        self._weight_cache_daemon_procs = weight_cache_daemon_procs
        if tokenizer_manager is not None:
            tokenizer_manager._subprocess_watchdog = subprocess_watchdog
        self.port_args = port_args

        if isinstance(tokenizer_manager, MultiTokenizerRouter):
            # --tokenizer-worker-num > 1: the router only bridges tokenizer workers to
            # the scheduler and has no generate_request. Publish the launch data the
            # workers need (same shared-memory contract as `sglang serve`) and give
            # this process its own worker so Engine.generate() keeps working here;
            # more processes join with Engine.attach_tokenizer_worker().
            self.tokenizer_router = tokenizer_manager
            scheduler_info = {
                **scheduler_init_result.scheduler_infos[0],
                "startup_time": tokenizer_manager.startup_time,
            }
            self._multi_tokenizer_shm = write_data_for_multi_tokenizer(
                port_args, server_args, scheduler_info
            )
            try:
                self.tokenizer_manager, self.template_manager = (
                    self._init_tokenizer_worker(server_args, port_args, scheduler_info)
                )
            except KeyboardInterrupt:
                self._stop_subprocesses(
                    scheduler_init_result,
                    subprocess_watchdog,
                    weight_cache_daemon_procs,
                )
                raise
            self.tokenizer_manager._subprocess_watchdog = subprocess_watchdog

        # Enable tracing
        if get_observability().enable_trace:
            process_tracing_init(
                get_observability().otlp_traces_endpoint,
                get_observability().otlp_service_name,
                trace_modules=get_observability().trace_modules,
            )
            thread_label = "Tokenizer"
            if get_disagg().disaggregation_mode == "prefill":
                thread_label = "Prefill Tokenizer"
            elif get_disagg().disaggregation_mode == "decode":
                thread_label = "Decode Tokenizer"
            trace_set_thread_info(thread_label)

        self.loop = self._ensure_event_loop()

    def get_all_child_pids(self) -> List[int]:
        """Returns a list of all child process PIDs."""
        return self._scheduler_init_result.all_child_pids

    def _resolve_routed_dp_rank(
        self,
        routed_dp_rank: Optional[int],
    ) -> Optional[int]:
        if routed_dp_rank is not None:
            num_dp_ranks = get_parallel().num_dp_ranks
            if num_dp_ranks <= 1 and routed_dp_rank == 0:
                logger.debug(
                    f"routed_dp_rank={routed_dp_rank} is ignored because num_dp_ranks={num_dp_ranks}"
                )
                return None
            if routed_dp_rank < 0 or routed_dp_rank >= num_dp_ranks:
                raise ValueError(
                    f"routed_dp_rank={routed_dp_rank} out of range [0, {num_dp_ranks})"
                )

        logger.debug(f"routed_dp_rank: {routed_dp_rank}")
        return routed_dp_rank

    # KeyboardInterrupt raised inside handle_loop would end it, and every later call would hang.
    def _run_interruptible(self, awaitable):
        default = signal.getsignal(signal.SIGINT) is signal.default_int_handler
        if threading.current_thread() is not threading.main_thread() or not default:
            return self.loop.run_until_complete(awaitable)
        task = asyncio.ensure_future(awaitable, loop=self.loop)
        interrupted = False

        def on_sigint(signum, frame):
            nonlocal interrupted
            interrupted = True
            self.loop.call_soon_threadsafe(task.cancel)

        signal.signal(signal.SIGINT, on_sigint)
        try:
            return self.loop.run_until_complete(task)
        finally:
            signal.signal(signal.SIGINT, signal.default_int_handler)
            if interrupted:
                raise KeyboardInterrupt from None

    @classmethod
    def _stop_subprocesses(cls, scheduler_init_result, watchdog, daemon_procs):
        # A rank failing a collective sends SIGQUIT and a second Stop sends
        # SIGINT while rollback is still killing the remaining workers.
        previous = {}
        if threading.current_thread() is threading.main_thread():
            for sig in (signal.SIGINT, signal.SIGQUIT):
                previous[sig] = signal.getsignal(sig)
        try:
            for sig in previous:
                signal.signal(sig, signal.SIG_IGN)
            if watchdog is not None:
                watchdog.stop()
            if scheduler_init_result is not None:
                for pid in scheduler_init_result.all_child_pids:
                    kill_process_tree(pid)
            cls._terminate_weight_cache_daemons(daemon_procs)
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)

    def generate(
        self,
        # The input prompt. It can be a single prompt or a batch of prompts.
        prompt: Optional[Union[List[str], str]] = None,
        sampling_params: Optional[Union[List[Dict], Dict]] = None,
        # The token ids for text; one can either specify text or input_ids.
        input_ids: Optional[Union[List[List[int]], List[int]]] = None,
        # The image input. It can be an image instance, file name, URL, or base64 encoded string.
        # Can be formatted as:
        # - Single image for a single request
        # - List of images (one per request in a batch)
        # - List of lists of images (multiple images per request)
        # - List of preprocessed outputs from a Huggingface processor, each as a dict containing `format`: 'processor_output' and other data
        # - List of precomputed image embeddings, each as a dict containing field `format`: 'precomputed_embedding' and `feature`: the precomputed embedding
        # See also python/sglang/srt/utils.py:load_image for more details.
        image_data: Optional[MultimodalDataInputFormat] = None,
        audio_data: Optional[MultimodalDataInputFormat] = None,
        video_data: Optional[MultimodalDataInputFormat] = None,
        # See GenerateReqInput.mm_hashes / async_generate for the contract.
        mm_hashes: Optional[Union[List[str], List[List[str]]]] = None,
        # See GenerateReqInput.mm_routing_labels.
        mm_routing_labels: Optional[Union[List[str], List[List[str]]]] = None,
        # SHA-256 identities for the original media contents. See
        # GenerateReqInput.mm_content_hashes.
        mm_content_hashes: Optional[
            Union[List[Optional[str]], List[List[Optional[str]]]]
        ] = None,
        return_logprob: Optional[Union[List[bool], bool]] = False,
        logprob_start_len: Optional[Union[List[int], int]] = None,
        top_logprobs_num: Optional[Union[List[int], int]] = None,
        token_ids_logprob: Optional[Union[List[List[int]], List[int]]] = None,
        lora_path: Optional[List[Optional[str]]] = None,
        custom_logit_processor: Optional[Union[List[str], str]] = None,
        require_reasoning: bool = False,
        return_hidden_states: Union[
            ReturnHiddenStatesMode, List[ReturnHiddenStatesMode]
        ] = False,
        return_routed_experts: bool = False,
        routed_experts_start_len: int = 0,
        stream: bool = False,
        bootstrap_host: Optional[Union[List[str], str]] = None,
        bootstrap_port: Optional[Union[List[int], int]] = None,
        bootstrap_room: Optional[Union[List[int], int]] = None,
        routed_dp_rank: Optional[int] = None,
        disagg_prefill_dp_rank: Optional[int] = None,
        kv_hints: Optional[Dict] = None,
        external_trace_header: Optional[Dict] = None,
        rid: Optional[Union[List[str], str]] = None,
        session_params: Optional[Dict] = None,
        priority: Optional[int] = None,
        session_id: Optional[str] = None,
        *,
        cache_salt: Optional[Union[List[str], str]] = None,
    ) -> Union[Dict, Iterator[Dict]]:
        """
        The arguments of this function is the same as `sglang/srt/managers/io_struct.py::GenerateReqInput`.
        Please refer to `GenerateReqInput` for the documentation.
        """
        routed_dp_rank = self._resolve_routed_dp_rank(routed_dp_rank)

        obj = GenerateReqInput(
            text=prompt,
            input_ids=input_ids,
            sampling_params=sampling_params,
            image_data=image_data,
            audio_data=audio_data,
            video_data=video_data,
            mm_hashes=mm_hashes,
            mm_routing_labels=mm_routing_labels,
            mm_content_hashes=mm_content_hashes,
            cache_salt=cache_salt,
            return_logprob=return_logprob,
            logprob_start_len=logprob_start_len,
            top_logprobs_num=top_logprobs_num,
            token_ids_logprob=token_ids_logprob,
            lora_path=lora_path,
            custom_logit_processor=custom_logit_processor,
            require_reasoning=require_reasoning,
            return_hidden_states=return_hidden_states,
            return_routed_experts=return_routed_experts,
            routed_experts_start_len=routed_experts_start_len,
            stream=stream,
            bootstrap_host=bootstrap_host,
            bootstrap_port=bootstrap_port,
            bootstrap_room=bootstrap_room,
            routed_dp_rank=routed_dp_rank,
            disagg_prefill_dp_rank=disagg_prefill_dp_rank,
            kv_hints=kv_hints,
            external_trace_header=external_trace_header,
            rid=rid,
            session_id=session_id,
            session_params=session_params,
            priority=priority,
        )
        generator = self.tokenizer_manager.generate_request(obj, None)

        if stream:

            def generator_wrapper():
                try:
                    while True:
                        yield self._run_interruptible(generator.__anext__())
                except StopAsyncIteration:
                    pass
                finally:
                    self.loop.run_until_complete(generator.aclose())

            return generator_wrapper()
        else:
            ret = self._run_interruptible(generator.__anext__())
            return ret

    async def async_generate(
        self,
        # The input prompt. It can be a single prompt or a batch of prompts.
        prompt: Optional[Union[List[str], str]] = None,
        sampling_params: Optional[Union[List[Dict], Dict]] = None,
        # The token ids for text; one can either specify text or input_ids.
        input_ids: Optional[Union[List[List[int]], List[int]]] = None,
        # The image input. It can be an image instance, file name, URL, or base64 encoded string.
        # Can be formatted as:
        # - Single image for a single request
        # - List of images (one per request in a batch)
        # - List of lists of images (multiple images per request)
        # - List of preprocessed outputs from a Huggingface processor, each as a dict containing `format`: 'processor_output' and other data
        # - List of precomputed image embeddings, each as a dict containing field `format`: 'precomputed_embedding' and `feature`: the precomputed embedding
        # See also python/sglang/srt/utils.py:load_image for more details.
        image_data: Optional[MultimodalDataInputFormat] = None,
        audio_data: Optional[MultimodalDataInputFormat] = None,
        video_data: Optional[MultimodalDataInputFormat] = None,
        # Optional per-image routing hints (hex strings). These never replace
        # the server-computed full content/configuration identity and cannot
        # force cache sharing. See GenerateReqInput.mm_hashes.
        mm_hashes: Optional[Union[List[str], List[List[str]]]] = None,
        # See GenerateReqInput.mm_routing_labels.
        mm_routing_labels: Optional[Union[List[str], List[List[str]]]] = None,
        mm_content_hashes: Optional[
            Union[List[Optional[str]], List[List[Optional[str]]]]
        ] = None,
        return_logprob: Optional[Union[List[bool], bool]] = False,
        logprob_start_len: Optional[Union[List[int], int]] = None,
        top_logprobs_num: Optional[Union[List[int], int]] = None,
        token_ids_logprob: Optional[Union[List[List[int]], List[int]]] = None,
        lora_path: Optional[List[Optional[str]]] = None,
        custom_logit_processor: Optional[Union[List[str], str]] = None,
        require_reasoning: bool = False,
        return_hidden_states: Union[
            ReturnHiddenStatesMode, List[ReturnHiddenStatesMode]
        ] = False,
        return_routed_experts: bool = False,
        routed_experts_start_len: int = 0,
        stream: bool = False,
        bootstrap_host: Optional[Union[List[str], str]] = None,
        bootstrap_port: Optional[Union[List[int], int]] = None,
        bootstrap_room: Optional[Union[List[int], int]] = None,
        routed_dp_rank: Optional[int] = None,
        disagg_prefill_dp_rank: Optional[int] = None,
        kv_hints: Optional[Dict] = None,
        external_trace_header: Optional[Dict] = None,
        rid: Optional[Union[List[str], str]] = None,
        session_params: Optional[Dict] = None,
        priority: Optional[int] = None,
        session_id: Optional[str] = None,
        *,
        cache_salt: Optional[Union[List[str], str]] = None,
    ) -> Union[Dict, AsyncIterator[Dict]]:
        """
        The arguments of this function is the same as `sglang/srt/managers/io_struct.py::GenerateReqInput`.
        Please refer to `GenerateReqInput` for the documentation.
        """
        routed_dp_rank = self._resolve_routed_dp_rank(routed_dp_rank)

        obj = GenerateReqInput(
            text=prompt,
            input_ids=input_ids,
            sampling_params=sampling_params,
            image_data=image_data,
            audio_data=audio_data,
            video_data=video_data,
            mm_hashes=mm_hashes,
            mm_routing_labels=mm_routing_labels,
            mm_content_hashes=mm_content_hashes,
            cache_salt=cache_salt,
            return_logprob=return_logprob,
            logprob_start_len=logprob_start_len,
            top_logprobs_num=top_logprobs_num,
            token_ids_logprob=token_ids_logprob,
            lora_path=lora_path,
            require_reasoning=require_reasoning,
            return_hidden_states=return_hidden_states,
            return_routed_experts=return_routed_experts,
            routed_experts_start_len=routed_experts_start_len,
            stream=stream,
            custom_logit_processor=custom_logit_processor,
            bootstrap_host=bootstrap_host,
            bootstrap_port=bootstrap_port,
            bootstrap_room=bootstrap_room,
            routed_dp_rank=routed_dp_rank,
            disagg_prefill_dp_rank=disagg_prefill_dp_rank,
            kv_hints=kv_hints,
            external_trace_header=external_trace_header,
            rid=rid,
            session_id=session_id,
            session_params=session_params,
            priority=priority,
        )
        generator = self.tokenizer_manager.generate_request(obj, None)

        if stream is True:
            return generator
        else:
            return await generator.__anext__()

    def encode(
        self,
        prompt: Optional[Union[str, List[str], List[Dict], List[List[Dict]]]] = None,
        image_data: Optional[MultimodalDataInputFormat] = None,
        audio_data: Optional[MultimodalDataInputFormat] = None,
        video_data: Optional[MultimodalDataInputFormat] = None,
        dimensions: Optional[int] = None,
        encoding_format: Optional[str] = None,
        lora_path: Optional[Union[List[Optional[str]], Optional[str]]] = None,
        embed_override_token_id: Optional[int] = None,
        embed_overrides: Optional[List[List[torch.Tensor]]] = None,
        external_trace_header: Optional[Dict] = None,
        rid: Optional[Union[List[str], str]] = None,
        # The token ids for the prompt; one can either specify prompt or input_ids.
        # Required when the engine runs with skip_tokenizer_init=True.
        input_ids: Optional[Union[List[List[int]], List[int]]] = None,
    ) -> Dict:
        """
        The arguments of this function is the same as `sglang/srt/managers/io_struct.py::EmbeddingReqInput`.
        Please refer to `EmbeddingReqInput` for the documentation.
        """
        obj = EmbeddingReqInput(
            text=prompt,
            input_ids=input_ids,
            image_data=image_data,
            audio_data=audio_data,
            video_data=video_data,
            dimensions=dimensions,
            encoding_format=encoding_format,
            lora_path=lora_path,
            embed_override_token_id=embed_override_token_id,
            embed_overrides=embed_overrides,
            external_trace_header=external_trace_header,
            rid=rid,
        )
        generator = self.tokenizer_manager.generate_request(obj, None)
        ret = self._run_interruptible(generator.__anext__())
        return ret

    async def async_encode(
        self,
        prompt: Optional[Union[str, List[str], List[Dict], List[List[Dict]]]] = None,
        image_data: Optional[MultimodalDataInputFormat] = None,
        audio_data: Optional[MultimodalDataInputFormat] = None,
        video_data: Optional[MultimodalDataInputFormat] = None,
        dimensions: Optional[int] = None,
        encoding_format: Optional[str] = None,
        lora_path: Optional[Union[List[Optional[str]], Optional[str]]] = None,
        embed_override_token_id: Optional[int] = None,
        embed_overrides: Optional[List[List[torch.Tensor]]] = None,
        external_trace_header: Optional[Dict] = None,
        rid: Optional[Union[List[str], str]] = None,
        # The token ids for the prompt; one can either specify prompt or input_ids.
        # Required when the engine runs with skip_tokenizer_init=True.
        input_ids: Optional[Union[List[List[int]], List[int]]] = None,
    ) -> Dict:
        """
        Asynchronous version of encode method.

        The arguments of this function is the same as `sglang/srt/managers/io_struct.py::EmbeddingReqInput`.
        Please refer to `EmbeddingReqInput` for the documentation.
        """
        obj = EmbeddingReqInput(
            text=prompt,
            input_ids=input_ids,
            image_data=image_data,
            audio_data=audio_data,
            video_data=video_data,
            dimensions=dimensions,
            encoding_format=encoding_format,
            lora_path=lora_path,
            embed_override_token_id=embed_override_token_id,
            embed_overrides=embed_overrides,
            external_trace_header=external_trace_header,
            rid=rid,
        )
        generator = self.tokenizer_manager.generate_request(obj, None)
        return await generator.__anext__()

    def rerank(
        self,
        prompt: Union[List[List[str]]],
    ) -> Dict:
        """
        The arguments of this function is the same as `sglang/srt/managers/io_struct.py::EmbeddingReqInput`.
        Please refer to `EmbeddingReqInput` for the documentation.
        """
        obj = EmbeddingReqInput(text=prompt, is_cross_encoder_request=True)
        generator = self.tokenizer_manager.generate_request(obj, None)
        ret = self.loop.run_until_complete(generator.__anext__())
        return ret

    @classmethod
    def _launch_weight_cache_daemons(cls, server_args: ServerArgs):
        """Launch weight cache daemon processes for this node's PP×TP ranks.

        All daemon processes join the same NCCL distributed group so that
        TP-sharded model loading works correctly. Each daemon holds its
        rank's weight shard in GPU memory and serves IPC handles.

        Lifecycle: these daemons are *co-terminal* with the engine. They are
        children of this process (kill_itself_when_parent_died installs
        PR_SET_PDEATHSIG) and are gracefully reaped in ``shutdown()``. They do
        NOT persist across engine restarts, so ``--weight-cache-mode daemon``
        on its own does not deliver a faster restart -- the first start is in
        fact slower (disk-load into the daemon plus the IPC handshake). The
        fast-recovery story is the standalone launcher
        (``python -m sglang.srt.weight_cache.daemon``) plus
        ``--weight-cache-mode client``, where the daemon outlives the engine.
        """
        # Multi-node needs an explicit rendezvous address; otherwise each node
        # picks its own local 127.0.0.1 port (below) and the per-node daemons
        # can never form the joint process group.
        if get_parallel().nnodes > 1 and not get_parallel().dist_init_addr:
            raise ValueError(
                "Multi-node weight cache daemons (nnodes > 1) require "
                "--dist-init-addr so all nodes rendezvous at the same endpoint."
            )

        pp_rank_range, tp_rank_range, pp_size_per_node, tp_size_per_node = (
            _calculate_rank_ranges(get_parallel().node_rank)
        )

        # Build the distributed init method (multi-node uses the user-provided
        # dist_init_addr so all nodes reach the same endpoint).
        if get_parallel().dist_init_addr:
            host, port = get_parallel().dist_init_addr.rsplit(":", 1)
            dist_init_method = f"tcp://{host}:{port}"
        else:
            # Fresh free port for the daemons' own rendezvous, not the engine's
            # nccl_port: a pinned --nccl-port would otherwise collide with the
            # engine's own NCCL TCPStore.
            dist_init_method = NetworkAddress("127.0.0.1", get_free_port()).to_tcp()

        num_daemons = len(pp_rank_range) * len(tp_rank_range)
        daemon_procs = []
        logger.info(
            f"Launching {num_daemons} weight cache daemon(s) on node "
            f"{get_parallel().node_rank} for model={get_model().model_path}, "
            f"pp_ranks={pp_rank_range.start}..{pp_rank_range.stop - 1}, "
            f"tp_ranks={tp_rank_range.start}..{tp_rank_range.stop - 1}, "
            f"dist_init_method={dist_init_method}"
        )

        # Validate and clean up stale .ready/.sock files from prior runs.
        # If a daemon is still alive at this GPU, raise instead of clobbering.
        for pp_rank in pp_rank_range:
            for tp_rank in tp_rank_range:
                gpu_id = compute_local_gpu_id(
                    pp_rank,
                    tp_rank,
                    pp_size_per_node,
                    tp_size_per_node,
                    base_gpu_id=get_device().base_gpu_id,
                    gpu_id_step=get_device().gpu_id_step,
                )
                cleanup_stale_daemon_files(current_platform.get_device_uuid(gpu_id))

        for pp_rank in pp_rank_range:
            for tp_rank in tp_rank_range:
                gpu_id = compute_local_gpu_id(
                    pp_rank,
                    tp_rank,
                    pp_size_per_node,
                    tp_size_per_node,
                    base_gpu_id=get_device().base_gpu_id,
                    gpu_id_step=get_device().gpu_id_step,
                )
                proc = spawn_weight_cache_daemon(
                    server_args,
                    gpu_id=gpu_id,
                    tp_rank=tp_rank,
                    pp_rank=pp_rank,
                    dist_init_method=dist_init_method,
                    no_sigint=True,
                )

                daemon_procs.append(proc)

        # Wait for all daemons to be ready (ready file exists). On any failure
        # (readiness timeout or a daemon exiting early) terminate the siblings
        # we already spawned before propagating, so a partial launch does not
        # leak GPU-resident daemons.
        timeout = get_model().weight_cache_timeout
        check_interval = 2
        start_time = time.time()
        try:
            for pp_rank in pp_rank_range:
                for tp_rank in tp_rank_range:
                    gpu_id = compute_local_gpu_id(
                        pp_rank,
                        tp_rank,
                        pp_size_per_node,
                        tp_size_per_node,
                        base_gpu_id=get_device().base_gpu_id,
                        gpu_id_step=get_device().gpu_id_step,
                    )
                    ready_path = get_ready_path(
                        current_platform.get_device_uuid(gpu_id)
                    )
                    while not os.path.exists(ready_path):
                        time.sleep(check_interval)
                        if time.time() - start_time > timeout:
                            raise TimeoutError(
                                f"Weight cache daemon for pp_rank={pp_rank} "
                                f"tp_rank={tp_rank} did not become ready "
                                f"within {timeout}s"
                            )
                        # Check if daemon process is still alive
                        for p in daemon_procs:
                            if not p.is_alive():
                                raise RuntimeError(
                                    f"Weight cache daemon (pid={p.pid}) exited prematurely "
                                    f"with code {p.exitcode}"
                                )
                    logger.info(
                        f"Weight cache daemon for pp_rank={pp_rank} "
                        f"tp_rank={tp_rank} is ready"
                    )
        except BaseException:
            cls._terminate_weight_cache_daemons(daemon_procs)
            raise

        logger.info(
            f"All {num_daemons} weight cache daemons on node "
            f"{get_parallel().node_rank} are ready"
        )
        return daemon_procs

    @staticmethod
    def _terminate_weight_cache_daemons(procs, timeout: float = 10.0):
        """Gracefully stop engine-spawned weight cache daemons.

        Send SIGTERM first so each daemon's signal handler can unlink its
        ``.sock``/``.ready`` files, then SIGKILL any straggler. This matters
        because ``shutdown()`` otherwise reaps children via
        ``kill_process_tree`` (SIGKILL), which would skip that cleanup and
        leave stale files that make the next client-mode boot fail with a
        confusing "socket exists but connection refused" instead of a clean
        "no daemon" path.
        """
        if not procs:
            return
        for p in procs:
            if p.is_alive():
                p.terminate()  # SIGTERM -> daemon cleanup handler runs
        # One shared bound per signal: kill_process_tree waits 60s for a
        # SIGKILLed child, GPU teardown can outlast 1s, and a live pid makes
        # the next launch refuse the stale socket instead of cleaning it.
        reap_timeout = 60.0
        deadline = time.monotonic() + timeout
        for p in procs:
            p.join(timeout=max(0.0, deadline - time.monotonic()))
        stragglers = [p for p in procs if p.is_alive()]
        for p in stragglers:
            logger.warning(
                f"Weight cache daemon (pid={p.pid}) did not exit within "
                f"{timeout}s of SIGTERM; sending SIGKILL."
            )
            p.kill()
        deadline = time.monotonic() + reap_timeout
        for p in stragglers:
            p.join(timeout=max(0.0, deadline - time.monotonic()))
        for p in stragglers:
            if p.is_alive():
                logger.warning(
                    f"Weight cache daemon (pid={p.pid}) not reaped within "
                    f"{reap_timeout}s of SIGKILL; its .sock/.ready files "
                    f"may be left behind."
                )

    @classmethod
    def _launch_scheduler_processes(
        cls,
        server_args: ServerArgs,
        port_args: PortArgs,
        run_scheduler_process_func: Callable,
        *,
        placement_group=None,
    ) -> Tuple[SchedulerInitResult, Optional[List]]:
        """Launch scheduler processes using multiprocessing.
        Override in subclasses for different backends (e.g. Ray).

        Returns:
            Tuple of (SchedulerInitResult, scheduler_procs).
            scheduler_procs is None for RayEngine (uses Ray actors instead).
        """
        scheduler_procs = []
        # Elastic EP offset joiners always use the DPC; the primary owns the tokenizer.
        use_dp_controller = (
            get_parallel().num_dp_ranks > 1 or get_exec().moe.is_ep_offset_joiner
        )
        prelaunch_dp_schedulers = (
            use_dp_controller
            and get_parallel().attn_dp_enabled
            and get_exec().moe.elastic_ep_backend is None
            and not get_exec().moe.is_ep_joiner
        )
        prelaunched_schedulers = {}
        rust_listener_procs = []

        # Foundry (--cuda-graph-persistence) is activated here at the latest;
        # it wraps every spawn below with its hook preload and environment pins.
        foundry_adapter = activate_foundry(server_args)
        if not use_dp_controller or prelaunch_dp_schedulers:
            # Launch tensor parallel scheduler processes
            memory_saver_adapter = TorchMemorySaverAdapter.create(
                enable=get_exec().features.enable_memory_saver
            )
            scheduler_pipe_readers = []

            pp_rank_range, tp_rank_range, pp_size_per_node, tp_size_per_node = (
                _calculate_rank_ranges(get_parallel().node_rank)
            )

            scheduler_inits = []
            for pp_rank in pp_rank_range:
                for tp_rank in tp_rank_range:
                    reader, writer = mp.Pipe(duplex=True)
                    gpu_id = compute_local_gpu_id(
                        pp_rank,
                        tp_rank,
                        pp_size_per_node,
                        tp_size_per_node,
                        base_gpu_id=get_device().base_gpu_id,
                        gpu_id_step=get_device().gpu_id_step,
                    )

                    with maybe_reindex_device_id(gpu_id) as gpu_id:
                        # Arguments follow over the pipe: pickled with the process,
                        # ones larger than a pipe buffer block start() until the
                        # child has imported the scheduler, one rank after another.
                        proc = mp.Process(
                            target=run_scheduler_process_with_init_pipe,
                            args=(run_scheduler_process_func, writer),
                        )
                        with (
                            memory_saver_adapter.configure_subprocess(),
                            foundry_adapter.configure_subprocess(server_args),
                            numa_utils.configure_subprocess(server_args, gpu_id),
                        ):
                            proc.start()
                    writer.close()

                    scheduler_procs.append(proc)
                    if envs.SGLANG_RUST_SERVER.get() and _rank_hosts_rust_listener(
                        pp_rank, tp_rank
                    ):
                        rust_listener_procs.append(proc)
                    if prelaunch_dp_schedulers:
                        prelaunched_schedulers[pp_rank, tp_rank] = (proc.pid, reader)
                    else:
                        scheduler_args = (
                            server_args,
                            port_args,
                            gpu_id,
                            tp_rank,
                            pp_rank,
                            None,
                        )
                        scheduler_inits.append((reader, scheduler_args))
                        scheduler_pipe_readers.append(reader)

            _send_scheduler_args(
                scheduler_inits=scheduler_inits, scheduler_procs=scheduler_procs
            )

        local_scheduler_procs = list(scheduler_procs)
        if use_dp_controller:
            # Launch the data parallel controller
            reader, writer = mp.Pipe(duplex=False)
            scheduler_pipe_readers = [reader]
            proc = mp.Process(
                target=run_data_parallel_controller_process,
                kwargs=dict(
                    server_args=server_args,
                    port_args=port_args,
                    pipe_writer=writer,
                    run_scheduler_process_func=run_scheduler_process_func,
                    prelaunched_schedulers=prelaunched_schedulers or None,
                ),
            )
            try:
                # The controller passes the hook preload on to its schedulers.
                with foundry_adapter.configure_subprocess(server_args):
                    proc.start()
            except BaseException:
                for p in [*scheduler_procs, proc]:
                    if p.pid is not None:
                        kill_process_tree(p.pid)
                raise
            finally:
                for _, init_pipe in prelaunched_schedulers.values():
                    init_pipe.close()
            scheduler_procs.insert(0, proc)

        all_child_pids = [proc.pid for proc in scheduler_procs]
        scheduler_infos = []

        def wait_for_ready():
            infos = _wait_for_scheduler_ready(scheduler_pipe_readers, scheduler_procs)
            # Each PP stage reports only its own L3 pools; give every info the merged layout.
            merge_scheduler_info_layouts(infos)
            scheduler_infos.extend(infos)
            if use_dp_controller and not prelaunch_dp_schedulers:
                for info in infos:
                    if SCHEDULER_PIDS_ARG in info:
                        all_child_pids.extend(info[SCHEDULER_PIDS_ARG])

        block_until_scheduler_exits = _make_block_until_scheduler_exits(
            scheduler_procs,
            prelaunch_dp_schedulers=prelaunch_dp_schedulers,
        )

        return (
            SchedulerInitResult(
                scheduler_infos=scheduler_infos,
                all_child_pids=all_child_pids,
                wait_for_ready=wait_for_ready,
                block_until_scheduler_exits=block_until_scheduler_exits,
                scheduler_procs=local_scheduler_procs,
                rust_listener_procs=rust_listener_procs,
            ),
            scheduler_procs,
        )

    @staticmethod
    def _wait_for_rust_crash_dumps_on_sigquit(
        server_args: ServerArgs,
        scheduler_init_result: SchedulerInitResult,
        subprocess_watchdog: SubprocessWatchdog,
    ) -> None:
        """With ``--crash-dump-folder`` set, give the schedulers that embed the
        Rust server time to write their crash dumps before a child's
        ``SIGQUIT`` kills the process tree (see ``CrashDumpGrace``), which
        the launch-phase handler then does as before."""
        folder = get_observability().crash_dump_folder
        if (
            not folder
            or resolving_view(server_args).custom_sigquit_handler is not None
            or threading.current_thread() is not threading.main_thread()
        ):
            return
        previous = signal.getsignal(signal.SIGQUIT)
        if not callable(previous):
            previous = lambda signum, frame: kill_process_tree(os.getpid())  # noqa: E731
        grace = CrashDumpGrace(
            folder,
            # Absent in DP-controller layouts, which then are not waited for.
            writer_pids=[
                info["rust_server_pid"]
                for info in scheduler_init_result.scheduler_infos
                if "rust_server_pid" in info
            ],
            previous=previous,
            before_wait=subprocess_watchdog.stop,
        )
        signal.signal(signal.SIGQUIT, grace.handle_sigquit)

    @classmethod
    def _launch_detokenizer_subprocesses(
        cls,
        server_args: ServerArgs,
        port_args: PortArgs,
        run_detokenizer_process_func: Callable,
    ) -> Tuple[List[mp.Process], List[str]]:
        """Launch detokenizer worker(s).

        - When ``detokenizer_worker_num == 1``: a single detokenizer process listens on
          ``port_args.detokenizer_ipc_name`` (the original behavior).
        - When ``detokenizer_worker_num > 1``: each detokenizer worker gets its own
          private IPC socket, and a ``MultiDetokenizerRouter`` process owns the
          original ``port_args.detokenizer_ipc_name`` and fans out to them.

        Returns (processes, names) for SubprocessWatchdog.
        """
        processes: List[mp.Process] = []
        names: List[str] = []

        if get_serving().detokenizer_worker_num <= 1:
            proc = mp.Process(
                target=run_detokenizer_process_func,
                args=(server_args, port_args),
            )
            proc.start()
            processes.append(proc)
            names.append("detokenizer")
            return processes, names

        router_ipc_name = port_args.detokenizer_ipc_name
        worker_ipc_names: List[str] = []
        try:
            for i in range(get_serving().detokenizer_worker_num):
                worker_ipc = f"ipc://{tempfile.NamedTemporaryFile(delete=False).name}"
                port_args.detokenizer_ipc_name = worker_ipc
                proc = mp.Process(
                    target=run_detokenizer_process_func,
                    args=(server_args, port_args),
                )
                proc.start()
                processes.append(proc)
                names.append(f"detokenizer_{i}")
                worker_ipc_names.append(worker_ipc)
        finally:
            port_args.detokenizer_ipc_name = router_ipc_name

        router_proc = mp.Process(
            target=run_multi_detokenizer_router_process,
            args=(worker_ipc_names, server_args, port_args),
            kwargs={"enable_metrics": get_observability().enable_metrics},
        )
        router_proc.start()
        processes.append(router_proc)
        names.append("detokenizer_router")

        return processes, names

    @staticmethod
    def _set_startup_time(
        set_startup_time: Callable[[Dict[str, Any]], None],
        scheduler_init_result: SchedulerInitResult,
        startup_tic: float,
    ) -> None:
        startup_time = build_engine_startup_time(
            (
                info.get("startup_time")
                for info in scheduler_init_result.scheduler_infos
            ),
            tokenizer_e2e=time.perf_counter() - startup_tic,
        )
        set_startup_time(startup_time)
        cuda_graph_timings = ", ".join(
            f"{phase}={duration:.2f}"
            for phase, duration in startup_time["cuda_graph"].items()
        )
        logger.info(
            "Engine startup timings (s): load_weight=%.2f, "
            "kv_cache_allocation=%.2f, scheduler_e2e=%.2f, "
            "cuda_graph={%s}, tokenizer_e2e=%.2f",
            startup_time["load_weight"],
            startup_time["kv_cache_allocation"],
            startup_time["scheduler_e2e"],
            cuda_graph_timings,
            startup_time["tokenizer_e2e"],
        )

    @classmethod
    def _handle_follower_sigterm(cls, signum, frame) -> None:
        # Non-zero ranks cannot drain on their own: rank 0 stops every TP rank
        # via the ShutdownReq broadcast, and the orchestrator's kill timeout is
        # the backstop. Subclasses may override this to ask rank 0 to drain.
        logger.warning(
            f"SIGTERM received on node_rank {get_parallel().node_rank}; "
            "waiting for the rank-0 ShutdownReq broadcast to stop "
            "the schedulers."
        )

    @classmethod
    def _launch_subprocesses(
        cls,
        server_args: ServerArgs,
        init_tokenizer_manager_func: Callable,
        run_scheduler_process_func: Callable,
        run_detokenizer_process_func: Callable,
        port_args: Optional[PortArgs] = None,
        placement_group=None,
    ) -> Tuple[
        TokenizerManager,
        TemplateManager,
        PortArgs,
        SchedulerInitResult,
        Optional[SubprocessWatchdog],
    ]:
        """Launch the TokenizerManager in the main process, the Scheduler in a subprocess, and the DetokenizerManager in another subprocess.

        Returns:
            Tuple of (tokenizer_manager, template_manager, port_args, scheduler_init_result, subprocess_watchdog, weight_cache_daemon_procs).
        """
        startup_tic = time.perf_counter()

        # Configure global environment
        configure_logger(server_args)
        server_args.resolve_once()

        _set_envs_and_config(server_args)

        # Defensive: ensure plugins loaded (may already be loaded by
        # Engine.__init__ or CLI entry).
        load_plugins()

        # Not read-only: the LoRA checks normalize adapter paths through late
        # resolution, which a published config refuses. Hence before publish --
        # and before the parser detection below, which consumes the "auto"
        # sentinel: a record rejected here has to stay retryable.
        server_args.check_server_args()

        # Architecture defaults and template auto-detection must run before
        # publication; plugins may register parsers used by either path.
        resolve_auto_parsers(server_args)

        # This publish replaces whatever was published before it, so the
        # rollback below restores that rather than clearing the process: a
        # caller that catches the launch error still has the context it had.
        context_before_publish = snapshot_context()
        publish(server_args, role="tokenizer")

        # Nothing below has spawned yet, so a failure here leaves a record the
        # caller can hand back -- but only once the publication goes with it:
        # the validation stage writes through late resolution, which refuses a
        # record that is already published.
        reserved_metrics_socket = None
        try:
            _check_rust_server_warmups()
            # Reserve --metrics-server-port before PortArgs.init_new and model
            # load so an occupied port fails fast and random port pickers skip it.
            # Subprocesses use the "spawn" start method (_set_envs_and_config),
            # so FD_CLOEXEC (set_inheritable(False)) prevents child inheritance.
            obs = get_observability()
            if obs.enable_metrics and obs.metrics_server_port is not None:
                serving = get_serving()
                if envs.SGLANG_RUST_SERVER.get():
                    from sglang.srt.rust_server.server import node_listener_ports

                    rust_http_ports = node_listener_ports()
                    if obs.metrics_server_port in rust_http_ports:
                        raise ValueError(
                            f"--metrics-server-port ({obs.metrics_server_port}) "
                            f"collides with Rust HTTP listener port "
                            f"({obs.metrics_server_port})"
                        )
                    if serving.grpc_port is not None:
                        rust_grpc_ports = [
                            serving.grpc_port + (p - serving.port)
                            for p in rust_http_ports
                        ]
                        if obs.metrics_server_port in rust_grpc_ports:
                            raise ValueError(
                                f"--metrics-server-port ({obs.metrics_server_port}) "
                                f"collides with Rust gRPC listener port "
                                f"({obs.metrics_server_port})"
                            )
                reserved_metrics_socket = reserve_metrics_socket(
                    serving.host, obs.metrics_server_port
                )
            # Allocate ports for inter-process communications
            if port_args is None:
                port_args = PortArgs.init_new(server_args)
            if (
                obs.enable_metrics
                and obs.metrics_server_port is not None
                and port_args.nccl_port == obs.metrics_server_port
            ):
                raise ValueError(
                    f"--metrics-server-port ({obs.metrics_server_port}) collides with "
                    f"allocated nccl_port ({port_args.nccl_port})"
                )
            logger.info(f"server_args={_server_args_for_logging(server_args)}")

            # Start the engine info bootstrap server if per-rank info is needed.
            engine_info_bootstrap_server = None
            if (
                get_model().remote_instance_weight_loader_start_seed_via_transfer_engine
                and get_parallel().node_rank == 0
            ):
                bootstrap_port = get_model().engine_info_bootstrap_port
                if not is_port_available(bootstrap_port):
                    raise RuntimeError(
                        f"engine_info_bootstrap_port {bootstrap_port} is already in use. "
                        f"When running multiple instances on the same node, each instance must use a "
                        f"different --engine-info-bootstrap-port."
                    )
                engine_info_bootstrap_server = EngineInfoBootstrapServer(
                    host=get_serving().host, port=bootstrap_port
                )

            # Launch daemons (daemon mode only). The handles travel back to the
            # Engine that spawned them; shutdown() reaps from there.
            weight_cache_daemon_procs: List = []
            if get_model().weight_cache_mode == "daemon":
                weight_cache_daemon_procs = cls._launch_weight_cache_daemons(
                    server_args
                )
        except BaseException:
            if reserved_metrics_socket is not None:
                reserved_metrics_socket.close()
            restore_context(context_before_publish)
            raise

        scheduler_init_result = subprocess_watchdog = None
        try:
            # Launch scheduler processes
            # Passed only when there is one: this hook is an override point, and a
            # subclass written against the three-argument signature must keep working.
            launch_kwargs = (
                {"placement_group": placement_group}
                if placement_group is not None
                else {}
            )
            scheduler_init_result, scheduler_procs = cls._launch_scheduler_processes(
                server_args, port_args, run_scheduler_process_func, **launch_kwargs
            )
            scheduler_init_result.engine_info_bootstrap_server = (
                engine_info_bootstrap_server
            )

            if (
                get_exec().moe.enable_elastic_expert_backup
                and get_exec().moe.elastic_ep_backend is not None
            ):
                run_expert_backup_manager(server_args, port_args)

            if get_parallel().node_rank >= 1:
                # Non-zero-rank nodes do not run tokenizer processes.
                scheduler_init_result.wait_for_ready()

                if not envs.SGLANG_BLOCK_NONZERO_RANK_CHILDREN.get():
                    # When using `Engine` as a Python API, we don't want to block here.
                    if reserved_metrics_socket is not None:
                        reserved_metrics_socket.close()
                        reserved_metrics_socket = None
                    return (
                        None,
                        None,
                        port_args,
                        scheduler_init_result,
                        None,
                        weight_cache_daemon_procs,
                    )

                # With a local Rust listener, `_block_until_follower_schedulers_exit`
                # relays SIGTERM to it instead. Install before the health server
                # starts, so a ready follower always handles SIGTERM. Any SIGTERM
                # delivered earlier during startup happens only while the process
                # is already stopping.
                if (
                    threading.current_thread() is threading.main_thread()
                    and not scheduler_init_result.rust_listener_procs
                ):
                    follower_sigterm = _install_follower_sigterm_handler(
                        cls._handle_follower_sigterm
                    )
                else:
                    follower_sigterm = _SigtermFlag()

                # A node-local Rust listener owns the health endpoints when present.
                rust_server_owns_base_port = (
                    envs.SGLANG_RUST_SERVER.get() and node_hosts_rust_server()
                )
                with ExitStack() as follower_stack:
                    obs = get_observability()
                    if not rust_server_owns_base_port:
                        launch_dummy_health_check_server(
                            get_serving().host,
                            get_serving().port,
                            obs.enable_metrics,
                            mount_metrics=obs.metrics_server_port is None,
                        )
                    if obs.enable_metrics and obs.metrics_server_port is not None:
                        metrics_sock = reserved_metrics_socket
                        reserved_metrics_socket = None
                        follower_stack.enter_context(
                            dedicated_metrics_server(
                                get_serving().host,
                                obs.metrics_server_port,
                                reserved_socket=metrics_sock,
                            )
                        )
                    _block_until_follower_schedulers_exit(
                        scheduler_init_result,
                        scheduler_procs,
                        port_args.instance_id,
                        rust_server_owns_base_port,
                        sigterm_received=follower_sigterm,
                    )
                if reserved_metrics_socket is not None:
                    reserved_metrics_socket.close()
                    reserved_metrics_socket = None
                return (
                    None,
                    None,
                    port_args,
                    scheduler_init_result,
                    None,
                    weight_cache_daemon_procs,
                )

            # The embedded Rust server (started inside the rank-0 scheduler) owns
            # the API server, tokenization, and detokenization. In that mode we do
            # not start the Python detokenizer subprocess(es) or tokenizer manager.
            # Do not use RayEngine with the Rust server, as it is not supported.
            if envs.SGLANG_RUST_SERVER.get():
                # In place of the tokenizer manager, which starts the KV bootstrap
                # server in Python mode.
                scheduler_init_result.kv_bootstrap_server = (
                    start_disagg_service_for_rust_server()
                )
                scheduler_init_result.wait_for_ready()
                cls._set_startup_time(
                    _rust_server_startup_time_sink(), scheduler_init_result, startup_tic
                )
                # Set up subprocess liveness watchdog to detect crashes
                processes = list(scheduler_procs or [])
                names = [f"scheduler_{i}" for i in range(len(processes))]
                subprocess_watchdog = SubprocessWatchdog(
                    processes=processes, process_names=names
                )
                subprocess_watchdog.start()
                cls._wait_for_rust_crash_dumps_on_sigquit(
                    server_args, scheduler_init_result, subprocess_watchdog
                )
                scheduler_init_result.reserved_metrics_socket = reserved_metrics_socket
                reserved_metrics_socket = None

                return (
                    None,
                    None,
                    port_args,
                    scheduler_init_result,
                    subprocess_watchdog,
                    weight_cache_daemon_procs,
                )

            # Launch detokenizer process(es) — optionally fronted by a router when
            # detokenizer_worker_num > 1.
            detoken_procs, detoken_names = cls._launch_detokenizer_subprocesses(
                server_args=server_args,
                port_args=port_args,
                run_detokenizer_process_func=run_detokenizer_process_func,
            )
            for p in detoken_procs:
                scheduler_init_result.all_child_pids.append(p.pid)

            # Init tokenizer manager first, as the bootstrap server is initialized here
            if get_serving().tokenizer_worker_num == 1:
                tokenizer_manager, template_manager = init_tokenizer_manager_func(
                    server_args, port_args
                )
            else:
                # Launch multi-tokenizer router
                tokenizer_manager = MultiTokenizerRouter(server_args, port_args)
                template_manager = None

            startup_complete = False
            try:
                # Wait for the model to finish loading
                scheduler_init_result.wait_for_ready()

                cls._set_startup_time(
                    tokenizer_manager.set_startup_time,
                    scheduler_init_result,
                    startup_tic,
                )

                # Get back some info from scheduler to tokenizer_manager
                scheduler_info = scheduler_init_result.scheduler_infos[0]
                tokenizer_manager.max_req_len = scheduler_info["max_req_len"]
                tokenizer_manager.max_req_input_len = scheduler_info[
                    "max_req_input_len"
                ]

                # Set up subprocess liveness watchdog to detect crashes
                # Note: RayEngine returns scheduler_procs=None as it uses Ray actors instead of mp.Process
                processes = list(scheduler_procs or [])
                names = [f"scheduler_{i}" for i in range(len(processes))]
                processes.extend(detoken_procs)
                names.extend(detoken_names)
                subprocess_watchdog = SubprocessWatchdog(
                    processes=processes, process_names=names
                )
                subprocess_watchdog.start()
                startup_complete = True
            finally:
                if not startup_complete and isinstance(
                    tokenizer_manager, TokenizerManager
                ):
                    tokenizer_manager.cuda_vmm_feature_transport.shutdown()
                    if tokenizer_manager.shm_feature_writer is not None:
                        tokenizer_manager.shm_feature_writer.shutdown()

            scheduler_init_result.reserved_metrics_socket = reserved_metrics_socket
            reserved_metrics_socket = None
            return (
                tokenizer_manager,
                template_manager,
                port_args,
                scheduler_init_result,
                subprocess_watchdog,
                weight_cache_daemon_procs,
            )
        except BaseException:
            cls._stop_subprocesses(
                scheduler_init_result, subprocess_watchdog, weight_cache_daemon_procs
            )
            if reserved_metrics_socket is not None:
                reserved_metrics_socket.close()
            raise

    @staticmethod
    def _init_tokenizer_worker(
        server_args: ServerArgs, port_args: PortArgs, scheduler_info: Dict[str, Any]
    ) -> Tuple[TokenizerManager, TemplateManager]:
        # TokenizerManager.__init__ registers with the router over a zmq.asyncio
        # socket, which needs the loop the Engine will later run to be current.
        Engine._ensure_event_loop()
        port_args = copy.copy(port_args)
        port_args.tokenizer_ipc_name = (
            f"ipc://{tempfile.NamedTemporaryFile(delete=False).name}"
        )
        tokenizer_manager, template_manager = init_tokenizer_manager(
            server_args,
            port_args,
            TokenizerManagerClass=get_tokenizer_worker_class(server_args),
        )
        tokenizer_manager.max_req_len = scheduler_info["max_req_len"]
        tokenizer_manager.max_req_input_len = scheduler_info["max_req_input_len"]
        tokenizer_manager.set_startup_time(scheduler_info["startup_time"])
        return tokenizer_manager, template_manager

    @staticmethod
    def _ensure_event_loop() -> asyncio.AbstractEventLoop:
        try:
            return asyncio.get_running_loop()
        except RuntimeError:
            pass
        try:
            return asyncio.get_event_loop_policy().get_event_loop()
        except RuntimeError:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            return loop

    @classmethod
    def attach_tokenizer_worker(cls, parent_pid: Optional[int] = None) -> Engine:
        """Join an Engine launched with ``tokenizer_worker_num > 1`` from another
        process on the same host.

        The returned Engine has no subprocesses of its own: it holds a
        tokenizer worker registered with the parent's ``MultiTokenizerRouter``, so
        ``generate``/``async_generate`` run on this process while prefill and decode
        stay on the parent's schedulers. Use it to spread the per-request Python
        work of one engine over several processes (what ``sglang serve`` does with
        uvicorn workers). ``parent_pid`` defaults to the multiprocessing parent, so
        children spawned by the parent can omit it. Weight updates and other RPCs
        must go through the parent Engine.
        """
        parent_pid = get_main_process_id() if parent_pid is None else parent_pid
        port_args, server_args, scheduler_info = read_from_shared_memory(
            f"multi_tokenizer_args_{parent_pid}"
        )
        publish(server_args, role="tokenizer")
        self = cls.__new__(cls)
        self._attached = True
        self.server_args = server_args
        self.port_args = port_args
        self._scheduler_init_result = types.SimpleNamespace(
            scheduler_infos=[scheduler_info], all_child_pids=[]
        )
        self._weight_cache_daemon_procs = []
        self.tokenizer_manager, self.template_manager = self._init_tokenizer_worker(
            server_args, port_args, scheduler_info
        )
        self.loop = self._ensure_event_loop()
        return self

    def shutdown(self):
        """Shutdown the engine; block until the scheduler subprocess releases
        its GPU context so the caller can immediately reallocate on the same
        device."""
        if self._attached:
            if isinstance(self.tokenizer_manager, TokenizerManager):
                mm_processor = getattr(self.tokenizer_manager, "mm_processor", None)
                if mm_processor is not None:
                    mm_processor.shutdown()
                self.tokenizer_manager.cuda_vmm_feature_transport.shutdown()
                if self.tokenizer_manager.shm_feature_writer is not None:
                    self.tokenizer_manager.shm_feature_writer.shutdown()
            return
        shm = getattr(self, "_multi_tokenizer_shm", None)
        if shm is not None:
            try:
                shm.unlink()
            except FileNotFoundError:
                pass
            self._multi_tokenizer_shm = None
            unlink_pushed_counts(self.port_args.instance_id)
        record_error = None
        if get_spec().speculative_token_map_record and isinstance(
            self.tokenizer_manager, TokenizerManager
        ):
            try:
                self.tokenizer_manager.finish_token_map_record()
            except Exception as e:  # Raised after teardown, so no GPU stays held.
                record_error = e
        try:
            if (
                self.tokenizer_manager is not None
                and self.tokenizer_manager._subprocess_watchdog is not None
            ):
                self.tokenizer_manager._subprocess_watchdog.stop()

            # Gracefully stop weight cache daemons *before* the blanket
            # kill_process_tree below, so their SIGTERM handlers can unlink the
            # .sock/.ready files instead of being SIGKILLed and leaving stale state.
            daemon_procs = getattr(self, "_weight_cache_daemon_procs", None)
            if daemon_procs:
                self._terminate_weight_cache_daemons(daemon_procs)
                self._weight_cache_daemon_procs = []

            kill_process_tree(os.getpid(), include_parent=False, wait_timeout=60)
        finally:
            if isinstance(self.tokenizer_manager, TokenizerManager):
                mm_processor = getattr(self.tokenizer_manager, "mm_processor", None)
                if mm_processor is not None:
                    mm_processor.shutdown()
                self.tokenizer_manager.cuda_vmm_feature_transport.shutdown()
                if self.tokenizer_manager.shm_feature_writer is not None:
                    self.tokenizer_manager.shm_feature_writer.shutdown()
        if record_error is not None:
            raise record_error

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.shutdown()
        return False

    def flush_cache(self):
        return self.loop.run_until_complete(self.tokenizer_manager.flush_cache())

    def open_session(
        self,
        capacity_of_str_len: int,
        session_id: Optional[str] = None,
        streaming: bool = False,
        timeout: Optional[float] = None,
        attention_eviction: bool = False,
    ) -> str:
        """Open a session for multi-turn conversation with shared context.

        Args:
            capacity_of_str_len: Maximum string length capacity for the session.
            session_id: Optional session ID. If not provided, a UUID will be generated.
            streaming: Use low-overhead path for realtime streaming (append-only mode).
            timeout: If set, the session is automatically closed after being inactive
                for this many seconds. Inactivity is measured from session open or the
                most recent request submission.
            attention_eviction: Enable selective full-attention KV eviction while
                retaining linear-attention recurrent state (requires streaming=True).

        Returns:
            The session ID (either the provided one or a newly generated UUID).
        """
        obj = OpenSessionReqInput(
            capacity_of_str_len=capacity_of_str_len,
            session_id=session_id,
            streaming=streaming,
            timeout=timeout,
            attention_eviction=attention_eviction,
        )
        return self.loop.run_until_complete(
            self.tokenizer_manager.open_session(obj, None)
        )

    def close_session(self, session_id: str) -> None:
        """Close a session and release its resources.

        Args:
            session_id: The session ID to close.
        """
        obj = CloseSessionReqInput(session_id=session_id)
        self.loop.run_until_complete(self.tokenizer_manager.close_session(obj, None))

    def start_profile(self, **kwargs):
        req = ProfileReq(req_type=ProfileReqType.START_PROFILE, **kwargs)
        self.loop.run_until_complete(self.tokenizer_manager.start_profile(req))

    def stop_profile(self):
        self.loop.run_until_complete(self.tokenizer_manager.stop_profile())

    def start_expert_distribution_record(self):
        self.loop.run_until_complete(
            self.tokenizer_manager.start_expert_distribution_record()
        )

    def stop_expert_distribution_record(self):
        self.loop.run_until_complete(
            self.tokenizer_manager.stop_expert_distribution_record()
        )

    def dump_expert_distribution_record(self):
        self.loop.run_until_complete(
            self.tokenizer_manager.dump_expert_distribution_record()
        )

    def get_server_info(self):
        internal_states = self.loop.run_until_complete(
            self.tokenizer_manager.get_internal_state()
        )
        return msgspec_to_builtins(
            redact_watermark_secrets(
                {
                    **redact_server_args_secrets(
                        self.tokenizer_manager.server_args.resolved_dict()
                    ),
                    "launch_command": self.tokenizer_manager.server_args.launch_command,
                    **self._scheduler_init_result.scheduler_infos[0],
                    "startup_time": self.tokenizer_manager.startup_time,
                    "internal_states": internal_states,
                    "version": __version__,
                }
            )
        )

    def get_model_info(self):
        """What this engine is serving right now.

        `get_server_info` answers with the record: the launch configuration,
        parsers included -- `auto` resolves into the record before the config
        is published. This surface adds what the control plane changed after
        publication: the model a weight update swapped in, its load format, an
        operator-set weight version. The HTTP and gRPC model-info endpoints
        answer with the same fields.
        """
        tm = self.tokenizer_manager
        return {
            "model_path": tm.model_path,
            "served_model_name": tm.served_model_name,
            "is_generation": tm.is_generation,
            "weight_version": tm.config_value("weight_version"),
            "load_format": tm.config_value("load_format"),
            "reasoning_parser": tm.config_value("reasoning_parser"),
            "tool_call_parser": tm.config_value("tool_call_parser"),
            "disaggregation_mode": tm.config_value("disaggregation_mode"),
        }

    def init_weights_update_group(
        self,
        master_address: str,
        master_port: int,
        rank_offset: int,
        world_size: int,
        group_name: str,
        backend: str = "nccl",
    ):
        """Initialize parameter update group."""
        obj = InitWeightsUpdateGroupReqInput(
            master_address=master_address,
            master_port=master_port,
            rank_offset=rank_offset,
            world_size=world_size,
            group_name=group_name,
            backend=backend,
        )
        return self.loop.run_until_complete(
            self.tokenizer_manager.init_weights_update_group(obj, None)
        )

    def destroy_weights_update_group(
        self,
        group_name: str,
    ):
        """Destroy parameter update group."""
        obj = DestroyWeightsUpdateGroupReqInput(
            group_name=group_name,
        )
        return self.loop.run_until_complete(
            self.tokenizer_manager.destroy_weights_update_group(obj, None)
        )

    def begin_weight_update(self, selector: str = "all"):
        """Open a weight-update session; close it with end_weight_update()."""
        obj = BeginWeightUpdateReqInput(selector=selector)
        return self.loop.run_until_complete(
            self.tokenizer_manager.begin_weight_update(obj, None)
        )

    def end_weight_update(self):
        """Close the session and finalize quantized weights into kernel layout."""
        obj = EndWeightUpdateReqInput()
        return self.loop.run_until_complete(
            self.tokenizer_manager.end_weight_update(obj, None)
        )

    def update_weights_from_distributed(
        self,
        names: list[str],
        dtypes: list[Union[str, torch.dtype]],
        shapes: list[list[int]],
        group_name: str = "weight_update_group",
        flush_cache: bool = True,
        load_format: Optional[str] = None,
    ):
        """Update weights from distributed source."""
        obj = UpdateWeightsFromDistributedReqInput(
            names=names,
            # msgpack IPC carries dtype names only.
            dtypes=[str(dtype).removeprefix("torch.") for dtype in dtypes],
            shapes=shapes,
            group_name=group_name,
            flush_cache=flush_cache,
            load_format=load_format,
        )
        return self.loop.run_until_complete(
            self.tokenizer_manager.update_weights_from_distributed(obj, None)
        )

    def update_weights_from_tensor(
        self,
        named_tensors: Union[
            List[Tuple[str, torch.Tensor]],
            List[SerializedTensorPayload],
        ],
        load_format: Optional[str] = None,
        flush_cache: bool = True,
    ):
        """Update weights from distributed source. If there are going to be more updates, set `flush_cache` to be false
        to avoid duplicated cache cleaning operation."""
        serialized_named_tensors = self.serialize_tensors_per_rank(
            named_tensors, load_format
        )
        obj = UpdateWeightsFromTensorReqInput(
            serialized_named_tensors=serialized_named_tensors,
            load_format=load_format,
            flush_cache=flush_cache,
        )
        return self.loop.run_until_complete(
            self.tokenizer_manager.update_weights_from_tensor(obj, None)
        )

    def update_weights_from_disk(
        self,
        model_path: str,
        load_format: Optional[str] = None,
    ):
        """Update the weights from disk inplace without re-launching the engine.

        This method allows updating the model weights from disk without restarting
        the engine. It can be used to load a different model or update weights with
        new training.
        """
        obj = UpdateWeightFromDiskReqInput(
            model_path=model_path,
            load_format=load_format,
        )

        return self.loop.run_until_complete(
            self.tokenizer_manager.update_weights_from_disk(obj, None)
        )

    def update_weights_from_ipc(
        self,
        zmq_handles: Dict[str, str],
        flush_cache: bool = True,
    ):
        """Update weights from IPC for checkpoint-engine integration."""
        obj = UpdateWeightsFromIPCReqInput(
            zmq_handles=zmq_handles,
            flush_cache=flush_cache,
        )
        return self.loop.run_until_complete(
            self.tokenizer_manager.update_weights_from_ipc(obj, None)
        )

    def get_weights_by_name(self, name: str, truncate_size: int = 100):
        """Get weights by parameter name."""
        obj = GetWeightsByNameReqInput(name=name, truncate_size=truncate_size)
        return self.loop.run_until_complete(
            self.tokenizer_manager.get_weights_by_name(obj, None)
        )

    def serialize_tensors_per_rank(
        self,
        tensors,
        load_format: Optional[str],
    ) -> List[bytes]:
        """One serialized payload per engine rank (tp_size * pp_size, in world
        rank order): each rank deserializes only its own copy, so producer-side
        CUDA-IPC refcounts drop cleanly after every load. flattened_bucket
        callers pass pre-serialized per-rank payloads."""
        if load_format == "flattened_bucket":
            return normalize_serialized_named_tensor_payloads(
                cast(List[SerializedTensorPayload], tensors)
            )
        else:
            parallel = get_parallel()
            return [
                MultiprocessingSerializer.serialize(tensors)
                for _ in range(parallel.tp_size * parallel.pp_size)
            ]

    def load_lora_adapter_from_tensors(
        self,
        lora_name: str,
        tensors: Union[Dict[str, torch.Tensor], List[SerializedTensorPayload]],
        config_dict: Dict,
        load_format: Optional[str] = None,
        pinned: bool = False,
    ):
        serialized_named_tensors = self.serialize_tensors_per_rank(tensors, load_format)
        lora_req = LoadLoRAAdapterFromTensorsReqInput(
            lora_name=lora_name,
            config_dict=config_dict,
            serialized_named_tensors=serialized_named_tensors,
            pinned=pinned,
            load_format=load_format,
        )
        return self.loop.run_until_complete(
            self.tokenizer_manager.load_lora_adapter_from_tensors(lora_req, None)
        )

    def load_lora_adapter(self, lora_name: str, lora_path: str, pinned: bool = False):
        """Load a new LoRA adapter without re-launching the engine."""

        obj = LoadLoRAAdapterReqInput(
            lora_name=lora_name,
            lora_path=lora_path,
            pinned=pinned,
        )

        return self.loop.run_until_complete(
            self.tokenizer_manager.load_lora_adapter(obj, None)
        )

    def unload_lora_adapter(self, lora_name: str):
        """Unload a LoRA adapter without re-launching the engine."""

        obj = UnloadLoRAAdapterReqInput(lora_name=lora_name)

        return self.loop.run_until_complete(
            self.tokenizer_manager.unload_lora_adapter(obj, None)
        )

    async def async_load_lora_adapter(
        self, lora_name: str, lora_path: str, pinned: bool = False
    ):
        """
        Asynchronous version of load_lora_adapter.

        See load_lora_adapter() for detailed documentation.
        """

        obj = LoadLoRAAdapterReqInput(
            lora_name=lora_name,
            lora_path=lora_path,
            pinned=pinned,
        )

        return await self.tokenizer_manager.load_lora_adapter(obj, None)

    async def async_unload_lora_adapter(self, lora_name: str):
        """
        Asynchronous version of unload_lora_adapter.

        See unload_lora_adapter() for detailed documentation.
        """

        obj = UnloadLoRAAdapterReqInput(lora_name=lora_name)

        return await self.tokenizer_manager.unload_lora_adapter(obj, None)

    def release_memory_occupation(self, tags: Optional[List[str]] = None):
        obj = ReleaseMemoryOccupationReqInput(tags=tags)
        return self.loop.run_until_complete(
            self.tokenizer_manager.release_memory_occupation(obj, None)
        )

    def resume_memory_occupation(self, tags: Optional[List[str]] = None):
        obj = ResumeMemoryOccupationReqInput(tags=tags)
        return self.loop.run_until_complete(
            self.tokenizer_manager.resume_memory_occupation(obj, None)
        )

    def checkpoint_prepare(
        self, mode: Literal["abort", "retract"] = "abort"
    ) -> CheckpointReqOutput:
        """Start preparing for an external process checkpoint: pause generation
        with `mode` as pause_generation does, then release the KV cache. Poll
        checkpoint_state() until its state is PREPARED. If the engine cannot
        prepare now, success is False and nothing changed."""
        return self.loop.run_until_complete(
            self.tokenizer_manager.checkpoint_prepare(mode)
        )

    def checkpoint_restore(self) -> CheckpointReqOutput:
        """Bring back what preparing released and continue generation, in a
        process started from the capture or in place."""
        return self.loop.run_until_complete(self.tokenizer_manager.checkpoint_restore())

    def checkpoint_state(self) -> CheckpointReqOutput:
        """The lifecycle state of every DP rank, with the error if FAILED."""
        return self.loop.run_until_complete(self.tokenizer_manager.checkpoint_state())

    def freeze_gc(self):
        """
        To maintain a high performance server with low latency, we want to reduce the
        stalls caused by the garbage collector scanning through a large number of objects.

        It is usually helpful to start the server and warm it up with real requests to
        initialize many of the long-lived objects that do not need to be garbage collected.

        After sufficient warmup, we can call this function to freeze the garbage collector
        so that all objects created before this point are considered out of scope for garbage
        collection.
        """

        self.loop.run_until_complete(self.tokenizer_manager.freeze_gc())

    """
    Execute an RPC call on all scheduler processes.
    """

    def collective_rpc(self, method: str, **kwargs):
        obj = RpcReqInput(method=method, parameters=kwargs)
        result = self.loop.run_until_complete(
            self.tokenizer_manager.collective_rpc(obj)
        )
        if not result.success:
            raise RuntimeError(f"collective_rpc {method!r} failed: {result.message}")

    def save_remote_model(self, **kwargs):
        self.collective_rpc("save_remote_model", **kwargs)

    def save_sharded_model(self, **kwargs):
        self.collective_rpc("save_sharded_model", **kwargs)

    # score() and async_score() are provided by EngineScoreMixin


def _set_envs_and_config(server_args: ServerArgs):
    cfg = resolving_view(server_args)
    # Set global environments
    # MNNVL fabric (GB200/GB300) multi-node: cross-node NVLink needs NCCL's
    # cuMem-based buffers and MNNVL transport. Default them on (user-set
    # values win; the symm-mem override below only fires when unset).
    if cfg.nnodes > 1 and is_mnnvl_fabric_device():
        os.environ.setdefault("NCCL_CUMEM_ENABLE", "1")
        os.environ.setdefault("NCCL_MNNVL_ENABLE", "1")
    if "NCCL_CUMEM_ENABLE" not in os.environ or cfg.enable_symm_mem:
        os.environ["NCCL_CUMEM_ENABLE"] = str(int(cfg.enable_symm_mem))
    if (
        "NCCL_NVLS_ENABLE" not in os.environ
        or cfg.enable_nccl_nvls
        or cfg.enable_symm_mem
    ):
        os.environ["NCCL_NVLS_ENABLE"] = str(
            int(cfg.enable_nccl_nvls or cfg.enable_symm_mem)
        )
    if "NCCL_GRAPH_MIXING_SUPPORT" not in os.environ or cfg.enable_symm_mem:
        # Note(wh): NCCL_GRAPH_MIXING_SUPPORT=0 can help improve performance for symmetric kernels.
        # details in https://github.com/NVIDIA/nccl-tests/issues/333#issuecomment-3103636985
        if cfg.dcp_size > 1:
            os.environ["NCCL_GRAPH_MIXING_SUPPORT"] = "0"
    os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "8")
    configure_torch_cuda_env(
        borrow_graph_pool=envs.SGLANG_ENABLE_GRAPH_POOL_BORROW.get()
    )
    if cfg.device == "xpu":
        # Workaround: the torch XPU static Triton launcher segfaults loading inductor kernels
        # (compiled repetition penalty); likely pytorch/pytorch#199511, drop once the XPU torch
        # pin includes that fix. Must be set before workers spawn.
        os.environ.setdefault("TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER", "0")

    if os.environ.get("TRTLLM_ENABLE_PDL", "1") != "0":
        # flashinfer uses this environment variable for various kernels from MoE to quant kernels
        os.environ["TRTLLM_ENABLE_PDL"] = "1"

    # CuTe DSL needs console logging for the warning level to take effect.
    os.environ.setdefault("CUTE_DSL_LOG_LEVEL", "30")
    os.environ.setdefault("CUTE_DSL_LOG_TO_CONSOLE", "1")

    # FlashInfer's kernel-compile workers are fresh interpreters that take their log level
    # from the environment; at INFO they print two lines per kernel.
    os.environ.setdefault("FLASHINFER_LOGGING_LEVEL", "warning")

    # Can also be passed as argument
    os.environ["SGLANG_RUN_ID"] = (
        f"sglang-run-{time.time()}-{random.randint(0, 100000000)}"
    )

    # Set prometheus env vars
    if cfg.enable_metrics:
        set_prometheus_multiproc_dir()

    # Set ulimit
    set_ulimit()

    # Check flashinfer version
    if not get_bool_env_var("SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK"):
        if (
            "flashinfer" in attention_backends_of(resolved_view(cfg))
            or cfg.dsa_topk_backend == "flashinfer"
            or cfg.speculative_dsa_topk_backend == "flashinfer"
        ):
            assert_pkg_version(
                "flashinfer_python",
                "0.7.8",
                "Please uninstall the old version and "
                "reinstall the latest version by following the instructions "
                "at https://docs.flashinfer.ai/installation.html.",
            )
        if _is_cuda:
            assert_pkg_version(
                "sglang-kernel",
                "0.4.12",
                "Please reinstall the latest version with `pip install sglang-kernel --force-reinstall`",
            )
            warn_if_torch_cuda_untested()

    # Signal handlers can only be registered from the main thread.
    if threading.current_thread() is threading.main_thread():
        if cfg.custom_sigquit_handler is None:
            # Register the signal handler.
            # The child processes will send SIGQUIT to this process when any error happens
            # This process then clean up the whole process tree
            # Note: This sigquit handler is used in the launch phase, and may be replaced by
            # the running_phase_sigquit_handler in the tokenizer manager after the grpc server is launched.
            def launch_phase_sigquit_handler(signum, frame):
                logger.error(
                    "Received sigquit from a child process. It usually means the child failed."
                )
                kill_process_tree(os.getpid())

            signal.signal(signal.SIGQUIT, launch_phase_sigquit_handler)
        else:
            # Allow users to register a custom SIGQUIT handler for things like crash dump
            logger.error(f"Using custom SIGQUIT handler: {cfg.custom_sigquit_handler}")
            signal.signal(signal.SIGQUIT, cfg.custom_sigquit_handler)
    else:
        logger.warning(
            "Signal handler is not added because the engine is not in the "
            "main thread. This disables the SIGQUIT handler for cleaning up "
            "the process tree when a child process fails."
        )

    # Set mp start method
    mp.set_start_method("spawn", force=True)

    # Set gc threshold
    if gc_threshold := cfg.gc_threshold:
        gc.set_threshold(*gc_threshold)


def _scheduler_died_error(rank: int, proc) -> RuntimeError:
    """Build a descriptive error for a scheduler process that died during init."""
    proc.join(timeout=10)
    return RuntimeError(
        f"Rank {rank} scheduler died during initialization "
        f"(exit code: {proc.exitcode}). "
        f"If exit code is -9 (SIGKILL), a common cause is the OS OOM killer. "
        f"Run `dmesg -T | grep -i oom` to check."
    )


def _send_scheduler_args(scheduler_inits: List, scheduler_procs: List) -> None:
    try:
        for reader, scheduler_args in scheduler_inits:
            # A rank that died before reading is reported by the ready wait.
            with contextlib.suppress(BrokenPipeError):
                reader.send((scheduler_args, ()))
    except BaseException:
        # Ranks still in recv() wait for as long as anything holds their reader,
        # such as a caller that keeps the traceback.
        for reader, _ in scheduler_inits:
            reader.close()
        for proc in scheduler_procs:
            proc.kill()
        for proc in scheduler_procs:
            proc.join()
        raise


def _wait_for_scheduler_ready(
    scheduler_pipe_readers: List,
    scheduler_procs: List,
) -> List[Dict]:
    """Wait for the model to finish loading and return scheduler infos.

    Uses poll() with timeout instead of blocking recv(), so that child process
    death (e.g. OOM SIGKILL) is detected promptly instead of hanging forever.
    """
    scheduler_infos = []
    for i in range(len(scheduler_pipe_readers)):
        while True:
            if scheduler_pipe_readers[i].poll(timeout=5.0):
                try:
                    data = scheduler_pipe_readers[i].recv()
                except EOFError:
                    raise _scheduler_died_error(i, scheduler_procs[i])
                if data["status"] != "ready":
                    raise RuntimeError(
                        "Initialization failed. Please see the error messages above."
                    )
                scheduler_infos.append(data)
                break

            # Poll timed out — check all processes for early death
            for j in range(len(scheduler_procs)):
                if not scheduler_procs[j].is_alive():
                    raise _scheduler_died_error(j, scheduler_procs[j])

    return scheduler_infos


def _calculate_rank_ranges(node_rank: int) -> Tuple[range, range, int, int]:
    """Calculate pp_rank_range and tp_rank_range for a given node.

    `node_rank` stays an argument because the Ray launchers size every node
    from the driver, not just their own.

    Args:
        node_rank: The rank of the node to compute ranges for.

    Returns:
        A tuple of (pp_rank_range, tp_rank_range, pp_size_per_node, tp_size_per_node):
        - pp_rank_range: range of pipeline-parallel ranks assigned to this node.
        - tp_rank_range: range of tensor-parallel ranks assigned to this node.
        - pp_size_per_node: number of PP ranks per node.
        - tp_size_per_node: number of TP ranks per node.
    """
    parallel = get_parallel()
    return local_worker_rank_ranges(
        nnodes=parallel.nnodes,
        node_rank=node_rank,
        pp_size=parallel.pp_size,
        tp_size=parallel.tp_size,
    )


def _check_rust_server_warmups() -> None:
    """In Rust mode, refuse a ``--warmups`` it cannot run before any scheduler
    loads weights. The listener-hosting schedulers run the warmups, but this
    process has the registry Python mode reads: an entry point may register a
    warmup only in this launcher process, which a spawned scheduler would not
    know and would skip as unknown."""
    if envs.SGLANG_RUST_SERVER.get():
        from sglang.srt.rust_server.warmups import (
            check_rust_server_warmups,
            rust_server_warmup_names,
        )

        check_rust_server_warmups(rust_server_warmup_names(get_serving().warmups))


def _rank_hosts_rust_listener(pp_rank: int, tp_rank: int) -> bool:
    """Whether the scheduler at (pp_rank, tp_rank) embeds a Rust listener,
    assuming Rust mode: each attention DP group hosts one on its first rank
    (CP=TP=0) of the first pipeline stage (`Scheduler._hosts_rust_server`)."""
    parallel = get_parallel()
    return (
        pp_rank == 0 and tp_rank % (parallel.attn_tp_size * parallel.attn_cp_size) == 0
    )


_SCHEDULER_WAIT_POLL_SECS = 1.0
_SCHEDULER_REAP_BACKOFF_SECS = 0.05


class _SigtermFlag:
    """Lock-free flag safe to set from a reentrant SIGTERM handler."""

    def __init__(self) -> None:
        self.received = False

    def set(self) -> None:
        self.received = True


def _install_follower_sigterm_handler(
    on_sigterm: Callable[[int, Any], None],
) -> _SigtermFlag:
    """Install the follower SIGTERM handler and return its lock-free flag."""
    flag = _SigtermFlag()

    def _handler(signum, frame) -> None:
        flag.set()
        on_sigterm(signum, frame)

    signal.signal(signal.SIGTERM, _handler)
    return flag


def _make_block_until_scheduler_exits(
    scheduler_procs: List[Any],
    *,
    prelaunch_dp_schedulers: bool,
) -> Callable[..., None]:
    """Build the follower scheduler-exit waiter bound to ``scheduler_procs``."""

    def block_until_scheduler_exits(
        sigterm_received: Optional[_SigtermFlag] = None,
    ) -> None:
        watchdog = None
        if prelaunch_dp_schedulers and get_parallel().node_rank > 0:
            ignore_exits = (
                (
                    lambda code: (
                        sigterm_received.received and is_expected_drain_exit(code)
                    )
                )
                if sigterm_received is not None
                else None
            )
            watchdog = SubprocessWatchdog(scheduler_procs, ignore_exits=ignore_exits)
        _wait_for_scheduler_procs(
            scheduler_procs,
            sigterm_received=sigterm_received,
            watchdog=watchdog,
        )

    return block_until_scheduler_exits


def _wait_for_scheduler_procs(
    scheduler_procs: List[Any],
    *,
    sigterm_received: Optional[_SigtermFlag] = None,
    watchdog: Optional[Any] = None,
) -> None:
    """Wait concurrently on worker scheduler processes using only non-blocking
    ``is_alive()`` / ``exitcode`` polling (never ``join(timeout)``, which can
    block in ``waitpid(pid, 0)`` once a sentinel closes before the child is
    reapable). Latches the first non-zero exit observed before SIGTERM, as well
    as fatal-signal exits (other than ``-SIGTERM``) during a SIGTERM drain, and
    raises immediately so caller cleanup reaps any wedged siblings."""
    if watchdog is not None:
        watchdog.start()
    logged: set[int] = set()
    latched_failures: List[tuple[Optional[int], Optional[int]]] = []
    # Sentinels that reported ready while their child was still unreapable;
    # excluded from blocking wait() so we back off without busy-spinning while
    # still waking immediately on any other child's exit.
    unreaped_ready: set[int] = set()
    try:
        while True:
            alive = []
            for idx, proc in enumerate(scheduler_procs):
                if idx in logged:
                    continue
                if proc.is_alive():
                    alive.append((idx, proc))
                    continue
                # Non-blocking observation: sample SIGTERM fresh at each exit
                # observation BEFORE logging so (a) a crash observed before
                # SIGTERM stays latched even if SIGTERM arrives during logging,
                # and (b) a SIGTERM arriving while logging an earlier clean exit
                # is visible before observing a later child's exit in this scan.
                sigterm_now = sigterm_received is not None and sigterm_received.received
                code = proc.exitcode
                logged.add(idx)
                unreaped_ready.discard(idx)
                if code != 0 and not (sigterm_now and is_expected_drain_exit(code)):
                    latched_failures.append((proc.pid, code))
                log = logger.info if code == 0 else logger.error
                log(
                    f"Scheduler or DataParallelController {proc.pid} "
                    f"terminated with {code}"
                )
            if latched_failures:
                break
            if not alive:
                break
            wait_sentinels = [
                proc.sentinel for idx, proc in alive if idx not in unreaped_ready
            ]
            if unreaped_ready:
                if wait_sentinels:
                    ready = multiprocessing.connection.wait(
                        wait_sentinels, timeout=_SCHEDULER_REAP_BACKOFF_SECS
                    )
                else:
                    time.sleep(_SCHEDULER_REAP_BACKOFF_SECS)
                    ready = []
            else:
                ready = multiprocessing.connection.wait(
                    wait_sentinels, timeout=_SCHEDULER_WAIT_POLL_SECS
                )
            if ready:
                ready_set = set(ready)
                for idx, proc in alive:
                    if proc.sentinel in ready_set:
                        unreaped_ready.add(idx)
    finally:
        if watchdog is not None:
            watchdog.stop()
    if latched_failures:
        details = ", ".join(
            f"pid={pid} exitcode={code}" for pid, code in latched_failures
        )
        raise RuntimeError(f"Scheduler process exited non-zero: {details}")


def _block_until_follower_schedulers_exit(
    scheduler_init_result: SchedulerInitResult,
    scheduler_procs: List[mp.Process],
    instance_id: str,
    node_hosts_listener: bool,
    sigterm_received: Optional[_SigtermFlag] = None,
) -> None:
    """Block a node >= 1 launcher until its schedulers exit, running the
    ``--sidecar`` module meanwhile (``rust_server_sidecar``).

    Non-zero nodes cannot stop on their own: rank 0 stops every TP rank via
    the ShutdownReq broadcast, and the orchestrator's kill timeout is the
    backstop. Rust listeners on this node (one per attention DP group whose
    first rank is here) still drain as node 0's do: SIGTERM is relayed to them
    (``RustServerSigtermDrain``), so their health answers 503 and their
    in-flight requests finish before they close; rank 0's drain waits for them
    (the MLP-sync gather carries every DP listener's drain state, and a drain
    on any listener begins on all of them), and their schedulers then exit on
    rank 0's ShutdownReq. Without a SIGTERM here, the first scheduler exiting
    0 bounds the others. Without a local listener, the caller has already
    routed SIGTERM to ``Engine._handle_follower_sigterm``.
    """
    on_main_thread = threading.current_thread() is threading.main_thread()
    if scheduler_init_result.rust_listener_procs and on_main_thread:
        from sglang.srt.rust_server.server import drain_notify_name
        from sglang.srt.rust_server.shutdown import RustServerSigtermDrain

        # The watchdog `block_until_scheduler_exits` runs for prelaunched DP
        # schedulers, which every listener-hosting node >= 1 has; the drain
        # stops it on SIGTERM, from when scheduler exits are expected.
        watchdog = SubprocessWatchdog(scheduler_procs)
        watchdog.start()
        drain = RustServerSigtermDrain(
            scheduler_init_result.scheduler_procs,
            scheduler_init_result.rust_listener_procs,
            watchdog,
            drain_notify_name(instance_id),
        )
        drain.install()
        try:
            # Entered after the drain's handler is installed, so SIGTERM stops
            # the sidecar first and then reaches the drain.
            with rust_server_sidecar(node_hosts_listener):
                drain.wait()
        finally:
            watchdog.stop()
        return

    with rust_server_sidecar(node_hosts_listener):
        scheduler_init_result.block_until_scheduler_exits(
            sigterm_received=sigterm_received
        )


def _rust_server_startup_time_sink() -> Callable[[Dict[str, Any]], None]:
    """Where the startup phases go when the Rust server replaces the
    TokenizerManager: this process records the startup-time metrics the
    TokenizerManager would."""
    if not get_observability().enable_metrics:
        return lambda startup_time: None
    # Read at call time: a plugin or model package may replace the module's
    # collector class with its own subclass after this module is imported.
    collector_cls = resolve_collector_class(
        STAT_LOGGER_ROLE_TOKENIZER, metrics_collector.TokenizerMetricsCollector
    )
    return collector_cls(labels=tokenizer_metric_labels()).emit_startup_time


def node_hosts_rust_server() -> bool:
    """Whether this node contains a Rust listener rank, assuming Rust mode."""
    from sglang.srt.rust_server.server import node_listener_ports

    return bool(node_listener_ports())
