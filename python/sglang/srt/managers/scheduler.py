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
# ======================================================================="""A scheduler that manages a tensor parallel GPU worker."""

import copy
import dataclasses
import faulthandler
import logging
import math
import os
import signal
import sys
import time
from array import array
from collections import deque
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from http import HTTPStatus
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Deque,
    Dict,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

from sglang.srt.runtime_context import (
    SpawnRanks,
    attention_backends,
    get_context,
    get_device,
    get_disagg,
    get_exec,
    get_lora,
    get_memory,
    get_mm,
    get_model,
    get_observability,
    get_parallel,
    get_schedule,
    get_serving,
    get_spec,
    install_model_execution_configs,
    is_scheduler_io_rank,
    publish,
    spawn_world_rank,
)

from sglang.srt.utils.log_utils import suppress_noisy_warnings  # isort: skip

suppress_noisy_warnings()

import psutil  # isort: skip
import setproctitle
import torch
import torch.distributed

if TYPE_CHECKING:
    from torch.cuda import Stream as CudaStream

    from sglang.srt.model_executor.model_runner import ModelRunner

try:
    from sglang.kernels.ops.mamba.triton_ops import (
        initialize_mamba_selective_state_update_backend,
    )
except ImportError:
    initialize_mamba_selective_state_update_backend = None
import traceback

import msgspec

from sglang.srt.beam_search.batch_tail import is_beam_only_batch
from sglang.srt.beam_search.coordinator import BeamCoordinator
from sglang.srt.configs.hybrid_arch import tracks_exact_state_depth
from sglang.srt.configs.model_config import (
    ModelConfig,
    ModelImpl,
    is_deepseek_v4,
    is_minimax_sparse,
    is_unlimited_ocr_v2,
)
from sglang.srt.configs.model_execution import (
    ModelRole,
    model_execution_config,
    model_role_scope,
    resolve_model_execution_configs,
    roles_with_models,
)
from sglang.srt.constrained.grammar_manager import GrammarManager
from sglang.srt.debug_utils.pr_fix_toggle import maybe_revert_pr_fix
from sglang.srt.disaggregation import role_switch
from sglang.srt.disaggregation.checksum import KvChecksumComputer
from sglang.srt.disaggregation.decode import (
    DecodePreallocQueue,
    DecodeTransferQueue,
    SchedulerDisaggregationDecodeMixin,
)
from sglang.srt.disaggregation.decode_kvcache_offload_manager import (
    DecodeKVCacheOffloadManager,
)
from sglang.srt.disaggregation.encoder.receiver import create_mm_receiver
from sglang.srt.disaggregation.kv_events import uses_dynamo_format
from sglang.srt.disaggregation.mode import (
    DisaggregationMode,
    current_disaggregation_mode,
)
from sglang.srt.disaggregation.prefill import (
    PrefillBootstrapQueue,
    SchedulerDisaggregationPrefillMixin,
)
from sglang.srt.disaggregation.utils import (
    MetadataBuffers,
    ReqToMetadataIdxAllocator,
    TransferBackend,
    decode_offloads_kvcache,
    get_dsa_seed_metadata_dim,
    lacks_decode_peer,
    prepare_abort,
)
from sglang.srt.distributed import bootstrap
from sglang.srt.distributed.communication_op import control_request_all_gather_object
from sglang.srt.distributed.parallel_state import (
    abort_distributed_environment,
    close_custom_all_reduce,
)
from sglang.srt.dllm.blocks import OutputBlocks
from sglang.srt.dllm.mixin.scheduler import SchedulerDllmMixin
from sglang.srt.dllm.overlap import (
    admit_continuing_batch,
    needs_batch_result,
    resolve_dllm_inputs,
)
from sglang.srt.environ import envs, freeze_env_reads
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.hardware_backend.mlx.runtime import use_mlx
from sglang.srt.hf_transformers import (
    get_processor,
    get_tokenizer,
    get_tokenizer_from_processor,
)
from sglang.srt.kernel_plugins.nvidia.binding import install_megakernel_hooks
from sglang.srt.layers.cp.base import get_cp_strategy, is_cp_sharded_padded
from sglang.srt.layers.cp.utils import from_cp_sharded
from sglang.srt.layers.dp_attention import get_dp_tp_group, require_mlp_sync
from sglang.srt.layers.layernorm_sp import is_muse_spark_architecture
from sglang.srt.layers.moe import initialize_moe_config
from sglang.srt.layers.quantization.fp4_utils import initialize_fp4_gemm_config
from sglang.srt.layers.quantization.fp8_utils import initialize_fp8_gemm_config
from sglang.srt.layers.quantization.unquant import initialize_bf16_gemm_config
from sglang.srt.lora.lora_drainer import LoRADrainer
from sglang.srt.lora.lora_overlap_loader import LoRAOverlapLoader
from sglang.srt.managers.decode_rows import DecodeRows
from sglang.srt.managers.deferred_output import ResponseCompletion
from sglang.srt.managers.disagg_service import maybe_create_ascend_config_store
from sglang.srt.managers.hisparse_coordinator import HiSparseCoordinator
from sglang.srt.managers.io_struct import (
    AbortReq,
    ActiveRanksOutput,
    AddExternalCorpusReqInput,
    AddExternalCorpusReqOutput,
    AttachHiCacheStorageReqInput,
    AttachHiCacheStorageReqOutput,
    BatchTokenizedEmbeddingReqInput,
    BatchTokenizedGenerateReqInput,
    BeginWeightUpdateReqInput,
    CheckpointReqInput,
    CheckWeightsReqInput,
    ClearHiCacheReqInput,
    ClearHiCacheReqOutput,
    CloseSessionReqInput,
    ConfigureLoggingReq,
    ContinueGenerationReqInput,
    ControlAckOutput,
    DestroyWeightsUpdateGroupReqInput,
    DetachHiCacheStorageReqInput,
    DetachHiCacheStorageReqOutput,
    DumperControlReqInput,
    DumperControlReqOutput,
    EndWeightUpdateReqInput,
    ExpertDistributionReq,
    ExpertDistributionReqOutput,
    ExpertDistributionReqType,
    FinishReasonDict,
    FlushCacheReqInput,
    FreezeGCReq,
    GetHiCacheL3LayoutReq,
    GetHiCacheL3LayoutReqOutput,
    GetInternalStateReq,
    GetWeightsByNameReqInput,
    HealthCheckOutput,
    InitWeightsSendGroupForRemoteInstanceReqInput,
    InitWeightsSendGroupForRemoteInstanceReqOutput,
    InitWeightsUpdateGroupReqInput,
    ListExternalCorporaReqInput,
    ListExternalCorporaReqOutput,
    LoadLoRAAdapterFromTensorsReqInput,
    LoadLoRAAdapterFromTensorsReqOutput,
    LoadLoRAAdapterReqInput,
    LoadLoRAAdapterReqOutput,
    LoRAUpdateOutput,
    MMInputsProcessError,
    OpenSessionReqInput,
    OpenSessionReqOutput,
    PauseGenerationReqInput,
    PdRoleSwitchReqInput,
    PluginWeightUpdateReqInput,
    ProfileReq,
    ReleaseMemoryOccupationReqInput,
    ReleaseMemoryOccupationReqOutput,
    ReleaseUocrDocReqInput,
    RemoveExternalCorpusReqInput,
    RemoveExternalCorpusReqOutput,
    ResumeMemoryOccupationReqInput,
    RpcReqInput,
    RpcReqOutput,
    ScaleElasticEPReqInput,
    ScaleElasticEPReqOutput,
    SendWeightsToRemoteInstanceReqInput,
    SendWeightsToRemoteInstanceReqOutput,
    SetInternalStateReq,
    ShutdownReq,
    SlowDownReqInput,
    SlowDownReqOutput,
    TokenizedEmbeddingReqInput,
    TokenizedGenerateReqInput,
    UnloadLoRAAdapterReqInput,
    UnloadLoRAAdapterReqOutput,
    UpdateCacheLinkerReqInput,
    UpdateCacheLinkerReqOutput,
    UpdateWeightFromDiskReqInput,
    UpdateWeightsFromDistributedReqInput,
    UpdateWeightsFromIPCReqInput,
    UpdateWeightsFromTensorReqInput,
    UpdateWeightVersionReqInput,
    UpdateWeightVersionReqOutput,
)
from sglang.srt.managers.load_snapshot import create_load_snapshot_writer
from sglang.srt.managers.min_free_slots_delayer import (
    MinFreeSlotsDelayer,
    resolve_min_free_slots,
)
from sglang.srt.managers.mm_schedule import (
    clear_mm_embedding_cache,
    release_held_video_tail,
)
from sglang.srt.managers.mm_utils import duplicate_pad_mm_input_ids, join_padded_mm_turn
from sglang.srt.managers.multimodal_processor import get_mm_processor, import_processors
from sglang.srt.managers.overlap_utils import (
    RelayPayload,
    decide_needs_confidence_relay,
    decide_needs_cpu_seq_lens,
    resolve_forward_inputs,
)
from sglang.srt.managers.prefill_delayer import (
    PrefillDelayer,
    PrefillDelayerSinglePassExecutor,
    RecentPrefillBatchSizeTracker,
)
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import (
    FINISH_ABORT,
    MultimodalInputs,
    MultimodalProcessorOutput,
)
from sglang.srt.managers.schedule_batch import (
    DecodePressure,
    NextBatchPlan,
    ScheduleBatch,
    retract_all,
    retract_decode,
    schedule_batch_field_names,
    schedule_batch_field_values,
)
from sglang.srt.managers.schedule_policies.planner import (
    WAITING_QUEUE_PREFIX_MATCH_MAX,
    SchedulePlanner,
)
from sglang.srt.managers.schedule_policies.rankers.base import prefill_work
from sglang.srt.managers.schedule_policies.rankers.shortest_prefill import (
    ShortestPrefillTiers,
)
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.checkpoint_manager import (
    SchedulerCheckpointManager,
)
from sglang.srt.managers.scheduler_components.deferred_responses import (
    DeferredResponses,
)
from sglang.srt.managers.scheduler_components.dp_attn import (
    DRAIN_STATE_NO_LISTENER,
    MLP_SYNC_CARRIES_DRAIN_STATE,
    SchedulerDPAttnAdapter,
    should_skip_scheduler_all_gather,
)
from sglang.srt.managers.scheduler_components.dynamic_chunk_sizer import (
    DynamicChunkSizer,
)
from sglang.srt.managers.scheduler_components.exit_ledger import record_send
from sglang.srt.managers.scheduler_components.flush_wrapper import SchedulerFlushWrapper
from sglang.srt.managers.scheduler_components.gc_controller import GCController
from sglang.srt.managers.scheduler_components.idle_sleeper import (
    IdleSleeper,
    RustServerIdleSleeper,
)
from sglang.srt.managers.scheduler_components.inflight_steps import (
    InflightStep,
    InflightSteps,
)
from sglang.srt.managers.scheduler_components.internal_state import (
    SchedulerInternalStateController,
)
from sglang.srt.managers.scheduler_components.invariant_checker import (
    SchedulerInvariantChecker,
    create_scheduler_watchdog,
)
from sglang.srt.managers.scheduler_components.ipc_channels import SchedulerIpcChannels
from sglang.srt.managers.scheduler_components.kv_events_publisher import (
    SchedulerKvEventsPublisher,
)
from sglang.srt.managers.scheduler_components.kv_release_gate import KVReleaseGate
from sglang.srt.managers.scheduler_components.load_inquirer import SchedulerLoadInquirer
from sglang.srt.managers.scheduler_components.load_publisher import (
    SchedulerLoadPublisher,
)
from sglang.srt.managers.scheduler_components.logprob_result_processor import (
    SchedulerLogprobResultProcessor,
)
from sglang.srt.managers.scheduler_components.memory_usage import (
    combine_graph_memory_usage,
)
from sglang.srt.managers.scheduler_components.metrics_reporter import (
    RECORD_STEP_TIME,
    PrefillStats,
    SchedulerMetricsReporter,
    _prefill_attention_pairs,
)
from sglang.srt.managers.scheduler_components.mm_request_processor import (
    MultimodalRequestProcessor,
)
from sglang.srt.managers.scheduler_components.new_token_ratio_tracker import (
    NewTokenRatioTracker,
)
from sglang.srt.managers.scheduler_components.output_sender import (
    SchedulerOutputCallback,
)
from sglang.srt.managers.scheduler_components.output_streamer import (
    SchedulerOutputStreamer,
)
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_components.pool_stats_observer import (
    SchedulerPoolStatsObserver,
)
from sglang.srt.managers.scheduler_components.post_capture_transient import (
    measure_post_capture_transient,
)
from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillAdder,
)
from sglang.srt.managers.scheduler_components.profiler_manager import (
    SchedulerProfilerManager,
)
from sglang.srt.managers.scheduler_components.recv_skipper import (
    SchedulerRecvSkipper,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    ReqList,
    move,
)
from sglang.srt.managers.scheduler_components.request_receiver import (
    SchedulerRequestReceiver,
)
from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer
from sglang.srt.managers.scheduler_components.shm_tag_exchange import get_shm_exchange
from sglang.srt.managers.scheduler_components.state_check import CheckPhase
from sglang.srt.managers.scheduler_components.weight_updater import (
    RPC_METHODS,
    SchedulerWeightUpdaterManager,
)
from sglang.srt.managers.scheduler_input_blocker import SchedulerInputBlocker
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.managers.utils import (
    EmbeddingBatchResult,
    GenerationBatchResult,
    PinnedSmallD2HRing,
    allocate_distinct_stream,
    get_preserve_last_token_id,
    is_health_check_generate_req,
    is_war_barrier_enabled,
    make_abort_req,
    validate_input_length,
)
from sglang.srt.mem_cache.allocator.page_interleave import page_interleave_shard_size
from sglang.srt.mem_cache.common import checkpoint_kv_cache, storage_prefetch_end
from sglang.srt.mem_cache.decode_tracking import decode_tracking_needs_sync
from sglang.srt.mem_cache.events import KvEventLoraNames
from sglang.srt.mem_cache.kv.alloc.demand import window_retirement
from sglang.srt.mem_cache.kv.alloc.forward_steps import (
    ForwardLaunch,
    forward_steps_of,
    record_forward_writes,
)
from sglang.srt.mem_cache.kv_cache_configurator import (
    KVCacheConfigurator,
    allocate_target_memory_pool,
)
from sglang.srt.mem_cache.kv_weight_version_tracker import KvWeightVersionTracker
from sglang.srt.mem_cache.post_capture_kv_resize import finalize_post_capture_kv
from sglang.srt.mem_cache.prefill_match import PrefillScan, PrefixMatchMode
from sglang.srt.mem_cache.prefill_plan import prefill_alignment
from sglang.srt.mem_cache.static_kv_storage import StaticPoolShape, kv_storage_of
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_hbm_segment import (
    MooncakeHbmLender,
    lender_hbm_segment_size,
)
from sglang.srt.mem_cache.tree_cache_builder import (
    agree_on_stage_request_capacity,
    build_tree_cache,
    prepare_hicache_staging,
    register_cpu_retraction_draft_pools,
    resolve_decode_retraction_backup,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.mem_cache.window_retirement import protect_prefill_windows
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils.pool import prewarm_graph_pool_borrow
from sglang.srt.model_loader.utils import get_resolved_model_impl
from sglang.srt.models.unlimited_ocr_v2_support.admission import UocrPrefillAdder
from sglang.srt.models.unlimited_ocr_v2_support.decode_graph_io import (
    resolve_uocr_decode_graph_io,
)
from sglang.srt.models.unlimited_ocr_v2_support.scheduler_runtime import (
    UocrSchedulerRuntime,
)
from sglang.srt.multimodal.token_space_mm_process.registry import (
    register_token_space_models,
)
from sglang.srt.multimodal.transport.cuda_ipc import CudaIpcTensorTransportProxy
from sglang.srt.multimodal.transport.paired_shm_cache import (
    clear_mm_shm_receiver_cache,
)
from sglang.srt.multimodal.transport.receive_budget import (
    ReceiveFeatureBudget,
    resolve_receive_feature_gpu_budget_bytes,
)
from sglang.srt.observability.metrics_collector import SchedulerMetricsCollector
from sglang.srt.observability.req_time_stats import (
    flush_trace_batch,
    set_schedule_time_batch,
    set_time_batch,
)
from sglang.srt.observability.scheduler_stage_metrics import (
    SCHEDULER_STAGE_GET_NEXT_BATCH,
    SCHEDULER_STAGE_IDLE,
    SCHEDULER_STAGE_PROCESS_BATCH_RESULT,
    SCHEDULER_STAGE_PROCESS_REQUESTS,
    SCHEDULER_STAGE_RUN_BATCH,
    scheduler_stage_method,
)
from sglang.srt.observability.startup_time import build_scheduler_startup_time
from sglang.srt.observability.trace import process_tracing_init, trace_set_thread_info
from sglang.srt.parser.reasoning_parser import (
    BaseReasoningFormatDetector,
    ReasoningParser,
)
from sglang.srt.parser.response_template import ResponseTemplateReasoningDetector
from sglang.srt.platforms import current_platform
from sglang.srt.plugins import load_plugins
from sglang.srt.rust_server.server import (
    RustServer,
    claim_sigterm_before_compiles,
    drain_notify_name,
)
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.sampling_mask_validation import validate_sampling_mask_request
from sglang.srt.server_args import PortArgs, ServerArgs
from sglang.srt.session.session_controller import SessionController
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.dflash_utils import validate_dflash_request
from sglang.srt.speculative.dfly_validation import (
    dfly_targets_hy4_flash,
    validate_dfly_request,
)
from sglang.srt.speculative.eagle_utils import (
    get_draft_recurrent_hidden_state_spec_from_config,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.uno_validation import validate_uno_request
from sglang.srt.state_capturer.indexer_topk import destroy_global_indexer_capturer
from sglang.srt.state_capturer.routed_experts import destroy_global_experts_capturer
from sglang.srt.utils import (
    DynamicGradMode,
    configure_gc_logging,
    configure_logger,
    disable_transparent_hugepages,
    freeze_gc,
    get_available_gpu_memory,
    get_int_env_var,
    is_cuda,
    is_hip,
    is_mps,
    kill_itself_when_parent_died,
    rank_consensus_checker,
    set_gpu_proc_affinity,
    set_random_seed,
    suppress_other_loggers,
    triton_load_watch,
)
from sglang.srt.utils.common import TypeBasedDispatcher
from sglang.srt.utils.device import is_confidential_compute, is_npu
from sglang.srt.utils.foundry_adapter import activate_foundry, get_foundry_adapter
from sglang.srt.utils.numa_utils import get_numa_node_if_available, numa_bind_to_node
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
from sglang.srt.utils.weight_versions import record_weight_version_events

if is_mps():
    CudaStreamContext = nullcontext
    from sglang.srt.hardware_backend.mlx.scheduler_mixin import SchedulerMlxOverlapMixin
else:
    from torch.cuda import StreamContext as CudaStreamContext

    class SchedulerMlxOverlapMixin:
        pass


logger = logging.getLogger(__name__)

# Cap on rids printed per --log-schedule-decisions line.
_MAX_LOGGED_RIDS = 16


def _prewarm_hccl_group(device, group, device_module):
    warmup_tensor = torch.zeros(1, dtype=torch.int32, device=device)
    torch.distributed.all_reduce(warmup_tensor, group=group)
    device_module.synchronize()


# Test retract decode for debugging purposes
TEST_RETRACT = envs.SGLANG_TEST_RETRACT.get()
TEST_RETRACT_INTERVAL = envs.SGLANG_TEST_RETRACT_INTERVAL.get()
TEST_RETRACT_NO_PREFILL_BS = envs.SGLANG_TEST_RETRACT_NO_PREFILL_BS.get()


STEP_MAX_US = 2_000_000
# Min wall-clock between load publishes on the stalled no-batch path, which
# spins on_idle without sleeping. Bounds the O(queue) get_loads for both the
# DP-balancing writer and the router-facing socket.
LOAD_STALL_REFRESH_S = 0.05


@dataclasses.dataclass(frozen=True)
class _MultimodalInputBroadcast:
    inputs: Optional[MultimodalInputs] = None
    error: Optional[str] = None


class _MultimodalInputProcessingError(RuntimeError):
    pass


def _order_stream_after(dst_stream, src_stream, ev) -> None:
    if dst_stream is src_stream:
        return
    if ev is None:
        dst_stream.wait_stream(src_stream)
        return
    ev.record(src_stream)
    dst_stream.wait_event(ev)


def _accumulate_decode_moment(
    totals: list[float],
    batch_size: int,
    step_us: int,
    generated: Optional[int] = None,
) -> None:
    """Add one step to [n, Σb, Σt, Σb², Σb·t] and, with ``generated``, Σg."""
    if batch_size <= 0 or step_us <= 0:
        return
    b = float(batch_size)
    t = float(step_us)
    totals[0] += 1.0
    totals[1] += b
    totals[2] += t
    totals[3] += b * b
    totals[4] += b * t
    if generated is not None:
        totals[5] += float(generated)


_is_npu = is_npu()
_is_hip = is_hip()


class Scheduler(
    SchedulerDisaggregationDecodeMixin,
    SchedulerDisaggregationPrefillMixin,
    SchedulerPPMixin,
    SchedulerDllmMixin,
    SchedulerMlxOverlapMixin,
):
    """A scheduler that manages a tensor parallel GPU worker."""

    # Logical-to-physical KV capacity ratio; defaults to 1 before pool init.
    kv_shard_widening: int = 1
    # Set by maybe_init_rust_server; a watchdog timeout reads it to dump. A
    # class-level default, so it reads as None before __init__ gets that far.
    rust_server: Optional[RustServer] = None
    # The gang's decode moments, set in init_load_inquirer; a scheduler built
    # without it (a test double) records no gang step.
    decode_moment_gang_totals: Optional[list[float]] = None
    # The alignment a truncated prefill chunk is cut to; None leaves it free.
    truncation_align_size: Optional[int] = None

    # Class-level default so on_idle's stall gate works even if a fork
    # overrides init_load_publisher (which would otherwise not set it).
    _last_stall_publish_ts: float = float("-inf")
    # The reason the abort recorded in `_pending_chunked_abort_req` came with, if any.
    _pending_chunked_abort_reason: Optional[FINISH_ABORT] = None
    kv_checksum_computer: Optional[KvChecksumComputer] = None
    # Unlimited-OCR collaborators; None for every other model.
    uocr_runtime: Optional[UocrSchedulerRuntime] = None
    resolve_forward_inputs = staticmethod(resolve_forward_inputs)
    # Class-level defaults so stub schedulers built via __new__ skip the log.
    log_schedule_decisions: bool = False
    _last_empty_schedule_decision: Optional[Tuple[int, ...]] = None
    # Class-level default so stub schedulers built via __new__ skip the GC freeze.
    gc_controller: Optional[GCController] = None
    # PP0 linker arrivals of the receive round in progress, awaiting one batched
    # store probe; None outside a round or when not batching.
    _linker_ingress_pending: Optional[list] = None
    _sched_to_fwd_event: Optional[Any] = None
    _fwd_to_sched_event: Optional[Any] = None
    _fwd_to_copy_event: Optional[Any] = None
    _copy_done_events: Optional[tuple] = None
    _copy_done_idx: int = 0
    _d2h_pinned_ring: Optional[PinnedSmallD2HRing] = None
    # Class-level default so stub schedulers built via __new__ keep the merge order.
    sort_running_longest_kv_first: bool = False

    def __init__(
        self,
        server_args: ServerArgs,
        port_args: PortArgs,
        *,
        output_sink: Optional[SchedulerOutputCallback] = None,
    ):
        """
        Args:
            output_sink: If given, called with each scheduler output (token outputs,
                aborts, control replies) instead of sending it to the tokenizer or
                detokenizer over ZMQ, on every rank it is passed to. Outputs are
                not detokenized: token outputs arrive as `BatchTokenIDOutput`.
                The callback runs on the scheduler thread inside the event loop,
                so it must return quickly.
        """
        # NOTE: KEEP THE FOLLOWING CODE STYLE for this function:
        # Keep __init__ as an orchestrator: sequence init_* and maybe_init_* calls
        # with minimal glue. Move substantial component-specific logic into
        # dedicated methods instead of adding inline blocks here.
        from sglang.srt.kernel_plugins.megakernel import check_oot_megakernel_worker

        check_oot_megakernel_worker(server_args)
        self.init_startup_timing_begin()
        self.is_initializing = True
        # init_soft_watchdog starts a daemon thread that reads these on its first tick.
        self.forward_ct: int = 0
        # Beats while the scheduler waits inside a step (`feed_watchdog`).
        self.watchdog_heartbeats: int = 0
        # Prefill tokens processed so far; used as the aging axis for the HRRN scheduling policy. Reqs snapshot this at waiting_queue entry.
        self.processed_tokens_counter: int = 0
        self.cur_batch_for_debug: Optional[ScheduleBatch] = None
        self.init_soft_watchdog()

        # Parse args
        self.server_args = server_args
        self.nccl_port = port_args.nccl_port
        self.schedule_policy = get_schedule().schedule_policy
        self.enable_priority_scheduling = get_schedule().enable_priority_scheduling
        self.abort_on_priority_when_disabled = (
            get_schedule().abort_on_priority_when_disabled
        )
        self.schedule_low_priority_values_first = (
            get_schedule().schedule_low_priority_values_first
        )
        self.priority_scheduling_preemption_threshold = (
            get_schedule().priority_scheduling_preemption_threshold
        )
        self.enable_lora = get_lora().enable_lora
        self.enable_lora_overlap_loading = get_lora().enable_lora_overlap_loading
        self.max_device_loras = get_lora().max_device_loras
        self.enable_overlap_mlx = (
            not get_schedule().disable_overlap_schedule and use_mlx()
        )
        self.skip_tokenizer_init = get_serving().skip_tokenizer_init
        self.stream_interval = get_serving().stream_interval
        self.spec_algorithm = SpeculativeAlgorithm.from_string(
            get_spec().speculative_algorithm
        )
        self.page_size = get_schedule().page_size
        self.enable_hierarchical_cache = get_memory().enable_hierarchical_cache
        self.enable_lmcache = get_memory().enable_lmcache
        self.enable_session_radix_cache = get_memory().enable_session_radix_cache
        self.enable_hicache_storage = get_memory().hicache_storage_backend is not None
        self.enable_unified_cache_external_linker = (
            get_memory().enable_unified_cache_external_linker
        )
        self.enable_decode_hicache = (
            get_disagg().disaggregation_decode_enable_radix_cache
            and self.enable_hierarchical_cache
        )
        self.max_recv_per_poll = envs.SGLANG_SCHEDULER_MAX_RECV_PER_POLL.get()
        self.max_new_tokens_limit = envs.SGLANG_MAX_NEW_TOKENS_LIMIT.get()
        self.enable_hisparse = get_memory().enable_hisparse
        self.attn_dp_enabled = get_parallel().attn_dp_enabled
        self.enable_unified_memory = get_memory().enable_unified_memory

        # Init model configs
        self.init_model_config()

        # Init ZBAL, switch allocator should before any torch alloc action
        self.init_zbal_on_npu()

        bootstrap.init_parallel_runtime(
            server_args=server_args,
            device=get_device().device,
            dist_port=self.nccl_port,
        )
        bootstrap.init_layer_runtime(model_config=self.model_config)

        # Init metrics stats
        self.init_metrics_collector()

        # Init inter-process communication
        self.init_ipc_channels(port_args, output_sink)
        self.init_idle_sleeper()

        # Init tokenizer
        self.init_tokenizer()

        # Init moe config and GEMM config (FP8 GEMM, etc.)
        self.init_moe_gemm_config()

        # Init mamba backend
        self.init_mamba_backend()

        # Resolve each model's execution choices before any worker is built
        self.init_model_execution_configs()

        # Must precede init_model_worker: revert targets like _init_pools run during it,
        # so patching them afterwards is a no-op.
        maybe_revert_pr_fix()

        # Launch a model worker and draft model worker if using speculative decoding
        self.init_model_worker()

        if (t := envs.SGLANG_TEST_STUCK_SCHEDULER_INIT.get()) > 0:
            time.sleep(t)

        self.maybe_init_hccl_dp_prewarm()

        # Init cache and memory pool
        self.init_tree_cache()

        # Init running status
        self.init_running_status()
        self.init_pause_state()

        # Init chunked prefill
        self.init_chunked_prefill()
        self.maybe_init_dynamic_chunk_sizer()

        # Init diffusion LLM
        self.init_diffusion_llm()

        self.init_metrics_reporter()
        self.scheduler_stage_metrics = self.metrics_reporter.scheduler_stage_metrics

        # The Rust frontend snapshots local KV-event discovery metadata while it
        # builds its typed server info, so the publisher must exist before the
        # frontend starts.
        self.init_kv_events_publisher()

        # Init the schedule planner, prefill delayer, priority preemption, and
        # new token estimation
        self.init_schedule_planner()
        self.init_prefill_delayer()
        self.init_priority_preemption()
        self.init_new_token_ratio_tracker()

        # Init watchdog, memory saver, input blocker and recv skipper
        self.init_watch_dog_memory_saver_input_blocker()

        # Init profiler
        self.init_profiler()

        # Start the embedded Rust frontend (rank 0). Must precede
        # init_disaggregation: on PD prefill the rust api listener also serves
        # the KV bootstrap registry, and the KVManagers built there register to
        # it synchronously. (The listener is bound synchronously inside launch,
        # so the registry is accepting once this returns.) Must also precede
        # the request receiver, which reads self.recv_from_tokenizer to pick
        # its ingress transport.
        self.maybe_init_rust_server(port_args)

        # Init overlap schedule
        self.init_overlap()

        # Init Unlimited-OCR document-window hooks and crop transfer
        self.maybe_init_uocr_runtime()

        self.init_output_streamer()

        self.init_beam_coordinator()

        self.init_request_retirer()

        self.maybe_wire_uniboost_gamma_ada()

        # Init PD disaggregation; its queues take the request retirer.
        self.init_disaggregation()

        # Init Ngram Embedding
        self.maybe_init_ngram_embedding()

        # Init prefill kv split size when deterministic inference is enabled with various attention backends
        self.init_deterministic_inference_config()
        self.init_dsa_kpool_truncation_align()
        self.init_mamba_truncation_align()
        self.check_truncation_align_fits_chunk()

        self.init_weight_updater()
        self.init_checkpoint_manager()
        self.maybe_init_kv_release_gate()

        # Init request dispatcher
        self.init_request_dispatcher()

        # Init LoRA drainer for fair scheduling
        self.init_lora_drainer()

        # Init LoRA overlap loader
        self.init_lora_overlap_loader()

        # Init the grammar backend for constrained generation
        self.init_grammar_manager()

        self.maybe_init_scripted_scheduler_hook()

        self.maybe_init_mm_feature_receive_budget()

        # Before the DP-attention adapter, which carries its full-GC votes.
        self.init_gc_controller()
        self.init_dp_attn_adapter()

        self.init_pool_stats_observer()

        self.init_invariant_checker()

        self.init_load_publisher()

        self.init_load_inquirer()

        self.init_kv_weight_version_tracker()

        self.init_deferred_responses()

        self.init_request_receiver()

        self.maybe_init_decode_offload_manager()

        self.maybe_init_hbm_lender()

        self.init_batch_result_processor()

        self.init_internal_state()

        self.init_rank_consensus_checker()

        # Init SLA dynamic batching
        self.init_sla_constraint()

        self.is_initializing = False
        self.init_startup_timing_summary()

    def init_startup_timing_begin(self) -> None:
        self.scheduler_startup_begin = time.perf_counter()

    def init_startup_timing_summary(self) -> None:
        self.startup_time = build_scheduler_startup_time(
            target_load_weight=self.tp_worker.weight_load_time,
            draft_load_weight=(
                0.0 if self.draft_worker is None else self.draft_worker.weight_load_time
            ),
            kv_cache_allocation=self.kv_cache_allocation_time,
            scheduler_e2e=time.perf_counter() - self.scheduler_startup_begin,
            target_cuda_graph=self.tp_worker.graph_time_usage,
            draft_cuda_graph=(
                None
                if self.draft_worker is None
                else self.draft_worker.graph_time_usage
            ),
        )
        if self.rust_server is not None:
            self.rust_server.set_startup_time(self.startup_time)

    def maybe_init_hccl_dp_prewarm(self) -> None:
        if not (
            _is_npu
            and is_deepseek_v4(self.tp_worker.model_runner.model_config.hf_config)
        ):
            return

        parallel = get_parallel()
        tp_group = parallel.tp_group
        rank = (
            parallel.dp_rank if parallel.dp_rank is not None else tp_group.rank_in_group
        )
        logger.info("HCCL DP prewarm start: rank=%s", rank)
        _prewarm_hccl_group(
            device=tp_group.device,
            group=tp_group.device_group,
            device_module=tp_group.device_module,
        )
        logger.info("HCCL DP prewarm done: rank=%s", rank)
        if self.server_args.hicache_storage_backend == "mooncake":
            from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (
                prewarm_dsv4_aicpu,
            )

            logger.info("DSV4 AiCPU prewarm start: rank=%s", rank)
            prewarm_dsv4_aicpu(
                self.tp_worker.model_runner.attn_backend, tp_group.device
            )
            logger.info("DSV4 AiCPU prewarm done: rank=%s", rank)

    def init_zbal_on_npu(self):
        if _is_npu:
            from sglang.srt.hardware_backend.npu.utils import init_zbal

            if get_parallel().pp_size > 1:
                logger.error("only zbal mix mode support pp_size > 1!")
            init_zbal(
                get_parallel().tp_size, get_device().gpu_id, get_parallel().tp_rank
            )  # only switch allocator if is mix mode

    def init_model_config(self):
        self.model_config = ModelConfig.from_server_args(self.server_args)

    def init_metrics_collector(self) -> None:
        self.metrics_collector_context = SchedulerMetricsCollector.init_new(
            server_args=self.server_args,
            enable_priority_scheduling=self.enable_priority_scheduling,
            enable_lora=self.enable_lora,
            enable_hierarchical_cache=self.enable_hierarchical_cache,
        )
        self.metrics_collector = self.metrics_collector_context.collector

    def init_ipc_channels(
        self, port_args: PortArgs, output_sink: Optional[SchedulerOutputCallback] = None
    ):
        is_rank_zero = is_scheduler_io_rank()
        self.ipc_channels = SchedulerIpcChannels.create(
            port_args=port_args,
            is_rank_zero=is_rank_zero,
            # The snapshot taken at construction, not a second bag read: this
            # scheduler gates its tokenizer init on the same value, and the two
            # must not be able to disagree.
            skip_tokenizer_init=self.skip_tokenizer_init,
            metrics_enabled=get_observability().enable_metrics
            and (
                get_parallel().attn_tp_rank == 0
                or get_observability().enable_metrics_for_all_schedulers
            ),
            enable_scripted_runtime=envs.SGLANG_TEST_SCRIPTED_RUNTIME.get(),
            output_sink=output_sink,
        )

        self.load_snapshot_writer = None
        self.recv_from_tokenizer = None

        if not is_rank_zero:
            return

        self.recv_from_tokenizer = self.ipc_channels.recv_from_tokenizer
        dp_rank = get_parallel().dp_rank if get_parallel().dp_rank is not None else 0
        try:
            self.load_snapshot_writer = create_load_snapshot_writer(
                port_args,
                get_parallel().num_dp_ranks,
                dp_rank,
                publish_interval=get_observability().load_snapshot_publish_interval,
            )
        except Exception as e:
            logger.warning("load snapshot writer init failed: %s", e)

    def init_idle_sleeper(self) -> None:
        if (
            get_parallel().pp_rank == 0
            and get_parallel().attn_tp_rank == 0
            and get_parallel().attn_cp_rank == 0
            and get_device().sleep_on_idle
        ):
            self.idle_sleeper = IdleSleeper(
                sockets=[self.ipc_channels.recv_from_tokenizer],
                can_empty_cache=lambda: not self.pause_state.paused,
            )
        else:
            self.idle_sleeper = None

    def publish_load_snapshot(self, force: bool = False):
        """Returns the LoadSnapshot it published, or None when disabled,
        throttled, or failed — so co-located sinks (the router-facing load
        publisher) can reuse it instead of walking the queues again."""
        writer = self.load_snapshot_writer
        if writer is None:
            return None
        if not force:
            writer.publish_counter += 1
            if writer.publish_counter < writer.publish_interval:
                return None
        writer.publish_counter = 0
        try:
            load = self.load_inquirer.get_loads()
            writer.write(load)
            return load
        except Exception as e:
            logger.warning("load snapshot publish failed: %s", e)
            return None

    def init_tokenizer(self):
        server_args = self.server_args
        self.is_generation = self.model_config.is_generation

        if self.skip_tokenizer_init:
            self.tokenizer = self.processor = None
        else:
            if self.model_config.is_multimodal:
                self.processor = get_processor(
                    get_serving().tokenizer_path,
                    tokenizer_mode=get_serving().tokenizer_mode,
                    trust_remote_code=get_model().trust_remote_code,
                    revision=get_model().revision,
                    image_processor_backend=get_mm().image_processor_backend,
                    tokenizer_backend=get_serving().tokenizer_backend,
                    model_name=get_model().model_path,
                )
                self.tokenizer = get_tokenizer_from_processor(self.processor)
            else:
                self.tokenizer = get_tokenizer(
                    get_serving().tokenizer_path,
                    tokenizer_mode=get_serving().tokenizer_mode,
                    trust_remote_code=get_model().trust_remote_code,
                    revision=get_model().revision,
                    tokenizer_backend=get_serving().tokenizer_backend,
                )

        # Load multimodal processor for M-RoPE fallback computation.
        self._mm_processor = None
        if (
            self.model_config.is_multimodal
            and self.processor is not None
            and not get_disagg().language_model_only
        ):
            try:
                import_processors("sglang.srt.multimodal.processors")
                register_token_space_models()
                self._mm_processor = get_mm_processor(
                    self.model_config.hf_config,
                    server_args,
                    self.processor,
                    "default",
                    skip_mm_pool=True,
                )
            except Exception:
                logger.warning(
                    "Failed to load multimodal processor in scheduler; "
                    "M-RoPE fallback will not be available."
                )

        if get_serving().reasoning_parser and self.tokenizer:
            reasoning_parser = ReasoningParser(
                model_type=get_serving().reasoning_parser,
                stream_reasoning=False,
                tokenizer=self.tokenizer,
            )
            think_end_ids = reasoning_parser.detector.get_think_end_token_ids(
                self.tokenizer
            )
            if think_end_ids:
                detector = reasoning_parser.detector
                self.model_config.think_end_ids = think_end_ids
                self.model_config.think_end_lookahead_id = (
                    detector.get_think_end_lookahead_id(self.tokenizer)
                )
                self.model_config.self_opened_think_start_ids = (
                    detector.get_self_opened_think_start_token_ids(self.tokenizer)
                )
                optional_start_ids = (
                    [optional_id]
                    if isinstance(detector, BaseReasoningFormatDetector)
                    and (
                        optional_id := detector.get_optional_think_start_token_id(
                            self.tokenizer
                        )
                    )
                    is not None
                    else (
                        detector.get_think_start_token_ids(self.tokenizer)
                        if isinstance(detector, ResponseTemplateReasoningDetector)
                        else None
                    )
                )
                self.model_config.think_start_ids = (
                    self.model_config.self_opened_think_start_ids or optional_start_ids
                )
                implicit_end_tokens = (
                    detector.get_think_implicit_end_tokens()
                    if isinstance(detector, BaseReasoningFormatDetector)
                    else (
                        ((detector.tool_start_token, False),)
                        if detector.tool_start_token
                        else ()
                    )
                )
                lookahead_id = self.model_config.think_end_lookahead_id
                seen_implicit: set[tuple[int, ...]] = set()
                implicit_end_sequences: list[tuple[list[int], bool]] = []
                for marker, skip_in_stop in implicit_end_tokens:
                    encoded = self.tokenizer.encode(marker, add_special_tokens=False)
                    if not encoded or (
                        lookahead_id is not None and encoded == [lookahead_id]
                    ):
                        continue
                    key = tuple(encoded)
                    if key not in seen_implicit:
                        seen_implicit.add(key)
                        implicit_end_sequences.append((encoded, skip_in_stop))
                if implicit_end_sequences:
                    self.model_config.think_implicit_end_ids = implicit_end_sequences
            else:
                logger.warning(
                    "Reasoning parser think_end_token %r (tool_start_token %r) has "
                    "no usable token ids; grammar-gated reasoning is disabled.",
                    reasoning_parser.detector.think_end_token,
                    reasoning_parser.detector.tool_start_token,
                )

            selectable_tokens = getattr(
                reasoning_parser.detector,
                "request_selectable_think_end_tokens",
                (),
            )
            if selectable_tokens:
                selectable_sequences = []
                for end_token in selectable_tokens:
                    token_ids = self.tokenizer.encode(
                        end_token, add_special_tokens=False
                    )
                    if not token_ids:
                        raise ValueError(
                            f"Request-selectable reasoning terminator {end_token!r} "
                            "could not be encoded"
                        )
                    selectable_sequences.append(token_ids)
                self.model_config.request_selectable_think_end_id_sequences = [
                    list(sequence)
                    for sequence in dict.fromkeys(
                        tuple(sequence) for sequence in selectable_sequences
                    )
                ]

        self._embedding_preserve_last_token_id = get_preserve_last_token_id(
            tokenizer=self.tokenizer, is_generation=self.is_generation
        )

    def init_mamba_backend(self) -> None:
        if initialize_mamba_selective_state_update_backend is not None:
            initialize_mamba_selective_state_update_backend(self.server_args)

    def init_moe_gemm_config(self):
        # Use the language config already normalized by ModelConfig. Multimodal
        # wrappers expose it under different attributes (for example,
        # ``text_config`` or ``llm_config``).
        config_to_check = self.model_config.hf_text_config

        # Different MoE architectures expose the per-token expert count under
        # different attribute names (e.g. Gemma4 uses ``top_k_experts``,
        # LongCat-2.0 uses ``moe_topk``).
        moe_topk_attrs = (
            "num_experts_per_tok",
            "num_experts_per_token",
            "top_k_experts",
            "moe_top_k",
            "moe_topk",
        )
        uses_moe = any(hasattr(config_to_check, attr) for attr in moe_topk_attrs)
        spec = get_spec()
        if (
            not uses_moe
            and not self.spec_algorithm.is_none()
            and spec.speculative_draft_model_path is not None
        ):
            # A dense target can run an MoE draft (e.g. STANDALONE), whose
            # layers read the same MoE flags. Without a speculative algorithm
            # the draft is never loaded, so its config is not read.
            draft_config = ModelConfig.from_server_args(
                self.server_args,
                model_path=spec.speculative_draft_model_path,
                model_revision=spec.speculative_draft_model_revision,
                is_draft_model=True,
            ).hf_text_config
            uses_moe = any(hasattr(draft_config, attr) for attr in moe_topk_attrs)
        if uses_moe:
            initialize_moe_config()

        # Initialize GEMM-related configuration for FP8 and FP4 backends.
        initialize_fp8_gemm_config()
        initialize_fp4_gemm_config()
        initialize_bf16_gemm_config(self.model_config.hf_config.architectures or ())

        # This must be called after initialize_moe_config
        self.require_mlp_sync = require_mlp_sync()

    def init_tp_model_worker(self):
        worker_kwargs = dict(
            server_args=self.server_args,
            gpu_id=get_device().gpu_id,
            nccl_port=self.nccl_port,
            sampling_barrier=(
                self._sampling_barrier
                if get_schedule().launches_before_result
                and (
                    self.spec_algorithm.is_none()
                    or self.spec_algorithm.supports_sampling_barrier()
                )
                else None
            ),
        )

        # FIXME: move tp worker's init logic outside of the scheduler.
        if use_mlx():
            from sglang.srt.hardware_backend.mlx.tp_worker import MlxTpModelWorker

            self.tp_worker = MlxTpModelWorker(**worker_kwargs)
        else:
            from sglang.srt.managers.tp_worker import TpModelWorker

            self.tp_worker = TpModelWorker(**worker_kwargs)

    def maybe_init_draft_worker(self):
        if self.spec_algorithm.is_none():
            self.draft_worker = None
            self.external_corpus_manager = None
            return

        if (
            envs.SGLANG_ENABLE_PP_SPEC.get()
            and get_parallel().pp_size > 1
            and get_parallel().pp_rank != get_parallel().pp_size - 1
        ):
            # PP+spec: the draft model (MTP layer) needs final hidden states and
            # the lm_head, both of which live on the last PP stage only.
            self.draft_worker = None
            self.external_corpus_manager = None
            return

        # Launch a draft worker for speculative decoding. It builds its draft
        # from this process's own config: what differs for the draft — the
        # target's context length, the draft load format, its attention backend
        # — is resolved per runner, not on a config copy.
        draft_worker_kwargs = dict(
            server_args=self.server_args,
            gpu_id=get_device().gpu_id,
            nccl_port=self.nccl_port,
            target_worker=self.tp_worker,
        )

        DraftWorkerClass = self.spec_algorithm.create_worker(self.server_args)
        self.draft_worker = DraftWorkerClass(**draft_worker_kwargs)

        if self.spec_algorithm.is_ngram():
            from sglang.srt.speculative.external_corpus_manager import (
                ExternalCorpusManager,
            )

            self.external_corpus_manager = ExternalCorpusManager(
                self.draft_worker,
                self.ipc_channels.send_to_tokenizer.send_output,
            )
        else:
            self.external_corpus_manager = None

    def init_memory_pools(self) -> Optional[KVCacheConfigurator]:
        """Allocate KV cache pools for target and draft workers."""
        post_capture_configurator = allocate_target_memory_pool(
            tp_worker=self.tp_worker,
            draft_worker=self.draft_worker,
        )
        # Lands the retraction backend on the disagg bag before the draft
        # worker's HiCache plan and CPU-retraction registration read it.
        resolve_decode_retraction_backup(tp_worker=self.tp_worker)
        if self.draft_worker is not None:
            pool, allocator, sampling_params_pool = self.tp_worker.get_memory_pool()
            self.draft_worker.alloc_memory_pool(
                memory_pool_config=self.tp_worker.model_runner.memory_pool_config,
                req_to_token_pool=pool,
                token_to_kv_pool_allocator=allocator,
                sampling_params_pool=sampling_params_pool,
            )
            self.draft_worker.init_hicache_draft_plan()
            draft_kv_ring = self.draft_worker.draft_kv_ring
            register_cpu_retraction_draft_pools(
                allocator=allocator,
                draft_runners=self.draft_worker.draft_model_runners(),
                exclude_pools=(
                    (draft_kv_ring.pool,) if draft_kv_ring is not None else ()
                ),
            )
        return post_capture_configurator

    def init_tree_cache(self) -> None:
        self.init_kv_event_lora_names()
        result = build_tree_cache(
            server_args=self.server_args,
            model_config=self.model_config,
            tp_worker=self.tp_worker,
            page_size=self.page_size,
            spec_algorithm=self.spec_algorithm,
            enable_metrics=get_observability().enable_metrics,
            enable_kv_cache_events=bool(
                get_observability().kv_events_config
                and get_parallel().pp_rank == 0
                and get_parallel().attn_tp_rank == 0
                and get_parallel().attn_cp_rank == 0
            ),
            dynamo_kv_event_format=uses_dynamo_format(
                get_observability().kv_events_config
            ),
            kv_event_lora_names=self.kv_event_lora_names,
            enable_hierarchical_cache=self.enable_hierarchical_cache,
            hicache_draft_plan=(
                self.draft_worker.hicache_draft_plan
                if self.draft_worker is not None
                else None
            ),
            draft_window_reaches=(
                self.draft_worker.draft_window_reaches
                if self.draft_worker is not None
                else None
            ),
        )
        self.is_hybrid_swa = result.is_hybrid_swa
        self.is_hybrid_ssm = result.is_hybrid_ssm
        self.sliding_window_size = result.sliding_window_size
        self.full_tokens_per_layer = result.full_tokens_per_layer
        self.swa_tokens_per_layer = result.swa_tokens_per_layer
        self.req_to_token_pool = result.req_to_token_pool
        self.sampling_params_pool = result.sampling_params_pool
        self.token_to_kv_pool_allocator = result.token_to_kv_pool_allocator
        self.logical_page_size = self.page_size
        if is_cp_sharded_padded():
            self.logical_page_size *= get_cp_strategy().cp_size
        self.kv_shard_widening = page_interleave_shard_size(
            self.token_to_kv_pool_allocator
        )
        self.disable_radix_cache = result.disable_radix_cache
        self.tree_cache = result.tree_cache
        self.mm_prefix_page_size = self._mm_cache_proof_page_size()
        if self.enable_hierarchical_cache:
            cache_controller = self.tree_cache.cache_controller
            if cache_controller is not None:
                cache_controller.load_fence_stream = (
                    self.tp_worker.model_runner.forward_stream
                )
                cache_controller.write_fence_stream = (
                    self.tp_worker.model_runner.forward_stream
                )
                # Overlap only: under PP a Mamba no_buffer state copy can still
                # write a freed slot on the current stream.
                cache_controller.forward_on_fence_stream = (
                    get_schedule().launches_before_result
                )
        self.maybe_init_retraction_backup_fence()
        self.emit_metrics_constants()

        if (c := self.tp_worker.model_runner.canary_manager) is not None:
            c.attach_radix_cache(self.tree_cache)

        self.init_hisparse_coordinator()

        # Prefill read-done lets the schedule stream run ahead of the forward that
        # writes a stashed chunk. The cache controller's fence streams above order
        # its copies behind that forward; the decode offload controller has none.
        self.tp_worker.model_runner.kv_offload_fenced_on_forward_stream = (
            self.enable_hierarchical_cache
            and self.tree_cache.cache_controller is not None
            and not decode_offloads_kvcache()
        )

    def finalize_post_capture(
        self, post_capture_configurator: Optional[KVCacheConfigurator]
    ) -> None:
        model_runner = self.tp_worker.model_runner
        if model_runner.token_to_kv_pool.post_capture_active:
            prepare_hicache_staging(
                tp_worker=self.tp_worker,
                draft_plan=(
                    self.draft_worker.hicache_draft_plan
                    if self.draft_worker is not None
                    else None
                ),
            )
        self.init_streams(model_runner)
        device_module = torch.get_device_module(model_runner.device)
        # Warm up on the forward stream so the allocations stay reusable.
        with device_module.stream(self.forward_stream):
            prewarm_graph_pool_borrow()
            if self.draft_worker is None:
                model_runner.prewarm_sampling()
            else:
                self.draft_worker.prewarm_sampling()
            if model_runner.token_to_kv_pool.post_capture_active:
                measure_post_capture_transient(self)
        self.kv_cache_allocation_time += finalize_post_capture_kv(
            tp_worker=self.tp_worker,
            draft_worker=self.draft_worker,
            post_capture_configurator=post_capture_configurator,
        )
        agree_on_stage_request_capacity(tp_worker=self.tp_worker)

    def init_all_attention_backends(self):
        """Initialize attention backends for all workers."""
        self.tp_worker.init_attention_backends()
        if self.draft_worker is not None:
            self.draft_worker.init_attention_backends()

    # Not DynamicGradMode: tensors created under inference mode here could not
    # be written in place by the no_grad disagg event loops.
    @torch.no_grad()
    def init_all_cuda_graphs(self):
        """Capture cuda graphs for all workers."""
        self.tp_worker.init_cuda_graphs()
        if model_execution_config(ModelRole.DRAFT) is not None:
            # The target's graphs took memory: every rank, including stages
            # without a draft, refreshes the shared DeepGEMM budget here.
            from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
                refresh_deep_gemm_layout_memory_budget,
            )

            refresh_deep_gemm_layout_memory_budget(
                self.tp_worker.model_runner, only_if_initialized=True
            )
        if self.draft_worker is not None:
            self.draft_worker.init_cuda_graphs()

    def release_all_cuda_graphs(self) -> None:
        """Free the graphs init_all_cuda_graphs() captured. Graceful shutdown calls
        this while the communicators the graphs may use still exist."""
        from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
            release_graph_runners,
        )

        runners = self.tp_worker.cuda_graph_runners()
        if self.draft_worker is not None:
            runners += self.draft_worker.cuda_graph_runners()
        released = release_graph_runners(runners=runners)
        if released and get_parallel().tp_rank == 0:
            logger.info(f"Released the captured graphs of {released} graph runners")

    def init_model_execution_configs(self):
        model_configs = {ModelRole.TARGET: self.model_config}
        if ModelRole.DRAFT in roles_with_models(self.spec_algorithm):
            spec = get_spec()
            model_configs[ModelRole.DRAFT] = ModelConfig.from_server_args(
                self.server_args,
                model_path=spec.speculative_draft_model_path,
                model_revision=spec.speculative_draft_model_revision,
                is_draft_model=True,
            )
        install_model_execution_configs(resolve_model_execution_configs(model_configs))
        # The scheduler's own per-batch work (DP padding and votes, batch and
        # two-batch-overlap preparation) describes the served model; runners
        # and speculative draft work select their own model inside it.
        self._served_model_scope = ExitStack()
        self._served_model_scope.enter_context(model_role_scope(ModelRole.TARGET))

    def init_model_worker(self):
        # Load model weights.
        self.init_tp_model_worker()
        if get_model().is_startup_weight_load_overlap:
            self.tp_worker.start_startup_weight_load()
        self.maybe_init_draft_worker()

        # Prepare KV cache pools for all workers
        # Before KV sizing, whose free-memory reading must exclude the staging.
        self.maybe_init_pp_copy_engine()
        tic = time.perf_counter()
        post_capture_configurator = self.init_memory_pools()
        self.kv_cache_allocation_time = time.perf_counter() - tic
        if self.enable_unified_memory:
            # The first compaction move must not happen while serving with a
            # full pool (see Band.prewarm_compaction); prewarm it
            # before graph capture and KV sizing account for its memory.
            self.tp_worker.model_runner.token_to_kv_pool_allocator.prewarm_compaction()

        self.init_all_attention_backends()
        self.init_all_cuda_graphs()

        model_runner = self.tp_worker.model_runner
        self.finalize_post_capture(post_capture_configurator)

        if get_model().is_startup_weight_load_overlap:
            self.tp_worker.finalize_startup_weight_load()

        # Adaptive/speculative graphs and post-capture KV sizing can consume
        # the headroom seen by the initial DeepGEMM layout budget. Refresh it
        # after these allocations, before elastic EP rejoins healthy ranks
        # that do not participate in this startup collective.
        from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
            refresh_deep_gemm_layout_memory_budget,
        )

        refresh_deep_gemm_layout_memory_budget(model_runner, only_if_initialized=True)

        if (
            get_exec().moe.elastic_ep_backend is not None
            and get_exec().moe.ep_join_mode == "recover"
            and not get_exec().moe.is_ep_offset_joiner
        ):
            # Offset joiners already re-joined eagerly in ModelRunner.__init__.
            model_runner.post_capture_elastic_ep_recover()

        # Dispatch the model worker
        if self.spec_algorithm.is_none() or self.draft_worker is None:
            # PP+spec: non-last stages have no draft worker; they run the
            # verify-shaped target forward through the plain tp_worker.
            self.model_worker = self.tp_worker
        else:
            self.model_worker = self.draft_worker

        # Get token and memory info from the model worker
        (
            self.max_total_num_tokens,
            self.max_prefill_tokens,
            self.max_running_requests,
            self.max_queued_requests,
            self.max_req_len,
            self.max_req_input_len,
            self.random_seed,
            self.device,
            _,
            _,
            _,
            _,
        ) = self.tp_worker.get_worker_info()
        # Must precede resolve_min_free_slots, which sizes its threshold to it.
        if not get_parallel().pp_max_micro_batch_size:
            get_context().override(
                "scheduler.pp_max_micro_batch_size_default",
                pp_max_micro_batch_size=max(
                    self.max_running_requests // get_parallel().pp_size, 1
                ),
            )
        self.init_min_free_slots_delayer()

        self.tp_group = get_parallel().tp_group
        self.tp_cpu_group = self.tp_group.cpu_group
        self.attn_tp_group = get_parallel().attn_tp_group
        self.attn_tp_cpu_group = self.attn_tp_group.cpu_group
        self.attn_cp_group = get_parallel().attn_cp_group
        self.attn_cp_cpu_group = self.attn_cp_group.cpu_group
        self.pp_group = get_parallel().pp_group
        self.world_group = get_parallel().world_group

        # NOTE: dp_tp_* are request/data-plane coordination groups (not tensor collectives).
        # Entry rank is the local rank 0 in that group. Use the CPU (gloo) group to
        # broadcast VLM Python objects and avoid CUDA stream/device coupling (#11910).
        self.dp_tp_group = get_dp_tp_group()
        self.dp_tp_cpu_group = self.dp_tp_group.cpu_group

        self.pad_input_ids_func = self.tp_worker.get_pad_input_ids_func()
        set_random_seed(self.random_seed)

        # Print debug info
        # The server's device, not the runner's: MLX runs its Torch side on the host.
        memory_device = get_device().device
        self.startup_available_gpu_memory_gb = get_available_gpu_memory(
            memory_device, get_device().gpu_id, empty_cache=False
        )
        if get_parallel().tp_rank == 0:
            logger.info(
                f"max_total_num_tokens={self.max_total_num_tokens}, "
                f"chunked_prefill_size={get_schedule().chunked_prefill_size}, "
                f"max_prefill_tokens={self.max_prefill_tokens}, "
                f"max_running_requests={self.max_running_requests}, "
                f"context_len={self.model_config.context_len}, "
                f"{'available_cpu_mem' if memory_device == 'cpu' else 'available_gpu_mem'}="
                f"{self.startup_available_gpu_memory_gb:.2f} GB"
            )

    def maybe_init_retraction_backup_fence(self) -> None:
        """Order host-pool retraction backups after the forwards queued before them,
        and let them return before their copies end where page reuse follows the
        forward stream."""
        if get_disagg().disaggregation_decode_retraction_backup != "host_pool":
            return
        cache_controller = self.tree_cache.cache_controller
        # HiCache already wires this fence.
        if not self.enable_hierarchical_cache:
            cache_controller.write_fence_stream = (
                self.tp_worker.model_runner.forward_stream
            )
        # Without overlap, forwards run on the schedule stream, which the fence misses.
        self.tree_cache.nonblocking_retraction_backup = (
            get_schedule().launches_before_result
            and self.token_to_kv_pool_allocator.frees_follow_forward_stream
            and not any(
                entry.host_pool.backup_needs_host_wait
                for entry in self.tree_cache.host_pool_group.entries
            )
        )
        logger.info(
            "Host-pool retraction backups %s",
            (
                "return before their copies end"
                if self.tree_cache.nonblocking_retraction_backup
                else "wait for their copies on the host"
            ),
        )

    def _combined_graph_memory_usage(self) -> dict[str, float]:
        return combine_graph_memory_usage(
            self.tp_worker.graph_memory_usage,
            (
                None
                if self.draft_worker is None
                else self.draft_worker.graph_memory_usage
            ),
        )

    def emit_graph_memory_usage(self) -> None:
        if not get_observability().enable_metrics:
            return
        self.metrics_collector.emit_graph_memory_usage(
            self._combined_graph_memory_usage()
        )

    def emit_metrics_constants(self) -> None:
        if not get_observability().enable_metrics:
            return

        self.metrics_collector.emit_constants(
            max_total_num_tokens=self.max_total_num_tokens,
            max_total_num_tokens_window=self.window_token_capacities(),
            max_total_num_tokens_swa=self.swa_tokens_per_layer,
            weight_memory_usage_gb=self.tp_worker.model_runner.weight_load_mem_usage,
            kv_cache_memory_usage_gb=(
                self.token_to_kv_pool_allocator.get_kvcache().mem_usage
            ),
            graph_memory_usage_gb=self._combined_graph_memory_usage(),
            page_size=self.page_size,
            num_pages=self.max_total_num_tokens
            // self.token_to_kv_pool_allocator.page_size,
            context_len=self.model_config.context_len,
            startup_available_gpu_memory_gb=self.startup_available_gpu_memory_gb,
        )

    def init_hisparse_coordinator(self) -> None:
        self.hisparse_coordinator: Optional[HiSparseCoordinator] = None
        if not self.enable_hisparse:
            return

        # Coordinator was created inside ModelRunner.initialize() before CUDA graph capture.
        self.hisparse_coordinator = self.tp_worker.model_runner.hisparse_coordinator
        self.hisparse_coordinator.set_decode_producer_stream(self.forward_stream)

    def init_running_status(self):
        self.tp_size = get_parallel().tp_size
        # Set by a runtime PD role switch to break out of the current event loop.
        self._event_loop_should_restart = False
        # Guards against concurrent/re-entrant PD role switches.
        self._pd_role_switch_in_progress = False
        # Set if a role switch tore down the old role but failed to rebuild
        # either the new or the old role; the instance can no longer serve.
        self._pd_role_switch_unhealthy = False
        # Set by the ShutdownReq handler to break the event loop for graceful shutdown.
        self.gracefully_exit = False
        self.waiting_queue = IndexedReqList(
            ListKind.WAITING,
            abort=self._abort_waiting,
            track_predicate=self._may_hold_or_borrow_req_row,
        )
        # Read on every prefill pass, so cache it.
        self.log_schedule_decisions = get_observability().log_schedule_decisions
        # The running decoding batch for continuous batching
        self.running_batch: ScheduleBatch = ScheduleBatch(reqs=[], batch_is_full=False)
        # Requests merged into a running batch, until they finish or a retract,
        # preemption or pause takes them out.
        self.running_reqs = KeyedReqList(ListKind.DECODING)
        # Prefill requests whose last chunk is in a built batch, until their next
        # holder takes them: the running batch at the merge, the PD transfer
        # queue, HiSparse staging, or a requeue.
        self.prefill_launched_reqs = KeyedReqList(ListKind.PREFILL_LAUNCHED)
        # The current forward batch
        self.cur_batch_for_debug: Optional[ScheduleBatch] = None
        # The last forward batch
        self.last_batch: Optional[ScheduleBatch] = None
        # The last prefill admission pass refused a request with NO_TOKEN; the
        # PD prefill parked-yield rule reads and clears it.
        self.prefill_admission_no_token = False
        # Launched steps whose results are not processed yet (overlap loops).
        self.inflight_steps = InflightSteps()
        self.enable_continuous_input_polling = False
        self.enable_skip_finishing_decode = False
        self.forward_ct = 0
        self.return_health_check_ipcs: Deque[Optional[str]] = deque()
        self.flush_wrapper = SchedulerFlushWrapper(
            flush_cache=self.flush_cache,
            is_fully_idle=self.is_fully_idle,
            send_output=self.send_control_output,
            pp_rank=get_parallel().pp_rank if get_parallel().pp_size > 1 else None,
        )
        self._last_logged_elastic_radix_namespace: Optional[str] = None
        attn_backend = self.tp_worker.model_runner.attn_backend
        # Two-batch overlap splits the batch by row index; HiSparse is untested.
        self.sort_running_longest_kv_first = (
            attn_backend is not None
            and attn_backend.resolve(ForwardMode.DECODE).prefers_longest_kv_first
            and not get_exec().overlap.enable_two_batch_overlap
            and not self.enable_hisparse
        )
        self.session_controller = SessionController(
            self.tree_cache,
            # Publishing a streaming turn needs the recurrent state saved at an
            # exact depth off the page grid.
            share_history_supported=not self.is_hybrid_ssm
            or tracks_exact_state_depth(self.model_config),
            mm_eviction_supported=get_resolved_model_impl(self.model_config)
            != ModelImpl.TRANSFORMERS,
            attention_eviction_supported=(
                self.model_config.model_is_mrope
                and getattr(attn_backend, "supports_retained_recurrent_state", False)
            ),
        )
        self.forward_sleep_time = None

    def init_pause_state(self):
        self.pause_state = PauseState()

    def init_chunked_prefill(self):
        self.chunked_prefill_size = get_schedule().chunked_prefill_size
        self.prefill_decode_interval = get_schedule().prefill_decode_interval or 0
        self._prefill_decode_interval_remaining = 0
        self.prefill_decode_interval_min_bs = (
            get_schedule().prefill_decode_interval_min_bs
        )
        uses_transformers_backend = (
            get_resolved_model_impl(self.model_config) == ModelImpl.TRANSFORMERS
        )
        if (
            self.chunked_prefill_size is not None
            and self.chunked_prefill_size > 0
            and self.model_config.is_multimodal
            and uses_transformers_backend
        ):
            logger.warning(
                "Chunked prefill is disabled for multimodal models with the "
                "Transformers backend to avoid partial multimodal chunk mismatches."
            )
            self.chunked_prefill_size = None
        elif self.chunked_prefill_size is not None and self.chunked_prefill_size <= 0:
            self.chunked_prefill_size = None
        self.chunked_reqs = IndexedReqList(ListKind.CHUNKED, abort=self._abort_chunked)
        self._pending_chunked_abort_req = None
        self.is_mixed_chunk = (
            self.chunked_prefill_size is not None and get_schedule().enable_mixed_chunk
        )

    def maybe_init_dynamic_chunk_sizer(self) -> None:
        """Profile a PP prefill latency model that sizes chunks per stage."""
        self.dynamic_chunk_sizer: Optional[DynamicChunkSizer] = None
        if not (get_schedule().enable_dynamic_chunking and get_parallel().pp_size > 1):
            return
        sizer = DynamicChunkSizer(
            model_runner=self.tp_worker.model_runner,
            model_config=self.model_config,
            tree_cache=self.tree_cache,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            spec_algorithm=self.spec_algorithm,
            chunked_prefill_size=self.chunked_prefill_size,
            max_prefill_tokens=self.max_prefill_tokens,
            page_size=self.page_size,
            device=self.device,
        )
        if sizer.profile_and_fit():
            self.dynamic_chunk_sizer = sizer

    def _should_defer_prefill(self, running_batch: ScheduleBatch) -> bool:
        if self._prefill_decode_interval_remaining == 0:
            return False

        # A small running batch admits prefill every round so it can grow;
        # the interval only protects decode once the batch is large enough.
        # With nothing decoding there is no decode to protect, and waiting only
        # idles the GPU between chunks. DP attention keeps the synchronized
        # cadence because peer ranks may still be decoding.
        nothing_decodes = running_batch.is_empty() or running_batch.is_prefill_only
        if running_batch.batch_size() < self.prefill_decode_interval_min_bs or (
            nothing_decodes and not self.require_mlp_sync
        ):
            self._prefill_decode_interval_remaining = 0
            return False

        self._prefill_decode_interval_remaining -= 1
        return True

    def _negotiate_prefill_delayer_while_deferring(self) -> None:
        # A DP peer below prefill_decode_interval_min_bs does not defer and runs
        # the delayer's all-gather; join it with nothing to prefill.
        if (
            not self.require_mlp_sync
            or self.prefill_decode_interval_min_bs == 0
            or self.prefill_delayer is None
        ):
            return
        PrefillDelayerSinglePassExecutor(
            self.prefill_delayer, token_usage=0.0
        ).finalize(actual_prefill_bs=0)

    def _arm_prefill_decode_interval(self, batch: Optional[ScheduleBatch]) -> None:
        if batch is None:
            return
        prefill_delayer = getattr(self, "prefill_delayer", None)
        if prefill_delayer is not None and prefill_delayer.coalesce:
            is_extend = (
                batch.is_extend_in_batch
                if self.require_mlp_sync
                else batch.forward_mode.is_extend()
            )
            if is_extend:
                prefill_delayer.arm_decode_interval()
            return
        if self.prefill_decode_interval == 0:
            return

        # DP attention synchronizes this flag across ranks. This keeps every
        # rank on the same prefill/decode cadence even when only one rank has
        # local prefill work. Non-DP scheduling can use the local mode directly.
        is_extend = (
            batch.is_extend_in_batch
            if self.require_mlp_sync
            else batch.forward_mode.is_extend()
        )
        if is_extend:
            self._prefill_decode_interval_remaining = self.prefill_decode_interval

    def init_metrics_reporter(self) -> None:
        # Override point for deployments that need a specialized reporter.
        self.metrics_reporter = SchedulerMetricsReporter(
            scheduler=self,
            metrics_collector_context=self.metrics_collector_context,
            metrics_collector=self.metrics_collector,
        )

    def init_schedule_planner(self):
        self.schedule_planner = SchedulePlanner(
            self.schedule_policy,
            self.tree_cache,
            self.enable_hierarchical_cache,
            self.enable_priority_scheduling,
            self.schedule_low_priority_values_first,
            shortest_prefill_aging_factor=get_schedule().shortest_prefill_aging_factor,
            bounded_lpm_enabled=self.dllm_config is None,
            uniboost_gamma=get_schedule().uniboost_gamma,
            enable_uniboost_gamma_ada=get_schedule().enable_uniboost_gamma_ada,
            # Every rank of a TP or PP group must admit the same batch.
            uniboost_rank_invariant=get_parallel().tp_size > 1
            or get_parallel().pp_size > 1,
            uniboost_step_clock=lambda: self.forward_ct,
            prefill_chunk_share_min_tokens=get_schedule().prefill_chunk_share_min_tokens,
            shortest_prefill_tiers=ShortestPrefillTiers.from_args(
                small_tokens=get_schedule().shortest_prefill_small_bypass_tokens,
                soft_age_s=get_schedule().shortest_prefill_age_cap_s,
                hard_age_s=get_schedule().shortest_prefill_hard_age_cap_s,
            ),
        )
        self.schedule_planner.on_bounded_lpm_state_change = lambda active: (
            self.waiting_queue.set_on_leave(
                self.schedule_planner.retire_waiting_members if active else None
            )
        )

    def init_prefill_delayer(self):
        self.prefill_delayer: Optional[PrefillDelayer] = None
        self.prefill_bs_tracker = RecentPrefillBatchSizeTracker(
            window_size=envs.SGLANG_PREFILL_DELAYER_MAX_PREFILL_BS_WINDOW_SIZE.get()
        )
        self.max_prefill_bs: int = 0
        if get_schedule().enable_prefill_delayer:
            if get_disagg().disaggregation_mode == "decode":
                logger.info(
                    "Ignoring --enable-prefill-delayer on decode engine "
                    "(no prefill scheduling path; delayer would be a no-op)."
                )
            else:
                self.prefill_delayer = PrefillDelayer(
                    metrics_collector=(
                        self.metrics_collector
                        if self.metrics_reporter.enable_metrics
                        else None
                    ),
                    max_delay_passes=get_schedule().prefill_delayer_max_delay_passes,
                    token_usage_low_watermark=get_schedule().prefill_delayer_token_usage_low_watermark,
                    debug_log_enabled=get_parallel().attn_tp_rank == 0,
                    chunk_tokens=self.chunked_prefill_size or self.max_prefill_tokens,
                    decode_interval=self.prefill_decode_interval,
                )
                if self.prefill_delayer.coalesce:
                    # The delayer counts the interval from the DP-synchronized
                    # prefill flag; the scheduler-side deferral would skip its
                    # per-pass gather on some passes.
                    self.prefill_decode_interval = 0
                    self._prefill_decode_interval_remaining = 0

    def init_priority_preemption(self):
        # NOTE: preemption is enabled by default for priority scheduling.
        # TODO(ch-wan): a unified pool admits by pricing demands, and preemption
        # does not yet ask admission itself whether its victims make room; it
        # stays off there until it does.
        self.enable_priority_preemption = (
            self.enable_priority_scheduling
            and not get_schedule().disable_priority_preemption
            and not get_memory().enable_unified_memory
        )

    def init_new_token_ratio_tracker(self):
        self.new_token_ratio_tracker = NewTokenRatioTracker.from_config()

    def feed_watchdog(self) -> None:
        """Tell the watchdogs the scheduler is alive while it waits on the host
        inside a step (a page move waiting for network transfers)."""
        self.watchdog_heartbeats += 1

    def init_soft_watchdog(self):
        if (x := get_device().soft_watchdog_timeout) is not None:
            self.soft_watchdog = create_scheduler_watchdog(
                self, watchdog_timeout=x, soft=True
            )

    def init_watch_dog_memory_saver_input_blocker(self):
        # Start watchdog thread
        self.watchdog = create_scheduler_watchdog(
            self, watchdog_timeout=get_device().watchdog_timeout
        )

        # A retiree's terminal park has to disarm the watchdog above.
        if self.server_args.elastic_ep_backend is not None:
            model_runner = getattr(self.tp_worker, "model_runner", None)
            if model_runner is not None:
                model_runner.elastic_park_hook = self.park_retired_rank
                model_runner.elastic_graph_recapture_hook = self.emit_graph_memory_usage

        # Init memory saver, profiler and metric stats
        self.memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=get_exec().features.enable_memory_saver
        )

        # Init recv skipper and input blocker
        self.recv_skipper = SchedulerRecvSkipper.maybe_create()
        self.input_blocker = (
            SchedulerInputBlocker(noop=get_parallel().attn_tp_rank != 0)
            if envs.SGLANG_ENABLE_COLOCATED_BATCH_GEN.get()
            else None
        )

        configure_gc_logging("Scheduler")

    @property
    def disaggregation_mode(self) -> DisaggregationMode:
        return current_disaggregation_mode()

    def init_disaggregation(self):
        self.mm_receiver = None
        self.disagg_prefill_bootstrap_queue = None
        self.disagg_prefill_transfer_queue = IndexedReqList(
            ListKind.PD_SENDING, abort=self._abort_prefill_transfer
        )
        self.disagg_decode_prealloc_queue = None
        self.disagg_decode_transfer_queue = None

        self.transfer_backend = TransferBackend(
            get_disagg().disaggregation_transfer_backend
        )

        # In rust-server mode the KV bootstrap server is already up before the
        # PrefillBootstrapQueue's KVManager below registers to it (synchronously;
        # a failed registration only retries ~60s then logs, leaving every PD
        # request unroutable): either the rust api listener serves the HTTP
        # registry (maybe_init_rust_server runs before this method), or, for a
        # transfer backend with its own bootstrap server, the main process has
        # started that server (start_disagg_service_for_rust_server). Only the
        # ascend config store, which start_disagg_service would otherwise
        # create, is left to do here.
        if (
            self.disaggregation_mode == DisaggregationMode.PREFILL
            and self._hosts_rust_server()
        ):
            maybe_create_ascend_config_store(
                transfer_backend=self.transfer_backend,
            )

        # A DFLASH draft KV ring is sent as its own state, not as draft KV pages.
        draft_kv_ring = None
        draft_token_to_kv_pool = None
        corrector_context = None
        corrector_on_wire = False
        if self.draft_worker is not None:
            if get_spec().speculative_dflash_draft_kv_ring:
                draft_kv_ring = self.draft_worker.draft_kv_ring
            else:
                draft_token_to_kv_pool = self.draft_worker.primary_draft_kv_pool
            corrector_context = getattr(self.draft_worker, "corrector_context", None)
            corrector_on_wire = getattr(self.draft_worker, "has_corrector", False)

        if self.spec_algorithm.carries_draft_hidden_states():
            # Derive the rank-uniform PD wire schema from config because only the
            # last prefill PP stage owns a draft runner.
            draft_model_config = ModelConfig.from_server_args(
                self.server_args,
                model_path=get_spec().speculative_draft_model_path,
                model_revision=get_spec().speculative_draft_model_revision,
                is_draft_model=True,
            )
            disagg_hidden_size, disagg_hidden_states_dtype = (
                get_draft_recurrent_hidden_state_spec_from_config(
                    draft_model_config, self.spec_algorithm
                )
            )
        else:
            disagg_hidden_size = 16  # minimal padding size for RDMA
            disagg_hidden_states_dtype = torch.float32

        # The PD metadata wire schema must match on P and D even when only D
        # enables spec decoding; a seedless prefill writes the invalid sentinel.
        output_dsa_topk_indices_dim = get_dsa_seed_metadata_dim(
            self.model_config.hf_config
        )

        if (
            self.disaggregation_mode == DisaggregationMode.DECODE
        ):  # *8 headroom for MiniMax-M3; *2 for other models.
            buffer_multiplier = (
                8 if is_minimax_sparse(self.model_config.hf_config) else 2
            )
            buffer_size = (self.req_to_token_pool.size) * buffer_multiplier
            self.req_to_metadata_buffer_idx_allocator = ReqToMetadataIdxAllocator(
                buffer_size
            )
            self.disagg_metadata_buffers = MetadataBuffers(
                buffer_size,
                hidden_size=disagg_hidden_size,
                hidden_states_dtype=disagg_hidden_states_dtype,
                max_sampling_mask_tokens=self.server_args.sampling_mask_max_tokens,
                custom_mem_pool=self.token_to_kv_pool_allocator.get_kvcache().maybe_get_custom_mem_pool(),
                max_top_logprobs_num=get_disagg().disaggregation_max_top_logprobs_num,
                output_dsa_topk_indices_dim=output_dsa_topk_indices_dim,
                kv_checksum_enabled=get_disagg().disaggregation_enable_kv_checksum,
            )

            # The decode requests polling kv cache
            self.disagg_decode_transfer_queue = DecodeTransferQueue(
                req_to_metadata_buffer_idx_allocator=self.req_to_metadata_buffer_idx_allocator,
                metadata_buffers=self.disagg_metadata_buffers,
                scheduler=self,
                request_retirer=self.request_retirer,
                tree_cache=self.tree_cache,
            )

            # The decode requests pending for pre-allocation
            self.disagg_decode_prealloc_queue = DecodePreallocQueue(
                req_to_token_pool=self.req_to_token_pool,
                token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
                draft_token_to_kv_pool=draft_token_to_kv_pool,
                req_to_metadata_buffer_idx_allocator=self.req_to_metadata_buffer_idx_allocator,
                metadata_buffers=self.disagg_metadata_buffers,
                scheduler=self,
                request_retirer=self.request_retirer,
                transfer_queue=self.disagg_decode_transfer_queue,
                tree_cache=self.tree_cache,
                gpu_id=get_device().gpu_id,
                bootstrap_port=get_disagg().disaggregation_bootstrap_port,
                max_total_num_tokens=self.max_total_num_tokens,
                num_reserved_decode_tokens=get_disagg().num_reserved_decode_tokens,
                transfer_backend=self.transfer_backend,
                draft_kv_ring=draft_kv_ring,
                corrector_context=corrector_context,
                corrector_on_wire=corrector_on_wire,
            )

        elif self.disaggregation_mode == DisaggregationMode.PREFILL:
            # *2 for the headroom.
            buffer_size = self.max_running_requests * 2
            self.req_to_metadata_buffer_idx_allocator = ReqToMetadataIdxAllocator(
                buffer_size
            )
            self.disagg_metadata_buffers = MetadataBuffers(
                buffer_size,
                hidden_size=disagg_hidden_size,
                hidden_states_dtype=disagg_hidden_states_dtype,
                max_sampling_mask_tokens=self.server_args.sampling_mask_max_tokens,
                custom_mem_pool=self.token_to_kv_pool_allocator.get_kvcache().maybe_get_custom_mem_pool(),
                max_top_logprobs_num=get_disagg().disaggregation_max_top_logprobs_num,
                output_dsa_topk_indices_dim=output_dsa_topk_indices_dim,
                kv_checksum_enabled=get_disagg().disaggregation_enable_kv_checksum,
            )

            self.disagg_prefill_bootstrap_queue = PrefillBootstrapQueue(
                token_to_kv_pool=self.token_to_kv_pool_allocator.get_kvcache(),
                draft_token_to_kv_pool=draft_token_to_kv_pool,
                req_to_metadata_buffer_idx_allocator=self.req_to_metadata_buffer_idx_allocator,
                metadata_buffers=self.disagg_metadata_buffers,
                gpu_id=get_device().gpu_id,
                bootstrap_port=get_disagg().disaggregation_bootstrap_port,
                max_total_num_tokens=self.max_total_num_tokens,
                scheduler=self,
                request_retirer=self.request_retirer,
                scheduler_stage_metrics=self.scheduler_stage_metrics,
                transfer_backend=self.transfer_backend,
                draft_kv_ring=draft_kv_ring,
                corrector_context=corrector_context,
                corrector_on_wire=corrector_on_wire,
            )
            self.enable_staging = envs.SGLANG_DISAGG_STAGING_BUFFER.get()

        # Init mm receiver for EPD disaggregation mode
        if get_disagg().language_only and get_disagg().encoder_transfer_backend in [
            "zmq_to_scheduler",
            "mooncake",
        ]:
            self.mm_receiver = create_mm_receiver(
                self.server_args,
                dtype=self.model_config.dtype,
                hf_config=self.model_config.hf_config,
                scheduler=self,
            )

    def init_streams(self, model_runner) -> None:
        # A scheduler that runs ahead of forwards gets its own stream so its
        # work does not queue behind them; otherwise both share one stream.
        self.forward_stream = model_runner.forward_stream
        if get_schedule().runs_ahead_of_forwards:
            self.schedule_stream = torch.get_device_module(model_runner.device).Stream(
                priority=envs.SGLANG_PLB_STREAM_PRIORITY.get()
            )
        else:
            self.schedule_stream = self.forward_stream

    def _gpu_work_on_forward_stream(self) -> bool:
        # Muse Spark's monokernel launches need every one of their workgroups resident
        # at once (they wait on each other); a kernel on another stream that takes a CU
        # while one is dispatched can leave it waiting forever. Keep the scheduler's GPU
        # work and the result readback on the forward stream (the host side still
        # overlaps; its kernels queue behind the forward's).
        architectures = self.model_config.hf_config.architectures
        return bool(
            _is_hip
            and get_exec().kernel.enable_amd_monokernel
            and architectures
            and is_muse_spark_architecture(architectures[0])
        )

    def init_overlap(self):
        self.device_module = torch.get_device_module(self.device)

        # FutureMap is always-on: input_ids relay used in both modes.
        # Workers without the spec_v2_attn_backends override fall back to
        # target-only so the helper still produces a safe decision (no
        # accidental opt-out for unaudited shapes).
        if self.draft_worker is not None:
            attn_backends = getattr(
                self.draft_worker,
                "spec_v2_attn_backends",
                (self.tp_worker.model_runner.attn_backend,),
            )
        else:
            attn_backends = (self.tp_worker.model_runner.attn_backend,)
        needs_cpu_seq_lens = decide_needs_cpu_seq_lens(attn_backends)
        needs_confidence_relay = decide_needs_confidence_relay()
        self.future_map = self.spec_algorithm.create_future_map(
            self.device,
            self.req_to_token_pool,
            needs_cpu_seq_lens=needs_cpu_seq_lens,
            needs_confidence_relay=needs_confidence_relay,
        )

        self._confidence_budget_prepare = None
        if (
            needs_confidence_relay
            and get_schedule().launches_before_result
            and self.draft_worker is not None
        ):
            self._confidence_budget_prepare = (
                self.draft_worker.get_confidence_budget_prepare()
            )

        # If enable async D2H copy when overlap is enabled
        # Currently used by NVIDIA Confidential Computing (CC) only
        self.enable_async_d2h_copy = False
        self.async_d2h_worker = None

        if use_mlx():
            # MLX uses its own overlap loop and does not create CUDA streams,
            # but the normal non-overlap scheduler path still relays decode
            # input IDs through FutureMap.
            self.mlx_pending_jobs: Deque = deque()
            return

        # forward_stream_ctx / copy_stream are also used by PP (non-overlap)
        # via scheduler_pp_mixin; init unconditionally to match main.
        self.forward_stream_ctx: CudaStreamContext = self.device_module.stream(
            self.forward_stream
        )
        self.copy_stream: CudaStream = (
            self.forward_stream
            if self._gpu_work_on_forward_stream()
            else self.device_module.Stream(
                priority=envs.SGLANG_PLB_STREAM_PRIORITY.get()
            )
        )
        self.copy_stream_ctx: CudaStreamContext = self.device_module.stream(
            self.copy_stream
        )

        if not get_schedule().launches_before_result:
            return

        self._sched_to_fwd_event = self.device_module.Event()
        self._fwd_to_sched_event = self.device_module.Event()
        self._fwd_to_copy_event = self.device_module.Event()
        # Overlap keeps at most two unconsumed results. Keep four events so
        # each result can wait for its own copy before the event is reused.
        self._copy_done_events = tuple(self.device_module.Event() for _ in range(4))
        self._copy_done_idx = 0
        self._d2h_pinned_ring = PinnedSmallD2HRing()

        # Under NVIDIA Confidential Computing (CC) the per-step D2H result readback is
        # forced synchronous and blocks the scheduler thread at issue, serializing the
        # overlap pipeline. Offload it to a worker thread (AsyncD2HCopyWorker).
        self.enable_async_d2h_copy = is_confidential_compute()
        if self.enable_async_d2h_copy:
            from sglang.srt.managers.async_d2h_copy_worker import AsyncD2HCopyWorker

            self.async_d2h_worker = AsyncD2HCopyWorker(self.device_module)
            logger.info(
                "NVIDIA Confidential Computing (CC) detected: "
                "using async D2H copy worker to preserve overlap scheduling."
            )

        self.batch_record_buf = [None] * 2
        self.batch_record_ct = 0

    def maybe_init_ngram_embedding(self):
        self.ngram_embedding_manager = (
            self.tp_worker.model_runner.ngram_embedding_manager
        )
        self.use_ngram_embedding = self.tp_worker.model_config.use_ngram_embedding

    def init_deterministic_inference_config(self):
        """Initialize deterministic inference configuration for different attention backends."""
        if not get_exec().deterministic.enable_deterministic_inference:
            self.truncation_align_size = None
            return

        # Only flashinfer needs chunks on its prefill split tiles; triton tiles
        # keys at absolute positions (align_window_kv_to_tiles).
        backend_sizes = {
            "flashinfer": ("SGLANG_FLASHINFER_PREFILL_SPLIT_TILE_SIZE", 4096),
        }
        prefill_backend, _ = attention_backends()
        env_var, default_size = backend_sizes.get(prefill_backend, (None, None))
        self.truncation_align_size = (
            get_int_env_var(env_var, default_size) if env_var else None
        )

    def init_dsa_kpool_truncation_align(self):
        """Kpool compress-write asserts chunked extends start on pool boundaries.
        Use the LCM to preserve any existing deterministic-inference alignment."""
        from sglang.srt.configs.model_config import (
            get_dsa_index_kpool,
            is_deepseek_dsa,
        )

        if not is_deepseek_dsa(self.model_config.hf_config):
            return

        dsa_index_kpool = get_dsa_index_kpool(self.model_config.hf_config)
        if dsa_index_kpool <= 1:
            return

        if self.truncation_align_size is None:
            self.truncation_align_size = dsa_index_kpool
        else:
            self.truncation_align_size = math.lcm(
                self.truncation_align_size, dsa_index_kpool
            )

    def init_mamba_truncation_align(self):
        """Fold the prefill cut grid into the truncation alignment."""
        self.truncation_align_size = prefill_alignment(
            self.tree_cache, self.truncation_align_size
        )

    def check_truncation_align_fits_chunk(self):
        """A chunk shorter than the alignment truncates to zero tokens, so a prompt
        longer than the chunk would wait in the queue forever."""
        align = self.truncation_align_size
        chunk = self.chunked_prefill_size
        if align is None or chunk is None or chunk >= align:
            return
        if self.disaggregation_mode == DisaggregationMode.DECODE:
            # A decode server never prefills a prompt.
            return
        attn_dp_size = get_parallel().attn_dp_size
        dp_note = (
            f" (--chunked-prefill-size is split across {attn_dp_size} DP attention ranks)"
            if attn_dp_size > 1
            else ""
        )
        raise ValueError(
            f"Chunked prefill is aligned to {align} tokens, but each rank's "
            f"chunked prefill size is {chunk}{dp_note}; a prompt longer than "
            f"{chunk} tokens could never be scheduled. Raise --chunked-prefill-size "
            f"to at least {align * attn_dp_size}. The alignment includes the Mamba "
            f"state checkpoint grid (under DCP, or under --enable-unified-memory "
            f"when sliding-window layers retire their rows behind the cached "
            f"checkpoints) and the Mamba kernel chunk grid (under "
            f"--enable-deterministic-inference); with the flashinfer backend "
            f"under deterministic inference, lowering "
            f"SGLANG_FLASHINFER_PREFILL_SPLIT_TILE_SIZE also helps."
        )

    def _validate_bidir_prompt_cut(self, req: Req) -> Optional[str]:
        if req.bidir_prefix_len < 0:
            return None
        # Window pools (a speculative draft's too) price a re-prefill by its chunk,
        # so the largest cut that fits after a retraction can split the prompt.
        if self.token_to_kv_pool_allocator.window_pool_names() or (
            self.sliding_window_size is not None and self.sliding_window_size > 0
        ):
            return (
                "bidir_prefix_len cannot run with sliding-window attention "
                "or sliding-window KV pools."
            )
        align = self.truncation_align_size
        if align is None:
            return None
        chunk = self.chunked_prefill_size
        if chunk is None:
            return None
        # A retracted request re-prefills in chunks cut on the alignment,
        # and admission waits rather than cut inside a block-bidirectional prompt.
        max_len = chunk // align * align
        if len(req.origin_input_ids) <= max_len:
            return None
        return (
            f"A bidir_prefix_len prompt may have at most {max_len} tokens on this "
            f"server, the chunked prefill size {chunk} rounded down to its "
            f"{align}-token chunk alignment, got {len(req.origin_input_ids)}."
        )

    def init_request_dispatcher(self):
        self._request_dispatcher = TypeBasedDispatcher(
            [
                (TokenizedGenerateReqInput, self.handle_generate_request),
                (TokenizedEmbeddingReqInput, self.handle_embedding_request),
                (BatchTokenizedGenerateReqInput, self.handle_batch_generate_request),
                (BatchTokenizedEmbeddingReqInput, self.handle_batch_embedding_request),
                (FlushCacheReqInput, self.flush_wrapper.handle),
                (CheckpointReqInput, self.checkpoint_manager.handle),
                (ClearHiCacheReqInput, self.clear_hicache_storage_wrapped),
                (UpdateCacheLinkerReqInput, self.update_cache_linker_wrapped),
                (AttachHiCacheStorageReqInput, self.attach_hicache_storage_wrapped),
                (DetachHiCacheStorageReqInput, self.detach_hicache_storage_wrapped),
                (AbortReq, self.abort_request),
                (OpenSessionReqInput, self.open_session),
                (CloseSessionReqInput, self.close_session),
                (ReleaseUocrDocReqInput, self.release_uocr_doc),
                (
                    UpdateWeightFromDiskReqInput,
                    self.weight_updater.update_weights_from_disk,
                ),
                (
                    InitWeightsUpdateGroupReqInput,
                    self.weight_updater.init_weights_update_group,
                ),
                (
                    DestroyWeightsUpdateGroupReqInput,
                    self.weight_updater.destroy_weights_update_group,
                ),
                (
                    InitWeightsSendGroupForRemoteInstanceReqInput,
                    self.init_weights_send_group_for_remote_instance,
                ),
                (
                    SendWeightsToRemoteInstanceReqInput,
                    self.send_weights_to_remote_instance,
                ),
                (
                    BeginWeightUpdateReqInput,
                    self.weight_updater.begin_weight_update,
                ),
                (
                    EndWeightUpdateReqInput,
                    self.weight_updater.end_weight_update,
                ),
                (
                    PluginWeightUpdateReqInput,
                    self.weight_updater.plugin_weight_update,
                ),
                (
                    UpdateWeightsFromDistributedReqInput,
                    self.weight_updater.update_weights_from_distributed,
                ),
                (
                    UpdateWeightsFromTensorReqInput,
                    self.weight_updater.update_weights_from_tensor,
                ),
                (
                    UpdateWeightsFromIPCReqInput,
                    self.weight_updater.update_weights_from_ipc,
                ),
                (
                    UpdateWeightVersionReqInput,
                    self.handle_update_weight_version,
                ),
                (
                    GetWeightsByNameReqInput,
                    self.weight_updater.get_weights_by_name,
                ),
                (
                    ReleaseMemoryOccupationReqInput,
                    self.weight_updater.release_memory_occupation,
                ),
                (
                    ResumeMemoryOccupationReqInput,
                    self.weight_updater.resume_memory_occupation,
                ),
                (
                    CheckWeightsReqInput,
                    self.weight_updater.check_weights,
                ),
                (SlowDownReqInput, self.slow_down),
                (PdRoleSwitchReqInput, self.handle_pd_role_switch),
                (
                    ProfileReq,
                    lambda req: self.profiler_manager._profile(req),
                ),
                (FreezeGCReq, self.handle_freeze_gc),
                (ShutdownReq, self.handle_shutdown),
                (GetInternalStateReq, self.get_internal_state),
                (SetInternalStateReq, self.set_internal_state),
                (GetHiCacheL3LayoutReq, self.get_hicache_l3_cache_layout),
                (RpcReqInput, self.handle_rpc_request),
                (ExpertDistributionReq, self.expert_distribution_handle),
                (LoadLoRAAdapterReqInput, self.load_lora_adapter),
                (
                    LoadLoRAAdapterFromTensorsReqInput,
                    self.load_lora_adapter_from_tensors,
                ),
                (UnloadLoRAAdapterReqInput, self.unload_lora_adapter),
                (PauseGenerationReqInput, self.pause_generation),
                (ContinueGenerationReqInput, self.continue_generation),
                (ConfigureLoggingReq, self.configure_logging),
                (ScaleElasticEPReqInput, self.handle_scale_elastic_ep),
                (DumperControlReqInput, self.handle_dumper_control),
                (AddExternalCorpusReqInput, self.add_external_corpus),
                (
                    RemoveExternalCorpusReqInput,
                    self.remove_external_corpus,
                ),
                (
                    ListExternalCorporaReqInput,
                    self.list_external_corpora,
                ),
            ]
        )

    def get_init_info(self) -> Dict[str, Any]:
        """Return scheduler initialization info for handshake.

        This method provides the initialization info needed by the tokenizer manager
        and other components to verify the scheduler is ready.
        """
        result_dict = {
            "status": "ready",
            "max_total_num_tokens": self.max_total_num_tokens,
            "max_req_len": self.max_req_len,
            "max_req_input_len": self.max_req_input_len,
            "startup_time": self.startup_time,
        }

        if self.rust_server is not None:
            # The main process waits for this process's crash dump.
            result_dict["rust_server_pid"] = os.getpid()
        result_dict["hicache_object_layout"] = self._hicache_l3_layout()
        if (
            self.enable_unified_cache_external_linker
            and self.tree_cache.linker is not None
            and self.tree_cache.linker.cache_linker.supernode_domain is not None
        ):
            result_dict["supernode_domain"] = (
                self.tree_cache.linker.cache_linker.supernode_domain
            )

        # Reported only by a storage backend that owns a router source.
        if self.enable_hierarchical_cache and (
            hint_sources := self.tree_cache.storage_kv_hint_sources()
        ):
            result_dict["kv_hint_sources"] = hint_sources

        # A backend publishing its own residency needs a discoverable raw
        # event source (e.g. for Dynamo's in-process engine).
        if self.tree_cache.storage_kv_events_enabled:
            result_dict["kv_event_sources"] = (
                self.kv_events_publisher.local_kv_event_sources(
                    self.page_size * get_parallel().dcp_size
                )
            )
        return result_dict

    def release_host_resources(self) -> None:
        self.request_receiver.close()
        if self.uocr_runtime is not None:
            self.uocr_runtime.close()
        # Release pinned host buffers in userspace on graceful shutdown; see
        # HostKVCache.destroy. Called from run_scheduler_process's finally.
        if self.hisparse_coordinator is not None:
            self.hisparse_coordinator.destroy()
        self.tree_cache.release_host_resources()
        if self.decode_offload_manager is not None:
            self.decode_offload_manager.release_host_resources()
        if self.hbm_lender is not None:
            self.hbm_lender.close()
        destroy_global_experts_capturer()
        destroy_global_indexer_capturer()

        rank_consensus_checker.shutdown()

    def run_event_loop(self) -> None:
        """Run the scheduler's event loop.

        The event loop blocks until shutdown.
        """
        # Engine init (graph capture, warmups) is done; from here on any
        # Triton kernel device-load is a lazy first-use at serving time.
        triton_load_watch.install()
        triton_load_watch.mark_serving_started()

        if use_mlx():
            # MLX overlap uses mx.async_eval for CPU/GPU overlap,
            # not PyTorch MPS streams.
            self.metrics_reporter.start_scheduler_time_accounting()
            dispatch_event_loop(self)
            return

        if self.device == "cpu":
            self.schedule_stream.synchronize = lambda: None  # No-op for CPU
        elif (is_cuda() or _is_hip) and self.schedule_stream is not self.forward_stream:
            # CUDA/HIP streams come from a fixed round-robin pool. Redraw if this
            # stream aliases forward_stream, which would eliminate scheduler
            # overlap. Only CUDA/HIP streams expose a ``cuda_stream`` handle;
            # other accelerators (e.g. NPU/XPU) skip the alias check.
            if self._gpu_work_on_forward_stream():
                self.schedule_stream = self.forward_stream
            elif self.schedule_stream.cuda_stream == self.forward_stream.cuda_stream:
                self.schedule_stream = allocate_distinct_stream(
                    self.device_module, (self.forward_stream,)
                )
        # The global WAR barrier fences the scheduler's next shared-buffer write
        # on the previous forward's read of the unified memory pool.
        self._war_barrier_enabled = is_war_barrier_enabled()
        freeze_env_reads()
        with self.device_module.StreamContext(self.schedule_stream):
            self.metrics_reporter.start_scheduler_time_accounting()
            dispatch_event_loop(self)

    def _next_copy_done_event(self):
        events = self._copy_done_events
        if events is None:
            return self.device_module.Event()
        idx = self._copy_done_idx
        self._copy_done_idx = (idx + 1) & 3
        return events[idx]

    def _apply_war_barrier(self):
        # WAR: keep later schedule_stream writes behind this forward's shared reads.
        # Clearing matters: a phase that skips the publish then falls back to coarse.
        if not self._war_barrier_enabled:
            return
        runner = self.model_worker.last_shared_read_runner
        ev = runner.shared_read_done_event
        runner.shared_read_done_event = None
        if ev is not None and not envs.SGLANG_FORCE_COARSE_WAR_BARRIER.get():
            self.schedule_stream.wait_event(ev)
        else:
            _order_stream_after(
                self.schedule_stream, self.forward_stream, self._fwd_to_sched_event
            )

    def wait_for_launched_forward(self) -> None:
        """Order later schedule_stream work after every launched forward, not only
        after its shared reads; an in_place pause can leave one reading the weights."""
        if self.forward_stream is not self.schedule_stream:
            self.schedule_stream.wait_stream(self.forward_stream)

    def increment_scheduler_iterations(self) -> None:
        if get_observability().enable_metrics:
            self.metrics_collector.increment_scheduler_iterations()

    @DynamicGradMode()
    def event_loop_normal(self):
        """A normal scheduler loop."""
        while True:
            if self.gracefully_exit:
                break
            self.increment_scheduler_iterations()

            self.tick_elastic_scale()

            # Receive requests
            self.ingest_requests()
            if self.pause_state.paused:
                self._record_scheduler_state_for_paused_engine()
                continue

            # Get the next batch to run
            plan = self.get_next_batch_to_run(
                running_batch=self.running_batch, last_batch=self.last_batch
            )
            self.running_batch = plan.running_batch
            batch = plan.batch_to_run
            self.cur_batch_for_debug = batch

            # Launch the current batch
            if batch:
                result = self.run_batch(batch)
                self.process_batch_result(batch, result)
            else:
                # When the server is idle, do self-check and re-init some states.
                self._sched_idled = True
                self.on_idle()

            # Update last_batch
            self.last_batch = batch
            self.invariant_checker.run(CheckPhase.BUSY, batch)

    @DynamicGradMode()
    def event_loop_overlap(self):
        """A scheduler loop that overlaps the CPU processing and GPU computation."""
        self.enable_skip_finishing_decode = True

        def pop_and_process():
            # Process the results of the last batch
            step = self.inflight_steps.popleft()
            self.process_batch_result(step.batch, step.result)

        while True:
            if self.gracefully_exit:
                break
            self.increment_scheduler_iterations()

            self.tick_elastic_scale()

            # Receive requests
            self.ingest_requests()
            if self.pause_state.paused:
                self._record_scheduler_state_for_paused_engine()
                continue

            process_last_batch_early = self.should_process_last_batch_early(
                self.last_batch
            )
            if process_last_batch_early:
                pop_and_process()
                # Opportunistic flush at the early-processing sync boundary:
                # forward_stream is idle (prev forward drained, next not launched),
                # so `_flush`'s non-urgent guard compacts freely. Sync-free. A
                # failure propagates: a move that stopped midway leaves the pool's
                # page tables and ledger inconsistent.
                if self.enable_unified_memory:
                    self.token_to_kv_pool_allocator.flush_opportunistic()

            # Get the next batch to run
            plan = self.get_next_batch_to_run(
                running_batch=self.running_batch, last_batch=self.last_batch
            )
            self.running_batch = plan.running_batch
            batch = plan.batch_to_run
            self.cur_batch_for_debug = batch

            # Launch the current batch
            if batch:
                batch_result = self.run_batch(batch)
                # Fence result processing behind this forward's shared reads.
                self._apply_war_barrier()
                self.inflight_steps.push(InflightStep(batch.copy(), batch_result))
            else:
                self._sched_idled = True

            # Process the last batch
            if self.last_batch:
                if not process_last_batch_early:
                    pop_and_process()
            elif batch is None:
                # When the server is idle, do self-check and re-init some states
                self.on_idle()

            # Update last_batch
            self.last_batch = batch

            self.invariant_checker.run(CheckPhase.BUSY, batch)

    def should_process_last_batch_early(
        self, last_batch: Optional[ScheduleBatch]
    ) -> bool:
        """Whether to process the last result before scheduling the next batch,
        not after launching it, so the requests it finishes are never launched."""
        if last_batch is None:
            return False

        if last_batch.dllm_config is not None and needs_batch_result(last_batch):
            if self.enable_async_d2h_copy or not admit_continuing_batch(
                self.inflight_steps.oldest().result
            ):
                return True

        # A prefill's result goes early, for its TTFT. Under DP, is_extend_in_batch is
        # synced, so all ranks decide the same (no deadlock).
        if envs.SGLANG_DISABLE_OVERLAP_AFTER_PREFILL.get():
            if self.require_mlp_sync:
                last_batch_is_extend = last_batch.is_extend_in_batch
            else:
                last_batch_is_extend = last_batch.forward_mode.is_extend()
            if last_batch_is_extend:
                return True

        if decode_tracking_needs_sync(last_batch):
            return True

        # No sampling barrier hands the next sample this result's FSM or tokens.
        return (
            last_batch.grammar_needs_sync()
            or last_batch.custom_logit_processor_needs_sync(
                mixed_chunk=self.is_mixed_chunk
            )
        )

    def _sampling_barrier(self) -> Dict[Req, List[int]]:
        """Advance the grammar FSM over the queued results and return each custom
        logit processor request's pending output ids. Idempotent.

        The resolve has waited for each result's tokens, so a scheduler that
        opts in (_emits_output_at_grammar_barrier) also streams them from here.
        """
        emit_output = self._emits_output_at_grammar_barrier()
        pending_output_ids: Dict[Req, List[int]] = {}
        for step in self.inflight_steps:
            prev_batch, prev_result = step.batch, step.result
            mode = prev_batch.forward_mode
            # A prefill-only batch wrote placeholder tokens, not output ids.
            if prev_batch.is_prefill_only or not (mode.is_decode() or mode.is_extend()):
                continue
            processor_rows = [
                i
                for i, req in enumerate(prev_batch.reqs)
                if req.custom_logit_processor is not None and self.still_in_batch(req)
            ]
            # Nothing this sample reads: do not wait on the batch's copy.
            if not processor_rows and not prev_batch.has_grammar:
                continue
            output_ids = self.batch_result_processor.resolve_output_ids(
                prev_result, prev_batch
            )
            for i in processor_rows:
                pending_output_ids.setdefault(prev_batch.reqs[i], []).extend(
                    output_ids[i]
                )
            if emit_output:
                # The barrier runs under the forward stream; device work a streamer
                # does at stream time stays on the schedule stream, as at the retire.
                with self.device_module.StreamContext(self.schedule_stream):
                    self.batch_result_processor.emit_decode_output(
                        prev_result, prev_batch
                    )
        return pending_output_ids

    def _emits_output_at_grammar_barrier(self) -> bool:
        """Whether the sampling barrier also streams the queued results' output
        (emit_decode_output), instead of leaving it to process_batch_result.

        Off here. A subclass turns it on for a worker once nothing that runs
        between the barrier and process_batch_result, in the worker or in the
        scheduler, reads or withholds a request's finish state.
        """
        return False

    def ingest_requests(self, stop_at_pause: bool = False) -> List:
        """Receive and broadcast input, then dispatch queued requests in order.

        With stop_at_pause, retain the first pause and all following inputs
        until the caller reaches a scheduling boundary. Receiving and broadcasting
        continue each pass; all ranks retain the same suffix.

        The one place a new per-iteration input source belongs; the return
        value, held requests included, exists for the pipeline stages that
        relay requests onward.
        """
        if self.uocr_runtime is not None:
            # Document windows released while their predecessor's KV was freed.
            released = self.uocr_runtime.released
            for req in list(released):
                self._add_request_to_queue(req)
        local_reqs = []
        # Avoid re-enqueuing timeout aborts while dispatch is stopped at a pause.
        if (
            not self.pause_state.holds_inputs()
            and get_parallel().pp_rank == 0
            and get_parallel().attn_tp_rank == 0
            and get_parallel().attn_cp_rank == 0
        ):
            local_reqs = self._poll_timeout_aborts()
        recv_start_ns = time.monotonic_ns()
        received_reqs = self.request_receiver.recv_requests(local_reqs=local_reqs)
        recv_reqs = self.pause_state.take_inputs(
            received_reqs, stop_at_pause=stop_at_pause
        )

        if recv_reqs:
            # Count successful receive/broadcast time as active; empty polls stay idle.
            self.metrics_reporter.record_scheduler_active(recv_start_ns)
        track_held_pp_relay = (
            get_parallel().pp_size > 1
            and get_parallel().pp_rank == 0
            and self.mm_feature_receive_budget is not None
        )
        self._last_dispatched_req_ids = set() if track_held_pp_relay else None
        try:
            self.process_input_requests(recv_reqs)
            if track_held_pp_relay:
                return self._prepare_held_pp_relay_requests(
                    received_reqs, self._last_dispatched_req_ids
                )
            return received_reqs
        finally:
            self._last_dispatched_req_ids = None

    def _process_input_request(self, recv_req) -> None:
        # Before any early exit, so every request releases its CUDA IPC pool slot.
        for tokenized_req in self._tokenized_requests(recv_req):
            if tokenized_req.positional_embed_overrides is not None:
                tokenized_req.positional_embed_overrides.reconstruct(
                    get_device().gpu_id
                )

        pp_relay_states = None
        vmm_errors = None
        if self.mm_feature_receive_budget is not None:
            if get_parallel().pp_size > 1:
                pp_relay_states = self._snapshot_mm_inputs_for_pp_relay(recv_req)
            vmm_errors = self._materialize_cuda_vmm_inputs(recv_req)
            if pp_relay_states:
                pp_relay_states = self._capture_pp_relay_states(
                    pp_relay_states, vmm_errors
                )

        try:
            if (
                not isinstance(
                    recv_req,
                    (TokenizedGenerateReqInput, BatchTokenizedGenerateReqInput),
                )
                or is_health_check_generate_req(recv_req)
                or (vmm_errors is not None and any(vmm_errors))
            ):
                # Anything but a plain generate request is an ordering barrier.
                self._flush_linker_ingress_batch()

            # Skip health check when server is busy — ongoing requests already carry health info.
            if is_health_check_generate_req(recv_req) and not self.is_fully_idle(
                for_health_check=True
            ):
                self.return_health_check_ipcs.append(
                    getattr(recv_req, "http_worker_ipc", None)
                )
                return

            if vmm_errors is not None and any(vmm_errors):
                self._dispatch_tokenized_mm_requests(recv_req, vmm_errors)
                return

            output = self._request_dispatcher(recv_req)
            if output is None:
                output = self._rust_control_ack(recv_req)
            if output is not None:
                if get_parallel().pp_size > 1 and isinstance(
                    output, (ReleaseMemoryOccupationReqOutput, RpcReqOutput)
                ):
                    # Answered by the first stage once every stage has run it.
                    self._pp_pass_verdict(output, recv_req)
                else:
                    self.send_control_output(output, recv_req)
        finally:
            if pp_relay_states:
                # Build relay payloads after dispatch so turn-local mutations
                # (e.g. session BOS stripping) stay aligned with input_ids while
                # adjust_mm_offsets(copy_items=True) does not leak absolute offsets.
                for tokenized_req, relay_mm in self._build_pp_relay_mm_inputs(
                    pp_relay_states
                ):
                    tokenized_req.mm_inputs = relay_mm

    @scheduler_stage_method(SCHEDULER_STAGE_PROCESS_REQUESTS)
    def process_input_requests(self, recv_reqs: List):
        now = time.monotonic()
        self.session_controller.maybe_reap(now)

        linker = (
            self.tree_cache.linker
            if self.enable_unified_cache_external_linker
            else None
        )
        self._linker_ingress_pending = (
            [] if linker is not None and linker.supports_ingress_batching else None
        )
        # Every rank and pipeline stage releases and resumes the KV cache in
        # the same iteration, so each holds and dispatches the same inputs.
        inputs = (
            recv_reqs
            if self.kv_release_gate is None
            else self.kv_release_gate.admit(recv_reqs)
        )
        dispatched_ids = getattr(self, "_last_dispatched_req_ids", None)
        try:
            for recv_req in inputs:
                if dispatched_ids is not None:
                    dispatched_ids.add(id(recv_req))
                self._process_input_request(recv_req)
            self._flush_linker_ingress_batch()
        finally:
            self._linker_ingress_pending = None

        self.flush_wrapper.check_pending()
        self.checkpoint_manager.check_pending()
        if self.external_corpus_manager is not None:
            self.external_corpus_manager.check_pending_load()

        # A runtime PD role switch rebuilt the disaggregation structures for a new
        # role. The response has already been sent above; now break out of the
        # current (old-role) event loop so the supervisor can re-dispatch.
        if get_disagg().enable_pd_role_switch and self._event_loop_should_restart:
            self._event_loop_should_restart = False
            raise role_switch.PdRoleSwitchRestart()

    def send_abort_output(self, abort_req: AbortReq, req: Req) -> None:
        """Report a request the scheduler ends outside the output stream
        (aborted while queued, preempted, retracted or rejected)."""
        record_send(req, "abort")
        if self.rust_server is not None:
            # The zmq tokenizer socket is not consumed in Rust mode.
            self.rust_server.push_abort(abort_req, req)
        else:
            self.output_streamer.release_detokenize_state(req)
            self.ipc_channels.send_to_tokenizer.send_output(abort_req, req)

    # The control requests whose handlers return nothing: Python's
    # TokenizerManager fire-and-forgets them. The Rust frontend waits for one
    # reply per control request, so under it each gets a ControlAckOutput.
    _RUST_ACKED_CONTROL_REQUESTS = (
        PauseGenerationReqInput,
        ContinueGenerationReqInput,
        FreezeGCReq,
        ConfigureLoggingReq,
        CloseSessionReqInput,
    )

    def _rust_control_ack(self, recv_req):
        """The reply the Rust frontend waits for after a no-reply control
        handler ran; None for any other request, and under the Python frontend."""
        if not isinstance(recv_req, self._RUST_ACKED_CONTROL_REQUESTS):
            return None
        return ControlAckOutput() if self.rust_server is not None else None

    def send_control_output(self, output, recv_req) -> None:
        """Answer a control request, at dispatch or later (a deferred flush)."""
        if self.rust_server is not None:
            # Embedded Rust server: every control-request response goes
            # back through the egress ring (the zmq tokenizer socket is
            # not consumed); the Rust api_server shapes it per-endpoint.
            self.rust_server.push_control_output(recv_req, output)
        else:
            sender = self._elastic_control_sender()
            if sender is not None:
                from sglang.srt.managers.io_struct import (
                    ElasticControlOutput,
                )

                output = ElasticControlOutput(sender_dp_rank=sender, payload=output)
            self.ipc_channels.send_to_tokenizer.send_output(output, recv_req)

    @staticmethod
    def _elastic_control_sender() -> Optional[int]:
        """This rank's DP slot, where a shrink can narrow the control fan-out mid-call
        (shrinks need a single tokenizer)."""
        parallel = get_parallel()
        if (
            parallel.elastic_ep_initial_size is None
            or get_serving().tokenizer_worker_num != 1
        ):
            return None
        from sglang.srt.elastic_ep.topology import (
            attn_replica_size,
            physical_ep_rank_to_dp_rank,
        )

        return physical_ep_rank_to_dp_rank(
            parallel.tp_rank + parallel.ep_join_rank_offset, attn_replica_size()
        )

    @staticmethod
    def _tokenized_requests(recv_req):
        if isinstance(
            recv_req, (TokenizedGenerateReqInput, TokenizedEmbeddingReqInput)
        ):
            return (recv_req,)
        if isinstance(
            recv_req,
            (BatchTokenizedGenerateReqInput, BatchTokenizedEmbeddingReqInput),
        ):
            return tuple(recv_req)
        return ()

    def _snapshot_mm_inputs_for_pp_relay(self, recv_req):
        """Isolate ``mm_inputs`` on ``recv_req`` so PP stage-0 materialization
        keeps ``recv_req`` as the live dispatch envelope (preserving PP handoff
        fields such as ``pp_prefetch_ticketed`` and external-cache boundaries)
        while leaving a wire-compatible relay payload after dispatch."""
        snapshots = []
        for idx, tokenized_req in enumerate(self._tokenized_requests(recv_req)):
            mm_inputs = tokenized_req.mm_inputs
            if not isinstance(mm_inputs, MultimodalProcessorOutput):
                continue
            cloned_items = []
            for item in mm_inputs.mm_items:
                # copy.copy preserves _embedding_pool_lease outside struct fields.
                copied_item = copy.copy(item)
                copied_item.model_specific_data = dict(item.model_specific_data)
                cloned_items.append(copied_item)
            cloned_mm = msgspec.structs.replace(mm_inputs, mm_items=cloned_items)
            wrapper_lease = mm_inputs.__dict__.get("_embedding_pool_lease")
            if wrapper_lease is not None:
                cloned_mm.__dict__["_embedding_pool_lease"] = wrapper_lease
            tokenized_req.mm_inputs = cloned_mm
            # Hold only the wire-compatible envelope without raw items or leases.
            relay_template = msgspec.structs.replace(mm_inputs, mm_items=[])
            snapshots.append((idx, tokenized_req, relay_template))
        return snapshots

    @staticmethod
    def _capture_pp_relay_states(snapshots, vmm_errors: Optional[List[Optional[str]]]):
        """Capture materialized turn-local items before dispatch mutates ``local_mm``."""
        states = []
        for idx, tokenized_req, relay_template in snapshots:
            err = vmm_errors[idx] if vmm_errors is not None else None
            if err is not None:
                states.append((tokenized_req, relay_template, None, None, err))
                continue
            local_mm = tokenized_req.mm_inputs
            assert isinstance(local_mm, MultimodalInputs)
            states.append(
                (tokenized_req, relay_template, local_mm, list(local_mm.mm_items), None)
            )
        return states

    @staticmethod
    def _build_pp_relay_mm_inputs(states):
        """Build wire-compatible PP relay payloads from materialized turn-local items."""
        relay_pairs = []
        for tokenized_req, relay_template, local_mm, turn_local_items, err in states:
            if err is not None:
                relay_pairs.append((tokenized_req, MMInputsProcessError(err)))
                continue
            relay_items = [
                msgspec.structs.replace(
                    item,
                    feature=None,
                    precomputed_embeddings=None,
                    model_specific_data={
                        k: v
                        for k, v in item.model_specific_data.items()
                        if not isinstance(v, CudaIpcTensorTransportProxy)
                    },
                )
                for item in turn_local_items
            ]
            relay_pairs.append(
                (
                    tokenized_req,
                    msgspec.structs.replace(
                        relay_template,
                        mm_items=relay_items,
                        padded_input_ids=local_mm.padded_input_ids,
                    ),
                )
            )
        return relay_pairs

    @staticmethod
    def _copy_req_with_relay_mm_inputs(recv_req, relay_by_id: Dict[int, Any]):
        """Return a shallow request copy carrying wire-compatible relay ``mm_inputs``."""
        if isinstance(
            recv_req, (TokenizedGenerateReqInput, TokenizedEmbeddingReqInput)
        ):
            return msgspec.structs.replace(
                recv_req, mm_inputs=relay_by_id[id(recv_req)]
            )
        if isinstance(
            recv_req,
            (BatchTokenizedGenerateReqInput, BatchTokenizedEmbeddingReqInput),
        ):
            return msgspec.structs.replace(
                recv_req,
                batch=[
                    (
                        msgspec.structs.replace(sub, mm_inputs=relay_by_id[id(sub)])
                        if id(sub) in relay_by_id
                        else sub
                    )
                    for sub in recv_req.batch
                ],
            )
        return recv_req

    def _prepare_held_pp_relay_requests(
        self, received_reqs: List, dispatched_ids: Set[int]
    ) -> List:
        """Materialize PP0 requests held behind a pause/gate before relaying them so
        failures propagate as ``MMInputsProcessError`` and raw proxies are not sent."""
        if all(id(req) in dispatched_ids for req in received_reqs):
            return received_reqs
        relay_reqs = []
        for req in received_reqs:
            if id(req) in dispatched_ids:
                relay_reqs.append(req)
                continue
            snapshots = self._snapshot_mm_inputs_for_pp_relay(req)
            if not snapshots:
                relay_reqs.append(req)
                continue
            vmm_errors = self._materialize_cuda_vmm_inputs(req)
            states = self._capture_pp_relay_states(snapshots, vmm_errors)
            relay_pairs = self._build_pp_relay_mm_inputs(states)
            for tokenized_req, relay_mm in relay_pairs:
                if isinstance(relay_mm, MMInputsProcessError):
                    # Keep the same rejection on the held PP0 request for drain time.
                    tokenized_req.mm_inputs = relay_mm
            relay_by_id = {id(t_req): relay_mm for t_req, relay_mm in relay_pairs}
            relay_reqs.append(self._copy_req_with_relay_mm_inputs(req, relay_by_id))
        return relay_reqs

    def _vmm_error_consensus_groups(self) -> List:
        """CPU groups whose ranks share a request queue and must reject together."""
        groups: List = []
        dp_tp_group = getattr(self, "dp_tp_cpu_group", None)
        if dp_tp_group is not None:
            groups.append(dp_tp_group)
        # Under attention DP + CP (e.g. TP=4, DP=2, CP=2), dp_tp_cpu_group is
        # attn_tp_cpu_group (world_size=1), so CP peers need their own vote.
        attn_cp_group = getattr(self, "attn_cp_cpu_group", None)
        tp_cpu_group = getattr(self, "tp_cpu_group", None)
        if (
            attn_cp_group is not None
            and attn_cp_group is not dp_tp_group
            and dp_tp_group is not tp_cpu_group
        ):
            groups.append(attn_cp_group)
        return groups

    def _gather_group_vmm_errors(
        self, group, local_error: Optional[str]
    ) -> Optional[List[Optional[str]]]:
        world_size = torch.distributed.get_world_size(group=group)
        if world_size == 1:
            # all_gather_object still pickles and runs two collectives on a
            # one-rank group, on the scheduler thread for every multimodal request.
            return None
        # One fixed-size flag on every request; the object gather (two
        # collectives plus pickling) runs only when some rank failed.
        failed = int(local_error is not None)
        exchange = get_shm_exchange(group, kind="vmm_errors")
        if exchange is not None:
            any_failed = any(row[0] for row in exchange.allgather([failed]))
        else:
            flag = torch.tensor([failed], dtype=torch.int32)
            torch.distributed.all_reduce(
                flag, op=torch.distributed.ReduceOp.MAX, group=group
            )
            any_failed = bool(flag.item())
        if not any_failed:
            return [None] * world_size
        errors: List[Optional[str]] = [None] * world_size
        torch.distributed.all_gather_object(
            errors,
            local_error,
            group=group,
        )
        return errors

    def _gather_vmm_materialization_errors(
        self, local_error: Optional[str]
    ) -> List[Optional[str]]:
        if not (
            torch.distributed.is_available() and torch.distributed.is_initialized()
        ):
            return [local_error]
        groups = self._vmm_error_consensus_groups()
        if not groups:
            return [local_error]
        active_errors: Optional[List[Optional[str]]] = None
        propagated_error = local_error
        for group in groups:
            group_errors = self._gather_group_vmm_errors(group, propagated_error)
            if group_errors is None:
                continue
            active_errors = group_errors
            if propagated_error is None:
                first_err = next((e for e in group_errors if e is not None), None)
                if first_err is not None:
                    propagated_error = first_err
        return active_errors if active_errors is not None else [local_error]

    def _materialize_cuda_vmm_inputs(self, recv_req) -> Optional[List[Optional[str]]]:
        """Materialize each request and agree on failures across TP ranks."""
        tokenized_reqs = self._tokenized_requests(recv_req)
        if not tokenized_reqs:
            return None

        request_errors = []
        for tokenized_req in tokenized_reqs:
            # The request broadcast makes this skip consistent across ranks.
            if tokenized_req.mm_inputs is None:
                request_errors.append(None)
                continue
            if isinstance(tokenized_req.mm_inputs, MMInputsProcessError):
                request_errors.append(tokenized_req.mm_inputs.message)
                continue

            local_error = None
            try:
                if not isinstance(tokenized_req.mm_inputs, MultimodalInputs):
                    tokenized_req.mm_inputs = self.mm_feature_receive_budget.materialize(
                        tokenized_req.mm_inputs,
                        requires_mm_token_modalities=self.model_config.requires_mm_token_modalities,
                    )
            except Exception as error:
                local_error = f"{type(error).__name__}: {error}"

            rank_errors = self._gather_vmm_materialization_errors(local_error)
            failed_ranks = [
                rank for rank, error in enumerate(rank_errors) if error is not None
            ]
            if failed_ranks:
                details = "; ".join(
                    f"rank {rank}: {rank_errors[rank]}" for rank in failed_ranks
                )
                error_msg = f"Multimodal feature reconstruction failed ({details})"
                logger.error(error_msg)
                if isinstance(
                    tokenized_req.mm_inputs,
                    (MultimodalInputs, MultimodalProcessorOutput),
                ):
                    for item in tokenized_req.mm_inputs.mm_items:
                        item.release_transport_proxies()
                tokenized_req.mm_inputs = None
                request_errors.append(error_msg)
            else:
                request_errors.append(None)
        return request_errors

    def _dispatch_tokenized_mm_requests(
        self, recv_req, errors: List[Optional[str]]
    ) -> None:
        tokenized_reqs = self._tokenized_requests(recv_req)
        if len(tokenized_reqs) != len(errors):
            raise RuntimeError("VMM materialization results do not match requests")
        for tokenized_req, error in zip(tokenized_reqs, errors, strict=True):
            if isinstance(tokenized_req, TokenizedGenerateReqInput):
                self.handle_generate_request(tokenized_req, mm_input_error=error)
            elif isinstance(tokenized_req, TokenizedEmbeddingReqInput):
                self.handle_embedding_request(tokenized_req, mm_input_error=error)
            else:
                raise TypeError(
                    f"Unsupported tokenized request type: {type(tokenized_req).__name__}"
                )

    def init_profiler(self) -> None:
        self.profiler_manager = SchedulerProfilerManager(
            get_forward_ct=lambda: self.forward_ct,
        )

    def init_weight_updater(self) -> None:
        self.weight_updater = SchedulerWeightUpdaterManager(
            tp_worker=self.tp_worker,
            draft_worker=self.draft_worker,
            memory_saver_adapter=self.memory_saver_adapter,
            flush_cache=self.flush_cache,
            is_fully_idle=self.is_fully_idle,
            scheduler=self,
            metrics_collector=self.metrics_collector,
        )

    def init_checkpoint_manager(self) -> None:
        self.checkpoint_manager = SchedulerCheckpointManager(
            enable_memory_saver=get_exec().features.enable_memory_saver,
            offload_tags=self.weight_updater.offload_tags,
            is_engine_paused=lambda: self.pause_state.paused,
            is_fully_idle=self.is_fully_idle,
            release_memory_occupation=self.weight_updater.release_memory_occupation,
            resume_memory_occupation=self.weight_updater.resume_memory_occupation,
            all_gather_object=control_request_all_gather_object,
            send_output=self.send_control_output,
            pp_rank=get_parallel().pp_rank if get_parallel().pp_size > 1 else None,
        )

    def maybe_init_kv_release_gate(self) -> None:
        """Hold generation and embedding inputs while the KV cache is released."""
        self.kv_release_gate: Optional[KVReleaseGate] = None
        # Only the memory saver unmaps a released KV cache; without it the
        # inputs may run.
        if not get_exec().features.enable_memory_saver:
            return
        self.kv_release_gate = KVReleaseGate(
            offload_tags=self.weight_updater.offload_tags
        )

    def init_lora_drainer(self) -> None:
        if get_lora().lora_drain_wait_threshold > 0.0:
            self.lora_drainer = LoRADrainer(
                get_lora().max_device_loras,
                get_lora().lora_drain_wait_threshold,
            )
        else:
            self.lora_drainer = None

    def init_lora_overlap_loader(self) -> None:
        if self.enable_lora_overlap_loading:
            self.lora_overlap_loader = LoRAOverlapLoader(
                self.tp_worker.model_runner.lora_manager
            )

    def init_grammar_manager(self) -> None:
        self.grammar_manager = GrammarManager(self)

    def maybe_init_mm_feature_receive_budget(self) -> None:
        self.mm_feature_receive_budget = None
        gpu_budget_bytes = resolve_receive_feature_gpu_budget_bytes(
            get_mm().mm_feature_transport, envs.SGLANG_MM_FEATURE_CACHE_MB.get()
        )
        if gpu_budget_bytes is not None:
            self.mm_feature_receive_budget = ReceiveFeatureBudget(
                device_index=torch.cuda.current_device(),
                gpu_budget_bytes=gpu_budget_bytes,
            )
            # The error-consensus exchange is collective on first use: create it
            # here, where every rank is in step, so a failure shows at startup
            # instead of hanging the first multimodal request.
            for group in self._vmm_error_consensus_groups():
                get_shm_exchange(group, kind="vmm_errors")

    def maybe_init_scripted_scheduler_hook(self) -> None:
        if envs.SGLANG_TEST_SCRIPTED_RUNTIME.get():
            from sglang.test.scripted_runtime.scheduler_hook import (
                ScriptedSchedulerHook,
            )

            self.scripted_scheduler_hook = ScriptedSchedulerHook(
                scheduler=self,
                tokenizer_recv_proxy=self.ipc_channels.recv_from_tokenizer,
            )
        else:
            self.scripted_scheduler_hook = None

    def _hosts_rust_server(self) -> bool:
        """Whether this scheduler rank embeds the Rust server (rank 0 only) —
        and with it the server-process duties a Python ``TokenizerManager``
        would otherwise own (e.g. serving the PD KV bootstrap registry)."""
        return envs.SGLANG_RUST_SERVER.get() and (
            get_parallel().pp_rank == 0
            and get_parallel().attn_tp_rank == 0
            and get_parallel().attn_cp_rank == 0
        )

    def maybe_init_rust_server(self, port_args: PortArgs) -> None:
        """Start the embedded Rust server (rank 0) if ``SGLANG_RUST_SERVER`` is
        set, and point the ingress receiver at it. All the plumbing lives in
        ``RustServer`` (scheduler_components/rust_scheduler.py)."""

        hosts_listener = self._hosts_rust_server()
        # A collective: every rank takes part so the listener ranks learn
        # every other listener's address, for control-request fan-out.
        self.rust_server_endpoints = (
            self.get_rust_server_class().gather_server_endpoints(hosts_listener)
            if envs.SGLANG_RUST_SERVER.get()
            else []
        )
        # Also a collective: attention-DP listeners sharing one CPU mask split it.
        frontend_cpu_share = (
            self.get_rust_server_class().gather_frontend_cpu_share(hosts_listener)
            if envs.SGLANG_RUST_SERVER.get()
            else (0, 1)
        )
        if not hosts_listener:
            # Always define the attribute: init_output_streamer and the
            # process_input_requests hook read self.rust_server unconditionally.
            self.rust_server = None
            return

        rust_server = self.get_rust_server_class().launch(
            self, frontend_cpu_share=frontend_cpu_share
        )
        rust_server.install_sigterm_drain(
            notify=drain_notify_name(port_args.instance_id),
            hold_drain_end=self._holds_rust_drain_end(),
        )
        self.rust_server = rust_server
        # The rust server *is* the ingress source: SchedulerRequestReceiver
        # drains its request ring (rust_server_mode) instead of a zmq socket.
        self.recv_from_tokenizer = rust_server
        # The idle loop parks on the request ring in the server's wait_request,
        # only with --sleep-on-idle or the Python MM fallback.
        self.idle_sleeper = RustServerIdleSleeper(
            rust_server, can_empty_cache=lambda: not self.pause_state.paused
        )

    def dump_requests_before_crash(self) -> None:
        """The embedded Rust server's ``--crash-dump-folder`` dump, written
        before this process goes down (the Python ``TokenizerManager`` writes
        its own when the parent gets ``SIGQUIT``)."""
        if self.rust_server is not None:
            self.rust_server.dump_requests_before_crash()

    def _holds_rust_drain_end(self) -> bool:
        """Whether this listener's drain ends only once every attention-DP
        listener closed (``RustServer.on_drain_rows``): its ``ShutdownReq``
        stops every rank. The DP groups share their drain state through the
        MLP-sync gather of every step, which PP > 1 and
        ``SGLANG_SCHEDULER_SKIP_ALL_GATHER`` do not run."""
        parallel = get_parallel()
        if parallel.attn_dp_size == 1 or parallel.tp_rank != 0:
            return False
        if (
            parallel.dp_size == 1
            and len(self.rust_server_endpoints) == parallel.attn_dp_size
            and self.require_mlp_sync
            and not should_skip_scheduler_all_gather(parallel.num_dp_ranks)
            and parallel.pp_size == 1
            and MLP_SYNC_CARRIES_DRAIN_STATE
        ):
            return True
        logger.warning(
            "rust server: no per-step MLP-sync gather between the attention-DP "
            "listeners; DP rank 0's drain ends once its own listener closed, so "
            "the other DP listeners' last requests may be cut"
        )
        return False

    def get_prefill_adder_class(self) -> type[PrefillAdder]:
        return UocrPrefillAdder if self.uocr_runtime is not None else PrefillAdder

    def get_rust_server_class(self) -> type[RustServer]:
        return RustServer

    def rust_server_tokenizer_path(self) -> str:
        return get_serving().tokenizer_path

    def _target_model_runner(self) -> "ModelRunner":
        return self.tp_worker.model_runner

    def maybe_init_uocr_runtime(self) -> None:
        """Initialize Unlimited-OCR v2 split-document KV reuse and prefetch."""
        if not is_unlimited_ocr_v2(self.model_config.hf_config):
            return
        runner = self._target_model_runner()
        self.uocr_runtime = UocrSchedulerRuntime(
            tree_cache=self.tree_cache,
            crop_transfer=runner.model.crop_transfer,
            attn_backend=runner.attn_backend,
            early_embeddings=runner.model.early_embeddings,
            device=torch.device(runner.device),
            forward_stream=runner.forward_stream,
            tp_size=get_parallel().tp_size,
            decode_graph_io=lambda: resolve_uocr_decode_graph_io(
                runner.decode_cuda_graph_runner
            ),
            abort_windows=self._abort_uocr_doc_windows,
        )
        self.resolve_forward_inputs = self.uocr_runtime.resolve_forward_inputs

    def init_request_receiver(self) -> None:
        receiver_factory = SchedulerRequestReceiver
        if self.uocr_runtime is not None:
            receiver_factory = partial(
                self.uocr_runtime.create_request_receiver,
                parallel=get_parallel(),
                attn_dp_enabled=self.attn_dp_enabled,
                mm_feature_transport=get_mm().mm_feature_transport,
            )
        self.request_receiver = receiver_factory(
            recv_from_tokenizer=self.recv_from_tokenizer,
            recv_skipper=self.recv_skipper,
            input_blocker=self.input_blocker,
            mm_request_processor=MultimodalRequestProcessor.from_config(
                model_config=self.model_config,
                mm_receiver=self.mm_receiver,
            ),
            max_recv_per_poll=self.max_recv_per_poll,
            get_last_batch=lambda: self.last_batch,
            rust_server_mode=envs.SGLANG_RUST_SERVER.get(),
            scripted_scheduler_hook=self.scripted_scheduler_hook,
            scheduler_stage_metrics=self.scheduler_stage_metrics,
        )

    def init_dp_attn_adapter(self) -> None:
        self.dp_attn_adapter = SchedulerDPAttnAdapter(
            model_runner=self.tp_worker.model_runner,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            tree_cache=self.tree_cache,
            offload_tags=self.weight_updater.offload_tags,
            model_config=self.model_config,
            spec_algorithm=self.spec_algorithm,
            get_require_mlp_sync=lambda: self.require_mlp_sync,
            get_shutting_down=lambda: self.gracefully_exit,
            on_peer_shutdown=self.handle_peer_shutdown,
            **self.gc_controller.full_gc_vote_callbacks(),
            **self.profiler_manager.dp_decode_hold_callbacks(),
            **self._dp_drain_column_callbacks(),
        )

    def _dp_drain_column_callbacks(self) -> dict:
        """The listener drain state this rank gathers (``DPDrainColumn``), and
        on a listener-hosting rank what to do with every DP group's."""
        if self.rust_server is not None:
            return dict(
                get_drain_state=self.rust_server.drain_state,
                on_drain_rows=self.rust_server.on_drain_rows,
            )
        if envs.SGLANG_RUST_SERVER.get():
            return dict(get_drain_state=lambda: DRAIN_STATE_NO_LISTENER)
        return {}

    def _observed_storage(self):
        """The sub-pools the pool observers report: a unified pool's own
        storage, else the static pools described by their sizing."""
        global_tokens = self.max_total_num_tokens * self.kv_shard_widening
        if is_cp_sharded_padded():
            global_tokens = from_cp_sharded(global_tokens)
        return kv_storage_of(
            self.req_to_token_pool,
            self.token_to_kv_pool_allocator,
            shape=StaticPoolShape(
                has_window=self.is_hybrid_swa,
                has_state=self.is_hybrid_ssm,
                # Match the allocator and radix counters' logical units.
                token_capacity=global_tokens,
                full_tokens_per_layer=self.full_tokens_per_layer,
                swa_tokens_per_layer=self.swa_tokens_per_layer,
                window=self.sliding_window_size,
            ),
        )

    def window_token_capacities(self) -> Dict[str, int]:
        """Each window pool's token capacity by window name, as its usage gauges
        divide by; a draft's own window included."""
        return {
            usage.label: usage.capacity
            for usage in self._observed_storage().usage()
            if usage.metrics == "window"
        }

    def init_pool_stats_observer(self) -> None:
        self.pool_stats_observer = SchedulerPoolStatsObserver(
            tree_cache=self.tree_cache,
            storage=self._observed_storage(),
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            session_controller=self.session_controller,
            hisparse_coordinator=self.hisparse_coordinator,
            enable_hisparse=self.enable_hisparse,
        )

    def init_invariant_checker(self) -> None:
        self.invariant_checker = SchedulerInvariantChecker(
            page_size=self.logical_page_size,
            tree_cache=self.tree_cache,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            req_to_token_pool=self.req_to_token_pool,
            pool_stats_observer=self.pool_stats_observer,
            get_request_lists=self.request_lists,
            get_chunked_req=lambda: self.chunked_req,
            get_running_batches=lambda: (
                self.running_batch,
                *(self.running_mbs if get_parallel().pp_size > 1 else ()),
            ),
            get_pp_mbs=lambda: self.mbs if get_parallel().pp_size > 1 else (),
            # Hisparse pool counters diverge during host backup (see the
            # _get_swa_token_info clamp), and pending deferred KV releases hold
            # pages out of the allocator by design.
            get_skip_idle_pool_checks=lambda: (
                self.enable_hisparse
                or (
                    self.disaggregation_mode == DisaggregationMode.DECODE
                    and self.disagg_decode_transfer_queue.has_pending_deferred_releases()
                )
            ),
            scheduler_stage_metrics=self.scheduler_stage_metrics,
        )

    def init_gc_controller(self) -> None:
        """Freeze the heap when idle or every N batches; warn on heap growth and
        frozen garbage; with attention-DP gathers, run automatic full collections
        on every rank at once."""
        device = get_device()
        self.gc_controller = GCController(
            freeze_on_idle_secs=device.gc_freeze_on_idle_secs,
            freeze_after_batches=device.gc_freeze_after_batches,
            freeze_every_batches=device.gc_freeze_every_batches,
            sync_full_gc=not should_skip_scheduler_all_gather(
                get_parallel().num_dp_ranks
            ),
        )

    def init_rank_consensus_checker(self) -> None:
        groups = []
        if self.attn_cp_group is not None and self.attn_tp_group is not None:
            groups += [self.attn_cp_group, self.attn_tp_group]
        else:
            groups += [self.tp_group]
        if self.pp_group is not None:
            groups += [self.pp_group]
        rank_consensus_checker.configure(groups)

    def init_kv_event_lora_names(self) -> None:
        """Init the table that maps lora_id to adapter name for KV events."""
        self.kv_event_lora_names = KvEventLoraNames.from_lora_refs(
            get_lora().lora_paths
        )

    def init_kv_events_publisher(self) -> None:
        self.kv_events_publisher = SchedulerKvEventsPublisher(
            kv_events_config=get_observability().kv_events_config,
            tree_cache=self.tree_cache,
            send_metrics_from_scheduler=self.ipc_channels.send_metrics_from_scheduler,
            get_max_running_requests=self.get_max_running_requests,
            max_total_num_tokens=self.max_total_num_tokens,
            get_stats=lambda: self.metrics_reporter.stats,
            metrics_collector=self.metrics_collector,
            local_relay=self._hosts_rust_server()
            and get_serving().grpc_port is not None,
        )

    def init_load_publisher(self) -> None:
        # Router-facing load reporting; rank gating and no-op fallback live
        # inside the component. Same interval as the DP-balancing writer so
        # the two fire in phase and the load sink always reuses that snapshot
        # instead of walking the queues itself.
        self.load_publisher = SchedulerLoadPublisher(
            kv_events_config=get_observability().kv_events_config,
            load_publish_endpoint=get_observability().load_publish_endpoint,
            publish_interval=get_observability().load_snapshot_publish_interval,
        )

    def init_load_inquirer(self) -> None:
        self.total_prefill_uncached_tokens = 0
        self.total_prefill_attention_pairs = 0
        self.total_prefill_busy_us = 0
        self.total_prefill_steps = 0
        self.decode_moment_totals: list[float] = [0.0] * 6
        # The gang's decode moments [n, ΣB, Σt, ΣB², ΣB·t] (_record_gang_step);
        # they stay zero on every rank but DP gather slot 0.
        self.decode_moment_gang_totals: list[float] = [0.0] * 5
        self._prev_gang_launch: Optional[Tuple[int, float]] = None
        # Launches in a row whose batch carried a gang batch.
        self._gang_decode_run = 0
        self._prev_step: Optional[Tuple[int, float, bool]] = None
        self._prev_prefill_end_ts: Optional[float] = None
        self._sched_idled = False
        global_tokens = self.max_total_num_tokens * self.kv_shard_widening
        if is_cp_sharded_padded():
            global_tokens = from_cp_sharded(global_tokens)
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        self.load_inquirer = SchedulerLoadInquirer(
            # The worker reports logical DCP capacity; add KV shard widening.
            max_total_num_tokens=global_tokens,
            get_max_running_requests=self.get_max_running_requests,
            pool_stats_observer=self.pool_stats_observer,
            tp_worker=self.tp_worker,
            draft_worker=self.draft_worker,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            spec_algorithm=self.spec_algorithm,
            get_running_batch=lambda: self.running_batch,
            get_waiting_queue=lambda: self.waiting_queue,
            waiting_queue_prefix_matched=lambda: (
                self.schedule_planner.waiting_queue_prefix_matched(self.waiting_queue)
            ),
            get_recent_cache_hit_rate=lambda: (
                self.metrics_reporter.recent_cache_hit_rate
            ),
            get_stats=lambda: self.metrics_reporter.stats,
            get_chunked_req=lambda: self.chunked_req,
            get_request_lists=self.request_lists,
            get_disagg_decode_prealloc_queue=lambda: self.disagg_decode_prealloc_queue,
            get_disagg_prefill_bootstrap_queue=lambda: (
                self.disagg_prefill_bootstrap_queue
            ),
            get_spec_total_num_accept_tokens=lambda: (
                self.metrics_reporter.spec_total_num_accept_tokens
            ),
            get_spec_total_num_forward_ct=lambda: (
                self.metrics_reporter.spec_total_num_forward_ct
            ),
            get_total_prefill_uncached_tokens=lambda: (
                self.total_prefill_uncached_tokens
            ),
            get_total_prefill_attention_pairs=lambda: (
                self.total_prefill_attention_pairs
            ),
            get_total_prefill_busy_us=lambda: self.total_prefill_busy_us,
            get_total_prefill_steps=lambda: self.total_prefill_steps,
            get_decode_moment_totals=lambda: self.decode_moment_totals,
            get_decode_moment_gang_totals=lambda: self.decode_moment_gang_totals,
            get_waiting_storage_span=self.tree_cache.waiting_storage_span,
            # The embedded Rust listener counts its generations as it drains
            # them; the receiver counts a TokenizerManager's.
            get_received=lambda: (
                self.rust_server.received
                if self.rust_server is not None
                else self.request_receiver.received
            ),
            get_storage_metrics_collector=lambda: (
                self.tree_cache.storage_metrics_collector
            ),
            get_gpu_cache_eviction_age_s=getattr(
                self.tree_cache, "gpu_cache_eviction_age_s", None
            ),
            get_prefetch_load_stats=(
                self.tree_cache.get_prefetch_load_stats
                if isinstance(self.tree_cache, UnifiedRadixCache)
                else None
            ),
        )

    def init_kv_weight_version_tracker(self) -> None:
        self.kv_weight_version_tracker = KvWeightVersionTracker.maybe_create(
            server_args=self.server_args,
            model_config=self.model_config,
            allocator=self.token_to_kv_pool_allocator,
            req_to_token_pool=self.req_to_token_pool,
        )

    def init_output_streamer(self) -> None:
        self.output_streamer = self.get_output_streamer_class()(
            send_to_detokenizer=self.ipc_channels.send_to_detokenizer,
            tree_cache=self.tree_cache,
            server_args=self.server_args,
            is_generation=self.is_generation,
            spec_algorithm=self.spec_algorithm,
            skip_tokenizer_init=self.skip_tokenizer_init,
            enable_hicache_storage=lambda: (
                self.enable_hicache_storage or self.enable_lmcache
            ),
            rust_server=self.rust_server,
            uocr_runtime=self.uocr_runtime,
        )

    def get_output_streamer_class(self) -> type[SchedulerOutputStreamer]:
        return SchedulerOutputStreamer

    def init_deferred_responses(self) -> None:
        self.deferred_responses = DeferredResponses(
            output_streamer=self.output_streamer,
            request_retirer=self.request_retirer,
            send_abort=lambda req, finished_reason: self.send_abort_output(
                make_abort_req(req, finished_reason=finished_reason), req
            ),
        )

    def defer_response(self, req: Req, completion: ResponseCompletion) -> None:
        """Hold a finished response until completion; see deferred_output."""
        self.deferred_responses.defer(req, completion)

    def init_beam_coordinator(self) -> None:
        self.beam_coordinator = BeamCoordinator(
            model_config=self.model_config,
            spec_algorithm=self.spec_algorithm,
            dllm_enabled=self.dllm_config is not None,
            max_req_len=self.max_req_len,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            tree_cache=self.tree_cache,
            future_map=self.future_map,
        )

    def init_request_retirer(self) -> None:
        self.request_retirer = RequestRetirer(
            tree_cache=self.tree_cache,
            beam_coordinator=self.beam_coordinator,
            hisparse_coordinator=self.hisparse_coordinator,
            uocr_runtime=self.uocr_runtime,
            sampling_params_pool=self.sampling_params_pool,
            send_abort_output=self.send_abort_output,
            stream_output=self.output_streamer.stream_output,
        )

    def maybe_wire_uniboost_gamma_ada(self) -> None:
        # gamma-Ada records the latency of every request that ends.
        if self.schedule_planner.uniboost_gamma_ada is not None:
            self.request_retirer.release_observer = (
                self.schedule_planner.uniboost_gamma_ada.record_finish
            )

    def maybe_init_decode_offload_manager(self) -> None:
        self.decode_offload_manager = None
        if decode_offloads_kvcache():
            self.decode_offload_manager = DecodeKVCacheOffloadManager(
                req_to_token_pool=self.req_to_token_pool,
                token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
                tp_group=self.dp_tp_cpu_group,
                tree_cache=self.tree_cache,
                request_retirer=self.request_retirer,
            )

    def maybe_init_hbm_lender(self) -> None:
        self.hbm_lender = None
        if size := lender_hbm_segment_size():
            self.hbm_lender = MooncakeHbmLender(
                size=size,
                device=torch.cuda.current_device(),
                tp_rank=get_parallel().attn_tp_rank,
                mem_fraction_static=get_schedule().mem_fraction_static,
            )

    def init_batch_result_processor(self) -> None:
        """Wire result processing to the scheduler's completion and release hooks."""
        self.batch_result_processor = SchedulerBatchResultProcessor(
            is_generation=self.is_generation,
            model_config=self.model_config,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            tree_cache=self.tree_cache,
            hisparse_coordinator=self.hisparse_coordinator,
            req_to_token_pool=self.req_to_token_pool,
            kv_weight_version_tracker=self.kv_weight_version_tracker,
            decode_offload_manager=self.decode_offload_manager,
            metrics_collector=self.metrics_collector,
            metrics_reporter=self.metrics_reporter,
            draft_worker=self.draft_worker,
            model_worker=self.model_worker,
            logprob_result_processor=SchedulerLogprobResultProcessor(
                model_config=self.model_config
            ),
            output_streamer=self.output_streamer,
            beam_coordinator=self.beam_coordinator,
            request_retirer=self.request_retirer,
            abort_request=self.abort_request,
            uocr_runtime=self.uocr_runtime,
            prefill_launched_reqs=self.prefill_launched_reqs,
            still_in_batch=self.still_in_batch,
        )

    def init_internal_state(self) -> None:
        self.internal_state = SchedulerInternalStateController(
            scheduler=self,
            record_step_time=RECORD_STEP_TIME,
        )

    # =============================================================================
    # SLA (Service Level Agreement) Constrained Dynamic Batching
    # =============================================================================
    #
    # Reference:
    #     Pang, Li, and Wang. "Optimizing LLM Inference Throughput via Memory-aware
    #     and SLA-constrained Dynamic Batching", arXiv:2503.05248, 2025.
    #
    # Theoretical background:
    #     Throughput Phi(t) is monotonically increasing with batch size b_t
    #     but with diminishing marginal returns (concave: dPhi/db_t > 0,
    #     d^2Phi/db_t^2 < 0). Decoding latency D(b_t) grows linearly with b_t.
    #     Memory consumption M(b_t) scales linearly with both batch size and
    #     sequence length due to KV cache overheads.
    #
    #     The online optimization problem at each scheduling step is:
    #         max_{b_t}  Phi(t) = E[ T * lambda(t) / (tau_step(b_t) * n(b_t)) ]
    #         s.t.  P(M(b_t) > M_max) <= epsilon_M     (memory soft constraint)
    #               D(b_t) - D_SLA <= epsilon_D          (SLA hard constraint)
    #               b_t in Z+
    #
    #     The optimal batch size is:
    #         b* = min{ b_mem, b_SLA }
    #     where b_mem is the memory-bounded batch size and
    #     b_SLA is the latency-bounded batch size.
    #
    # Core algorithm:
    #     Maintains a dynamic search space [b_low, b_high] and uses a binary-search-
    #     like feedback mechanism with parameters alpha (interval width) and
    #     delta (corrective step size) to keep decode latency within the target
    #     SLA range [D_SLA - epsilon_D, D_SLA + epsilon_D].
    # =============================================================================

    # History tracking constants
    SLA_LATENCY_HISTORY_MAXLEN = 100
    SLA_BATCH_HISTORY_MAXLEN = 100
    SLA_MIN_HISTORY_SAMPLES = 3
    SLA_COLD_START_MIN_SAMPLES = 1

    # Interval expansion constants
    SLA_INTERVAL_MIN_MULTIPLIER = 2
    SLA_INTERVAL_EXPAND_MULTIPLIER = 4

    # Latency adjustment factors
    SLA_SHRINK_FACTOR = 0.8
    SLA_AGGRESSIVE_GROWTH_THRESHOLD = 0.5
    SLA_MAX_GROWTH_FACTOR = 1.5
    SLA_BASE_GROWTH_FACTOR = 1.0
    SLA_WEIGHTED_LOW_FACTOR = 0.3
    SLA_WEIGHTED_HIGH_FACTOR = 0.7

    # Memory safety constants
    SLA_MEMORY_SAFETY_FACTOR = 0.8
    SLA_MAX_TOKENS_MULTIPLIER = 2
    SLA_MIN_TOKENS_PER_REQ = 1

    # Smoothing and tuning constants
    SLA_DEFAULT_MAX_CHANGE = 30
    SLA_ALPHA_DIVISOR = 2
    SLA_BOUNDARY_BUFFER = 1
    SLA_MIN_BATCH_SIZE = 1

    # Token ratio adjustment constant
    SLA_TOKEN_RATIO_BOOST = 1.2

    def init_sla_constraint(self):
        """Initialize SLA-constrained dynamic batching state.

        Loads hyper-parameters from server_args corresponding to the paper's
        notation:
            - sla_latency  -> D_SLA (target decode latency)
            - sla_epsilon  -> epsilon_D (SLA tolerance / absolute error)
            - sla_alpha    -> alpha (minimum search-interval width)
            - sla_sigma    -> delta (conservative corrective step size)
            - batch_size_lower / batch_size_upper -> B_min / B_max

        Initializes the search space [batch_lower_bound, batch_upper_bound],
        latency history dequeues, and tracking variables for the online
        SLA-constrained dynamic batching algorithm in the paper.

        Returns immediately if enable_sla_constraint is False.
        """
        self.enable_sla_constraint = getattr(
            self.server_args, "enable_sla_constraint", False
        )
        if not self.enable_sla_constraint:
            return

        # Load SLA parameters from server args
        self.sla_latency = self.server_args.sla_latency
        self.sla_epsilon = self.server_args.sla_epsilon
        self.sla_alpha = self.server_args.sla_alpha
        self.sla_sigma = self.server_args.sla_sigma
        self.sla_max_change = self.server_args.sla_max_change_per_step

        # Batch size bounds (with PP-aware limits)
        self.batch_lower_bound = self.server_args.batch_size_lower
        pp_max_micro_batch = get_parallel().pp_max_micro_batch_size
        self.batch_upper_bound = min(
            self.server_args.batch_size_upper,
            self.max_running_requests,
            pp_max_micro_batch if get_parallel().pp_size > 1 else float("inf"),
        )
        self.sla_pp_max_limit = pp_max_micro_batch if get_parallel().pp_size > 1 else None

        # Ensure a minimum interval between lower and upper bounds
        min_interval_size = self.sla_alpha * self.SLA_INTERVAL_MIN_MULTIPLIER
        if self.batch_upper_bound <= self.batch_lower_bound + min_interval_size:
            self.batch_upper_bound = self.batch_lower_bound + min_interval_size

        # SLA latency bounds
        self.sla_low = self.sla_latency - self.sla_epsilon
        self.sla_high = self.sla_latency + self.sla_epsilon

        # History tracking for statistics
        self.latency_history = deque(maxlen=self.SLA_LATENCY_HISTORY_MAXLEN)
        self.batch_history = deque(maxlen=self.SLA_BATCH_HISTORY_MAXLEN)

        # Batch timing tracking
        self.current_batch_start_time = None
        self.current_decode_batch_size = 0
        self._prev_effective_max_running = self.max_running_requests

        # Growth rate and memory parameters
        self.sla_max_growth_rate = getattr(self.server_args, "sla_max_growth_rate", 1.2)
        self.sla_avg_tokens_per_req = getattr(
            self.server_args, "sla_avg_tokens_per_req", 50
        )

        logger.info(
            f"SLA constraint enabled: target={self.sla_latency}s, "
            f"epsilon={self.sla_epsilon}, "
            f"bounds=[{self.batch_lower_bound}, {self.batch_upper_bound}]"
        )

    def _get_recent_stats(self) -> Tuple[float, float]:
        """Calculate recent average decode latency D(b_t) and average batch size.

        Returns the statistics required by the SLA algorithm to
        determine whether the current latency is above, below, or within
        the target SLA range [D_SLA - epsilon_D, D_SLA + epsilon_D].
        """
        if (
            len(self.batch_history) < self.SLA_MIN_HISTORY_SAMPLES
            or len(self.latency_history) < self.SLA_MIN_HISTORY_SAMPLES
        ):
            return 0.0, self.batch_lower_bound

        avg_latency = sum(self.latency_history) / len(self.latency_history)
        avg_batch = sum(self.batch_history) / len(self.batch_history)
        return avg_latency, avg_batch

    def _update_sla_bounds(self) -> int:
        """Update batch size bounds based on SLA latency constraints.

        Implements the online SLA-constrained dynamic batching algorithm from the paper:
        "Optimizing LLM Inference Throughput via Memory-aware and
        SLA-constrained Dynamic Batching" (Pang et al., 2025).

        The algorithm maintains a dynamic search space [b_low, b_high] and
        adjusts it based on recent average decode latency D(b_t) relative
        to the SLA target D_SLA with tolerance epsilon_D:
            - High latency (D > D_SLA + epsilon_D): shrink upper bound
              aggressively to restore SLA compliance.
            - Low latency (D < D_SLA - epsilon_D): expand bounds to improve
              GPU utilization, with aggressive or conservative growth.
            - Within SLA range: fine-tune by tightening boundaries around
              the current average batch size.

        The optimal batch size is b* = min{b_mem, b_SLA}, where b_mem is
        obtained from _get_memory_limited_batch_size() and b_SLA is the
        value returned by this method.

        Returns:
            int: Recommended maximum batch size b_SLA for the next decode step.
        """
        if len(self.latency_history) < self.SLA_COLD_START_MIN_SAMPLES:
            return self.max_running_requests

        avg_latency, avg_batch = self._get_recent_stats()
        memory_limited_bs = self._get_memory_limited_batch_size()
        current_decode_bs = self.current_decode_batch_size

        avg_batch = max(avg_batch, self.server_args.batch_size_lower)

        # Adjust bounds based on latency
        if avg_latency > self.sla_high:
            # High latency: aggressive shrink to quickly restore SLA
            self.batch_upper_bound = max(
                int(avg_batch * self.SLA_SHRINK_FACTOR),
                self.batch_lower_bound + self.sla_alpha,
                current_decode_bs,
            )
            self.batch_lower_bound = max(
                self.batch_lower_bound
                - self.sla_sigma * self.SLA_INTERVAL_MIN_MULTIPLIER,
                self.server_args.batch_size_lower,
            )
        elif avg_latency < self.sla_low:
            # Low latency: expand batch size to improve GPU utilization
            gap_ratio = (self.sla_low - avg_latency) / self.sla_latency

            if gap_ratio > self.SLA_AGGRESSIVE_GROWTH_THRESHOLD:
                # Aggressive growth: latency is well below target, plenty of headroom
                growth_factor = min(
                    self.SLA_MAX_GROWTH_FACTOR, self.SLA_BASE_GROWTH_FACTOR + gap_ratio
                )
                self.batch_lower_bound = min(
                    int(avg_batch * growth_factor),
                    self.batch_upper_bound - self.sla_alpha,
                )
                self.batch_upper_bound = min(
                    int(self.batch_upper_bound * self.sla_max_growth_rate),
                    memory_limited_bs,
                )
            else:
                # Conservative linear growth
                target_lower = min(
                    int(avg_batch), self.batch_upper_bound - self.sla_alpha
                )
                self.batch_lower_bound = max(
                    target_lower, self.server_args.batch_size_lower
                )
                self.batch_upper_bound = min(
                    self.batch_upper_bound + self.sla_sigma, self.max_running_requests
                )

            # Ensure valid interval
            if self.batch_upper_bound <= self.batch_lower_bound + self.sla_alpha:
                self.batch_upper_bound = (
                    self.batch_lower_bound
                    + self.sla_alpha * self.SLA_INTERVAL_EXPAND_MULTIPLIER
                )
        else:
            # Within SLA range: fine-tune, tightening boundaries around current average batch size
            alpha_adj = self.sla_alpha // self.SLA_ALPHA_DIVISOR
            self.batch_upper_bound = min(
                int(avg_batch) + alpha_adj, self.max_running_requests
            )
            self.batch_lower_bound = max(
                int(avg_batch) - alpha_adj, self.server_args.batch_size_lower
            )

        # Apply hard constraints: memory limit, max running requests, min batch size
        self.batch_upper_bound = min(
            self.batch_upper_bound, memory_limited_bs, self.max_running_requests
        )
        self.batch_lower_bound = max(
            min(
                self.batch_lower_bound,
                self.batch_upper_bound - self.SLA_BOUNDARY_BUFFER,
            ),
            self.server_args.batch_size_lower,
            self.SLA_MIN_BATCH_SIZE,
        )

        # Weighted average toward upper bound to improve GPU utilization
        new_batch_size = int(
            self.batch_lower_bound * self.SLA_WEIGHTED_LOW_FACTOR
            + self.batch_upper_bound * self.SLA_WEIGHTED_HIGH_FACTOR
        )
        new_batch_size = max(new_batch_size, min(current_decode_bs, memory_limited_bs))
        new_batch_size = min(new_batch_size, memory_limited_bs)

        # Smooth with max change limit to prevent violent oscillation between boundaries
        prev = getattr(self, "_prev_effective_max_running", new_batch_size)
        max_change = getattr(self, "sla_max_change", self.SLA_DEFAULT_MAX_CHANGE)
        new_batch_size = max(prev - max_change, min(new_batch_size, prev + max_change))
        self._prev_effective_max_running = new_batch_size

        # Debug logging
        if get_parallel().tp_rank == 0 and self.metrics_reporter.enable_metrics:
            gap_pct = ((self.sla_latency - avg_latency) / self.sla_latency) * 100
            logger.info(
                f"[SLA-Update] latency={avg_latency:.4f}s, target={self.sla_latency}s, "
                f"gap={gap_pct:.1f}%, "
                f"bounds=[{self.batch_lower_bound}, {self.batch_upper_bound}], "
                f"final={new_batch_size}"
            )

        return new_batch_size

    def _get_memory_limited_batch_size(self) -> int:
        """Calculate the memory-bounded maximum batch size b_mem.

        Estimates the maximum safe batch size based on available KV cache
        memory. Corresponds to the memory constraint P(M(b_t) > M_max) <= epsilon_M
        in the paper, using a conservative safety margin to prevent OOM.

        Returns:
            int: Maximum batch size b_mem limited by available token pool size.
        """
        available_tokens = self.req_to_token_pool.available_size()
        avg_tokens_per_req = self.sla_avg_tokens_per_req

        # Conservative memory estimation: account for safety margin
        safe_available = int(available_tokens * self.SLA_MEMORY_SAFETY_FACTOR)

        max_by_memory = int(
            safe_available / max(avg_tokens_per_req, self.SLA_MIN_TOKENS_PER_REQ)
        )

        max_by_memory = min(max_by_memory, self.server_args.batch_size_upper)

        return max(
            self.server_args.batch_size_lower,
            min(max_by_memory, self.max_running_requests),
        )

    def get_num_allocatable_reqs_sla(
        self, running_bs: int, max_running_reqs: int
    ) -> int:
        """Calculate the number of allocatable requests considering SLA constraints.

        Together with _get_memory_limited_batch_size(), this forms a "double guardrail"
        memory safety mechanism, ensuring the optimal batch size b* = min{b_mem, b_SLA}
        never exceeds either the latency SLA bound or the real-time memory capacity.

        Args:
            running_bs (int): Current number of running requests (batch size).
            max_running_reqs (int): Maximum allowed running requests.

        Returns:
            int: Number of additional requests that can be allocated, clamped to non-negative.
        """
        # Base calculation: in PP mode both microbatch and max_running_reqs limits must be satisfied
        if get_parallel().pp_size > 1:
            base_limit = get_parallel().pp_max_micro_batch_size
            effective_limit = min(base_limit, max_running_reqs)
            res = effective_limit - running_bs
        else:
            res = max_running_reqs - running_bs

        # Real-time memory hard constraint: cannot exceed current available token slots
        available_tokens = self.req_to_token_pool.available_size()
        min_tokens_per_req = self.sla_avg_tokens_per_req
        max_new_by_memory = available_tokens // min_tokens_per_req

        res = min(res, max_new_by_memory)
        # Prevent negative values
        return max(0, res)

    def init_req_max_new_tokens(self, req):
        # PD prefill never decodes: budget the single handoff token and, for a
        # causal prompt, return before the clamps, which could only lower it to a
        # dummy prefill-only 0. Constant output: every PP rank must derive the
        # same sampling_params (rank consensus hashes them).
        prefill_server = self.disaggregation_mode == DisaggregationMode.PREFILL
        # No decode takes a handoff from a request prefill answers alone,
        # so it keeps the budget it asked for.
        answered_alone = (
            prefill_server
            and self._lacks_decode_peer(req)
            and req.sampling_params.max_new_tokens in (0, 1)
        )
        prefill_handoff = prefill_server and not answered_alone
        if prefill_handoff:
            req.sampling_params.max_new_tokens = 1
            # min <= max invariant; EOS stays legal as the handoff token
            # unless the user set min_new_tokens.
            req.sampling_params.min_new_tokens = min(
                req.sampling_params.min_new_tokens, 1
            )
        # A block-bidirectional prompt is never split,
        # so it must fit the empty pool whole (priced below).
        if prefill_server and req.bidir_prefix_len < 0:
            return
        input_len = len(req.origin_input_ids)
        max_new_tokens = (
            req.sampling_params.max_new_tokens
            if req.sampling_params.max_new_tokens is not None
            else 1 << 30
        )
        if self.max_new_tokens_limit is not None and self.max_new_tokens_limit > 0:
            if max_new_tokens > self.max_new_tokens_limit:
                logger.warning(
                    f"Capping max_new_tokens of request {req.rid} to "
                    f"SGLANG_MAX_NEW_TOKENS_LIMIT={self.max_new_tokens_limit} "
                    f"(requested: {req.sampling_params.max_new_tokens})."
                )
            max_new_tokens = min(max_new_tokens, self.max_new_tokens_limit)

        context_max_new_tokens = self.max_req_len - input_len
        max_new_tokens = max(
            0,
            min(
                max_new_tokens,
                context_max_new_tokens,
            ),
        )
        # PrefillAdder reserves one page per shard; the allocator reserves one.
        # Subtract the other N - 1 pages to keep queue admission schedulable.
        token_capacity = (
            self.max_total_num_tokens * self.kv_shard_widening
            - self.page_size * (self.kv_shard_widening - 1)
        )
        # An allocator may own a wider logical page across DCP ranks.
        # Leave ordinary prompt rounding to that allocator.
        prompt_alignment = None
        if is_cp_sharded_padded():
            token_capacity = from_cp_sharded(token_capacity)
            # Reserve one logical page across the CP group.
            prompt_alignment = self.logical_page_size
            token_capacity -= self.logical_page_size - self.page_size
        retirement = window_retirement(
            shares_prefixes=self.tree_cache.supports_prefix_sharing()
        )
        requested = 1 if prefill_handoff else max_new_tokens
        # Price the full output before admission caps its estimate.
        blocks = (
            OutputBlocks.at_input(self.dllm_config, input_len)
            if self.dllm_config is not None
            else None
        )
        max_new_tokens = self.token_to_kv_pool_allocator.max_new_tokens_for_memory(
            input_tokens=input_len,
            max_new_tokens=blocks.span(requested) if blocks else requested,
            prompt_alignment=1 if blocks else prompt_alignment,
            token_capacity=token_capacity,
            sliding_window_size=self.sliding_window_size,
            # Admission never splits a block-bidirectional prompt: price it whole.
            chunk_size=None if req.bidir_prefix_len >= 0 else self.chunked_prefill_size,
            prefill_retire_lag=retirement.prefill_retire_lag,
            decode_retire_lag=retirement.decode_retire_lag,
            eviction_interval=retirement.eviction_interval,
            checkpoint_interval=self.tree_cache.window_checkpoint_interval(),
            reprefill_tail_tokens=self.tree_cache.window_reprefill_tail_tokens(),
            # Admission cuts a chunk on this alignment, so no smaller chunk runs.
            chunk_align=self.truncation_align_size,
            shares_prefixes=retirement.shares_prefixes,
        )
        if blocks is not None and max_new_tokens is not None:
            max_new_tokens = blocks.clip(requested=requested, available=max_new_tokens)
        if max_new_tokens is None or (prefill_handoff and max_new_tokens < 1):
            req.set_finish_with_abort(
                f"Request prompt and first dLLM block exceed the KV memory budget: input_len={input_len}."
                if blocks is not None
                else f"Request prompt exceeds the KV memory budget: input_len={input_len}."
            )
            max_new_tokens = 0

        req.sampling_params.max_new_tokens = max(0, max_new_tokens)
        # Clipping above can push max_new_tokens below min_new_tokens, which
        # would suppress EOS for the whole generation. Restore the invariant.
        if req.sampling_params.min_new_tokens > req.sampling_params.max_new_tokens:
            req.sampling_params.min_new_tokens = req.sampling_params.max_new_tokens

    def _process_and_broadcast_mm_inputs(
        self,
        raw_mm_inputs,
    ):
        """Materialize MultimodalInputs once on the entry rank and broadcast to others.

        Entry rank:
        - constructs MultimodalInputs.from_processor_output() once
        - broadcasts to other ranks in self.cpu_group (if world_size > 1)

        Non-entry ranks:
        - receive the object via broadcast (if world_size > 1)
        - otherwise (single-rank / no group) fall back to local from_processor_output

        Returns:
            MultimodalInputs | None

        Raises:
            _MultimodalInputProcessingError: The entry rank could not build the
                request's multimodal inputs. The same error is broadcast to all
                ranks before it is raised.
        """
        if raw_mm_inputs is None:
            return None

        group_world_size = 1
        try:
            if (
                torch.distributed.is_available()
                and torch.distributed.is_initialized()
                and self.dp_tp_cpu_group is not None
            ):
                group_world_size = torch.distributed.get_world_size(
                    group=self.dp_tp_cpu_group
                )
        except Exception as e:
            logger.warning(
                f"Failed to get world size in mm_inputs handling with {e}, fallback to 1."
            )

        # In case tp size > 1, all the Scheduler TP ranks runs the duplicated computing
        # process in CPU which occupies the main thread CPU cycle. This computing logic
        # merely needs to be run on TP0 and be broadcast to other TP ranks.
        # Since the Scheduler is single-threaded, any large CPU cost will impact
        # handling of other messages. For example, CPU hits 99.9% can significantly
        # increase the CUDA kernel launch time.
        result = None
        if self.dp_tp_group.rank_in_group == 0:
            try:
                result = _MultimodalInputBroadcast(
                    inputs=MultimodalInputs.from_processor_output(
                        raw_mm_inputs,
                        requires_mm_token_modalities=self.model_config.requires_mm_token_modalities,
                    )
                )
            except Exception as error:
                result = _MultimodalInputBroadcast(
                    error=(
                        "Multimodal input processing failed on the TP entry rank: "
                        f"{type(error).__name__}: {error}"
                    )
                )

            # Broadcast either the prepared inputs or the request-local error.
            if group_world_size > 1:
                obj_list = [result]
                torch.distributed.broadcast_object_list(
                    obj_list,
                    src=self.dp_tp_group.first_rank,
                    group=self.dp_tp_cpu_group,
                )
                result = obj_list[0]
        else:
            # Non-entry ranks: receive if group size > 1; otherwise materialize locally.
            if group_world_size > 1:
                obj_list = [None]
                torch.distributed.broadcast_object_list(
                    obj_list,
                    src=self.dp_tp_group.first_rank,
                    group=self.dp_tp_cpu_group,
                )
                result = obj_list[0]
            else:
                result = _MultimodalInputBroadcast(
                    inputs=MultimodalInputs.from_processor_output(
                        raw_mm_inputs,
                        requires_mm_token_modalities=self.model_config.requires_mm_token_modalities,
                    )
                )

        if result.error is not None:
            raise _MultimodalInputProcessingError(result.error)
        return result.inputs

    def _mm_cache_proof_page_size(self) -> int:
        """Only opt in where both reads and writes use the same local whole-page key."""
        if (
            self.model_config.hf_config.architectures
            != ["Qwen2_5_VLForConditionalGeneration"]
            or get_resolved_model_impl(self.model_config) != ModelImpl.SGLANG
        ):
            return 0
        tree = self.tree_cache
        if (
            type(tree) is not UnifiedRadixCache  # storage adapters may subclass it
            or tree.disable
            or tree.cache_controller is not None
            or tree.linker is not None
            or tree.is_swa_enabled
            or tree.is_mamba_enabled
            or tree.enable_session_radix_cache
        ):
            return 0
        if (
            get_observability().kv_events_config
            or not self.spec_algorithm.is_none()
            or get_disagg().disaggregation_mode != DisaggregationMode.NULL.value
            or get_disagg().enable_pd_role_switch
            or get_disagg().language_only
            or get_parallel().attn_cp_size != 1
        ):
            return 0
        return tree.page_size

    def _get_multimodal_inputs(self, mm_inputs):
        if isinstance(mm_inputs, MMInputsProcessError):
            raise _MultimodalInputProcessingError(mm_inputs.message)
        if isinstance(mm_inputs, MultimodalInputs):
            return mm_inputs

        if get_mm().enable_broadcast_mm_inputs_process:
            return self._process_and_broadcast_mm_inputs(mm_inputs)
        return MultimodalInputs.from_processor_output(
            mm_inputs,
            requires_mm_token_modalities=self.model_config.requires_mm_token_modalities,
        )

    @staticmethod
    def _try_apply_padded_mm_input_ids(recv_req, req, image_inputs) -> bool:
        """setup origin_input_ids with trying to reuse existing MultimodalInputs.padded_input_ids first,
        if absent, call pad_input_ids_func"""
        padded_input_ids = image_inputs.padded_input_ids
        if padded_input_ids is None or recv_req.input_ids is None:
            return False

        recv_input_len = len(recv_req.input_ids)
        if len(padded_input_ids) != recv_input_len:
            return False

        prefix_len = len(req.origin_input_ids) - recv_input_len
        if prefix_len < 0:
            return False

        padded_input_ids = array("q", padded_input_ids)
        if prefix_len == 0:
            req.origin_input_ids = padded_input_ids
        else:
            req.origin_input_ids = join_padded_mm_turn(
                req.origin_input_ids[:prefix_len], padded_input_ids, image_inputs
            )
        return True

    def _maybe_compute_mrope_positions(self, req) -> None:
        """Compute M-RoPE positions when they are missing (e.g. gRPC preprocessed path)."""
        if self._mm_processor is None:
            return
        mm = req.multimodal_inputs
        if mm is None or mm.mrope_positions is not None:
            return

        mrope_positions, mrope_position_delta = (
            self._mm_processor.compute_mrope_positions(
                req.origin_input_ids, mm.mm_items
            )
        )
        if mrope_positions is not None:
            mm.mrope_positions = mrope_positions
            mm.mrope_position_delta = mrope_position_delta

    def _record_kv_event_lora_name(self, req: Req, lora_name: Optional[str]) -> None:
        # Keyed by the final extra_key, so it must run after elastic namespacing.
        # The default event format namespaces only named LoRA keys, so a rank
        # that binds hinted storage keys to event IDs needs the name as well,
        # as does every shard describing pages for backend-owned events.
        if (
            self.kv_events_publisher.enable_kv_cache_events
            or self.kv_events_publisher.storage_publishes_kv_events
            or (
                req.kv_hints is not None
                and self.tree_cache.forwards_kv_hint_actions(req.kv_hints)
            )
        ) and self.tree_cache.supports_prefix_sharing():
            self.kv_event_lora_names.register(req, lora_name)

    def _maybe_namespace_elastic_radix_cache(self, req: Req) -> None:
        if (
            get_exec().moe.elastic_ep_backend is None
            or not self.tree_cache.supports_prefix_sharing()
        ):
            return

        from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager

        inst = ElasticEPStateManager.instance()
        if inst is None:
            return

        namespace = f"elastic_ep_size={ElasticEPStateManager.get_effective_ep_size()}"
        if req.extra_key:
            req.extra_key = f"{req.extra_key}|{namespace}"
        else:
            req.extra_key = namespace

        if self._last_logged_elastic_radix_namespace != namespace:
            self._last_logged_elastic_radix_namespace = namespace
            logger.debug(
                "[Elastic EP][scale] radix cache namespace is now %s",
                namespace,
            )

    def _maybe_clear_mm_inputs(self, batch: ScheduleBatch) -> None:
        for req in batch.reqs:
            if req.finished():
                self._release_mm_inputs(req)

    def _release_mm_inputs(self, req: Req) -> None:
        release_held_video_tail(req.rid)
        if not (mm_inputs := req.multimodal_inputs):
            return
        # For session requests, keep mm_inputs for the next request
        if req.session:
            if isinstance(req.finished_reason, FINISH_ABORT):
                req.release_mm_inputs_on_abort()
            else:
                # The session outlives the request; its EmbeddingPool slot must not.
                mm_inputs.offload_embedding_pool_views()
            return
        # For non-session requests, clear features and mm_inputs
        mm_inputs.release_features()
        req.multimodal_inputs = None

    def _create_generation_req(
        self, recv_req: TokenizedGenerateReqInput, *args, **kwargs
    ) -> Req:
        """Extension point for request-local state, including session requests."""
        return Req(*args, **kwargs)

    def handle_generate_request(
        self,
        recv_req: TokenizedGenerateReqInput,
        *,
        mm_input_error: Optional[str] = None,
    ):
        with ExitStack() as mm_cleanup:
            if isinstance(
                recv_req.mm_inputs, (MultimodalInputs, MultimodalProcessorOutput)
            ):
                for item in recv_req.mm_inputs.mm_items:
                    mm_cleanup.callback(item.release_transport_proxies)
            self._handle_generate_request(
                recv_req, mm_cleanup, mm_input_error=mm_input_error
            )

    def _handle_generate_request(
        self,
        recv_req: TokenizedGenerateReqInput,
        mm_cleanup: ExitStack,
        *,
        mm_input_error: Optional[str] = None,
    ):
        batch_ingress = self._can_batch_linker_ingress_request(recv_req)
        if not batch_ingress:
            self._flush_linker_ingress_batch()
        # Route: normal request / session request / session-not-found
        session_id = (
            recv_req.session_params.id if recv_req.session_params is not None else None
        )
        if recv_req.bootstrap_port is None:
            recv_req.bootstrap_port = get_disagg().disaggregation_bootstrap_port
        # Radix-native sessions use only the top-level session_id.
        radix_native_session = (
            recv_req.session_id is not None and self.enable_session_radix_cache
        )

        if session_id is None or radix_native_session:
            # Normal non-session request, or a radix-native session request
            if recv_req.input_embeds is not None:
                # Generate fake input_ids based on the length of input_embeds
                seq_length = len(recv_req.input_embeds)
                recv_req.input_ids = array("q", [1]) * seq_length

            is_beam = BeamCoordinator.request_beam_width(recv_req) > 1
            req = self._create_generation_req(
                recv_req,
                recv_req.rid,
                recv_req.input_text,
                recv_req.input_ids,
                recv_req.sampling_params,
                return_logprob=recv_req.return_logprob,
                top_logprobs_num=recv_req.top_logprobs_num,
                token_ids_logprob=recv_req.token_ids_logprob,
                return_sampling_mask=recv_req.return_sampling_mask,
                sampling_logprobs_mode=recv_req.sampling_logprobs_mode,
                return_flat_raw_top_logprobs=recv_req.return_flat_raw_top_logprobs,
                stream=recv_req.stream,
                lora_id=recv_req.lora_id,
                session_id=recv_req.session_id,
                input_embeds=recv_req.input_embeds,
                positional_embed_overrides=recv_req.positional_embed_overrides,
                token_type_ids=recv_req.token_type_ids,
                custom_logit_processor=recv_req.custom_logit_processor,
                bidir_prefix_len=recv_req.bidir_prefix_len,
                require_reasoning=recv_req.require_reasoning,
                initial_reasoning_state=recv_req.initial_reasoning_state,
                return_hidden_states=recv_req.return_hidden_states,
                return_routed_experts=recv_req.return_routed_experts,
                routed_experts_start_len=recv_req.routed_experts_start_len,
                return_indexer_topk=recv_req.return_indexer_topk,
                eos_token_ids=self.model_config.hf_eos_token_id,
                bootstrap_host=recv_req.bootstrap_host,
                bootstrap_port=recv_req.bootstrap_port,
                bootstrap_room=recv_req.bootstrap_room,
                disagg_mode=self.disaggregation_mode,
                routed_dp_rank=recv_req.routed_dp_rank,
                disagg_prefill_dp_rank=recv_req.disagg_prefill_dp_rank,
                kv_hints=recv_req.kv_hints,
                vocab_size=self.model_config.token_id_vocab_size,
                priority=recv_req.priority,
                metrics_collector=(
                    self.metrics_collector
                    if self.metrics_reporter.enable_metrics
                    else None
                ),
                routing_key=recv_req.routing_key,
                extra_key=recv_req.extra_key,
                cache_salt=recv_req.cache_salt,
                http_worker_ipc=recv_req.http_worker_ipc,
                dllm_config=self.dllm_config,
                time_stats=recv_req.time_stats,
                multi_item_delimiter_indices=recv_req.multi_item_delimiter_indices,
                token_indices_to_pool=recv_req.token_indices_to_pool,
                decision_layout=recv_req.decision_layout,
                filler_seed=recv_req.filler_seed,
            )
            req.tokenizer = self.tokenizer

            if radix_native_session:
                req.session_generation = self.tree_cache.ensure_session_generation(
                    recv_req.session_id
                )

            if is_beam:
                error_msg = self.beam_coordinator.validate_and_init(req, recv_req)
                if error_msg:
                    logger.error(error_msg)
                    prepare_abort(req, error_msg, status_code=HTTPStatus.BAD_REQUEST)
                    self.request_retirer.retire_unadmitted(req)
                    return

            if self.disaggregation_mode != DisaggregationMode.NULL:
                # Invalid request for disaggregated mode
                if (
                    recv_req.bootstrap_room is None
                    and self.transfer_backend != TransferBackend.FAKE
                    and not self._lacks_decode_peer(req)
                ):
                    error_msg = (
                        f"Invalid request: Disaggregated request received without "
                        f"bootstrap room id. {req.rid=}"
                    )
                    logger.error(error_msg)
                    prepare_abort(req, error_msg, status_code=HTTPStatus.BAD_REQUEST)
                    self.request_retirer.retire_unadmitted(req)
                    return

        elif (
            session_id in self.session_controller
            and not self.session_controller.get(session_id).close_on_finish
        ):
            # Session exists and is not closing: create request from session
            session = self.session_controller.get(session_id)
            req = session.create_req(
                recv_req,
                self.tokenizer,
                self.model_config.token_id_vocab_size,
                eos_token_ids=self.model_config.hf_eos_token_id,
                disagg_mode=self.disaggregation_mode,
                req_factory=partial(self._create_generation_req, recv_req),
                dllm_config=self.dllm_config,
            )
            if self.enable_session_radix_cache:
                req.session_generation = self.tree_cache.ensure_session_generation(
                    session_id
                )
            if self.metrics_reporter.enable_metrics:
                req.time_stats.set_metrics_collector(self.metrics_collector)
            # A turn the session rejected keeps a one-token stub for its ids, so
            # it skips media assembly. dLLM retires its pending aborts below.
            if isinstance(req.finished_reason, FINISH_ABORT) or (
                self.dllm_config is None and isinstance(req.to_finish, FINISH_ABORT)
            ):
                if (
                    session.streaming
                    and self.disaggregation_mode == DisaggregationMode.NULL
                ):
                    self.request_retirer.retire_unadmitted(req)
                else:
                    self.init_req_max_new_tokens(req)
                    self._add_request_to_queue(req)
                return

        else:
            # Session not found, or session is closing
            if session_id in self.session_controller:
                error_msg = (
                    f"Invalid request: close was requested for session {session_id}"
                )
            else:
                error_msg = f"Invalid request: session id {session_id} does not exist"
            req = self._create_generation_req(
                recv_req,
                recv_req.rid,
                recv_req.input_text,
                recv_req.input_ids,
                recv_req.sampling_params,
                vocab_size=self.model_config.token_id_vocab_size,
                http_worker_ipc=recv_req.http_worker_ipc,
                filler_seed=recv_req.filler_seed,
            )
            req.tokenizer = self.tokenizer
            req.set_finish_with_abort(error_msg)
            self.init_req_max_new_tokens(req)
            self._add_request_to_queue(req)
            return

        if recv_req.pp_prefetch_ticketed is True:
            self.tree_cache.bind_prefetch_ticket(req.rid)
        self._maybe_namespace_elastic_radix_cache(req)
        self._record_kv_event_lora_name(req, recv_req.lora_name)

        if mm_input_error is not None:
            req.set_finish_with_abort(
                mm_input_error,
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                err_type="InternalServerError",
            )
            self.init_req_max_new_tokens(req)
            self._add_request_to_queue(req)
            return

        if self.dllm_config is not None and isinstance(req.to_finish, FINISH_ABORT):
            finished_reason = req.to_finish.to_json()
            req.time_stats.trace_ctx.abort(abort_info=finished_reason)
            self.request_retirer.abort(
                req,
                reason=req.to_finish,
                finished_reason=finished_reason,
            )
            return

        if error_msg := self.validate_dllm_request(req):
            finished_reason = {
                "type": "abort",
                "status_code": HTTPStatus.BAD_REQUEST,
                "message": error_msg,
            }
            req.time_stats.trace_ctx.abort(abort_info=finished_reason)
            self.request_retirer.abort(
                req,
                reason=FINISH_ABORT(error_msg, HTTPStatus.BAD_REQUEST),
                finished_reason=finished_reason,
            )
            return

        if (
            isinstance(self.spec_algorithm, SpeculativeAlgorithm)
            and self.spec_algorithm.uses_block_verify()
        ):
            if self.spec_algorithm.is_dfly():
                error_msg = validate_dfly_request(
                    req,
                    targets_hy4_flash=dfly_targets_hy4_flash(
                        self.model_config.hf_config.architectures
                    ),
                )
                # A queued abort still prefills and samples with the refused feature.
                if error_msg is not None:
                    self._reject_bad_request(req, error_msg)
                    return
            else:
                error_msg = validate_dflash_request(
                    req,
                    bound_runtime=isinstance(self.draft_worker, BaseSpecWorker)
                    and self.draft_worker.has_bound_runtime,
                )
                if error_msg is not None:
                    req.set_finish_with_abort(error_msg)
                    self.init_req_max_new_tokens(req)
                    self._add_request_to_queue(req)
                    return

        if self.spec_algorithm.is_clover():
            from sglang.srt.speculative.clover_config import validate_clover_request

            error_msg = validate_clover_request(
                req, generation_config=self.model_config.hf_generation_config
            )
            if error_msg is not None:
                req.set_finish_with_abort(error_msg)
                self.init_req_max_new_tokens(req)
                self._add_request_to_queue(req)
                return

        if self.spec_algorithm.is_uno():
            error_msg = validate_uno_request(req)
            if error_msg is not None:
                req.set_finish_with_abort(error_msg)
                self.init_req_max_new_tokens(req)
                self._add_request_to_queue(req)
                return

        if self.uocr_runtime is not None:
            error_msg = self.uocr_runtime.validate_request(req)
            if error_msg is not None:
                self._reject_bad_request(req, error_msg)
                return

        if (
            isinstance(self.spec_algorithm, SpeculativeAlgorithm)
            and self.spec_algorithm.is_some()
            and req.sampling_params.min_p > 0
        ):
            error_msg = (
                f"min_p is not supported with {self.spec_algorithm.name} "
                "speculative decoding; "
                "disable min_p or speculative decoding."
            )
            if req.eviction_request is not None:
                self._reject_bad_request(req, error_msg)
                return
            req.set_finish_with_abort(error_msg)
            self.init_req_max_new_tokens(req)
            self._add_request_to_queue(req)
            return

        if self._lacks_decode_peer(req) and req.sampling_params.max_new_tokens not in (
            0,
            1,
        ):
            self._reject_bad_request(
                req,
                "A prefill request without a bootstrap host has no decode to "
                "continue it, so max_new_tokens must be 0 or 1; got "
                f"max_new_tokens={req.sampling_params.max_new_tokens}.",
            )
            return

        if (
            self.disaggregation_mode != DisaggregationMode.NULL
            and req.return_logprob
            and req.logprob.top_logprobs_num
            > get_disagg().disaggregation_max_top_logprobs_num
        ):
            self._reject_bad_request(
                req,
                f"top_logprobs_num {req.logprob.top_logprobs_num} exceeds "
                "disaggregation metadata capacity "
                f"{get_disagg().disaggregation_max_top_logprobs_num}. Lower "
                "top_logprobs_num or raise --disaggregation-max-top-logprobs-num "
                "on prefill and decode.",
            )
            return

        if req.return_sampling_mask:
            error_msg = validate_sampling_mask_request(
                req,
                max_tokens=self.server_args.sampling_mask_max_tokens,
                spec_algorithm=self.spec_algorithm,
                disaggregation_mode=self.disaggregation_mode,
                transfer_backend=self.transfer_backend,
            )
            if error_msg is not None:
                self._reject_bad_request(req, error_msg)
                return
            # Prefill raises a zero budget to 1 to sample the handoff token, for
            # which the client gets no row.
            if req.sampling_params.max_new_tokens == 0:
                req.return_sampling_mask = False

        # Handle multimodal inputs
        if recv_req.mm_inputs is not None:
            try:
                image_inputs = self._get_multimodal_inputs(recv_req.mm_inputs)
            except _MultimodalInputProcessingError as error:
                req.set_finish_with_abort(
                    str(error),
                    status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                    err_type="InternalServerError",
                )
                self.init_req_max_new_tokens(req)
                self._add_request_to_queue(req)
                return

            prefix_len = (
                len(req.origin_input_ids) - len(recv_req.input_ids)
                if recv_req.session_params is not None
                else 0
            )
            req.media_prefix_enabled = (
                self.tree_cache.supports_media_prefix
                and self.disaggregation_mode == DisaggregationMode.NULL
                and not get_disagg().language_only
            )

            # The following steps are already fast, execute locally on each rank.
            # Expand a single image token into multiple dummy tokens for receiving image embeddings.
            # The pad function is model-specific and can be None for some backends.
            if (
                not self._try_apply_padded_mm_input_ids(recv_req, req, image_inputs)
                and self.pad_input_ids_func
            ):
                req.origin_input_ids = duplicate_pad_mm_input_ids(
                    req.origin_input_ids,
                    image_inputs,
                    self.pad_input_ids_func,
                    prefix_len=prefix_len,
                )
            if prefix_len and image_inputs.num_image_tokens:
                if (
                    req.multimodal_inputs is not None
                    and req.multimodal_inputs.num_image_tokens
                ):
                    req.set_finish_with_abort(
                        "Appending another encoder block to an encoder-decoder session "
                        "is not supported. Include the media together in a new request.",
                        status_code=HTTPStatus.BAD_REQUEST,
                    )
                    self.init_req_max_new_tokens(req)
                    self._add_request_to_queue(req)
                    return
                if req.session is not None and req.session.streaming:
                    # New encoder slots precede the saved text, so its parked KV
                    # no longer matches the prompt.
                    self.tree_cache.release_session(req.session.session_id)
            if prefix_len:
                SessionController.adjust_mm_offsets(
                    prefix_len, image_inputs, req.origin_input_ids, copy_items=True
                )
            req.extend_image_inputs(
                image_inputs,
                cache_page_size=(
                    self.mm_prefix_page_size
                    if image_inputs.has_causal_image_positions
                    else 0
                ),
            )
            # the request now owns cleanup, including rejection after padding
            mm_cleanup.pop_all()
            self._maybe_compute_mrope_positions(req)

        if self._reject_over_mm_patch_budget(req):
            return

        if req.eviction_request is not None:
            try:
                req.eviction_request.validate_input(
                    req.origin_input_ids, req.multimodal_inputs
                )
                self.tree_cache.session.validate_eviction_resume(req)
            except ValueError as error:
                self._reject_bad_request(req, str(error))
                return

        # A dLLM block depends on the prompt length after any truncation.
        if self.dllm_config is None:
            self.init_req_max_new_tokens(req)

        # Validate prompt length (never auto-truncate eviction appends whose
        # explicit MRoPE positions and session reservation are fixed to input_ids).
        error_msg = validate_input_length(
            req,
            self.max_req_input_len,
            get_serving().allow_auto_truncate and req.eviction_request is None,
            self._embedding_preserve_last_token_id,
            is_multimodal=recv_req.mm_inputs is not None,
        )
        if error_msg:
            if req.eviction_request is not None:
                self._reject_bad_request(req, error_msg)
                return
            req.set_finish_with_abort(error_msg)
            if self.dllm_config is None:
                self._add_request_to_queue(req)
            else:
                self.request_retirer.retire_unadmitted(req)
            return
        if self.dllm_config is not None:
            self.init_req_max_new_tokens(req)
            if isinstance(req.to_finish, FINISH_ABORT):
                # Even a queued abort would have to run a denoising block.
                self.request_retirer.retire_unadmitted(req)
                return
        if req.sampling_params.max_new_tokens == 0:
            # The clamps can also leave no output token.
            req.return_sampling_mask = False
        if req.eviction_request is not None:
            max_pos_emb = int(
                vars(self.model_config.hf_text_config).get("max_position_embeddings", 0)
                or self.model_config.context_len
            )
            spec_margin = (
                max(0, int(get_spec().speculative_num_draft_tokens or 0) - 1)
                if self.spec_algorithm.is_dflash()
                else 0
            )
            try:
                req.eviction_request.validate_positions(
                    max_position_embeddings=max_pos_emb,
                    max_new_tokens=int(req.sampling_params.max_new_tokens),
                    spec_verify_margin=spec_margin,
                )
            except ValueError as error:
                self._reject_bad_request(req, str(error))
                return
        if error_msg := self._validate_bidir_prompt_cut(req):
            req.set_finish_with_abort(error_msg)
            self._add_request_to_queue(req)
            return

        if not recv_req.return_logprob and recv_req.logprob_start_len != -1:
            # When return_logprob is False, logprob_start_len should be ignored
            recv_req.logprob_start_len = -1

        if recv_req.logprob_start_len == -1:
            if recv_req.return_logprob and recv_req.token_ids_logprob is None:
                # If logprob is required but neither token_ids_logprob nor logprob_start_len is
                # set, return the logprobs for output tokens by default
                req.logprob_start_len = len(req.origin_input_ids)
            elif req.is_prefill_only:
                # For prefill-only requests with logprob_start_len == -1, set logprob_start_len
                # beyond input sequence to skip input logprob computation entirely
                req.logprob_start_len = len(req.origin_input_ids)
            else:
                # If return_logprob is False, only the last token requires logprob computation
                req.logprob_start_len = -1
        else:
            req.logprob_start_len = recv_req.logprob_start_len

        if req.logprob_start_len > len(req.origin_input_ids):
            error_msg = f"{req.logprob_start_len=} is higher than the number of input tokens {len(req.origin_input_ids)=}. Please use a smaller logprob_start_len."
            req.logprob_start_len = -1
            req.set_finish_with_abort(error_msg)
            self._add_request_to_queue(req)
            return

        if recv_req.token_ids_logprob_rows is not None:
            scored = len(req.origin_input_ids) - req.logprob_start_len - 1
            if len(recv_req.token_ids_logprob_rows) != scored:
                req.set_finish_with_abort(
                    f"token_ids_logprob_rows needs {scored} rows for the engine's input."
                )
                self._add_request_to_queue(req)
                return
            req.logprob.token_ids_logprob_rows = recv_req.token_ids_logprob_rows

        if (
            get_device().mlx_enable_sampling
            and req.return_logprob
            and 0 <= req.logprob_start_len < len(req.origin_input_ids)
        ):
            # The MLX sampling path computes output logprobs only; the
            # prefill result carries no input_token_logprobs, so letting
            # this through would crash output processing.
            error_msg = (
                "Prompt input logprobs (logprob_start_len) are not supported "
                "on the MLX sampling path; omit logprob_start_len to get "
                "output logprobs."
            )
            req.logprob_start_len = -1
            req.set_finish_with_abort(error_msg)
            self._add_request_to_queue(req)
            return

        if recv_req.return_routed_experts:
            error_msg = None
            if recv_req.routed_experts_start_len == -1:
                req.routed_experts_start_len = max(len(req.origin_input_ids) - 1, 0)
            elif recv_req.routed_experts_start_len < 0:
                error_msg = (
                    f"{recv_req.routed_experts_start_len=} is lower than -1. "
                    "Please use -1 or a non-negative routed_experts_start_len."
                )

            if recv_req.routed_experts_start_len > len(req.origin_input_ids):
                error_msg = (
                    f"{recv_req.routed_experts_start_len=} is higher than the "
                    f"number of input tokens {len(req.origin_input_ids)=}. Please "
                    f"use a smaller routed_experts_start_len."
                )

            if error_msg is not None:
                req.set_finish_with_abort(error_msg)
                self._add_request_to_queue(req)
                return

        if self._uses_pp_linker_boundary():
            if self._bind_pp_linker_arrival(req, recv_req, batch_ingress=batch_ingress):
                return
        else:
            self._bind_pp_arrival_prefetch(req, recv_req)
        self._finish_generate_request(req)

    def _finish_generate_request(self, req: Req) -> None:
        # Expected here too: the grammar queue holds it before it is queued.
        self.invariant_checker.expect_output(req)
        added_to_grammar_queue = self.grammar_manager.process_req_with_grammar(req)
        if not added_to_grammar_queue:
            self._add_request_to_queue(req)

    def _uses_pp_linker_boundary(self) -> bool:
        return (
            self.enable_unified_cache_external_linker
            and get_parallel().pp_size > 1
            and self.tree_cache.linker is not None
        )

    def _bind_pp_linker_arrival(
        self, req: Req, recv_req, *, batch_ingress: bool
    ) -> bool:
        # PP0 probes the store and publishes the boundary with the request; later
        # stages match within it. True when the request awaits the batched probe.
        if get_parallel().pp_rank != 0:
            req.external_cache_hit_length = recv_req.external_cache_hit_length
            req.external_cache_store_start = recv_req.external_cache_store_start
            # Matching mutates the tree, so every stage replays PP0's arrival match.
            req.init_next_round_input(self.tree_cache, match_mode=PrefixMatchMode.PROBE)
            return False
        if batch_ingress:
            pending = self._linker_ingress_pending
            if any(item[0].rid == req.rid for item in pending):
                self._flush_linker_ingress_batch()
                pending = self._linker_ingress_pending
            plan = self.tree_cache.linker.prepare_ingress_match(req)
            pending.append((req, recv_req, plan))
            # Arbitrary bound on one probe's size; no measurement behind it.
            if len(pending) >= 16:
                self._flush_linker_ingress_batch()
            return True
        req.init_next_round_input(self.tree_cache, match_mode=PrefixMatchMode.PROBE)
        self._publish_pp_linker_boundary(req, recv_req)
        return False

    @staticmethod
    def _publish_pp_linker_boundary(req: Req, recv_req) -> None:
        recv_req.external_cache_hit_length = req.external_cache_hit_length
        recv_req.external_cache_store_start = req.external_cache_store_start
        req.pp_external_boundary_frozen = True

    def _can_batch_linker_ingress_request(self, recv_req) -> bool:
        # Only plain requests; stateful or error-output paths are barriers.
        if self._linker_ingress_pending is None:
            return False
        sampling = recv_req.sampling_params
        return not (
            is_health_check_generate_req(recv_req)
            or recv_req.session_params is not None
            # Without the session radix cache, a valid top-level ID only tags
            # inserts and KV events. It does not change the prefix match.
            or (
                recv_req.session_id is not None
                and (
                    self.enable_session_radix_cache
                    or not isinstance(recv_req.session_id, str)
                    or not recv_req.session_id.strip()
                )
            )
            or recv_req.mm_inputs is not None
            or recv_req.input_embeds is not None
            or recv_req.positional_embed_overrides is not None
            or recv_req.return_sampling_mask
            or sampling.json_schema
            or sampling.regex
            or sampling.ebnf
            or sampling.structural_tag
            or self.spec_algorithm.is_dflash_family()
            or self.dllm_config is not None
            or (
                recv_req.bootstrap_room is None
                and self.transfer_backend != TransferBackend.FAKE
            )
        )

    def _flush_linker_ingress_batch(self) -> None:
        pending = self._linker_ingress_pending
        if not pending:
            return
        # Detach first: queueing a request may reach this method again.
        self._linker_ingress_pending = []
        linker = self.tree_cache.linker
        try:
            linker.finish_ingress_matches([plan for _, _, plan in pending])
            for req, recv_req, _ in pending:
                self._publish_pp_linker_boundary(req, recv_req)
                self._finish_generate_request(req)
        except BaseException:
            for req, _, _ in pending:
                linker.hit_markers.pop(req.rid, None)
            raise

    def _bind_pp_arrival_prefetch(self, req: Req, recv_req) -> None:
        """PP0 decides the request's L3 ticket on arrival; every stage takes the
        prefix match behind that decision at the same step."""
        controller = self.tree_cache.cache_controller
        if controller is None or controller.pp_prefetch_command_group is None:
            return
        if get_parallel().pp_rank == 0:
            recv_req.pp_prefetch_ticketed = bool(self._prefetch_kvcache(req))
            self.tree_cache.bind_prefetch_ticket(req.rid, recv_req.pp_prefetch_ticketed)
            return
        # PP0's ticket match refreshes the LRU and may split a node. A request the
        # grammar queue holds back is enqueued (and matched) steps later, so take
        # the same match here or the stages' trees drift apart in between.
        req.init_next_round_input(self.tree_cache, match_mode=PrefixMatchMode.PROBE)

    def handle_batch_generate_request(
        self,
        recv_req: BatchTokenizedGenerateReqInput,
    ):
        """Handle optimized batch generate request."""
        logger.debug(f"Processing batch generate request with {len(recv_req)} requests")

        # Process each request in the batch
        for tokenized_req in recv_req:
            self.handle_generate_request(tokenized_req)

    def _prefetch_kvcache(self, req: Req, storage_hit_end: Optional[int] = None):
        if (
            self.enable_unified_cache_external_linker
            and self.tree_cache.linker is not None
        ):
            return self.tree_cache.linker.prefetch(req)
        if self.enable_hicache_storage or self.enable_lmcache:
            req.init_next_round_input(self.tree_cache, match_mode=PrefixMatchMode.PROBE)
            tree_cache = self.tree_cache
            buffer_mode = get_memory().hicache_host_memory_mode == "buffer_only"
            last_host_node = req.last_host_node
            # Buffer mode host-backups nothing, so match_prefix anchors at
            # root; re-anchor on the deepest device node. The anchor is only
            # read for hash/extra-key context here (never locked), so a device
            # node serves. Cache mode keeps the is_backuped gate below: its
            # write-through prefix is contiguous from root, so an unbacked
            # anchor means a guaranteed storage miss.
            if (
                buffer_mode
                and tree_cache.is_root(last_host_node)
                and not tree_cache.is_root(req.last_node)
            ):
                last_host_node = req.last_node

            matched_len = req.prefix_len + req.host_hit_length
            req.storage_prefetch_last_match_len = matched_len

            if (
                tree_cache.is_backuped(last_host_node)
                or tree_cache.is_root(last_host_node)
                or (
                    buffer_mode
                    and tree_cache.get_last_hash_value(last_host_node) is not None
                )
            ):
                match_end = storage_prefetch_end(
                    tree_cache,
                    req,
                    req._compute_max_prefix_len(len(req.full_untruncated_fill_ids)),
                )
                new_input_tokens = req.full_untruncated_fill_ids[matched_len:match_end]
                prefix_keys = (
                    tree_cache.get_prefix_hash_values(last_host_node)
                    if tree_cache.hicache_storage_pass_prefix_keys
                    else None
                )
                return tree_cache.prefetch_from_storage(
                    req.cache_request_handle,
                    last_host_node,
                    new_input_tokens,
                    tree_cache.get_last_hash_value(last_host_node),
                    prefix_keys,
                    matched_prefix_tokens=req.full_untruncated_fill_ids[:matched_len],
                    extra_key=req.extra_key,
                    cache_salt=req.cache_salt,
                    storage_hit_end=storage_hit_end,
                    kv_hints=req.kv_hints,
                    media_identity=req.media_prefix_identity,
                    request_cache_salt=req._user_cache_salt,
                )

    def _process_storage_prefetch_retries(self):
        """Issue due L3 attempts in the current waiting-queue order."""
        retries = self.tree_cache.storage_prefetch_retries
        if retries is None:
            return
        memory = get_memory()
        for req, storage_hit_end in retries.pop_ready(
            self.waiting_queue,
            memory.hicache_storage_prefetch_retry_poll_interval,
            memory.hicache_storage_prefetch_retry_max_attempts,
        ):
            self._retry_storage_prefetch(req, storage_hit_end)

    def _retry_storage_prefetch(
        self, req: Req, storage_hit_end: Optional[int] = None
    ) -> None:
        req.storage_prefetch_retry_attempts += 1
        max_attempts = get_memory().hicache_storage_prefetch_retry_max_attempts
        if req.storage_prefetch_retry_attempts >= max_attempts:
            logger.warning(
                "HiCache storage prefetch reissue cap reached req=%s attempts=%d; "
                "the request is admitted without further L3 lookups",
                req.rid,
                req.storage_prefetch_retry_attempts,
            )
        else:
            logger.debug(
                "HiCache storage prefetch re-issue req=%s attempt=%d",
                req.rid,
                req.storage_prefetch_retry_attempts,
            )
        self._prefetch_kvcache(req, storage_hit_end)

    def _prepare_matched_prefetch(self, req: Req) -> bool:
        """A shorter device hit may need a new lookup before staging can proceed."""
        if self._prefetch_after_device_hit_loss(req):
            return False
        pipeline = self.tree_cache.buffer_pipeline
        if pipeline is None:
            return True
        ready = pipeline.prepare_staged_prefetch(req)
        req.time_stats.observe_storage_staging_ready(ready)
        return ready

    def _prefetch_after_device_hit_loss(self, req: Req) -> bool:
        """Re-query an L3 range newly exposed by queue-time device eviction."""
        previous_match_len = req.storage_prefetch_last_match_len
        buffer_pipeline = self.tree_cache.buffer_pipeline
        if not previous_match_len or (
            buffer_pipeline is not None
            and buffer_pipeline.has_staged(req.cache_request_handle)
        ):
            return False
        current_match_len = req.prefix_len + req.host_hit_length
        if current_match_len >= previous_match_len:
            return False
        if (
            req.storage_prefetch_retry_attempts
            >= get_memory().hicache_storage_prefetch_retry_max_attempts
        ):
            # Past the re-issue cap the shorter live match is admitted as is.
            req.storage_prefetch_last_match_len = current_match_len
            return False
        logger.warning(
            "HiCache device prefix shrank before admission req=%s "
            "lookup_match=%d current_match=%d; reissuing storage lookup",
            req.rid,
            previous_match_len,
            current_match_len,
        )
        self._retry_storage_prefetch(req)
        return True

    def _add_request_to_queue(
        self,
        req: Req,
        is_retracted: bool = False,
    ):
        """Queue a request, moving it out of the list it is in, if any. One
        refused at the door (an abort, the queue limit, the KV capacity) is
        finished and leaves for no list."""
        # Earlier arrivals queue first, before a rejected request's error.
        self._flush_linker_ingress_batch()
        if self._uses_pp_linker_boundary():
            req.pp_linker_verdict_end = req.pp_linker_owed_verdict_end()
        # Every request the scheduler keeps owes its output from here; one rejected
        # at intake without being queued sends it in the call that built it.
        self.invariant_checker.expect_output(req)
        if not self._set_or_validate_priority(req):
            return
        if is_retracted:
            req.storage_prefetch_retry_attempts = 0
            req.storage_prefetch_last_match_len = None
            req.staged_prefetch_plan = None
        if self.disaggregation_mode == DisaggregationMode.NULL:
            # A rejected append cannot borrow the session's row. Waiting for
            # another row to run its abort stub can keep the session busy forever.
            if (
                not is_retracted
                and isinstance(req.to_finish, FINISH_ABORT)
                and req.session is not None
                and req.session.streaming
            ):
                self.request_retirer.retire_unadmitted(req)
                return
            if self._abort_on_queued_limit(req):
                return
            self._prefetch_kvcache(req)
            if self.uocr_runtime is None:
                move([req], self.waiting_queue)
            elif not self.uocr_runtime.enqueue(
                self.waiting_queue, req, is_retracted=is_retracted
            ):
                return
            req.time_stats.set_wait_queue_entry_time()
            req.arrival_processed_tokens = self.processed_tokens_counter
        elif self.disaggregation_mode == DisaggregationMode.PREFILL:
            self._prefetch_kvcache(req)
            self.disagg_prefill_bootstrap_queue.add(
                req, self.model_config.num_key_value_heads
            )
            req.time_stats.set_prefill_bootstrap_queue_entry_time()
        elif self.disaggregation_mode == DisaggregationMode.DECODE:
            self.disagg_decode_prealloc_queue.add(req, is_retracted=is_retracted)
            if not is_retracted:
                req.time_stats.set_decode_prealloc_queue_entry_time()
            else:
                # Restart the queue wait here;
                # move_resumed() re-queues the request without stamping it.
                req.time_stats.set_wait_queue_entry_time()
        else:
            raise ValueError(f"Invalid {self.disaggregation_mode=}")

    def _lacks_decode_peer(self, req: Req) -> bool:
        # Only a prefill server consults its transfer backend for this.
        if self.disaggregation_mode != DisaggregationMode.PREFILL:
            return False
        return lacks_decode_peer(
            req,
            disaggregation_mode=self.disaggregation_mode,
            transfer_backend=self.transfer_backend,
        )

    def _reject_over_mm_patch_budget(self, req: Req) -> bool:
        mm = req.multimodal_inputs
        if mm is None:
            return False
        cfg = get_schedule()
        limits = (cfg.max_mm_patch_tokens_per_request, cfg.max_prefill_mm_patch_tokens)
        if limits == (None, None):
            return False
        try:
            total = mm.vit_patch_tokens()
        except ValueError as error:
            self._reject_bad_request(req, str(error))
            return True
        for limit, kind in zip(limits, ("per-request", "prefill batch")):
            if limit is not None and total > limit:
                self._reject_bad_request(
                    req,
                    f"The multimodal input requires {total} raw ViT patch tokens "
                    f"after image alignment, exceeding the {kind} limit of {limit}.",
                )
                return True
        return False

    def _reject_bad_request(self, req: Req, error_msg: str) -> None:
        """Return a validation error as a 400 without running the model."""
        self._flush_linker_ingress_batch()
        logger.error(f"{error_msg}, {req.rid=}")
        prepare_abort(req, error_msg, status_code=HTTPStatus.BAD_REQUEST)
        self.request_retirer.retire_unadmitted(req)

    def _set_or_validate_priority(self, req: Req) -> bool:
        """Set the default priority value, or abort the request based on the
        priority scheduling mode."""
        if self.enable_priority_scheduling and req.priority is None:
            if self.schedule_low_priority_values_first:
                req.priority = sys.maxsize
            else:
                req.priority = -sys.maxsize - 1
        elif (
            not self.enable_priority_scheduling
            and req.priority is not None
            and self.abort_on_priority_when_disabled
        ):
            self._abort_unavailable(
                req,
                message="Using priority is disabled for this server. Please send a new request without a priority.",
            )
            return False
        return True

    def _abort_unavailable(self, req: Req, *, message: str) -> None:
        self.request_retirer.abort(
            req,
            reason=FINISH_ABORT(message, HTTPStatus.SERVICE_UNAVAILABLE),
            finished_reason={
                "type": "abort",
                "status_code": HTTPStatus.SERVICE_UNAVAILABLE,
                "message": message,
            },
        )
        req.time_stats.trace_ctx.abort(abort_info={"reason": message})

    def _abort_uocr_doc_windows(
        self,
        reqs: List[Req],
        *,
        finished_reason: Optional[FinishReasonDict] = None,
    ) -> None:
        """Abort document windows held off the waiting queue."""
        for req in reqs:
            self.request_retirer.abort(req, finished_reason=finished_reason)

    def _abort_on_queued_limit(self, recv_req: Req) -> bool:
        """Abort an incoming or existing request if the waiting queue is full.
        Returns True if the incoming request is aborted."""
        if (
            self.max_queued_requests is None
            or len(self.waiting_queue) + 1 <= self.max_queued_requests
        ):
            return False

        if self.enable_priority_scheduling:
            # With priority scheduling, consider aboritng an existing request based on the priority.
            # direction = 1  => smaller number = higher priority; -1 => larger number = higher priority.
            # max(...) + (direction * priority, queue_time_start) picks the least-preferred request.
            # Tie: later queue_time_start (newer) is evicted first. Preempt only if strictly better.
            direction = 1 if self.schedule_low_priority_values_first else -1
            key_fn = lambda req: (
                direction * req.priority,
                req.time_stats.wait_queue_entry_time,
            )
            candidate_req = max(self.waiting_queue, key=key_fn)
            abort_existing_req = (
                direction * recv_req.priority < direction * candidate_req.priority
            )
            if abort_existing_req:
                self._abort_unavailable(
                    candidate_req,
                    message="The request is aborted by a higher priority request.",
                )
                # An evicted request sharing the incoming rid refuses it too.
                if candidate_req.rid != recv_req.rid:
                    return False

        # Reject the incoming request by default.
        self._abort_unavailable(recv_req, message="The request queue is full.")
        return True

    def _poll_timeout_aborts(self) -> List[AbortReq]:
        """Emit aborts only; every rank must drop the same requests in the
        same iteration, or the extend-vs-decode decision splits and the
        collectives hang.
        """
        aborts: List[AbortReq] = []

        if (timeout_s := envs.SGLANG_REQ_WAITING_TIMEOUT.get()) > 0:
            deadline = time.perf_counter() - timeout_s
            for req in self.waiting_queue:
                entry_time = req.time_stats.wait_queue_entry_time
                if 0 < entry_time < deadline:
                    aborts.append(
                        AbortReq(
                            rid=req.rid,
                            abort_message="Request waiting timeout reached.",
                            finished_reason={
                                "type": "abort",
                                "status_code": HTTPStatus.SERVICE_UNAVAILABLE,
                                "message": "Request waiting timeout reached.",
                            },
                        )
                    )

        if (timeout_s := envs.SGLANG_REQ_RUNNING_TIMEOUT.get()) > 0:
            deadline = time.perf_counter() - timeout_s
            inflight_batches = self._collect_inflight_batches()
            seen_rids = set()
            for reqs in [
                *(b.reqs for b in inflight_batches if b is not None),
                # A chunked request that ran no chunk in the last pass is in no
                # batch, whether it waited for memory or the planner skipped it.
                self.chunked_reqs,
            ]:
                for req in reqs:
                    # Polling must not re-emit an abort awaiting result processing.
                    if (
                        req.rid in seen_rids
                        or req.finished()
                        or req.to_finish is not None
                    ):
                        continue
                    seen_rids.add(req.rid)
                    if 0 < req.time_stats.forward_entry_time < deadline:
                        aborts.append(
                            AbortReq(
                                rid=req.rid,
                                abort_message="Request running timeout reached.",
                                finished_reason={
                                    "type": "abort",
                                    "status_code": HTTPStatus.SERVICE_UNAVAILABLE,
                                    "message": "Request running timeout reached.",
                                },
                            )
                        )

        return aborts

    def handle_embedding_request(
        self,
        recv_req: TokenizedEmbeddingReqInput,
        *,
        mm_input_error: Optional[str] = None,
    ):
        with ExitStack() as mm_cleanup:
            if isinstance(
                recv_req.mm_inputs, (MultimodalInputs, MultimodalProcessorOutput)
            ):
                for item in recv_req.mm_inputs.mm_items:
                    mm_cleanup.callback(item.release_transport_proxies)
            self._handle_embedding_request(
                recv_req, mm_cleanup, mm_input_error=mm_input_error
            )

    def _handle_embedding_request(
        self,
        recv_req: TokenizedEmbeddingReqInput,
        mm_cleanup: ExitStack,
        *,
        mm_input_error: Optional[str] = None,
    ):
        req = Req(
            recv_req.rid,
            recv_req.input_text,
            recv_req.input_ids,
            recv_req.sampling_params,
            positional_embed_overrides=recv_req.positional_embed_overrides,
            token_type_ids=recv_req.token_type_ids,
            routed_dp_rank=recv_req.routed_dp_rank,
            priority=recv_req.priority,
            dimensions=recv_req.dimensions,
            encoding_format=recv_req.encoding_format,
            lora_id=recv_req.lora_id,
            http_worker_ipc=recv_req.http_worker_ipc,
            time_stats=recv_req.time_stats,
            return_pooled_hidden_states=recv_req.return_pooled_hidden_states,
            multi_item_delimiter_indices=recv_req.multi_item_delimiter_indices,
            token_indices_to_pool=recv_req.token_indices_to_pool,
            decision_layout=recv_req.decision_layout,
        )
        req.tokenizer = self.tokenizer
        self._maybe_namespace_elastic_radix_cache(req)
        self._record_kv_event_lora_name(req, recv_req.lora_name)

        if mm_input_error is not None:
            req.set_finish_with_abort(
                mm_input_error,
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                err_type="InternalServerError",
            )
            self._add_request_to_queue(req)
            return

        # Handle multimodal inputs
        if recv_req.mm_inputs is not None:
            try:
                image_inputs = self._get_multimodal_inputs(recv_req.mm_inputs)
            except _MultimodalInputProcessingError as error:
                req.set_finish_with_abort(
                    str(error),
                    status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                    err_type="InternalServerError",
                )
                self._add_request_to_queue(req)
                return
            # Expand a single image token into multiple dummy tokens for receiving image embeddings
            # The `pad_input_ids_func` is model-specific and may be None for
            # embedding models or models not requiring special padding.
            # If None, `req.origin_input_ids` is expected to be correctly populated already.
            if (
                not self._try_apply_padded_mm_input_ids(recv_req, req, image_inputs)
                and self.pad_input_ids_func
            ):
                req.origin_input_ids = duplicate_pad_mm_input_ids(
                    req.origin_input_ids, image_inputs, self.pad_input_ids_func
                )

            req.extend_image_inputs(image_inputs)
            mm_cleanup.pop_all()
            self._maybe_compute_mrope_positions(req)

        if self._reject_over_mm_patch_budget(req):
            return

        # Validate prompts length
        error_msg = validate_input_length(
            req,
            self.max_req_input_len,
            get_serving().allow_auto_truncate,
            self._embedding_preserve_last_token_id,
            is_multimodal=recv_req.mm_inputs is not None,
        )
        if error_msg:
            req.set_finish_with_abort(error_msg)
            self._add_request_to_queue(req)
            return

        # Copy more attributes
        req.logprob_start_len = -1
        self._add_request_to_queue(req)

    def handle_batch_embedding_request(
        self,
        recv_req: BatchTokenizedEmbeddingReqInput,
    ):
        """Handle optimized batch embedding request."""
        logger.debug(
            f"Processing batch embedding request with {len(recv_req)} requests"
        )

        # Process each request in the batch
        for tokenized_req in recv_req:
            self.handle_embedding_request(tokenized_req)

    @property
    def chunked_req(self) -> Optional[Req]:
        """The request between two chunks of its prefill, or None."""
        return next(iter(self.chunked_reqs), None)

    def stash_chunked_request(self, req: Req):
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            self.checkpoint_disagg_prefill(req)
        else:
            checkpoint_kv_cache(req, self.tree_cache)

    def process_pending_chunked_abort(self) -> None:
        """Abort an in-flight chunked-prefill request once it is safe to do so.

        ``abort_request`` only records the target in ``_pending_chunked_abort_req``
        (tearing it down mid-iteration is unsafe). Clearing ``chunked_req`` here at
        the top of the scheduling step stops the next chunk from launching; the
        chunk already launched is drained when its result is resolved. Under overlap
        the result lands a step later; its batch still names the request as its
        ``chunked_req``, so the batch-result processors skip the aborted chunk:
        ``process_batch_result_disagg_prefill`` via its ``is_aborted`` drop, and
        ``process_batch_result_prefill`` as a row no longer in the batch (the
        aborted req left the chunked slot, so it commits and streams nothing, and
        its logprob offset is still accounted).
        Mirrors ``handle_bootstrap_failure``.
        """
        req = self._pending_chunked_abort_req
        if req is None or req.pp_linker_verdict_pending:
            # A held chunk still owns the forward rows its verdict reports on.
            return
        abort_reason = self._pending_chunked_abort_reason
        self._pending_chunked_abort_reason = None
        if self.chunked_req is not req:
            # Already past chunked prefill; the running-batch abort path handles
            # it. Drop the marker once the request is actually gone.
            if req.finished() or not req.kv.holds_kv:
                self._pending_chunked_abort_req = None
                return
            # The request moved to another scheduler queue after abort_request
            # deferred it, so retry against its current location.
            self._pending_chunked_abort_req = None
            self.abort_request(
                AbortReq(
                    rid=req.rid,
                    exact_match=True,
                    finished_reason=abort_reason and abort_reason.to_json(),
                    abort_message=abort_reason and abort_reason.message,
                )
            )
            return

        sent_reason = req.discard_output_reason or abort_reason
        reason = sent_reason or FINISH_ABORT("Aborted")
        prepare_abort(req, reason.message, reason.status_code)
        req.time_stats.trace_ctx.abort(abort_info={"reason": reason.message})
        req.clear_requested_finish()
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            self.release_prefill_sender(req, abort_sender=True)
        # A client abort leaves the message to the tokenizer.
        self.request_retirer.abort(
            req, finished_reason=sent_reason and reason.to_json()
        )

        self._pending_chunked_abort_req = None
        logger.debug(f"Abort chunked prefill request. {req.rid=}")

    def _build_hisparse_decode_batch(self, reqs):
        """Build a ScheduleBatch for hisparse requests transitioning from staging to decode."""
        device = self.device

        batch = ScheduleBatch.init_new(
            reqs=reqs,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            tree_cache=self.tree_cache,
            model_config=self.model_config,
            spec_algorithm=self.spec_algorithm,
            device=device,
        )

        req_pool_indices = [r.kv.req_pool_idx for r in reqs]
        batch.req_pool_indices = torch.tensor(
            req_pool_indices, dtype=torch.int64, device=device
        )
        batch.req_pool_indices_cpu = torch.tensor(req_pool_indices, dtype=torch.int64)
        seq_lens = [len(r.origin_input_ids) + len(r.output_ids) - 1 for r in reqs]
        batch.seq_lens = torch.tensor(seq_lens, dtype=torch.int64, device=device)
        batch.seq_lens_cpu = torch.tensor(seq_lens, dtype=torch.int64)
        batch.orig_seq_lens = torch.tensor(seq_lens, dtype=torch.int32, device=device)
        batch.seq_lens_sum = sum(seq_lens)
        # Stash last token into relay; resolve_forward_inputs will gather.
        last_tokens = torch.tensor(
            [r.output_ids[-1] for r in reqs], dtype=torch.int64, device=device
        )
        self.future_map.stash(
            batch.req_pool_indices, RelayPayload(bonus_tokens=last_tokens)
        )
        batch.input_ids = None

        if not batch.spec_algorithm.is_none():
            batch.spec_info = self.future_map.make_staged_spec_input(
                batch.req_pool_indices
            )

        if batch.return_logprob:
            batch.top_logprobs_nums = [r.logprob.top_logprobs_num for r in reqs]
            batch.token_ids_logprobs = [list(r.origin_input_ids) for r in reqs]

        batch.sampling_info = SamplingBatchInfo(
            vocab_size=self.model_config.vocab_size, device=batch.device
        )
        # todo hisparse, maybe other info to contain for the new batch
        return batch

    def _process_hicache_events(
        self, should_retry_storage_prefetch: bool = True
    ) -> None:
        # The HiCache drain is consensus over one DP rank's attention TP and CP
        # ranks, not TP-wide; run it before rank-local decisions
        # (_should_defer_prefill) or ranks enter different collectives.
        if (
            self.enable_hierarchical_cache
            or get_memory().enable_flexkv
            or (
                self.enable_unified_cache_external_linker
                and self.tree_cache.linker is not None
            )
            or self.enable_lmcache
        ):
            self.tree_cache.check_hicache_events()
            if self.enable_hicache_storage and should_retry_storage_prefetch:
                self._process_storage_prefetch_retries()

    @scheduler_stage_method(SCHEDULER_STAGE_GET_NEXT_BATCH)
    def get_next_batch_to_run(
        self, running_batch: ScheduleBatch, last_batch: Optional[ScheduleBatch]
    ) -> NextBatchPlan:
        self.process_pending_chunked_abort()
        self._process_hicache_events()

        staged = []
        if self.dllm_config is not None:
            # Read before the merge below empties last_batch.
            staged = self.dllm_manager.staged_reqs(last_batch)

        # Merge the prefill batch into the running batch
        reqs_to_exclude = set(staged)
        for req in staged:
            self.finish_dllm_forward(req)

        if self.chunked_req is not None:
            # Move the chunked request out of the batch so that we can merge
            # only finished requests to running_batch.
            reqs_to_exclude.add(self.chunked_req)

            # A chunk that waited or was skipped leaves extend_end at
            # prefix_len: it computed no new KV, so nothing to stash.
            if (
                not self.chunked_req.pp_linker_verdict_pending
                and self.chunked_req.extend_end > self.chunked_req.prefix_len
            ):
                self.stash_chunked_request(self.chunked_req)

        # HiSparse has its own prefill-to-decode transition; skip last_batch merge.
        if self.enable_hisparse:
            ready_reqs = self.hisparse_coordinator.move_ready_reqs(self.running_reqs)
            if len(ready_reqs) > 0:
                new_batch = self._build_hisparse_decode_batch(ready_reqs)
                if running_batch.is_empty():
                    running_batch = new_batch
                else:
                    running_batch.merge_batch(new_batch)
                running_batch.hisparse_coordinator = self.hisparse_coordinator
            # Reset batch_is_full so the scheduler can schedule more prefills.
            running_batch.batch_is_full = False

        if (
            not self.enable_hisparse
            and last_batch
            and last_batch.forward_mode.is_extend()
        ):
            if last_batch.chunked_req is not None:
                # In the context pipeline parallelism, after the last chunk, the current microbatch still track outdated chunked_req.
                # We need to discard it.
                reqs_to_exclude.add(last_batch.chunked_req)

            if self.dllm_config is not None and last_batch.reqs:
                reqs_to_exclude.update(last_batch.reqs)

            # Filter batch
            last_bs = last_batch.batch_size()
            last_batch.filter_batch(reqs_to_exclude=list(reqs_to_exclude))
            if last_batch.batch_size() < last_bs:
                running_batch.batch_is_full = False

            # Merge the new batch into the running batch. A running batch that
            # DP attention converted to extend is last_batch itself: filtered
            # in place above, nothing to merge.
            if not last_batch.is_empty() and last_batch is not running_batch:
                # Its prefills start running at the merge; its mixed decode rows
                # are running already.
                move(
                    [req for req in last_batch.reqs if req not in self.running_reqs],
                    self.running_reqs,
                )
                if running_batch.is_empty():
                    running_batch = last_batch
                else:
                    # Merge running_batch with prefill batch
                    running_batch.merge_batch(last_batch)
                    if self.sort_running_longest_kv_first:
                        running_batch.sort_longest_kv_first()

        # Every step, not only after a merge: overlap merges a prefill's requests
        # before its result finishes them, and update_running_batch may never run.
        running_bs = running_batch.batch_size()
        running_batch.filter_batch()
        if running_batch.batch_size() < running_bs:
            running_batch.batch_is_full = False

        # Admission gate: block batches during FLIP_MASK -> RECONFIG (stale expert map).
        # Below the merge, else last tick's launched prefill never joins running_batch.
        if self._elastic_scale_down_in_transition():
            return NextBatchPlan(batch_to_run=None, running_batch=running_batch)

        if self.dllm_config is not None:
            new_batch = self.get_new_batch_dllm(running_batch, staged)
        elif self._should_defer_prefill(running_batch):
            new_batch = None
            self._negotiate_prefill_delayer_while_deferring()
        else:
            prefill_plan = self.get_new_batch_prefill(running_batch)
            new_batch = prefill_plan.batch_to_run
            running_batch = prefill_plan.running_batch

        need_mlp_sync = self.require_mlp_sync
        if (
            need_mlp_sync
            and not self.spec_algorithm.is_none()
            and not envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.get()
        ):
            # NOTE: This branch makes sure prefill and decode batches will not be mixed when spec and dp-attn is enabled.
            # Before merging the new batch into running batch:
            # 1. All new batches are none -> need_mlp_sync remains true (sync is needed for decode batch).
            # 2. All new batches are some (prefill / idle) -> we do not need prepare mlp sync one more time.
            new_batch = self.dp_attn_adapter.maybe_prepare_mlp_sync_batch(new_batch)
            need_mlp_sync = new_batch is None

        if new_batch is not None:
            # Run prefill first if possible
            ret = new_batch
        else:
            # Run decode (skip for prefill-only batches)
            if not running_batch.is_empty() and not running_batch.is_prefill_only:
                decode_batch = self.update_running_batch(running_batch)
                ret = (
                    decode_batch
                    if decode_batch is not None and not decode_batch.is_empty()
                    else None
                )
            else:
                ret = None

        # Handle DP attention and log stats
        ret = self.dp_attn_adapter.maybe_prepare_mlp_sync_batch(
            ret, need_sync=need_mlp_sync
        )
        # Decode->extend conversion keeps a heterogeneous dp step replayable.
        # A converted running batch stays the running batch; next step it comes
        # back as last_batch and is filtered in place, not merged with itself.
        ret = self.dp_attn_adapter.maybe_convert_decode_to_extend(ret)
        self._arm_prefill_decode_interval(ret)

        # Handle ngram embedding
        ret = self.ngram_embedding_manager.prepare_for_forward(
            ret, chunked_req=self.chunked_req
        )

        if ret:
            set_schedule_time_batch(ret)

        return NextBatchPlan(batch_to_run=ret, running_batch=running_batch)

    def init_min_free_slots_delayer(self):
        # DFlash auto-enables the legacy formula; other workloads opt in via
        # --min-free-slots-delay. Built independently of the prefill delayer.
        # Re-run when the admission cap changes, which sizes the default.
        self.min_free_slots_delayer: Optional[MinFreeSlotsDelayer] = None
        min_free_slots = resolve_min_free_slots(
            get_schedule().min_free_slots_delay,
            self.get_admission_cap(),
            is_dflash_family=self.spec_algorithm.is_dflash_family(),
        )
        if min_free_slots is not None:
            self.min_free_slots_delayer = MinFreeSlotsDelayer(
                min_free_slots=min_free_slots
            )

    def get_max_running_requests(self) -> int:
        """The most running requests this scheduler holds right now.

        Memory is sized by max_running_requests at startup; the cap, which
        /set_internal_state can change, only lowers it. Like
        --max-running-requests, the cap is global and split across the
        attention-DP ranks.
        """
        cap = get_schedule().max_running_requests_cap
        if cap is None:
            return self.max_running_requests
        per_rank_cap = max(1, cap // get_parallel().attn_dp_size)
        return min(per_rank_cap, self.max_running_requests)

    def get_admission_cap(self) -> int:
        """The most running requests one running batch admits right now: the
        scheduler's limit, lowered by the pipeline micro-batch size."""
        return min(
            get_parallel().pp_max_micro_batch_size, self.get_max_running_requests()
        )

    @staticmethod
    def _may_hold_or_borrow_req_row(req: Req) -> bool:
        """Fast predicate for waiting requests that may already own or borrow a row."""
        return req.kv.holds_kv or (req.session is not None and req.session.streaming)

    def _holds_or_borrows_req_row(self, req: Req) -> bool:
        """Count rows already owned by a request or its streaming session."""
        return req.kv.holds_kv or (
            req.session is not None
            and req.session.streaming
            and isinstance(self.tree_cache, UnifiedRadixCache)
            and self.tree_cache.session.will_lend_record(req)
        )

    def _count_waiting_held_rows(self) -> int:
        """Count waiting requests holding or borrowing a req row in O(tracked)."""
        tracked = self.waiting_queue.tracked_items()
        if tracked is not None:
            if not tracked:
                return 0
            return sum(self._holds_or_borrows_req_row(req) for req in tracked)
        return sum(self._holds_or_borrows_req_row(req) for req in self.waiting_queue)

    def get_num_allocatable_reqs(
        self,
        running_bs: int,
        beam_width: Optional[int] = None,
        running_batch: Optional[ScheduleBatch] = None,
        num_held_rows: int = 0,
        admitted_reqs: Sequence[Req] = (),
    ) -> int:
        slot_budget = self.get_admission_cap() - running_bs
        # Rows the counted requests may occupy: the free rows, plus the rows that
        # counted requests already hold (a continuing chunk, a session borrow),
        # minus the rows promised to beam members, both of running groups and of
        # leaders already admitted to the prefill being built.
        active_batch = running_batch or self.running_batch
        row_budget = max(
            self.req_to_token_pool.available_size()
            + num_held_rows
            - self.beam_coordinator.pending_member_rows(active_batch)
            - self.beam_coordinator.pending_member_rows_of(admitted_reqs),
            0,
        )
        res = min(slot_budget, row_budget)
        if beam_width is not None:
            # A beam candidate owns beam_width rows once decoding.
            res = min(res, row_budget // beam_width)

        # SLA: keep the architecture's own budgets and additionally respect
        # the latency/memory bounded batch size.
        if getattr(self, "enable_sla_constraint", False):
            res = min(
                res,
                self.get_num_allocatable_reqs_sla(
                    running_bs, self.max_running_requests
                ),
            )
            res = max(0, res)

        return res

    def get_new_batch_prefill(self, running_batch: ScheduleBatch) -> NextBatchPlan:
        prefill_delayer_single_pass = None
        if self.prefill_delayer:
            # Get max usage across all pools for prefill delay decision
            max_pool_usage = (
                self.pool_stats_observer.get_pool_stats().get_max_pool_usage()
            )
            coalesce_inputs = (
                dict(
                    running_batch=running_batch.batch_size(),
                    waiting_queue_len=len(self.waiting_queue),
                )
                if self.prefill_delayer.coalesce
                else {}
            )
            prefill_delayer_single_pass = PrefillDelayerSinglePassExecutor(
                self.prefill_delayer,
                token_usage=max_pool_usage,
                **coalesce_inputs,
            )

        ret, running_batch = self._get_new_batch_prefill_raw(
            prefill_delayer_single_pass=prefill_delayer_single_pass,
            running_batch=running_batch,
        )

        if self.prefill_delayer:
            observed_prefill_bs = prefill_delayer_single_pass.finalize(
                actual_prefill_bs=ret.batch_size() if ret is not None else 0
            )
            if observed_prefill_bs > 0:
                self.max_prefill_bs = self.prefill_bs_tracker.observe_attempt(
                    observed_prefill_bs
                )

        return NextBatchPlan(batch_to_run=ret, running_batch=running_batch)

    def _maybe_log_schedule_decision(
        self,
        *,
        can_run_list: List[Req],
        running_batch: ScheduleBatch,
        adder: PrefillAdder,
    ) -> None:
        if not self.log_schedule_decisions:
            return
        if get_parallel().attn_tp_rank != 0 or get_parallel().attn_cp_rank != 0:
            return
        # KV budget this pass saw: free now plus what eviction could reclaim.
        pool_stats = self.pool_stats_observer.get_pool_stats()
        counters = (
            len(self.waiting_queue),
            len(running_batch.reqs),
            len(adder.preempt_list),
            pool_stats.full_available_size,
            pool_stats.full_evictable_size,
        )
        if not can_run_list:
            # A blocked queue retries every iteration; log only state changes.
            if counters == self._last_empty_schedule_decision:
                return
            self._last_empty_schedule_decision = counters
        else:
            self._last_empty_schedule_decision = None

        picked_rids = [req.rid for req in can_run_list[:_MAX_LOGGED_RIDS]]
        num_hidden = len(can_run_list) - len(picked_rids)
        more = f" (+{num_hidden} more)" if num_hidden > 0 else ""
        num_left, num_running, num_preempted, kv_free, kv_evictable = counters
        logger.info(
            f"Schedule prefill: #picked={len(can_run_list)}, "
            f"#left-in-queue={num_left}, "
            f"#running={num_running}, "
            f"#preempted={num_preempted}, "
            f"kv-free-tokens={kv_free}, "
            f"kv-evictable-tokens={kv_evictable}, "
            f"picked-rids={picked_rids}{more}"
        )

    def _can_chunk_before_verdict(self, req: Req) -> bool:
        return not (
            get_schedule().launches_before_result
            or self.enable_staging
            or self.dynamic_chunk_sizer is not None
            or self.tree_cache.supports_mamba()
            or req.is_dllm()
            or req.session is not None
        )

    def _coalesce_pending_tokens(self) -> int:
        budget = self.prefill_delayer._coalesce_params.chunk
        pending = 0
        if self.chunked_req is not None:
            req = self.chunked_req
            pending = len(req.full_untruncated_fill_ids) - req.prefix_len
        for req in self.waiting_queue:
            if pending >= budget:
                break
            pending += prefill_work(self.tree_cache, req)
        return min(pending, budget)

    def _get_new_batch_prefill_raw(
        self,
        prefill_delayer_single_pass: Optional[PrefillDelayerSinglePassExecutor],
        running_batch: ScheduleBatch,
    ) -> Tuple[Optional[ScheduleBatch], ScheduleBatch]:
        chunked_req = self.chunked_req
        if chunked_req is not None and chunked_req.pp_linker_verdict_pending:
            if not self._can_chunk_before_verdict(chunked_req):
                return None, running_batch
            # The next chunk runs ahead of the verdict; a failed load aborts both.
            chunked_req.prefix_len = chunked_req.kv.kv_committed_len
        self.prefill_admission_no_token = False
        # Check if the grammar is ready in the grammar queue
        if self.grammar_manager.has_waiting_grammars():
            ready_grammar_requests = self.grammar_manager.get_ready_grammar_requests()
            for req in ready_grammar_requests:
                self._add_request_to_queue(req)

        waiting_held_rows = self._count_waiting_held_rows()
        if not self._prepare_prefill_admission(
            running_batch=running_batch, waiting_held_rows=waiting_held_rows
        ):
            return None, running_batch

        # After the early returns, so a full-batch pass does not scan the queue.
        self._ack_waiting_health_checks()
        # Get priority queue
        self.schedule_planner.poll_storage_prefetches(self.waiting_queue)
        consensus_now = (
            header.clock_s
            if self.schedule_planner.needs_consensus_clock
            and self.waiting_queue
            and (header := self.request_receiver.last_header) is not None
            else None
        )
        self.waiting_queue.reorder(
            self.schedule_planner.calc_priority(
                self.waiting_queue,
                running_batch.reqs,
                processed_tokens=self.processed_tokens_counter,
                bootstrap_queue=(
                    self.disagg_prefill_bootstrap_queue.queue
                    if self.disagg_prefill_bootstrap_queue is not None
                    else []
                ),
                consensus_now=consensus_now,
            )
        )

        if TEST_RETRACT and len(running_batch.reqs) > TEST_RETRACT_NO_PREFILL_BS:
            # If we are testing retraction and the running batch size exceeds
            # TEST_RETRACT_NO_PREFILL_BS, we skip the prefill to keep the requests
            # in the waiting queue.
            return None, running_batch

        if prefill_delayer_single_pass is not None and self.prefill_delayer.coalesce:
            # After the ranking above, num_matched_prefix_tokens is fresh.
            if not prefill_delayer_single_pass.negotiate_coalesce(
                local_prefillable=True,
                pending_tokens=self._coalesce_pending_tokens(),
                partial=self.chunked_req is not None,
            ):
                return None, running_batch
            prefill_delayer_single_pass = None

        adder = self._create_prefill_adder(
            running_batch=running_batch,
            prefill_delayer_single_pass=prefill_delayer_single_pass,
        )
        # The request between two chunks: in chunked_reqs, not in waiting_queue.
        resumed_req = self.chunked_req
        share_allows = None
        if resumed_req is not None:
            resumed_req.init_next_round_input()
            chunk_tokens = adder.chunk_budget(resumed_req)
            if adder.has_chunk_budget:
                chunk_tokens, share_allows = self.schedule_planner.plan_chunked_req(
                    resumed_req,
                    self.waiting_queue,
                    chunk_tokens,
                    self.page_size,
                    processed_tokens=self.processed_tokens_counter,
                    now=consensus_now,
                )
            if (
                adder.add_chunked_req(
                    resumed_req,
                    chunk_tokens,
                    self.truncation_align_size,
                    expandable=share_allows is not None,
                )
                is None
            ):
                # Its last chunk is in this batch.
                move([resumed_req], self.prefill_launched_reqs)
            if share_allows is not None and not adder.has_chunked_hold:
                share_allows = None

        running_loras = (
            self._prefill_running_loras(adder=adder, running_batch=running_batch)
            if self.enable_lora
            else None
        )
        with self.tree_cache.prefill_scan(
            adder.memory_budget, num_candidates=len(self.waiting_queue)
        ) as scan:
            self._scan_waiting_queue(
                adder=adder,
                running_batch=running_batch,
                scan=scan,
                waiting_held_rows=waiting_held_rows,
                running_loras=running_loras,
                chunk_share_allows=share_allows,
            )

        if share_allows is not None and adder.expand_chunked_req(
            self.truncation_align_size
        ):
            move([resumed_req], self.prefill_launched_reqs)

        return self._finish_prefill_batch(
            adder=adder,
            running_batch=running_batch,
            resumed_req=resumed_req,
        )

    def _prepare_prefill_admission(
        self, *, running_batch: ScheduleBatch, waiting_held_rows: int
    ) -> bool:
        """Reopen admission or reclaim a request row before ranking the queue."""
        if self.enable_priority_preemption or self.is_hybrid_swa or waiting_held_rows:
            # Reset batch_is_full to try preemption or admit session-owned rows.
            running_batch.batch_is_full = False
        if running_batch.is_empty():
            # An empty batch has no request left to leave, and only a leaving
            # request clears the flag elsewhere, so admission would stay shut.
            running_batch.batch_is_full = False

        if (
            running_batch.batch_is_full or len(self.waiting_queue) == 0
        ) and self.chunked_req is None:
            return False

        running_bs = len(running_batch.reqs)
        # Skipped during a chunked prefill: that pass must proceed regardless.
        if (
            self.min_free_slots_delayer is not None
            and self.chunked_req is None
            and self.min_free_slots_delayer.should_delay(
                running_bs=running_bs,
                num_allocatable_reqs=self.get_num_allocatable_reqs(
                    running_bs,
                    running_batch=running_batch,
                    num_held_rows=waiting_held_rows,
                ),
                num_waiting_reqs=len(self.waiting_queue),
            )
        ):
            return False

        num_allocatable_reqs = self.get_num_allocatable_reqs(
            running_bs,
            running_batch=running_batch,
            num_held_rows=waiting_held_rows,
        )
        if running_bs == 0 and self.chunked_req is None and num_allocatable_reqs <= 0:
            if self.get_prefill_adder_class().release_request_slot(
                self.tree_cache, self.waiting_queue
            ):
                num_allocatable_reqs = self.get_num_allocatable_reqs(
                    running_bs,
                    running_batch=running_batch,
                    num_held_rows=waiting_held_rows,
                )

        # A chunked request skips this check: it keeps its req_to_token row across
        # chunks, and under PP it (or a dllm request) may finish in another
        # microbatch, so holding it back here would leak its memory.
        if (
            num_allocatable_reqs <= 0
            and self.chunked_req is None
            and not self.enable_priority_preemption
        ):
            running_batch.batch_is_full = True
            return False
        return True

    def _create_prefill_adder(
        self,
        *,
        running_batch: ScheduleBatch,
        prefill_delayer_single_pass: Optional[PrefillDelayerSinglePassExecutor],
    ) -> PrefillAdder:
        # Determine chunked_prefill_size for this batch
        chunked_prefill_size = self.chunked_prefill_size
        if self.chunked_req is not None and self.dynamic_chunk_sizer is not None:
            history_len = self.chunked_req.prefix_len
            dynamic_size = self.dynamic_chunk_sizer.predict(history_len)
            if dynamic_size is not None:
                chunked_prefill_size = dynamic_size
        max_prefill_tokens = self.max_prefill_tokens
        num_mixed_decode_tokens = len(running_batch.reqs) if self.is_mixed_chunk else 0

        # Prefill policy
        # Get BLOCK_M from the backend for tile-budget admission logic
        attn_backend = self.tp_worker.model_runner.attn_backend
        if hasattr(attn_backend, "extend_attention_block_m"):
            prefill_tile_block_m = attn_backend.extend_attention_block_m
        else:
            prefill_tile_block_m = 64  # Fallback for non-Triton backends

        schedule = get_schedule()
        return self.get_prefill_adder_class()(
            self.page_size,
            self.tree_cache,
            self.token_to_kv_pool_allocator,
            running_batch,
            self.new_token_ratio_tracker.current,
            max_prefill_tokens,
            chunked_prefill_size,
            num_mixed_decode_tokens,
            self.priority_scheduling_preemption_threshold,
            max_prefill_bs=int(self.max_prefill_bs),
            max_running_requests=self.get_max_running_requests(),
            prefill_max_requests=schedule.prefill_max_requests,
            max_prefill_mm_patch_tokens=schedule.max_prefill_mm_patch_tokens,
            prefill_delayer_single_pass=prefill_delayer_single_pass,
            waiting_queue_len=len(self.waiting_queue),
            prefill_tile_block_m=prefill_tile_block_m,
            kv_awaiting_transfer=bool(self.disagg_prefill_transfer_queue),
        )

    def _prefill_running_loras(
        self, *, adder: PrefillAdder, running_batch: ScheduleBatch
    ) -> set[Optional[str]]:
        running_reqs = running_batch.reqs
        if get_parallel().pp_size > 1:
            running_reqs = [*running_reqs, *self._get_all_pp_reqs()]
        running_loras = {req.lora_id for req in running_reqs if not req.finished()}

        # Account for LoRAs that are already loaded in the adder, such as chunked requests
        running_loras.update(req.lora_id for req in adder.counted_reqs)

        if self.lora_drainer:
            lora_manager = self.tp_worker.model_runner.lora_manager
            self.lora_drainer.update_draining_state(
                self.waiting_queue,
                [*running_reqs, *adder.counted_reqs],
                pinned_loras=(
                    {uid for uid, ref in lora_manager.lora_refs.items() if ref.pinned}
                    if lora_manager.num_pinned_loras
                    else None
                ),
            )
        return running_loras

    def _scan_waiting_queue(
        self,
        adder: PrefillAdder,
        running_batch: ScheduleBatch,
        scan: PrefillScan,
        waiting_held_rows: int,
        running_loras: Optional[set[Optional[str]]],
        chunk_share_allows: Optional[Callable[[Req, int], bool]] = None,
    ) -> None:
        """Admit compatible waiting requests and abort permanently unschedulable ones."""
        if (
            adder.chunked_req_waits
            and self.disaggregation_mode == DisaggregationMode.PREFILL
            and self.has_bootstrapped_parked_chunk()
        ):
            # No KV for the next chunk of a bootstrapped request: refused as well.
            self.prefill_admission_no_token = True
        # Requests no memory will ever come back for; aborted after the loop.
        unschedulable: List[Req] = []
        streaming_sessions_enabled = bool(
            getattr(
                getattr(self, "server_args", None), "enable_streaming_session", False
            )
        )
        uncovered_released_mm: Optional[List[Req]] = None
        # Get requests from the waiting queue to a new prefill batch
        bounded_active = self.schedule_planner.bounded_lpm_active
        candidates = (
            self.schedule_planner.admission_candidates(self.waiting_queue)
            if bounded_active
            else self.waiting_queue
        )
        enable_mis = get_exec().features.enable_mis
        passed_over = 0
        for req in candidates:
            if bounded_active and not self.schedule_planner.allows_admission(req):
                break
            # A spent pass budget admits no one, even before the first
            # candidate: the resumed chunk or mixed decode rows can spend it.
            if adder.chunked_req_waits or adder.budget_state() == AddReqResult.OTHER:
                break
            if not self._compatible_prefill_candidate(
                req=req,
                admitted=adder.can_run_list,
                running_loras=running_loras,
                enable_mis=enable_mis,
            ):
                if bounded_active:
                    self.schedule_planner.mark_admission_skipped(req)
                continue
            if chunk_share_allows is not None and not chunk_share_allows(
                req, adder.rem_chunk_tokens
            ):
                passed_over += 1
                if (
                    adder.rem_chunk_tokens < self.page_size
                    or passed_over >= WAITING_QUEUE_PREFIX_MATCH_MAX
                ):
                    break
                if bounded_active:
                    self.schedule_planner.mark_admission_skipped(req)
                continue
            if not self._has_prefill_slot(
                req=req, adder=adder, running_batch=running_batch
            ):
                if waiting_held_rows and not self.enable_priority_preemption:
                    # A later continuation may already own its row.
                    if bounded_active:
                        self.schedule_planner.mark_admission_skipped(req)
                    continue
                running_batch.batch_is_full = True

            if running_batch.batch_is_full:
                if not self.enable_priority_preemption or not adder.preempt_to_schedule(
                    req, self.request_retirer
                ):
                    break

            if (
                self.enable_hicache_storage
                or self.enable_lmcache
                or self.enable_unified_cache_external_linker
            ) and not self._prefetch_ready(req):
                if bounded_active:
                    self.schedule_planner.mark_admission_skipped(req)
                continue

            with scan.match(req) as scope:
                if streaming_sessions_enabled:
                    mm_inputs = getattr(req, "multimodal_inputs", None)
                    if (
                        mm_inputs is not None
                        and mm_inputs.released_mm_before_pos > 0
                        and req.prefix_len < mm_inputs.released_mm_before_pos
                    ):
                        if uncovered_released_mm is None:
                            uncovered_released_mm = []
                        uncovered_released_mm.append(req)
                        continue
                if adder.should_defer(req):
                    break
                if self.enable_hicache_storage and not self._prepare_matched_prefetch(
                    req
                ):
                    if bounded_active:
                        self.schedule_planner.mark_admission_skipped(req)
                    continue

                outcome = adder.add_one_req(
                    req,
                    match=scope,
                    has_chunked_req=(self.chunked_req is not None),
                    truncation_align_size=self.truncation_align_size,
                )
                if outcome.scan_verdict == AddReqResult.UNSCHEDULABLE:
                    # No holder can free enough memory for a later retry.
                    unschedulable.append(req)
                    continue
                if outcome.admitted and running_loras is not None:
                    running_loras.add(req.lora_id)

                if outcome.scan_verdict == AddReqResult.NO_TOKEN:
                    # A cache may free capacity even when this request
                    # took the last token and kept its match.
                    running_batch.batch_is_full = adder.batch_is_full_after_no_token(
                        req
                    )
                    if not outcome.admitted:
                        self.prefill_admission_no_token = True
                if outcome.scan_verdict != AddReqResult.CONTINUE:
                    break

        for req in unschedulable:
            if self.disaggregation_mode == DisaggregationMode.PREFILL:
                # As a queued abort: the sender goes before the KV it reads.
                self.release_prefill_sender(req, abort_sender=True)
            self._abort_unavailable(
                req,
                message=(
                    "The request cannot be scheduled: it fits the KV memory "
                    "pool only once memory held elsewhere is freed, and "
                    "nothing that holds memory will free it."
                ),
            )

        if uncovered_released_mm is not None:
            for req in uncovered_released_mm:
                if self.disaggregation_mode == DisaggregationMode.PREFILL:
                    self.release_prefill_sender(req, abort_sender=True)
                self._abort_unavailable(
                    req,
                    message=(
                        "Streaming session cannot continue because its reusable KV "
                        "prefix no longer covers historical media whose features "
                        "were released."
                    ),
                )

    def _compatible_prefill_candidate(
        self,
        *,
        req: Req,
        admitted: List[Req],
        running_loras: Optional[set[Optional[str]]],
        enable_mis: bool,
    ) -> bool:
        if running_loras is not None and not self.can_schedule_lora_req(
            req, running_loras
        ):
            return False
        if not admitted:
            return True
        # A resumed chunk or the first admitted row sets the modes for the batch.
        first = admitted[0]
        return (
            (req.token_indices_to_pool is None) == (first.token_indices_to_pool is None)
            and (req.input_embeds is None) == (first.input_embeds is None)
            and (
                not enable_mis
                or (req.multi_item_delimiter_indices is None)
                == (first.multi_item_delimiter_indices is None)
            )
        )

    def _has_prefill_slot(
        self, *, req: Req, adder: PrefillAdder, running_batch: ScheduleBatch
    ) -> bool:
        running_bs = len(running_batch.reqs)
        candidate_beam_width = (
            req.beam_group.beam_width if req.beam_group is not None else None
        )
        counted_reqs = adder.counted_reqs
        num_held_rows = sum(r.kv.holds_kv for r in counted_reqs)
        num_held_rows += self._holds_or_borrows_req_row(req)
        return len(counted_reqs) < self.get_num_allocatable_reqs(
            running_bs,
            candidate_beam_width,
            running_batch=running_batch,
            num_held_rows=num_held_rows,
            admitted_reqs=counted_reqs,
        )

    def _prefetch_ready(self, req: Req) -> bool:
        prefetch_done = self.tree_cache.check_prefetch_progress(
            req.cache_request_handle
        )
        req.time_stats.observe_storage_prefetch_ready(prefetch_done)
        if not prefetch_done:
            return False
        # Pop the L3-loaded span. Unified cache exposes its absolute
        # start so cache-mode L2/L3 attribution survives L3-tail eviction.
        loaded_tokens, loaded_start = self.tree_cache.pop_prefetch_loaded_span(
            req.cache_request_handle
        )
        if loaded_tokens > 0:
            req.storage_hit_length = loaded_tokens
            req.storage_hit_start = loaded_start
            # Cache-mode host memory is a resident L2 tier. Buffer mode
            # marks the staged span when the buffered hit is surfaced.
            req.host_hit_is_storage = False
        return True

    def _finish_prefill_batch(
        self,
        adder: PrefillAdder,
        running_batch: ScheduleBatch,
        *,
        resumed_req: Optional[Req],
    ) -> Tuple[Optional[ScheduleBatch], ScheduleBatch]:
        # Update waiting queue
        can_run_list: List[Req] = adder.can_run_list
        if len(can_run_list) == 0:
            # Preemption already released these requests; requeue them even
            # though the request they made room for was not admitted.
            for req in adder.preempt_list:
                self._add_request_to_queue(req)
            # Empty passes are the key signal for head-of-line blocking.
            self._maybe_log_schedule_decision(
                can_run_list=can_run_list, running_batch=running_batch, adder=adder
            )
            return None, running_batch

        can_run_set = set(can_run_list)
        retries = self.tree_cache.storage_prefetch_retries
        if self.enable_hicache_storage and retries is not None:
            for req in can_run_list:
                retries.cancel(req.rid)
        # Every other request of the batch comes from the waiting queue.
        admitted = [req for req in can_run_list if req is not resumed_req]
        self.invariant_checker.check_admitted(admitted)
        new_chunked_req = adder.new_chunked_req
        if new_chunked_req is not None:
            # Update chunked prefill
            assert self.chunked_req is None
            move([new_chunked_req], self.chunked_reqs)
        move(
            [req for req in admitted if req is not new_chunked_req],
            self.prefill_launched_reqs,
        )
        if adder.preempt_list:
            for req in adder.preempt_list:
                self._add_request_to_queue(req)

        # After the re-queue, so #left-in-queue is what the next pass sees.
        self._maybe_log_schedule_decision(
            can_run_list=can_run_list, running_batch=running_batch, adder=adder
        )

        set_time_batch(can_run_list, "set_forward_entry_time")

        batch_chunked_req = (
            self.chunked_req if self.chunked_req in can_run_set else None
        )
        new_batch = self._build_prefill_batch(
            adder=adder,
            running_batch=running_batch,
            batch_chunked_req=batch_chunked_req,
        )
        running_batch = self._mix_prefill_with_running(
            new_batch=new_batch,
            running_batch=running_batch,
        )
        return new_batch, running_batch

    def _build_prefill_batch(
        self,
        *,
        adder: PrefillAdder,
        running_batch: ScheduleBatch,
        batch_chunked_req: Optional[Req],
    ) -> ScheduleBatch:
        can_run_list = adder.can_run_list
        new_batch = ScheduleBatch.init_new(
            can_run_list,
            self.req_to_token_pool,
            self.token_to_kv_pool_allocator,
            self.tree_cache,
            self.model_config,
            self.spec_algorithm,
            chunked_req=batch_chunked_req,
            device=self.device,
        )

        new_batch.contains_last_prefill_chunk = len(can_run_list) != int(
            batch_chunked_req is not None
        )
        new_batch.hisparse_coordinator = self.hisparse_coordinator

        if self.enable_hierarchical_cache or self.enable_unified_cache_external_linker:
            # todo (zhiqiang): disable cuda graph execution if hicache loading triggered
            new_batch.hicache_consumer_index = (
                self.tree_cache.ready_to_load_host_cache()
            )

        new_batch.prepare_for_extend()
        self.sampling_params_pool.admit(new_batch.reqs)

        protect_prefill_windows(
            can_run_list, prefill_aware=self.tp_worker.model_runner.prefill_aware_swa
        )

        # Record prefill stats for logging after forward.
        new_batch.prefill_stats = PrefillStats.from_adder(
            adder,
            running_batch.reqs,
            self.enable_priority_scheduling,
            num_pending_tokens=self.load_inquirer._get_num_pending_tokens(
                chunk_deduct=(
                    batch_chunked_req.extend_len if batch_chunked_req is not None else 0
                ),
            ),
        )

        return new_batch

    def _mix_prefill_with_running(
        self, *, new_batch: ScheduleBatch, running_batch: ScheduleBatch
    ) -> ScheduleBatch:
        if (
            self.is_mixed_chunk
            and not running_batch.is_empty()
            # mix_with_running cats input_ids but not input_embeds — shapes would mismatch
            and new_batch.input_embeds is None
            # Beam member rows are not supported inside a mixed extend batch.
            and all(r.beam_group is None for r in running_batch.reqs)
            # Prefill-only (scoring, max_new_tokens=0) rows must stay in an
            # is_prefill_only batch; mixing would sample them.
            and not any(r.is_prefill_only for r in new_batch.reqs)
        ):
            finishing_reqs = self._reqs_finishing_inflight(running_batch)
            running_batch.filter_batch(reqs_to_exclude=finishing_reqs)
            if finishing_reqs:
                running_batch.batch_is_full = False
            # The prefill admitted above may leave no KV room for the decode
            # rows. They then sit out this step and decode on the next decode
            # step, which fits them; a mixed step does not retract them.
            if not running_batch.is_empty() and running_batch.check_decode_mem():
                running_batch.prepare_for_decode()
                new_batch.mix_with_running(running_batch)
                new_batch.decoding_reqs = running_batch.reqs
                if (
                    not get_schedule().launches_before_result
                    and not self.spec_algorithm.is_none()
                ):
                    # Non-overlap spec never writes the relay; stash the
                    # tails' pending tokens for the mixed input resolve.
                    last_tokens = torch.tensor(
                        [r.output_ids[-1] for r in running_batch.reqs],
                        dtype=torch.int64,
                        device=self.device,
                    )
                    self.future_map.stash_bonus_tokens(
                        running_batch.req_pool_indices, last_tokens
                    )
                running_batch = ScheduleBatch(
                    reqs=[], batch_is_full=running_batch.batch_is_full
                )
        else:
            new_batch.decoding_reqs = None

        return running_batch

    def can_schedule_lora_req(
        self, req: Req, running_loras: set[Optional[str]]
    ) -> bool:
        """
        Check if a LoRA request can be scheduled.

        This method checks two conditions:
        1. The drainer allows scheduling (based on draining state)
        2. The LoRA adapter can be loaded (either already running or can be added)
        """
        if self.lora_drainer and not self.lora_drainer.can_schedule(req):
            return False

        if req.lora_id in running_loras:
            return True

        if self.enable_lora_overlap_loading:
            # For overlapping loading of LoRA weights with computation, we will load each
            # adapter one at a time, as opposed to loading them in one batch
            return self.lora_overlap_loader.try_overlap_load_lora(
                req.lora_id, running_loras
            )
        else:
            new_lora_set = {req.lora_id} | running_loras
            return self.tp_worker.model_runner.lora_manager.validate_lora_batch(
                new_lora_set
            )

    def _get_all_pp_reqs(self) -> List[Req]:
        return [
            req
            for batch in (*self.running_mbs, *self.mbs)
            if batch is not None
            for req in batch.reqs
            if not req.finished()
        ]

    def request_lists(self) -> Dict[ListKind, ReqList]:
        """The lists that hold the live requests, by kind. A request is in at
        most one."""
        lists = {
            ListKind.WAITING: self.waiting_queue,
            ListKind.GRAMMAR: self.grammar_manager.grammar_queue,
            ListKind.CHUNKED: self.chunked_reqs,
            ListKind.PREFILL_LAUNCHED: self.prefill_launched_reqs,
            ListKind.DECODING: self.running_reqs,
        }
        # Read at call time: a PD role switch rebuilds the PD queues.
        if self.disagg_prefill_bootstrap_queue is not None:
            lists[ListKind.PD_BOOTSTRAP] = self.disagg_prefill_bootstrap_queue.queue
            lists[ListKind.PD_ROOM_WAITERS] = (
                self.disagg_prefill_bootstrap_queue.room_waiters
            )
        lists[ListKind.PD_SENDING] = self.disagg_prefill_transfer_queue
        if self.dllm_config is not None:
            # It also holds the requests the current round runs.
            lists[ListKind.DLLM] = self.dllm_manager.waiting_queue
        components = (
            self.disagg_decode_prealloc_queue,
            self.disagg_decode_transfer_queue,
            self.hisparse_coordinator,
            self.uocr_runtime,
            self.deferred_responses,
            self.decode_offload_manager,
        )
        for component in components:
            if component is None:
                continue
            component_lists = component.request_lists()
            assert lists.keys().isdisjoint(component_lists), sorted(
                lists.keys() & component_lists.keys()
            )
            lists.update(component_lists)
        return lists

    def still_in_batch(self, req: Req) -> bool:
        """Whether `req` is still in the batch: in running, prefill_launched or
        chunked. A step's result commits only on the rows still in the batch; a
        request that left (finished, retracted, aborted) since the step launched is
        skipped."""
        return (
            req in self.running_reqs
            or req in self.prefill_launched_reqs
            or req in self.chunked_reqs
        )

    def _on_step_launch(self, batch: ScheduleBatch) -> Optional[ForwardLaunch]:
        """The bookkeeping of every step launch, before its forward is issued.
        Returns the unified pool's launch record, which the step's result
        carries to `_on_step_processed`."""
        self.metrics_reporter.record_scheduler_active(time.monotonic_ns())
        self.forward_ct += 1
        if self.gc_controller is not None:
            self.gc_controller.on_batch(self.forward_ct)
        batch.forward_iter = self.forward_ct
        batch.launch_ts = time.monotonic()
        batch.after_idle_gap = self._sched_idled
        self._sched_idled = False

        # Accumulate the prefill-token counter used for HRRN and shortest-prefill-first
        # aging, and for UniBoost's arrival under tp or pp > 1.
        # A batch reused for decode keeps its stale extend_num_tokens, so count extend batches only.
        if batch.forward_mode.is_extend() and batch.extend_num_tokens:
            self.processed_tokens_counter += batch.extend_num_tokens

        if self.scripted_scheduler_hook is not None:
            self.scripted_scheduler_hook.on_run_batch(batch)

        # Whether to run the profiler; a capture it starts here covers this step.
        self.profiler_manager._profile_batch_predicate(batch)
        batch.add_inflight_step()
        # A pool that hands freed pages out from the schedule stream keeps the
        # pages freed while this step's forward runs pending until processed.
        forward_steps = forward_steps_of(
            getattr(self, "token_to_kv_pool_allocator", None)
        )
        launch = None if forward_steps is None else forward_steps.forward_launched()
        self.invariant_checker.run(CheckPhase.LAUNCH, batch)
        return launch

    def _on_step_forward_recorded(self, forward_done) -> bool:
        """The launched step's forward is enqueued and ``forward_done`` records
        its end; pages freed from now on wait for it. Returns whether the pool
        keeps them pending on it."""
        forward_steps = forward_steps_of(
            getattr(self, "token_to_kv_pool_allocator", None)
        )
        if forward_steps is None:
            return False
        forward_steps.forward_recorded(forward_done)
        return True

    def _on_step_processed(
        self,
        batch: ScheduleBatch,
        result: Optional[Union[GenerationBatchResult, EmbeddingBatchResult]],
    ) -> None:
        """The bookkeeping of every step once its result is processed."""
        self.invariant_checker.run(CheckPhase.RESULT, batch)
        batch.drop_inflight_step()
        # The pages freed while the forward ran join the free lists. Every
        # result processor has already synchronized an event recorded behind
        # the step's `forward_done`: its `copy_done`, or on a pipeline stage its
        # `d2h_event` (see `_pp_result_done_event`).
        forward_steps = forward_steps_of(
            getattr(self, "token_to_kv_pool_allocator", None)
        )
        if forward_steps is not None:
            forward_steps.forward_processed(getattr(result, "forward_launch", None))

    def _reqs_finishing_inflight(self, batch: ScheduleBatch) -> List[Req]:
        """Requests whose step in flight commits their last output by length."""
        if not self.enable_skip_finishing_decode:
            return []
        return [
            req
            for req in batch.reqs
            if req.inflight_steps > 0
            and req.beam_group is None
            and req.next_output_finishes_by_length()
        ]

    def update_running_batch(self, batch: ScheduleBatch) -> Optional[ScheduleBatch]:
        """Update the running decoding batch in place; None skips decode this step."""
        update = self._try_update_running_batch(batch)
        if isinstance(update, DecodePressure):
            return self._resolve_decode_pressure(
                pressure=update, result_processed=False
            )
        return update

    def _try_update_running_batch(
        self, batch: ScheduleBatch
    ) -> ScheduleBatch | DecodePressure | None:
        initial_bs = batch.batch_size()

        # SLA: clear per-step timing state on every path, including early returns.
        if getattr(self, "enable_sla_constraint", False):
            self.current_batch_start_time = None
            self.current_decode_batch_size = 0

        finishing_reqs = self._reqs_finishing_inflight(batch)
        batch.filter_batch(reqs_to_exclude=finishing_reqs)
        if batch.is_empty():
            batch.batch_is_full = False
            return batch

        if self.uocr_runtime is not None:
            # Retained document windows yield to running requests before retraction.
            self.uocr_runtime.free_for_decode(batch)
        kv_full = not batch.check_decode_mem()
        if kv_full and finishing_reqs:
            # The queued result frees the finishing requests' KV at the end of
            # this step; decode the rest next step instead of retracting them.
            batch.batch_is_full = False
            return None

        forced = TEST_RETRACT and self.forward_ct % TEST_RETRACT_INTERVAL == 0
        if kv_full or forced:
            return DecodePressure(
                batch=batch, initial_bs=initial_bs, kv_full=kv_full, forced=forced
            )

        return self._finish_running_batch(batch=batch, initial_bs=initial_bs)

    def _resolve_decode_pressure(
        self, pressure: DecodePressure, *, result_processed: bool
    ) -> ScheduleBatch:
        batch = pressure.batch
        if result_processed:
            batch.filter_batch()
            if batch.is_empty():
                batch.batch_is_full = False
                return batch

        offload = self.decode_offload_manager
        if offload is not None:
            # A finished request may release its KV when its final copy completes.
            offload.check_offload_progress()

        # retract_decode always takes a first victim from a multi-row batch.
        kv_full = pressure.kv_full
        if result_processed or offload is not None:
            kv_full = not batch.check_decode_mem()

        return self._finish_running_batch(
            batch=batch,
            initial_bs=pressure.initial_bs,
            kv_full=kv_full,
            forced=pressure.forced,
        )

    def _finish_running_batch(
        self,
        batch: ScheduleBatch,
        initial_bs: int,
        *,
        kv_full: bool = False,
        forced: bool = False,
    ) -> ScheduleBatch:
        if kv_full or forced:
            if self.decode_offload_manager is not None:
                self.decode_offload_manager.require_no_pending_offload()
            old_available_tokens = self.token_to_kv_pool_allocator.available_size()
            old_ratio = self.new_token_ratio_tracker.current
            mamba_allocator = self.tree_cache.token_to_kv_pool_allocator.state_slots
            old_mamba_available = (
                mamba_allocator.available_size()
                if mamba_allocator is not None
                else None
            )
            retracted_reqs, new_token_ratio, reqs_to_abort = retract_decode(
                batch=batch, request_retirer=self.request_retirer
            )
            new_available_tokens = self.token_to_kv_pool_allocator.available_size()
            new_token_gained = new_available_tokens - old_available_tokens
            mamba_num_gained = (
                mamba_allocator.available_size() - old_mamba_available
                if mamba_allocator is not None
                else None
            )

            self.metrics_reporter.record_retractions(
                retracted_reqs, aborted=reqs_to_abort
            )
            self.new_token_ratio_tracker.current = new_token_ratio
            for req in reqs_to_abort:
                # retract_decode recorded the reason and freed any member rows.
                self.request_retirer.abort_retracted(req, reason=req.to_finish)

            msg_prefix = (
                "KV cache pool is full. Retract requests. "
                if kv_full
                else "Testing retraction. "
            )
            msg_details = f"#retracted_reqs: {len(retracted_reqs)}, #new_tokens_gained: {new_token_gained}"
            if mamba_num_gained is not None:
                msg_details += f", #mamba_num_gained: {mamba_num_gained}"
            if kv_full:
                msg_details += (
                    f", #new_token_ratio: {old_ratio:.4f} -> {new_token_ratio:.4f}"
                )
            logger.warning(msg_prefix + msg_details)

            for req in retracted_reqs:
                self._add_request_to_queue(req, is_retracted=True)
        else:
            self.new_token_ratio_tracker.decay_step()

        if batch.batch_size() < initial_bs:
            batch.batch_is_full = False

        if batch.is_empty():
            return batch

        # SLA: adaptive decode batch-size limit and latency sampling. Placed
        # after main's own resets so the flag is not overwritten.
        if getattr(self, "enable_sla_constraint", False) and batch.forward_mode.is_decode():
            sla_max_running_reqs = self._update_sla_bounds()
            current_bs = batch.batch_size()
            if current_bs > sla_max_running_reqs:
                logger.warning(
                    f"[SLA-Limit] bs={current_bs} > sla_max={sla_max_running_reqs}, marking batch full"
                )
                batch.batch_is_full = True
                self.new_token_ratio_tracker.current = min(
                    self.new_token_ratio_tracker.current * self.SLA_TOKEN_RATIO_BOOST,
                    self.new_token_ratio_tracker.init,
                )
            else:
                batch.batch_is_full = False
            self.current_batch_start_time = time.perf_counter()
            self.current_decode_batch_size = current_bs

        # Update batch tensors
        batch.prepare_for_decode()
        return batch

    def record_batch_in_overlap(self, batch: ScheduleBatch):
        # FIXME(lsyin): hacky way to keep a reference to avoid GPU tensors being freed by torch GC
        # NOTE: More Reliable: record all tensors into the forward stream
        # NOTE: - for all future tensors, we shall always read from future map
        #       - for all non-future tensors (produced only by schedule stream),
        #       we shall keep its reference not being release during all the forwarding pass
        # Snapshot all fields: spec V2 rebinds seq_lens / spec_info mid-forward.
        attr_snapshot = schedule_batch_field_values(batch)
        self.batch_record_ct = (self.batch_record_ct + 1) % 2
        retired = self.batch_record_buf[self.batch_record_ct]
        # List (not tuple) so that workers can register additional refs via
        # GenerationBatchResult.extra_keep_alive_refs after forward returns.
        self.batch_record_buf[self.batch_record_ct] = [batch, attr_snapshot]
        if (
            retired is not None
            and self.uocr_runtime is not None
            and self.uocr_runtime.overlap_release is not None
        ):
            # Dropping the last refs can free large multimodal tensors; do it off-thread.
            self.uocr_runtime.overlap_release.defer(retired)

    @contextmanager
    def _forward_isolation(self, batch: ScheduleBatch, *, overlap: bool):
        """Make SB transactional across one forward (overlap and non-overlap).

        1. Snapshot SB fields so V2's mid-forward mutations (forward_mode /
           input_ids / seq_lens / spec_info / ...) can be undone. V1 / non-spec
           only need sampling_info restored - V1 carries spec_info forward as
           next-iter draft input.
        2. Substitute sampling_info with a forward-only copy, so the forward's
           edits to it do not reach the scheduler's.
        3. (overlap=True only) Pin (batch, snapshot) into batch_record_buf
           for 2 iters so GPU tensors in the snapshot survive the caching
           allocator past the forward stream. Must run AFTER the sampling_info
           swap so the forward-only copy gets pinned. The non-overlap (sync) path
           runs on a single stream and doesn't allocate batch_record_buf, so it
           passes overlap=False.
        """
        # 1. snapshot
        snapshot_v2_full = not batch.spec_algorithm.is_none()
        sched_snapshot = (
            dict(
                zip(
                    schedule_batch_field_names(type(batch)),
                    schedule_batch_field_values(batch),
                )
            )
            if snapshot_v2_full
            else None
        )
        sched_sampling_info = batch.sampling_info

        # 2. sampling_info substitute
        if sched_sampling_info is not None:
            batch.sampling_info = sched_sampling_info.copy_for_forward()

        # 3. pin for 2-iter tensor lifetime (overlap path only)
        if overlap:
            self.record_batch_in_overlap(batch)

        try:
            yield
        finally:
            if snapshot_v2_full:
                # Plain dataclass fields (no descriptors, no __setattr__ hook).
                batch.__dict__.update(sched_snapshot)
            else:
                batch.sampling_info = sched_sampling_info

    def _record_unified_forward(
        self,
        *,
        batch: ScheduleBatch,
        stream,
        written_tokens: Optional[torch.Tensor],
    ):
        """Record a forward just launched on ``stream`` with the unified pool,
        so that no page move races it, and return the event that marks its end.

        The write set is gathered on the schedule stream, where compaction
        reads it."""
        forward_done = self.device_module.Event()
        forward_done.record(stream=stream)
        with self.device_module.stream(self.schedule_stream):
            record_forward_writes(
                kv_storage_of(self.req_to_token_pool, self.token_to_kv_pool_allocator),
                batch,
                forward_done,
                written_tokens,
            )
        self._on_step_forward_recorded(forward_done)
        return forward_done

    def _set_sampling_launch_state(self, batch: ScheduleBatch) -> None:
        if batch.forward_mode.is_decode():
            if batch.decode_rows is None or not batch.decode_rows.matches(batch):
                batch.decode_rows = DecodeRows.build(batch, self.sampling_params_pool)
            rows = batch.decode_rows.sampling_rows.for_another_launch()
        else:
            # A beam tail's member rows follow the requests' rows; they take no params.
            num_reqs = len(batch.reqs)
            rows = self.sampling_params_pool.gather(
                batch.req_pool_indices[:num_reqs],
                batch.req_pool_indices_cpu[:num_reqs],
            )
        batch.sampling_info.set_launch_state(
            batch.reqs, rows, num_prefill_rows=batch.num_prefill_rows()
        )

    @scheduler_stage_method(SCHEDULER_STAGE_RUN_BATCH)
    def run_batch(
        self,
        batch: ScheduleBatch,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> Union[GenerationBatchResult, EmbeddingBatchResult]:
        """Run a batch."""
        launch = self._on_step_launch(batch)

        if self.forward_sleep_time is not None:
            logger.info(f"Scheduler.run_batch sleep {self.forward_sleep_time}s")
            time.sleep(self.forward_sleep_time)

        # Place holder handling for pd-disagg decode event loop
        if batch.forward_mode.is_prebuilt():
            ret = self._run_batch_prebuilt(batch)
            # An inner idle batch ran as its own step: its result carries its
            # own launch.
            if ret.forward_launch is None:
                ret.forward_launch = launch
            return ret

        # PD prefill: early-send cached prefix KV, overlapping the suffix forward.
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            # A load-back submitted in this build may still be writing pages that a
            # later request matched as device prefix; don't early-send them (#44070).
            load_pending = batch.hicache_consumer_index >= 0 or batch.pp_linker_load
            for req in batch.reqs:
                self.maybe_send_cached_prefix(req, allow_send=not load_pending)

        # Run forward
        if self.is_generation:
            self._set_sampling_launch_state(batch)
            if get_schedule().launches_before_result:
                # Self-gates on batch.spec_info.future_indices; non-spec_v2
                # no-ops (ForwardBatch.init_new lazily computes the sum).
                gpu_only_lens = (
                    _is_hip
                    and self._confidence_budget_prepare is None
                    and not getattr(self.future_map, "needs_cpu_seq_lens", True)
                )
                if not gpu_only_lens:
                    self.future_map.resolve_seq_lens_cpu(batch)
                if self._confidence_budget_prepare is not None:
                    self._confidence_budget_prepare(batch, self.future_map)

                with self.forward_stream_ctx:
                    _order_stream_after(
                        self.forward_stream,
                        self.schedule_stream,
                        self._sched_to_fwd_event,
                    )
                    if gpu_only_lens:
                        # publish_ready was recorded on forward_stream: stream order
                        # fences the gather, no host sync / event wait needed.
                        self.future_map.resolve_seq_lens_cpu(batch, stream_ordered=True)
                    # resolve consumes SB staging (prefill_input_ids_cpu /
                    # mix_running_indices). Run OUTSIDE isolation so the
                    # snapshot captures the post-consume state — restoring
                    # post-forward must not un-consume staging.
                    if batch.is_dllm():
                        resolve_dllm_inputs(batch)
                        input_ids_from_graph = False
                    else:
                        input_ids_from_graph = self.resolve_forward_inputs(
                            batch, self.future_map
                        )

                    with self._forward_isolation(batch, overlap=True):
                        future_indices = batch.req_pool_indices

                        # Spec_v2 fires on_publish mid-worker (between verify and
                        # draft_extend) so schedule prep can overlap with draft_extend.
                        # Non-spec has no later work — scheduler publishes after return.
                        fwd_kwargs = {}
                        if not batch.spec_algorithm.is_none():
                            fwd_kwargs["on_publish"] = partial(
                                self.future_map.publish, future_indices
                            )

                        if input_ids_from_graph:
                            fwd_kwargs["input_ids_from_graph"] = True

                        # FIXME: pp is not compatible with overlap
                        batch_result = self.model_worker.forward_batch_generation(
                            batch, **fwd_kwargs
                        )
                        # Deferred decode graph I/O owns this step's relay.
                        if (
                            batch.spec_algorithm.is_none()
                            and not input_ids_from_graph
                            and not batch.is_dllm()
                        ):
                            self.future_map.publish(future_indices, batch.seq_lens + 1)
                        # Park any refs the worker wants kept alive 2 iters
                        # (cross-stream tensor lifetime; pinned in the same
                        # ring slot as the SB attr snapshot).
                        if batch_result.extra_keep_alive_refs:
                            self.batch_record_buf[self.batch_record_ct].extend(
                                batch_result.extra_keep_alive_refs
                            )
                        if self.enable_unified_memory:
                            # Before copy_to_cpu, so the event covers only the forward.
                            batch_result.unified_forward_done = (
                                self._record_unified_forward(
                                    batch=batch,
                                    stream=self.forward_stream,
                                    written_tokens=batch.out_cache_loc,
                                )
                            )
                        # FIXME(lsyin): maybe move this to forward_batch_generation
                        batch_result.copy_done = self._next_copy_done_event()
                        self._relay_forward_payload(batch, future_indices, batch_result)
                        if _is_hip:
                            # Cross-stream sync costs more than the tiny D2H it
                            # overlaps.
                            batch_result.copy_to_cpu(
                                return_logprob=batch.return_logprob,
                                return_hidden_states=batch.return_hidden_states,
                            )
                        else:
                            self._copy_result_to_cpu(batch_result, batch)

                # Next-iter input_ids relayed via future_map.
                batch.input_ids = None

                if not batch.spec_algorithm.is_none():
                    batch.spec_info = batch_result.next_draft_input
                    batch.spec_info.future_dsa_topk_indices_available = (
                        batch.spec_info.dsa_topk_indices is not None
                    )
                    batch.spec_info.future_indices = future_indices
            elif not batch.spec_algorithm.is_none():
                is_verify_round = get_parallel().pp_size > 1 and not (
                    batch.forward_mode.is_extend() or batch.is_extend_in_batch
                )
                # The relayed tree is what the requests carry between rounds;
                # the rebuild below swaps it for this round's verify input, so
                # hold on to it and put it back once the forward is done.
                relay_input = batch.spec_info if is_verify_round else None
                if is_verify_round:
                    # PP+spec decode: every stage rebuilds the same verify
                    # input from relayed per-req state (draft lives on the
                    # last stage only).
                    self._pp_spec_rebuild_verify_input(batch)
                if not self.pp_group.is_last_rank:
                    # PP+spec: non-last stages run only their model chunk on
                    # the verify-shaped batch; sampling, accept and draft all
                    # live on the last stage. The plain tp_worker path already
                    # returns pp_hidden_states_proxy_tensors for relay.
                    self.resolve_forward_inputs(batch, self.future_map)
                    if is_verify_round:
                        from sglang.srt.speculative.eagle_utils import (
                            eagle_prepare_for_verify,
                        )

                        # Isolation is load-bearing: eagle_prepare_for_verify
                        # mutates SB fields (forward_mode -> TARGET_VERIFY,
                        # input_ids, out_cache_loc); without the restore the
                        # next get_next_batch_to_run treats this decode batch
                        # as extend and re-merges it (duplicate reqs).
                        with self._forward_isolation(batch, overlap=False):
                            verify_forward_batch, can_run_cuda_graph = (
                                eagle_prepare_for_verify(
                                    batch.spec_info,
                                    self.req_to_token_pool,
                                    batch,
                                    self.tp_worker,
                                )
                            )
                            batch_result = self.tp_worker.forward_batch_generation(
                                batch=None,
                                forward_batch=verify_forward_batch,
                                pp_proxy_tensors=pp_proxy_tensors,
                                is_verify=True,
                            )
                        batch_result.can_run_cuda_graph = can_run_cuda_graph
                        # The isolation above restores batch.out_cache_loc, but
                        # this stage still has to compact its own accepted-path
                        # KV once the last stage relays which nodes it kept, so
                        # the verify slots have to outlive the forward.
                        batch_result.spec_verify_out_cache_loc = (
                            verify_forward_batch.out_cache_loc
                        )
                    else:
                        batch_result = self.model_worker.forward_batch_generation(
                            batch, pp_proxy_tensors=pp_proxy_tensors
                        )
                    batch.input_ids = None
                    # The verify input is per-round; between iterations
                    # spec_info carries the relayed tree, which is
                    # merge/filter-safe.
                    batch.spec_info = relay_input
                else:
                    # Non-overlap: drive the V2 worker synchronously (no
                    # future_map relay / on_publish).
                    self.resolve_forward_inputs(batch, self.future_map)
                    with self._forward_isolation(batch, overlap=False):
                        batch_result = self.model_worker.forward_batch_generation(
                            batch, pp_proxy_tensors=pp_proxy_tensors
                        )
                    # The isolation restore reverted the worker's in-forward SB edits;
                    # re-apply what must carry to the next iter. Under PP the
                    # tail draft already consumed the draft input in-round, and
                    # the next round's tree comes from the relay, so the last
                    # stage carries the same relayed tree as the others.
                    batch.spec_info = (
                        relay_input
                        if is_verify_round
                        else batch_result.next_draft_input
                    )
                    new_seq_lens = batch_result.new_seq_lens
                    # Extend rounds return batch.seq_lens itself; copying it back
                    # would block the scheduler until the whole forward has run.
                    if new_seq_lens is not None and new_seq_lens is not batch.seq_lens:
                        batch.seq_lens = new_seq_lens
                        if batch.seq_lens_cpu is not None:
                            batch.seq_lens_cpu = new_seq_lens.to("cpu")
                            batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
                    batch.input_ids = None  # rebuilt next iter from draft_token
                    self.update_cache_from_scheduler(batch, batch_result)
                    # Only the last PP rank owns real results requiring D2H; other ranks
                    # consume device tensors rebuilt from the output ring.
                    batch_result.copy_done = self.device_module.Event()
                    if (
                        batch_result.has_sampled_token_ids
                        and get_parallel().pp_size == 1
                    ):
                        batch_result.copy_to_cpu(
                            return_logprob=batch.return_logprob,
                            return_hidden_states=batch.return_hidden_states,
                        )
            else:
                kwargs = (
                    {"pp_proxy_tensors": pp_proxy_tensors}
                    if self.spec_algorithm.is_none()
                    else {}
                )
                if self.enable_lora and get_parallel().pp_size > 1:
                    kwargs["pp_loras"] = {
                        req.lora_id for req in self._get_all_pp_reqs()
                    }
                self.resolve_forward_inputs(batch, self.future_map)
                batch_result = self.model_worker.forward_batch_generation(
                    batch, **kwargs
                )
                if batch_result.has_sampled_token_ids:
                    # Non-spec: relay via future_map, gathered next iter.
                    self._relay_forward_payload(
                        batch, batch.req_pool_indices, batch_result
                    )
                    batch.input_ids = None
                self.update_cache_from_scheduler(batch, batch_result)
                self._copy_auxiliary_output_to_cpu(batch, batch_result)

            if self.uocr_runtime is not None:
                # Commit the overlap text before the next batch is built from this one.
                self.uocr_runtime.after_forward(batch, chunked_req=self.chunked_req)
            if (
                self.enable_unified_memory
                and not get_schedule().launches_before_result
                and get_parallel().pp_size > 1
            ):
                # A pipeline stage schedules its next microbatch while this
                # forward runs; the current stream is the one the forward ran on.
                # A single stage runs the forward on the schedule stream and
                # processes its result before the next allocation, so it records
                # nothing.
                batch_result.unified_forward_done = self._record_unified_forward(
                    batch=batch,
                    stream=self.device_module.current_stream(),
                    written_tokens=batch.out_cache_loc,
                )

            # These 2 values are needed for processing the output, but the values can be
            # modified by overlap schedule. So we have to copy them here so that
            # we can use the correct values in output processing.
            if batch.return_logprob or batch.return_hidden_states:
                batch_result.extend_input_len_per_req = (
                    list(batch.extend_lens) if batch.forward_mode.is_extend() else None
                )
            else:
                batch_result.extend_input_len_per_req = None

            if batch.return_logprob:
                batch_result.extend_logprob_start_len_per_req = (
                    batch.extend_logprob_start_lens
                )
            else:
                batch_result.extend_logprob_start_len_per_req = None

            ret = batch_result
        else:  # embedding or reward model
            if get_schedule().launches_before_result:
                self.record_batch_in_overlap(batch)
                with self.forward_stream_ctx:
                    _order_stream_after(
                        self.forward_stream,
                        self.schedule_stream,
                        self._sched_to_fwd_event,
                    )
                    self.resolve_forward_inputs(batch, self.future_map)
                    pooler_output, can_run_cuda_graph = (
                        self.tp_worker.forward_batch_embedding(batch)
                    )
                    ret = EmbeddingBatchResult(
                        embeddings=pooler_output.embeddings,
                        pooled_hidden_states=pooler_output.pooled_hidden_states,
                        can_run_cuda_graph=can_run_cuda_graph,
                    )
                    if self.enable_unified_memory:
                        # Before copy_to_cpu, so the event covers only the forward.
                        ret.unified_forward_done = self._record_unified_forward(
                            batch=batch,
                            stream=self.forward_stream,
                            written_tokens=batch.out_cache_loc,
                        )
                    ret.copy_to_cpu()
            else:
                self.resolve_forward_inputs(batch, self.future_map)
                pooler_output, can_run_cuda_graph = (
                    self.tp_worker.forward_batch_embedding(batch)
                )
                ret = EmbeddingBatchResult(
                    embeddings=pooler_output.embeddings,
                    pooled_hidden_states=pooler_output.pooled_hidden_states,
                    can_run_cuda_graph=can_run_cuda_graph,
                )

        if self.enable_unified_cache_external_linker:
            if batch.pp_linker_load:
                # The PP ring merges every stage's verdict.
                ret.pp_failed_load_rids = tuple(
                    self.tree_cache.linker.finish_loads(batch.reqs)
                )
            else:
                failed = self.tree_cache.finish_external_linker_loads(batch.reqs)
                if self.chunked_req in failed:
                    # Result processing finishes the others; a chunked one is
                    # released like a client abort so its next chunk never runs.
                    self._pending_chunked_abort_req = self.chunked_req

        self._maybe_report_active_ranks()

        ret.forward_launch = launch
        return ret

    def _maybe_report_active_ranks(self) -> None:
        if not (self.attn_dp_enabled and get_exec().moe.elastic_ep_backend is not None):
            return
        from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager
        from sglang.srt.elastic_ep.topology import (
            attn_replica_size,
            collapse_physical_rank_status,
        )

        inst = ElasticEPStateManager.instance()
        if inst is not None and inst.active_ranks_cpu is not None:
            dp_status = collapse_physical_rank_status(
                inst.active_ranks_cpu.tolist(),
                attn_replica_size(),
            )
            self.ipc_channels.send_to_tokenizer.send_output(
                ActiveRanksOutput(status=dp_status)
            )
        else:
            logger.debug("[Elastic EP] active rank state is unavailable")
            return

        self._publish_pending_elastic_scale(self.tp_worker.model_runner)

    def _publish_pending_elastic_scale(self, model_runner) -> None:
        """Send a finished scale's completion notice once the cohort can serve it."""
        from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager

        pending = model_runner._pending_elastic_scale_update
        if pending is None or ElasticEPStateManager.get_scale_phase() == "warming_up":
            return
        self.ipc_channels.send_to_tokenizer.send_output(pending)
        model_runner._pending_elastic_scale_update = None

    def _relay_forward_payload(
        self,
        batch: ScheduleBatch,
        future_indices: torch.Tensor,
        batch_result: GenerationBatchResult,
    ) -> None:
        """Stash this iter's relay payload for next iter's resolve_forward_inputs."""
        if self.spec_algorithm.is_ngram():
            if batch_result.next_draft_input is not None:
                payload = RelayPayload.from_ngram(batch_result.next_draft_input)
                self.future_map.stash(future_indices, payload)
            return
        if is_beam_only_batch(batch):
            # Nothing was sampled; the coordinator relays every row.
            self.beam_coordinator.maybe_select_and_relay(
                batch, batch_result, chunked_req=self.chunked_req
            )
            return
        if batch_result.next_draft_input is not None:
            payload = RelayPayload.from_draft_input(batch_result.next_draft_input)
        elif batch_result.has_sampled_token_ids:
            payload = RelayPayload(bonus_tokens=batch_result.next_token_ids)
        else:
            return
        if batch.beam_tail is not None:
            # The worker sliced the tail off before sampling, so sampled tokens
            # cover only the reqs-aligned rows; the coordinator relays the rest.
            future_indices = future_indices[: batch.beam_tail.num_base_rows]
        if self.uocr_runtime is not None:
            # The decode graph reads its relay; a step it did not publish seeds it.
            self.uocr_runtime.relay_result(batch, batch_result, future_indices)
        self.future_map.relay(
            future_indices,
            payload,
            draft_input=batch_result.next_draft_input,
            accepted_lengths=batch_result.accept_lens,
            allow_defer=batch.beam_tail is None,
        )
        self.beam_coordinator.maybe_select_and_relay(
            batch, batch_result, chunked_req=self.chunked_req
        )

    def _copy_auxiliary_output_to_cpu(
        self,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
    ) -> None:
        logits_output = result.logits_output
        if (
            logits_output is None
            or (
                logits_output.auxiliary_device_output is None
                and result.forward_auxiliary_output is None
            )
            or result.auxiliary_host_output is not None
        ):
            return
        # PP transports the device output to the first rank before copying it.
        if get_parallel().pp_size > 1:
            return
        if result.copy_done is not None:
            raise RuntimeError(
                "generation result has an uncopied auxiliary output after its "
                "device-to-host copy was scheduled"
            )
        result.copy_done = self.device_module.Event()
        result.copy_to_cpu(
            return_logprob=batch.return_logprob,
            return_hidden_states=batch.return_hidden_states,
        )

    def _copy_result_to_cpu(
        self, batch_result: GenerationBatchResult, batch: ScheduleBatch
    ) -> None:
        """Issue the result readback on copy_stream so it overlaps the next forward.

        copy_stream is a leaf gated by copy_done that forward_stream never waits
        for. Under Confidential Computing the copy would block this thread until
        the forward is done, so the worker issues it from its own thread instead.
        """
        if batch_result.dllm_output_ready is not None:
            self.copy_stream.wait_event(batch_result.dllm_output_ready)
        else:
            _order_stream_after(
                self.copy_stream,
                self.forward_stream,
                self._fwd_to_copy_event,
            )
        if batch_result.side_stream_done is not None:
            self.copy_stream.wait_event(batch_result.side_stream_done)
        with self.copy_stream_ctx:
            if (
                not self.enable_async_d2h_copy
                or batch.return_hidden_states
                or batch.spec_algorithm.is_dspark()
            ):
                # Hidden states and the DSpark accept lengths are views of CUDA
                # graph buffers that the next replay rewrites; only a copy queued
                # right behind this forward reads them in time.
                batch_result.copy_to_cpu(
                    return_logprob=batch.return_logprob,
                    return_hidden_states=batch.return_hidden_states,
                    pinned_ring=self._d2h_pinned_ring,
                    copy_stream=self.copy_stream,
                )
            else:
                copy_fn = partial(
                    batch_result.copy_to_cpu,
                    return_logprob=batch.return_logprob,
                    return_hidden_states=batch.return_hidden_states,
                )
                batch_result.copy_done = self.async_d2h_worker.submit(copy_fn)

    @scheduler_stage_method(SCHEDULER_STAGE_PROCESS_BATCH_RESULT)
    def process_batch_result(
        self,
        batch: ScheduleBatch,
        result: Union[GenerationBatchResult, EmbeddingBatchResult],
    ):
        self.deferred_responses.stream_released()

        # SLA: record decode latency and batch size for adaptive control.
        if (
            getattr(self, "enable_sla_constraint", False)
            and getattr(self, "current_batch_start_time", None) is not None
            and batch.forward_mode.is_decode()
        ):
            latency = time.perf_counter() - self.current_batch_start_time
            self.latency_history.append(latency)
            self.batch_history.append(self.current_decode_batch_size)
            self.current_batch_start_time = None

        # Flush async trace ops here: in overlap mode this CPU work runs while
        # the next batch's GPU forward is in flight, giving free overlap.
        flush_trace_batch(batch.reqs)
        # Extend and idle results always publish; decode steps are throttled
        # to the publish interval. An idle batch exists only to join
        # attention-DP collectives while other ranks have work, and on_idle
        # never runs then, so a throttled idle rank's snapshot would lag its
        # queues by many group steps.
        force_publish = batch.forward_mode.is_extend() or batch.forward_mode.is_idle()
        snapshot = self.publish_load_snapshot(force=force_publish)
        # Router-facing gauge on the dedicated PUB socket, reusing the
        # snapshot above rather than walking the queues again.
        self.load_publisher.publish_load_stat(
            self.load_inquirer.get_loads,
            force=force_publish,
            snapshot=snapshot,
        )

        if batch.forward_mode.is_decode():
            self.batch_result_processor.process_batch_result_decode(batch, result)
        elif batch.forward_mode.is_extend():
            if batch.is_dllm():
                self.process_batch_result_dllm(batch, result)
            elif self.disaggregation_mode == DisaggregationMode.PREFILL:
                self.process_batch_result_disagg_prefill(batch, result)
            else:
                self.batch_result_processor.process_batch_result_prefill(batch, result)
        elif batch.forward_mode.is_prebuilt():
            # An inner idle batch ran a forward (`_run_batch_prebuilt`), and
            # its launch is this result's: the host sees that forward end
            # before the step is processed.
            copy_done = getattr(result, "copy_done", None)
            if copy_done is not None:
                copy_done.synchronize()
            self.batch_result_processor.process_batch_result_prebuilt(batch)
        elif batch.forward_mode.is_idle():
            self.batch_result_processor.process_batch_result_idle(batch, result)
        self._on_step_processed(batch, result)

        # Submit this batch's queued host backups before the next scheduler step.
        self.tree_cache.flush_pending_backups()

        self._record_gang_step(batch)
        self._record_step_counters(batch, result)

        self.metrics_reporter.log_batch_result_stats(batch, result)

        # Emit forward pass metrics (every iteration when enabled)
        if self.enable_fpm:
            self.metrics_reporter._emit_forward_pass_metrics(batch, result)

        self._maybe_clear_mm_inputs(batch)
        self.maybe_send_health_check_signal()
        self.metrics_reporter.update_device_timer()

    def _prefill_step_end_ts(self, batch: ScheduleBatch) -> float:
        """When a prefill step ends for busy time: now, as its result is processed."""
        return time.monotonic()

    def _record_step_counters(
        self, batch: ScheduleBatch, result: GenerationBatchResult
    ) -> None:
        mode = batch.forward_mode
        is_prefill = mode.is_extend_without_speculative()
        if not (is_prefill or mode.is_decode() or mode.is_target_verify()):
            return
        if all(is_health_check_generate_req(req) for req in batch.reqs):
            return
        start_iter, start_ts = batch.forward_iter, batch.launch_ts
        prev = self._prev_step
        self._prev_step = (batch.forward_iter, batch.launch_ts, is_prefill)
        # An idle pass keeps forward_iter contiguous (forward_ct advances in run_batch).
        contiguous = False
        if prev is not None:
            prev_iter, prev_launch_ts, prev_is_prefill = prev
            contiguous = (
                not batch.after_idle_gap
                and prev_iter + 1 == start_iter
                and prev_is_prefill == is_prefill
            )
        if is_prefill:
            # Completion boundaries include the burst tail and scheduling overhead
            # without double-counting overlapping launch-to-result spans.
            end_ts = self._prefill_step_end_ts(batch)
            prev_end_ts = self._prev_prefill_end_ts
            self._prev_prefill_end_ts = end_ts
            if prev_end_ts is not None:
                # A new burst or mode can still overlap an earlier prefill.
                start_ts = prev_end_ts if contiguous else max(start_ts, prev_end_ts)
            paused = self.pause_state.consume_paused_time(start_ts, end_ts)
            step_us = int((end_ts - start_ts - paused) * 1e6)
        else:
            # Decode regression uses launch cadence and skips boundaries.
            if not contiguous:
                return
            step_us = int((batch.launch_ts - prev_launch_ts) * 1e6)
        # Only decode cadence is capped; a long prefill chunk is real busy time.
        if step_us <= 0 or (not is_prefill and step_us >= STEP_MAX_US):
            return
        if is_prefill:
            self.total_prefill_busy_us += step_us
            self.total_prefill_uncached_tokens += batch.extend_num_tokens
            self.total_prefill_attention_pairs += _prefill_attention_pairs(batch)
            self.total_prefill_steps += 1
        else:
            batch_size = len(batch.reqs)
            _accumulate_decode_moment(
                self.decode_moment_totals,
                batch_size,
                step_us,
                result.get_num_generated_tokens(batch_size),
            )

    def _record_gang_step(self, batch: ScheduleBatch) -> None:
        """Add a step to the gang's decode moments. Only DP gather slot 0's
        batches carry the gang's batch (dp_gang_decode_reqs), and that rank
        launches every gang step in lockstep, an idle batch when it has no
        requests of its own: its launch cadence is the gang's step time in
        every mode, so this runs before any mode or health-check filter."""
        gang = self.decode_moment_gang_totals
        if gang is None:
            return
        prev = self._prev_gang_launch
        self._prev_gang_launch = (batch.forward_iter, batch.launch_ts)
        reqs = batch.dp_gang_decode_reqs
        if not reqs:
            self._gang_decode_run = 0
            return
        contiguous = (
            prev is not None
            and not batch.after_idle_gap
            and prev[0] + 1 == batch.forward_iter
        )
        self._gang_decode_run = self._gang_decode_run + 1 if contiguous else 1
        # The cadence times the step one launch back, two under the overlap
        # schedule: sample once both of those carried a gang batch too.
        if self._gang_decode_run < 3:
            return
        step_us = int((batch.launch_ts - prev[1]) * 1e6)
        if step_us < STEP_MAX_US:
            _accumulate_decode_moment(gang, reqs, step_us)

    def _ack_waiting_health_checks(self) -> None:
        probes = [r for r in self.waiting_queue if is_health_check_generate_req(r)]
        # A lone probe runs: its forward pass is the check. Behind a prompt or a
        # chunked prefill it would wait out every chunk, so it is acknowledged.
        if not probes or (
            len(probes) == len(self.waiting_queue) and self.chunked_req is None
        ):
            return
        is_prefill = self.disaggregation_mode == DisaggregationMode.PREFILL
        for probe in probes:
            self.return_health_check_ipcs.append(probe.http_worker_ipc)
            # The acknowledgement is the probe's final output.
            record_send(probe, "health_check")
            # Released as _abort_waiting does, without an abort to the tokenizer.
            if is_prefill:
                self.release_prefill_sender(probe, abort_sender=True)
            probe.finish_outside_step(FINISH_ABORT())
            self.request_retirer.release(probe, checkpoint=False)

    def maybe_send_health_check_signal(self):
        if self.return_health_check_ipcs:
            # Return some signal for the health check.
            # This is used to prevent the health check signal being blocked by long context prefill.
            # However, one minor issue is that this code path does not check the status of detokenizer manager.
            if self.rust_server is not None:
                # The zmq tokenizer socket is not consumed in Rust mode. Rust
                # probes share one heartbeat, so one acknowledgement answers
                # every probe skipped so far.
                self.return_health_check_ipcs.clear()
                self.rust_server.push_health_ack()
            else:
                self.ipc_channels.send_to_tokenizer.send_output(
                    HealthCheckOutput(
                        http_worker_ipc=self.return_health_check_ipcs.popleft()
                    )
                )

    def add_external_corpus(
        self, recv_req: AddExternalCorpusReqInput
    ) -> Optional[AddExternalCorpusReqOutput]:
        if self.external_corpus_manager is None:
            return AddExternalCorpusReqOutput(
                success=False,
                message="Ngram speculative decoding is not enabled.",
            )
        return self.external_corpus_manager.add(recv_req)

    def remove_external_corpus(
        self, recv_req: RemoveExternalCorpusReqInput
    ) -> RemoveExternalCorpusReqOutput:
        if self.external_corpus_manager is None:
            return RemoveExternalCorpusReqOutput(
                success=False,
                message="Ngram speculative decoding is not enabled.",
            )
        return self.external_corpus_manager.remove(recv_req)

    def list_external_corpora(
        self, recv_req: ListExternalCorporaReqInput
    ) -> ListExternalCorporaReqOutput:
        if self.external_corpus_manager is None:
            return ListExternalCorporaReqOutput(
                success=False,
                message="Ngram speculative decoding is not enabled.",
            )
        return self.external_corpus_manager.list(recv_req)

    def clear_hicache_storage_wrapped(self, recv_req: ClearHiCacheReqInput):
        if self.enable_hierarchical_cache or self.enable_lmcache:
            self.tree_cache.clear_storage_backend()
            logger.info("Hierarchical cache or LMCache cleared successfully!")
            if_success = True
        else:
            logging.warning("Hierarchical cache or LMCache is not enabled.")
            if_success = False
        return ClearHiCacheReqOutput(success=if_success)

    def _elastic_scale_down_in_transition(self) -> bool:
        from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager

        return ElasticEPStateManager.get_scale_phase() in ("retiring", "reconfiguring")

    def park_retired_rank(self) -> None:
        """Park an external-lifecycle retiree forever, its groups destroyed. Disarms the
        watchdog, else it SIGQUITs the parent (on one node, the primary's launcher)."""
        self.cur_batch_for_debug = None
        self.is_initializing = False
        logger.info(
            "[Elastic EP][retire] parked with the watchdog disarmed; "
            "awaiting external termination"
        )
        while True:
            time.sleep(5.0)

    def tick_elastic_scale(self):
        """Advance the shrink FSM ahead of this tick's control-plane broadcast, which is
        a collective too: a survivor reconfiguring a tick late would wedge."""
        if get_exec().moe.elastic_ep_backend is None:
            return
        model_runner = self.tp_worker.model_runner
        # A callable: only a retiree in DRAIN consults it. A retiree holds none of an
        # idle batch's work, so idle batches do not count against it.
        model_runner.maybe_retire_ep_ranks(
            is_idle=lambda: self.is_fully_idle(ignore_idle_batches=True)
        )
        # Between forward passes; a failed scale can owe a rebuild from inside forward().
        model_runner.maybe_recapture_elastic_graphs()
        from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager

        # Same event loop as forward(), so forward_pass_id > 0 means one has returned.
        ElasticEPStateManager.settle_warmup(served=model_runner.forward_pass_id > 0)
        # The only drain on an idle cohort; settle_warmup's deadline releases it there.
        self._publish_pending_elastic_scale(model_runner)

    @scheduler_stage_method(SCHEDULER_STAGE_IDLE)
    def on_idle(self):
        """Idle housekeeping: guard, check, metrics, reset, sleep."""
        self.dp_attn_adapter.drop_sync_wait_carry()
        self.deferred_responses.stream_released()
        # Flush any health-check signal deferred while the engine was busy.
        self.maybe_send_health_check_signal()

        # Publish before the fully-idle gate: a no-batch-but-not-idle stall
        # (queues parked under KV pressure / disagg transfer) has no
        # process_batch_result to publish the growing gauge, and gating here
        # froze /get_loads, DP balancing, and the LoadStat for the stall. This
        # path is polled repeatedly, so a wall-clock floor bounds the
        # O(queue) get_loads for both sinks; the fully-idle publish runs
        # post-flush below.
        fully_idle = self.is_fully_idle()
        if not fully_idle:
            self.metrics_reporter.record_scheduler_active(time.monotonic_ns())
            now = time.monotonic()
            if now - self._last_stall_publish_ts >= LOAD_STALL_REFRESH_S:
                self._last_stall_publish_ts = now
                snapshot = self.publish_load_snapshot(force=True)
                self.load_publisher.publish_load_stat(
                    self.load_inquirer.get_loads, force=True, snapshot=snapshot
                )
            if (
                self.enable_hicache_storage
                or self.disaggregation_mode != DisaggregationMode.NULL
                or self.enable_lmcache
                or self.deferred_responses.has_pending()
                or (
                    self.enable_unified_cache_external_linker
                    and self.tree_cache.linker is not None
                    and self.tree_cache.linker.prefetches
                )
            ):
                # Storage, transfer, and deferred-output workers need the GIL
                # between I/O calls. Singleton PD polls no longer yield through
                # a collective.
                time.sleep(0)
            self.request_receiver.wait_for_progress()
            return
        self.metrics_reporter.record_scheduler_idle()

        if self.enable_unified_memory:
            self.token_to_kv_pool_allocator.flush_opportunistic()

        self.invariant_checker.run(CheckPhase.IDLE)
        self.gc_controller.on_idle(self.forward_ct)

        # metrics every 30s
        self.metrics_reporter._maybe_log_idle_metrics()

        # kv event publishing
        self.kv_events_publisher.publish_kv_events()

        # reset token ratio
        self.new_token_ratio_tracker.reset()

        # Fully-idle publish, post-flush so the gauge reflects compacted KV.
        # Forced (immediate) so the busy->idle transition is never delayed.
        snapshot = self.publish_load_snapshot(force=True)
        self.load_publisher.publish_load_stat(
            self.load_inquirer.get_loads, force=True, snapshot=snapshot
        )

        if self.deferred_responses.has_pending():
            # Held responses are released by polling, not by a socket event:
            # keep polling, and yield the GIL to the completion's worker.
            time.sleep(0)
        else:
            # sleep until next event
            self.maybe_sleep_on_idle()
        self.metrics_reporter.record_scheduler_idle()

    def process_paused_linker_io(self) -> None:
        """Commit external-linker offload ACKs while the loop is paused."""
        # is_fully_idle waits for them, and only batch scheduling polls them otherwise.
        if (
            self.enable_unified_cache_external_linker
            and self.tree_cache.linker is not None
            and self.tree_cache.linker.pending_offloads
        ):
            self.tree_cache.check_hicache_events()

    def _record_scheduler_state_for_paused_engine(self) -> None:
        self.process_paused_linker_io()
        if self.deferred_responses.has_pending():
            self.deferred_responses.stream_released()
            time.sleep(0)
        if self.is_fully_idle():
            self.metrics_reporter.record_scheduler_idle()
        else:
            self.metrics_reporter.record_scheduler_active(time.monotonic_ns())
        # Paused loops skip on_idle; publish here so a pause-time flush_cache
        # (weight update) reaches KV-event routers before resume.
        self.kv_events_publisher.publish_kv_events()

    def _pending_results(self, ignore_idle_batches: bool) -> int:
        """Results still to process, optionally excluding request-free batches."""
        if not ignore_idle_batches:
            return len(self.inflight_steps)
        return sum(1 for step in self.inflight_steps if not step.batch.is_empty())

    def is_fully_idle(
        self, for_health_check=False, ignore_waiting=False, ignore_idle_batches=False
    ) -> bool:
        # Health check piggybacks on running requests in process_output.
        # Only running_batch + waiting_queue guarantee active GPU processing;
        # disagg queues (bootstrap/prealloc/transfer) may have items without
        # any request actually running on GPU — e.g. stuck handshake, full
        # KV cache, or stalled transfer — so they can't carry health info.
        # Batch running status
        idle = (
            self.running_batch.is_empty()
            and (self.last_batch is None or self.last_batch.is_empty())
            and (
                not get_schedule().launches_before_result
                or self._pending_results(ignore_idle_batches) == 0
            )
            and self._pp_microbatches_drained()
        )

        lists = self.request_lists()
        if for_health_check:
            busy_lists = {ListKind.CHUNKED, ListKind.WAITING}
            if not self.pause_state.paused:
                busy_lists.add(ListKind.PD_RETRACTED)
        else:
            busy_lists = lists.keys() - {
                # Their steps are counted through the batches above.
                ListKind.DECODING,
                ListKind.PREFILL_LAUNCHED,
                # Held across a weight update, whose cache flush needs idle.
                ListKind.PD_HELD,
                # Counted by uocr blocks_flush below.
                ListKind.UOCR_PARKED,
                ListKind.UOCR_RELEASED,
                # Finished, and held only on the output rank; all ranks must agree.
                ListKind.DEFERRED,
            }
        if ignore_waiting:
            # Transferred PD-decode KV and retained dLLM blocks can outlive
            # last_batch. A paused flush must preserve their request rows.
            for kind in (ListKind.WAITING, ListKind.DLLM):
                busy_lists.discard(kind)
                idle &= not any(r.kv.holds_kv for r in lists.get(kind, ()))
        idle &= not any(lists.get(name) for name in busy_lists)

        if not for_health_check:
            idle &= not self.request_receiver.has_pending()
            if self.uocr_runtime is not None:
                idle &= not self.uocr_runtime.blocks_flush(
                    ignore_waiting=ignore_waiting
                )
            if (
                self.disaggregation_mode == DisaggregationMode.DECODE
                and self.decode_offload_manager is not None
            ):
                idle &= len(self.decode_offload_manager.ongoing_offload) == 0

            # HiCache: in-flight async ops (GPU↔Host↔L3) must drain before
            # destructive operations like attach/detach/flush_cache.
            if self.enable_hierarchical_cache:
                tc = self.tree_cache
                idle &= not tc.transfers_in_flight()
                if idle:
                    # Waited, not polled, so every rank agrees on idle.
                    tc.wait_fenced_writes()
            elif self.enable_lmcache:
                idle &= not self.tree_cache.has_pending_cache_operations()

            if (
                self.enable_unified_cache_external_linker
                and self.tree_cache.linker is not None
            ):
                # An offload pins its nodes until its ack commits.
                linker = self.tree_cache.linker
                idle &= not linker.prefetches and not linker.pending_offloads

        return idle

    def _pp_microbatches_drained(self) -> bool:
        if get_parallel().pp_size == 1:
            return True
        return all(x.is_empty() for x in self.running_mbs) and all(
            mb is None or mb.is_empty() for mb in self.mbs
        )

    def attach_hicache_storage_wrapped(
        self, recv_req: AttachHiCacheStorageReqInput
    ) -> AttachHiCacheStorageReqOutput:
        if not self.enable_hierarchical_cache:
            return AttachHiCacheStorageReqOutput(
                success=False, message="Hierarchical cache is not enabled."
            )

        if not self.is_fully_idle():
            return AttachHiCacheStorageReqOutput(
                success=False,
                message=(
                    "Reject attach: scheduler is not idle. "
                    f"#queue-req={len(self.waiting_queue)} "
                    f"#running-req={len(self.running_batch.reqs)}"
                ),
            )

        if not hasattr(self.tree_cache, "attach_storage_backend"):
            return AttachHiCacheStorageReqOutput(
                success=False,
                message="Current tree_cache implementation does not support dynamic attach.",
            )

        try:
            ok, msg = self.tree_cache.attach_storage_backend(
                storage_backend=recv_req.hicache_storage_backend,
                storage_backend_extra_config_json=recv_req.hicache_storage_backend_extra_config_json,
                served_model_name=get_serving().served_model_name,
                hicache_storage_prefetch_policy=recv_req.hicache_storage_prefetch_policy,
                hicache_write_policy=recv_req.hicache_write_policy,
            )
        except Exception as e:
            logger.exception("Attach HiCache storage backend failed with exception.")
            return AttachHiCacheStorageReqOutput(success=False, message=str(e))
        if ok:
            self.enable_hicache_storage = True
            hicache_fields = {
                "hicache_storage_backend": recv_req.hicache_storage_backend
            }
            if recv_req.hicache_storage_backend_extra_config_json is not None:
                hicache_fields["hicache_storage_backend_extra_config"] = (
                    recv_req.hicache_storage_backend_extra_config_json
                )
            if recv_req.hicache_storage_prefetch_policy is not None:
                hicache_fields["hicache_storage_prefetch_policy"] = (
                    recv_req.hicache_storage_prefetch_policy
                )
            if recv_req.hicache_write_policy is not None:
                hicache_fields["hicache_write_policy"] = recv_req.hicache_write_policy
            get_context().override("scheduler.attach_hicache", **hicache_fields)
            logger.info(
                f"Attached HiCache storage backend: {recv_req.hicache_storage_backend}"
            )
        return AttachHiCacheStorageReqOutput(success=ok, message=msg)

    def detach_hicache_storage_wrapped(
        self, recv_req: DetachHiCacheStorageReqInput
    ) -> DetachHiCacheStorageReqOutput:
        if not self.enable_hierarchical_cache:
            return DetachHiCacheStorageReqOutput(
                success=False, message="Hierarchical cache is not enabled."
            )

        if not self.is_fully_idle():
            return DetachHiCacheStorageReqOutput(
                success=False,
                message=(
                    "Reject detach: scheduler is not idle. "
                    f"#queue-req={len(self.waiting_queue)} "
                    f"#running-req={len(self.running_batch.reqs)}"
                ),
            )

        if not hasattr(self.tree_cache, "detach_storage_backend"):
            return DetachHiCacheStorageReqOutput(
                success=False,
                message="Current tree_cache implementation does not support dynamic detach.",
            )

        # Idempotent detach: even if scheduler thinks storage is disabled, we still
        # attempt best-effort cleanup in tree_cache (it may have leftover state).
        try:
            ok, msg = self.tree_cache.detach_storage_backend()
        except Exception as e:
            logger.exception("Detach HiCache storage backend failed with exception.")
            return DetachHiCacheStorageReqOutput(success=False, message=str(e))

        if ok or (not self.enable_hicache_storage):
            # Treat "already disabled / nothing to do" as success for idempotence.
            self.enable_hicache_storage = False
            get_context().override(
                "scheduler.detach_hicache",
                hicache_storage_backend=None,
                hicache_storage_backend_extra_config=None,
            )
            logger.info("Detached HiCache storage backend.")
            return DetachHiCacheStorageReqOutput(
                success=True, message=msg or "HiCache storage backend is detached."
            )

        return DetachHiCacheStorageReqOutput(success=False, message=msg)

    def update_cache_linker_wrapped(
        self, recv_req: UpdateCacheLinkerReqInput
    ) -> UpdateCacheLinkerReqOutput:
        if not self.enable_unified_cache_external_linker:
            message = "Launch with --enable-unified-cache-external-linker to manage an external linker."
        elif not self.is_fully_idle():
            message = "Reject external linker update: scheduler is not idle."
        else:
            success, message = self.tree_cache.linker_attachment.update(recv_req.attach)
            return UpdateCacheLinkerReqOutput(success=success, message=message)
        return UpdateCacheLinkerReqOutput(success=False, message=message)

    def flush_cache(
        self, empty_cache: bool = True, *, pp_all_idle: bool = False
    ) -> bool:
        """Flush memory pools (e.g., KV cache, Mamba cache) and optionally empty device allocator cache."""
        # After the PP vote, every stage must enter reset on the same iteration.
        if pp_all_idle or self.is_fully_idle(ignore_waiting=self.pause_state.paused):
            self.cur_batch_for_debug = None
            self.last_batch = None
            if self.uocr_runtime is not None:
                # Before the pool clear, which returns the retained windows' KV.
                self._abort_uocr_doc_windows(
                    self.uocr_runtime.reset(),
                    finished_reason={
                        "type": "abort",
                        "status_code": HTTPStatus.SERVICE_UNAVAILABLE,
                        "message": "The cache was flushed while this document "
                        "window waited for the previous one.",
                    },
                )
            self.tree_cache.reset()
            if (
                session_controller := getattr(self, "session_controller", None)
            ) is not None:
                session_controller.on_cache_reset()
            self.req_to_token_pool.clear()
            self.token_to_kv_pool_allocator.clear()
            self.req_to_token_pool.reset_aux_cache_allocator()
            self.grammar_manager.clear()
            self.metrics_reporter.reset_metrics()

            if self.draft_worker:
                self.draft_worker.clear_cache_pool()

            # Encoder outputs depend on the weights; drop them before empty_cache().
            clear_mm_embedding_cache()
            clear_mm_shm_receiver_cache()

            if empty_cache:
                current_platform.empty_cache()
            # Per-DP-group leader logs once: ranks within a DP group are
            # state-synchronous, but DP groups may diverge.
            if self.metrics_reporter.is_stats_logging_rank:
                logger.info("Cache flushed successfully!")
            self.invariant_checker.run(CheckPhase.FLUSH)
            self.gc_controller.on_cache_reset()
            success = True
        else:
            logging.warning(
                f"Cache not flushed because there are pending requests. "
                f"#queue-req: {len(self.waiting_queue)}, "
                f"#running-req: {len(self.running_batch.reqs)}"
            )
            success = False
        return success

    def get_internal_state(self, recv_req: GetInternalStateReq):
        return self.internal_state.get_internal_state(recv_req)

    def _hicache_l3_layout(self) -> dict:
        from sglang.srt.mem_cache.hicache_storage import disabled_l3_layout

        if self.enable_unified_cache_external_linker:
            return self._linker_l3_layout()
        if not self.enable_hierarchical_cache:
            return disabled_l3_layout(
                "Hierarchical cache is disabled", page_size=self.page_size
            )

        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
            MooncakeStore,
        )
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        tree_cache = self.tree_cache
        controller = tree_cache.cache_controller
        if controller is None:
            return disabled_l3_layout(
                "HiCache controller is not attached", page_size=self.page_size
            )
        storage_backend = controller.storage_backend
        if not isinstance(storage_backend, MooncakeStore):
            return disabled_l3_layout(
                "Mooncake storage is not attached",
                backend=controller.storage_backend_type,
                page_size=self.page_size,
            )

        sidecar_pool_specs = ()
        window_trailing_pages = {}
        if isinstance(tree_cache, UnifiedRadixCache):
            sidecar_pool_specs = tree_cache.sidecar_pool_specs
            window_trailing_pages = {
                str(window.pool_name): window.full_window_pages
                for window in (
                    tree_cache.components[ct] for ct in tree_cache.window_slots()
                )
            }
        return storage_backend.describe_l3_object_layout(
            sidecar_pool_specs=sidecar_pool_specs,
            window_trailing_pages=window_trailing_pages,
            page_size=self.page_size,
        )

    def _linker_l3_layout(self) -> dict:
        """The direct external linker's Mooncake objects, described like HiCache's:
        the linker writes through its own MooncakeStore with the same key builders."""
        from sglang.srt.mem_cache.hicache_storage import (
            PoolHitPolicy,
            PoolName,
            SidecarPoolSpec,
            disabled_l3_layout,
        )
        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_direct_linker import (
            MooncakeDirectLinker,
        )

        tree_cache = self.tree_cache
        wrapper = tree_cache.linker
        cache_linker = wrapper.cache_linker if wrapper is not None else None
        if not isinstance(cache_linker, MooncakeDirectLinker):
            return disabled_l3_layout(
                (
                    "External linker storage is not Mooncake"
                    if wrapper is not None
                    else "Mooncake external linker is not attached"
                ),
                backend=get_memory().unified_cache_external_linker_backend,
                page_size=self.page_size,
            )
        # Linker keys embed the attention-CP rank, so each CP shard is its own object.
        if get_parallel().attn_cp_size > 1:
            return disabled_l3_layout(
                "External L3 layout does not support attention context parallelism",
                backend="mooncake",
                page_size=self.page_size,
            )
        storage = cache_linker.storage
        window_trailing_pages = {
            str(window.pool_name): window.full_window_pages
            for window in (
                tree_cache.components[ct] for ct in tree_cache.window_slots()
            )
        }
        # The linker never fills tree_cache.sidecar_pool_specs; resolve_transfers
        # gives each entry its index source's hit policy, so mirror that here.
        trailing_sources = {str(PoolName.MAMBA), *window_trailing_pages}
        sidecar_pool_specs = [
            SidecarPoolSpec(
                pool_name=entry.name,
                indices_from_pool=entry.indices_from_pool,
                hit_policy=(
                    PoolHitPolicy.TRAILING_PAGES
                    if str(entry.indices_from_pool) in trailing_sources
                    else PoolHitPolicy.ALL_PAGES
                ),
            )
            for entry in storage.mem_pool_host.entries
            if entry.indices_from_pool != entry.name
        ]
        return storage.describe_l3_object_layout(
            sidecar_pool_specs=sidecar_pool_specs,
            window_trailing_pages=window_trailing_pages,
            page_size=self.page_size,
        )

    def get_hicache_l3_cache_layout(self, recv_req: GetHiCacheL3LayoutReq):
        """Reply with the same external L3 layout used by the startup handshake."""
        from sglang.srt.utils.msgspec_utils import msgspec_to_builtins

        return GetHiCacheL3LayoutReqOutput(
            layout=msgspec_to_builtins(self._hicache_l3_layout())
        )

    def set_internal_state(self, recv_req: SetInternalStateReq):
        return self.internal_state.set_internal_state(recv_req)

    def handle_rpc_request(self, recv_req: RpcReqInput):
        logger.info(
            f"handle_rpc_request: {recv_req.method}, param: {recv_req.parameters}"
        )

        error = None
        try:
            if recv_req.method not in RPC_METHODS:
                raise ValueError(
                    f"{recv_req.method!r} is not an RPC method; allowed: "
                    f"{', '.join(RPC_METHODS)}"
                )
            getattr(self.weight_updater, recv_req.method)(recv_req.parameters or {})
        except Exception as e:
            error = str(e)
            logger.error(f"Failed to call rpc {recv_req.method}: {error}")

        errors = control_request_all_gather_object(error)
        errors = [e for e in dict.fromkeys(errors) if e is not None]
        return RpcReqOutput(success=not errors, message="; ".join(errors))

    def handle_update_weight_version(
        self, recv_req: UpdateWeightVersionReqInput
    ) -> UpdateWeightVersionReqOutput:
        self.record_weight_version_change(new_version=recv_req.new_version)
        return UpdateWeightVersionReqOutput()

    def record_weight_version_change(self, new_version: Optional[str]) -> None:
        if new_version is None or new_version == get_serving().weight_version:
            return

        old_version = get_serving().weight_version
        get_context().override("scheduler.weight_version", weight_version=new_version)

        live_reqs = [req for reqs in self.request_lists().values() for req in reqs]
        num_recorded = record_weight_version_events(live_reqs, old_version=old_version)
        logger.info(
            f"Weight version changed. {old_version=} {new_version=} {num_recorded=}"
        )

    def collect_inflight_reqs(self) -> Set[Req]:
        inflight_reqs = {
            req
            for batch in self._collect_inflight_batches()
            if batch is not None
            for req in batch.reqs
        }
        # Prefilled and in no batch until their host copy lands.
        inflight_reqs.update(self.request_lists().get(ListKind.HISPARSE_STAGING, ()))
        return inflight_reqs

    def _collect_inflight_batches(self) -> list[ScheduleBatch | None]:
        if get_parallel().pp_size == 1:
            inflight_batches = [self.running_batch, self.last_batch]
        else:
            inflight_batches = [*self.running_mbs, *self.mbs]
        if self.enable_continuous_input_polling and self.inflight_steps:
            # Polling can run intake before the newest queued batch becomes last_batch.
            inflight_batches.extend(step.batch for step in self.inflight_steps)
        return inflight_batches

    def _abort_waiting(self, recv_req: AbortReq) -> None:
        is_decode = self.disaggregation_mode == DisaggregationMode.DECODE
        is_prefill = self.disaggregation_mode == DisaggregationMode.PREFILL
        for req in [r for r in self.waiting_queue if recv_req.matches(r.rid)]:
            if is_prefill:
                # A PD prefill request may hold KV its sender still reads; abort
                # the sender before that KV is freed.
                self.release_prefill_sender(req, abort_sender=True)
            # Without the initiator's reason the tokenizer falls back to a
            # generic abort message.
            self.request_retirer.abort(
                req, finished_reason=recv_req.finished_reason, checkpoint=is_decode
            )
            logger.debug(f"Abort queued request. {req.rid=}")

    def _abort_chunked(self, recv_req: AbortReq) -> None:
        """Mark the chunked request; `process_pending_chunked_abort` aborts it at
        the next schedule."""
        if (chunked_req := self.chunked_req) is not None:
            if recv_req.matches(chunked_req.rid):
                self._pending_chunked_abort_req = chunked_req
                if recv_req.rid != chunked_req.rid:
                    # Matched by prefix only: the reason belongs to another
                    # request, so keep whatever this one already recorded.
                    return
                reason = recv_req.finished_reason
                self._pending_chunked_abort_reason = reason and FINISH_ABORT(
                    message=reason.get("message"),
                    status_code=reason.get("status_code"),
                )

    def abort_request(self, recv_req: AbortReq):
        # Encoder waiters were already aborted in arrival order by
        # mm_receiver.process_waiting_requests; scanning them again here would
        # also hit requests that arrived after this AbortReq.
        for request_list in self.request_lists().values():
            request_list.abort(recv_req)

        # Delete requests in the running batch
        for req in self.collect_inflight_reqs():
            if not req.finished() and recv_req.matches(req.rid):
                # A running request is finished through `request_finish` and
                # still runs one decode forward pass.
                # Then we reuse all existing code to clean up the KV cache allocation.
                logger.debug(f"Abort running request. {req.rid=}")
                if recv_req.abort_message:
                    # Timeout aborts carry an SLA message + 503 for the client.
                    req.request_finish(
                        FINISH_ABORT(
                            recv_req.abort_message, HTTPStatus.SERVICE_UNAVAILABLE
                        )
                    )
                else:
                    req.request_finish(FINISH_ABORT())

    def pause_generation(self, recv_req: PauseGenerationReqInput):
        assert recv_req.mode in ("in_place", "retract")
        self.pause_state.pause()

        if recv_req.mode == "in_place":
            # In-place pause: just set the flag and return immediately.
            # All scheduler state (running_batch, last_batch, chunked_req,
            # inflight_steps) is left untouched. On resume, the normal event
            # loop (get_next_batch_to_run) handles last_batch merge,
            # chunked_req cleanup, and overlap result processing through
            # the standard code paths. This avoids duplicating batch
            # manipulation logic and the accounting bugs that come with it.
            self.pause_state.start_window()
            return

        if get_parallel().pp_size > 1:
            # The PP loops hold this pause until no micro-batch is in flight.
            self.pause_state.start_window()
            self._pp_retract_microbatches()
            self._publish_paused_state()
            return

        if get_schedule().launches_before_result and self.last_batch:
            if (
                self.disaggregation_mode == DisaggregationMode.PREFILL
                and (req := self.chunked_req) is not None
            ):
                # Retract skips the chunk step that sets this result's KV send boundary.
                req.end_send_idx = min(req.extend_end, len(req.origin_input_ids))
            step = self.inflight_steps.popleft()
            self.process_batch_result(step.batch, step.result)
        elif self.enable_overlap_mlx:
            self._drain_mlx_pending_jobs()
        # The pause starts once the in-flight result has drained.
        self.pause_state.start_window()
        self._retract_batches([(self.running_batch, self.last_batch)])
        self.last_batch = None
        self.cur_batch_for_debug = None
        self._publish_paused_state()

    def _retract_batches(
        self, batches: List[Tuple[ScheduleBatch, Optional[ScheduleBatch]]]
    ) -> None:
        """Retract every request that holds KV, once for the whole pause; `batches`
        holds one `(running_batch, last_batch)` pair per PP micro-batch, none in
        flight. PD prefill keeps the chunked request and a prefill already handed
        to transfer."""
        retract_reqs = []
        for running_batch, last_batch in batches:
            retract_reqs += [r for r in running_batch.reqs if not r.finished()]
            if (
                last_batch is not None
                and last_batch.forward_mode.is_extend()
                # A running batch that DP attention converted to extend is
                # last_batch itself; its requests are already listed above.
                and last_batch is not running_batch
                # Skip merge for disagg prefill: completed prefill requests are
                # already in disagg_prefill_transfer_queue. Merging them into
                # running_batch leaks them, since the prefill event loop never
                # calls update_running_batch to clean them up.
                and self.disaggregation_mode != DisaggregationMode.PREFILL
            ):
                retract_reqs += [r for r in last_batch.reqs if not r.finished()]

        # In disagg-PREFILL, keep a live mid-chunk chunked_req rather than retract it:
        # freeing its KV under a live disagg KV-sender crashes move_bootstrapped or
        # sends freed/reused KV to decode. Kept, it resumes prefill after the pause.
        # TODO(disagg-prefill-retract): tear the sender down (abort + release metadata
        # buffer + reset pending_bootstrap) before freeing KV, then retract for real.
        # Until then a weight-update pause leaves stale-weight prefix KV (off-policy).
        if (
            self.chunked_req is not None
            and not self.chunked_req.finished()
            and self.disaggregation_mode != DisaggregationMode.PREFILL
        ):
            retract_reqs.append(self.chunked_req)

        if self.hisparse_coordinator is not None:
            # Only a running loop moves a staged request on;
            # the whole queue, so TP ranks agree.
            retract_reqs += list(self.hisparse_coordinator.ack_staging_queue)

        if self.dllm_config is not None:
            # A dLLM request keeps its row between rounds.
            retract_reqs += [
                r for r in self.dllm_manager.waiting_queue if r.kv.holds_kv
            ]

        if self.disaggregation_mode == DisaggregationMode.DECODE:
            # Transferred requests wait for a slot holding their row and KV;
            # retract them too, so their KV is rebuilt under the new weights.
            retract_reqs += [r for r in self.waiting_queue if r.kv.holds_kv]

        # The chunked, a staged or a dLLM request may also sit in a batch.
        retract_reqs = list(dict.fromkeys(retract_reqs))

        if self.decode_offload_manager is not None:
            # Pending offload copies may still read the device KV that retraction frees,
            # and the paused decode loop never drains them.
            self.decode_offload_manager.drain_before_retraction()
        reqs_to_abort = []
        if retract_reqs:
            reqs_to_abort = retract_all(
                reqs=retract_reqs, request_retirer=self.request_retirer
            )
        for running_batch, _ in batches:
            # Empties the batch through filter_batch so a beam tail goes with the reqs.
            running_batch.filter_batch(keep_indices=[])
            running_batch.batch_is_full = False
        # Each request leaves the list it is in as it is aborted or re-queued.
        for req in retract_reqs:
            if req in reqs_to_abort:
                # retract_all recorded the reason and freed any member rows.
                self.request_retirer.abort_retracted(req, reason=req.to_finish)
            elif self.disaggregation_mode == DisaggregationMode.DECODE:
                req.time_stats.set_retract_time()
                self.disagg_decode_prealloc_queue.hold_rebootstrap(req)
            else:
                self._add_request_to_queue(req)

    def _publish_paused_state(self):
        # Surface the paused state to dashboards immediately. The scheduler
        # event loop short-circuits before reaching ``on_idle`` while paused,
        # so without this hop ``gen_throughput`` retains its last non-zero
        # value and KV events are not flushed for the entire pause window
        # (e.g. across a weight update). Zero the gauge, force a one-shot
        # idle log by resetting the rate-limit timestamp, and flush pending
        # KV events.
        self.metrics_reporter.last_gen_throughput = 0.0
        if self.metrics_reporter.current_scheduler_metrics_enabled:
            self.metrics_reporter.metrics_collector.last_log_time = 0.0
            self.metrics_reporter._maybe_log_idle_metrics()
        self.kv_events_publisher.publish_kv_events()

    def continue_generation(self, recv_req: ContinueGenerationReqInput):
        if recv_req.torch_empty_cache:
            before_mb = torch.cuda.memory_reserved() / (1024 * 1024)
            current_platform.empty_cache()
            after_mb = torch.cuda.memory_reserved() / (1024 * 1024)
            logger.info(
                f"[continue_generation] empty_cache() called: "
                f"reserved {before_mb:.1f} MB -> {after_mb:.1f} MB "
                f"(freed {before_mb - after_mb:.1f} MB)"
            )
        # Enqueue any rebootstrap requests that were staged during a
        # retract-mode pause. Deferring until resume keeps the preallocation
        # queue empty during the pause window (so an intervening weight update
        # can flush the cache) and recomputes the prefix KV under the updated
        # weights.
        if (
            self.disaggregation_mode == DisaggregationMode.DECODE
            and self.disagg_decode_prealloc_queue is not None
        ):
            self.disagg_decode_prealloc_queue.enqueue_held_rebootstrap()
        self.pause_state.resume()

    def handle_scale_elastic_ep(
        self, recv_req: ScaleElasticEPReqInput
    ) -> ScaleElasticEPReqOutput:
        """Begin a pending elastic EP scale-up request."""
        from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager

        old_ep_size = ElasticEPStateManager.get_effective_ep_size()
        new_ep_size = recv_req.new_ep_size
        max_ep_size = get_parallel().max_world_size

        logger.debug(
            "[Elastic EP][scale] request received: new_ep_size=%d "
            "old_ep_size=%d max_ep_size=%d",
            new_ep_size,
            old_ep_size,
            max_ep_size,
        )

        def _reject(message: str, **extra) -> ScaleElasticEPReqOutput:
            return ScaleElasticEPReqOutput(
                success=False,
                message=message,
                old_ep_size=old_ep_size,
                new_ep_size=new_ep_size,
                **extra,
            )

        if new_ep_size == old_ep_size:
            return _reject(
                f"new_ep_size ({new_ep_size}) == current ({old_ep_size}); noop."
            )
        if new_ep_size < old_ep_size:
            backend = self.server_args.elastic_ep_backend
            if backend != "mooncake":
                return _reject(
                    f"Scale-down ({new_ep_size}<{old_ep_size}) requires "
                    f"--elastic-ep-backend mooncake; got {backend!r}."
                )
            # Reject shrinks leaving any logical with zero replicas (EPLB divmod).
            from sglang.srt.eplb import expert_location

            metadata = expert_location.get_global_expert_location_metadata()
            if metadata is not None:
                num_local = metadata.num_local_physical_experts
                num_logical = metadata.num_logical_experts
                if num_local * new_ep_size < num_logical:
                    return _reject(
                        f"new_ep_size ({new_ep_size}) < min feasible "
                        f"({-(-num_logical // num_local)}); "
                        f"num_local={num_local} num_logical={num_logical}. "
                        "Increase --ep-num-redundant-experts."
                    )
        if new_ep_size > max_ep_size:
            return ScaleElasticEPReqOutput(
                success=False,
                message=(
                    f"new_ep_size ({new_ep_size}) exceeds --max-ep-size "
                    f"({max_ep_size}). Restart with a larger --max-ep-size."
                ),
                old_ep_size=old_ep_size,
                new_ep_size=new_ep_size,
            )
        from sglang.srt.elastic_ep.topology import attn_replica_size

        replica_size = attn_replica_size()
        if new_ep_size % replica_size != 0:
            return ScaleElasticEPReqOutput(
                success=False,
                message=(
                    f"new_ep_size ({new_ep_size}) would admit an incomplete "
                    f"attention replica with size {replica_size}."
                ),
                old_ep_size=old_ep_size,
                new_ep_size=new_ep_size,
            )
        if ElasticEPStateManager.is_scaling():
            # A fault inside the current width also reads as scaling. A resize's
            # barriers would wait on the faulted rank, so name it instead.
            faulted = ElasticEPStateManager.get_inactive_ranks()
            pending_ep_size = ElasticEPStateManager.get_pending_ep_size()
            # The tokenizer resends to every rank while one waits on a joiner; this
            # rank accepted already, and peers cannot finish the scale without it.
            if not faulted and pending_ep_size == new_ep_size:
                return ScaleElasticEPReqOutput(
                    success=True,
                    message=f"Scaling to {new_ep_size} already pending",
                    old_ep_size=old_ep_size,
                    new_ep_size=new_ep_size,
                    pending_ep_size=pending_ep_size,
                    scale_phase=ElasticEPStateManager.get_scale_phase(),
                )
            return ScaleElasticEPReqOutput(
                success=False,
                message=(
                    f"Ranks {list(faulted)} are inactive at the current width "
                    f"({old_ep_size}), so no resize can be admitted: its barriers "
                    "would wait on a rank that cannot arrive. Recover those ranks "
                    "first, or recreate the deployment."
                    if faulted
                    else "A previous scale operation has not completed yet. Wait "
                    "until all pending ranks have joined before issuing another scale."
                ),
                old_ep_size=old_ep_size,
                new_ep_size=new_ep_size,
                pending_ep_size=ElasticEPStateManager.get_pending_ep_size(),
                scale_phase=ElasticEPStateManager.get_scale_phase(),
            )

        if new_ep_size < old_ep_size:
            # Deferred from init so a fault-tolerance-only deployment, which never
            # retires a rank, is not held to a mooncake it does not need.
            from sglang.srt.elastic_ep.elastic_ep import assert_shrink_supported

            try:
                assert_shrink_supported()
            except RuntimeError as exc:
                return _reject(str(exc))

        # Grow-only: recover-mode (retired slot) vs scale-mode (append); no mixing.
        pending_recover_ranks: List[int] = []
        if new_ep_size > old_ep_size:
            launch_ep = (
                self.server_args.elastic_ep_initial_size or self.server_args.tp_size
            )
            active = ElasticEPStateManager.instance().active_ranks_cpu
            recover_slots, scale_slots = [], []
            for slot in range(old_ep_size, new_ep_size):
                retired = slot < launch_ep and (active is None or not int(active[slot]))
                (recover_slots if retired else scale_slots).append(slot)
            if recover_slots and scale_slots:
                return _reject(
                    f"Mixed grow (recover {recover_slots} + scale {scale_slots}) "
                    "unsupported; grow into retired slots first, then append."
                )
            # A joiner sizes its expert map to the top of its own span; a target off
            # that width kills the joiner when it receives the map.
            if recover_slots:
                from sglang.srt.elastic_ep.elastic_ep import announced_recover_widths

                widths = announced_recover_widths(recover_slots)
                if widths is None:
                    return _reject(
                        f"No joiner has announced on slots {recover_slots} yet, so "
                        "the width to grow to is not known. Retry once it has started.",
                        retry_when_joiner_announces=True,
                    )
                if len(widths) > 1:
                    return _reject(
                        f"The joiners waiting on slots {recover_slots} join at widths "
                        f"{sorted(widths)}. Grow to {min(widths)} first, then on.",
                    )
                (required,) = widths
                if required > new_ep_size:
                    return _reject(
                        f"Grow to {new_ep_size} cannot serve the joiner waiting on "
                        f"slots {recover_slots}: it joins at width {required}. "
                        f"Grow to {required} first, then shrink to {new_ep_size}.",
                        required_ep_size=required,
                    )
                if required < new_ep_size:
                    return _reject(
                        f"Grow to {new_ep_size} cannot serve the joiner waiting on "
                        f"slots {recover_slots}: it joins at width {required}. "
                        f"Grow to {required} first, then on to {new_ep_size}.",
                    )
            pending_recover_ranks = recover_slots

        if not ElasticEPStateManager.request_scale(new_ep_size, pending_recover_ranks):
            return ScaleElasticEPReqOutput(
                success=False,
                message=(
                    "Failed to queue elastic EP scale: no elastic state or "
                    "scale already pending."
                ),
                old_ep_size=old_ep_size,
                new_ep_size=new_ep_size,
                pending_ep_size=ElasticEPStateManager.get_pending_ep_size(),
                scale_phase=ElasticEPStateManager.get_scale_phase(),
            )
        if (eplb_manager := self.tp_worker.model_runner.eplb_manager) is not None:
            eplb_manager.disable_rebalance("elastic EP scale-up is pending")
        logger.debug(
            "[Elastic EP][scale] scale requested: target_ep_size=%d; "
            "waiting for a joining cohort",
            new_ep_size,
        )

        return ScaleElasticEPReqOutput(
            success=True,
            message=f"Scaling initiated from {old_ep_size} to {new_ep_size}",
            old_ep_size=old_ep_size,
            new_ep_size=new_ep_size,
            pending_ep_size=ElasticEPStateManager.get_pending_ep_size(),
            scale_phase=ElasticEPStateManager.get_scale_phase(),
        )

    def load_lora_adapter(
        self, recv_req: LoadLoRAAdapterReqInput
    ) -> LoadLoRAAdapterReqOutput:
        """In-place loading a new lora adapter from disk or huggingface."""

        result = self._run_lora_update(self.tp_worker.load_lora_adapter, recv_req)
        if result.success:
            self.kv_event_lora_names.register(
                lora_id=recv_req.lora_id, lora_name=recv_req.lora_name
            )
        return result

    def load_lora_adapter_from_tensors(
        self, recv_req: LoadLoRAAdapterFromTensorsReqInput
    ) -> LoadLoRAAdapterFromTensorsReqOutput:
        """In-place loading a new lora adapter from serialized tensors."""

        result = self._run_lora_update(
            self.tp_worker.load_lora_adapter_from_tensors, recv_req
        )
        if result.success:
            self.kv_event_lora_names.register(
                lora_id=recv_req.lora_id, lora_name=recv_req.lora_name
            )
        return result

    def unload_lora_adapter(
        self, recv_req: UnloadLoRAAdapterReqInput
    ) -> UnloadLoRAAdapterReqOutput:
        """Unload the lora adapter."""

        # The unload zeroes the adapter's pool slot on this stream; a step
        # launched before this request may still run that adapter.
        self.wait_for_launched_forward()
        return self._run_lora_update(self.tp_worker.unload_lora_adapter, recv_req)

    def _run_lora_update(self, update: Callable, recv_req) -> LoRAUpdateOutput:
        try:
            result = update(recv_req)
        except Exception as e:
            logger.exception("%s failed", type(recv_req).__name__)
            result = LoRAUpdateOutput(success=False, error_message=str(e))
        # Only the group's first rank replies, so it must carry any rank's failure.
        results = control_request_all_gather_object(result)
        failed = [r for r in results if not r.success]
        if not failed:
            return result
        error_message = " | ".join(
            dict.fromkeys(r.error_message for r in failed if r.error_message)
        )
        if not self.pp_group.is_first_rank:
            # Only the first stage replies, so a later stage's failure would go
            # unreported; stop the server instead.
            raise RuntimeError(
                f"{type(recv_req).__name__} failed on a later PP stage: {error_message}"
            )
        loaded_adapters = {}
        for r in results:
            loaded_adapters.update(r.loaded_adapters or {})
        return LoRAUpdateOutput(
            success=False,
            error_message=error_message,
            loaded_adapters=loaded_adapters,
        )

    def init_weights_send_group_for_remote_instance(
        self, recv_req: InitWeightsSendGroupForRemoteInstanceReqInput
    ):
        """Init the seed and client instance communication group."""
        success, message = self.tp_worker.init_weights_send_group_for_remote_instance(
            recv_req
        )
        return InitWeightsSendGroupForRemoteInstanceReqOutput(
            success=success, message=message
        )

    def send_weights_to_remote_instance(
        self, recv_req: SendWeightsToRemoteInstanceReqInput
    ):
        """Send the seed instance weights to the destination instance."""
        success, message = self.tp_worker.send_weights_to_remote_instance(recv_req)
        return SendWeightsToRemoteInstanceReqOutput(success=success, message=message)

    def slow_down(self, recv_req: SlowDownReqInput):
        t = recv_req.forward_sleep_time
        if t is not None and t <= 0:
            t = None
        self.forward_sleep_time = t
        return SlowDownReqOutput()

    def handle_pd_role_switch(self, recv_req: PdRoleSwitchReqInput):
        return role_switch.handle_pd_role_switch(self, recv_req)

    def expert_distribution_handle(self, recv_req: ExpertDistributionReq):
        action = recv_req.action
        if action == ExpertDistributionReqType.START_RECORD:
            get_global_expert_distribution_recorder().start_record()
        elif action == ExpertDistributionReqType.STOP_RECORD:
            get_global_expert_distribution_recorder().stop_record()
        elif action == ExpertDistributionReqType.DUMP_RECORD:
            get_global_expert_distribution_recorder().dump_record()
        else:
            raise ValueError(f"Unrecognized ExpertDistributionReq value: {recv_req=}")
        return ExpertDistributionReqOutput()

    def open_session(self, recv_req: OpenSessionReqInput):
        if (
            recv_req.streaming
            and get_exec().dllm.dllm_algorithm == "NemotronFastDiffuser"
        ):
            logger.warning(
                "NemotronFastDiffuser does not support streaming sessions. "
                "Open an ordinary session (streaming=false) or pass stream=true "
                "without a session."
            )
            output = OpenSessionReqOutput(session_id=recv_req.session_id, success=False)
        else:
            output = self.session_controller.open(recv_req)
        if output.success and self.enable_session_radix_cache:
            self.tree_cache.open_radix_session(recv_req.session_id)
        if (
            get_parallel().pp_rank == 0
            and get_parallel().tp_rank == 0
            and get_parallel().attn_cp_rank == 0
        ):
            return output
        return None

    def close_session(self, recv_req: CloseSessionReqInput):
        if self.enable_session_radix_cache:
            self.tree_cache.release_radix_session(recv_req.session_id)
        if (
            recv_req.session_id in self.session_controller
            or not self.enable_session_radix_cache
        ):
            self.session_controller.close(recv_req)

    def release_uocr_doc(self, recv_req: ReleaseUocrDocReqInput):
        """Free the window a split document retained for its next window."""
        if self.uocr_runtime is not None:
            self.uocr_runtime.release_doc(recv_req.doc_id)

    def maybe_sleep_on_idle(self):
        if self.idle_sleeper is not None:
            if self.input_blocker is not None and self.input_blocker.has_pending():
                time.sleep(0 if self.input_blocker.needs_polling() else 0.001)
                return
            self.idle_sleeper.maybe_sleep()

    def handle_freeze_gc(self, recv_req: FreezeGCReq):
        """Handle freeze_gc request: freeze scheduler's GC and forward to detokenizer."""
        freeze_gc("Scheduler", recv_req.gc_threshold)
        # The embedded Rust server's detokenizer runs in this process, which is
        # now frozen; no detokenizer process reads the socket.
        if self.rust_server is None:
            self.ipc_channels.send_to_detokenizer.send_output(recv_req, recv_req)
        return None

    def handle_shutdown(self, recv_req: ShutdownReq):
        # Break the event loop; the finally in run_scheduler_process releases resources.
        self.gracefully_exit = True
        return None

    def handle_peer_shutdown(self) -> None:
        # Another attention-DP rank honored a ShutdownReq in this step's MLP-sync
        # gather; leave at the same step boundary as it, before the next gather.
        logger.info("Scheduler exiting with its DP peers: a peer honored ShutdownReq")
        self.gracefully_exit = True

    def configure_logging(self, recv_req: ConfigureLoggingReq):
        if recv_req.log_level is not None:
            logging.getLogger().setLevel(recv_req.log_level.upper())
        # The embedded Rust server's detokenizer runs in this process; no
        # detokenizer process reads the socket (see handle_freeze_gc).
        if self.rust_server is None:
            self.ipc_channels.send_to_detokenizer.send_output(recv_req, recv_req)

    def handle_dumper_control(self, recv_req: DumperControlReqInput):
        from sglang.srt.debug_utils.dumper import dumper

        try:
            response: list = []
            if (
                not torch.distributed.is_initialized()
                or torch.distributed.get_rank() == 0
            ):
                response = dumper._http_manager.handle_request(
                    method=recv_req.method, body=recv_req.body
                )
            self.send_control_output(
                DumperControlReqOutput(success=True, response=response), recv_req
            )
        except Exception as e:
            print(f"[Scheduler] handle_dumper_control error: {e}", flush=True)
            self.send_control_output(
                DumperControlReqOutput(success=False, response=[], error=str(e)),
                recv_req,
            )

    # placeholder for override
    def update_cache_from_scheduler(
        self, schedule_batch: ScheduleBatch, batch_result: GenerationBatchResult
    ):
        pass


def dispatch_event_loop(scheduler: Scheduler):
    if scheduler.server_args.enable_pd_role_switch:
        return role_switch.run_event_loop_supervisor(
            scheduler,
            _dispatch_event_loop_once,
        )
    return _dispatch_event_loop_once(scheduler)


def _dispatch_event_loop_once(scheduler: Scheduler):
    # A PD role switch can select a different loop on the same scheduler.
    scheduler.enable_continuous_input_polling = False
    scheduler.enable_skip_finishing_decode = False
    overlap = get_schedule().launches_before_result
    disaggregation_mode: DisaggregationMode = scheduler.disaggregation_mode
    if disaggregation_mode == DisaggregationMode.NULL:
        if get_parallel().pp_size > 1:
            scheduler.event_loop_pp()
        elif scheduler.enable_overlap_mlx:
            scheduler.event_loop_overlap_mlx()
        elif overlap:
            scheduler.event_loop_overlap()
        else:
            scheduler.event_loop_normal()
    elif disaggregation_mode == DisaggregationMode.PREFILL:
        if get_parallel().pp_size > 1:
            scheduler.event_loop_pp_disagg_prefill()
        elif overlap:
            scheduler.event_loop_overlap_disagg_prefill()
        else:
            scheduler.event_loop_normal_disagg_prefill()
    elif disaggregation_mode == DisaggregationMode.DECODE:
        if get_parallel().pp_size > 1:
            scheduler.event_loop_pp_disagg_decode()
        elif overlap:
            scheduler.event_loop_overlap_disagg_decode()
        else:
            scheduler.event_loop_normal_disagg_decode()


def resolve_spawn_dp_rank(dp_rank: Optional[int]) -> Optional[int]:
    """Resolve the launcher DP rank, falling back to ``SGLANG_DP_RANK``."""
    if dp_rank is None and "SGLANG_DP_RANK" in os.environ:
        return int(os.environ["SGLANG_DP_RANK"])
    return dp_rank


def configure_scheduler_process(
    server_args: ServerArgs,
    gpu_id: int,
    display_tp_rank: Optional[int] = None,
    display_dp_rank: Optional[int] = None,
    display_moe_ep_rank: Optional[int] = None,
) -> None:
    """Configure scheduler worker logging and process title.

    Runs after `publish`, so every rank it labels the process with comes from
    the context. display_* ranks are cosmetic; runtime ranks stay local.
    """
    kill_itself_when_parent_died()
    if envs.SGLANG_RUST_SERVER.get():
        claim_sigterm_before_compiles()

    # Generate the logger prefix
    parallel = get_parallel()
    shown_dp = display_dp_rank if display_dp_rank is not None else parallel.dp_rank
    shown_tp = display_tp_rank if display_tp_rank is not None else parallel.tp_rank
    shown_moe_ep = (
        display_moe_ep_rank if display_moe_ep_rank is not None else parallel.moe_ep_rank
    )

    prefix = ""
    if shown_dp is not None:
        prefix += f" DP{shown_dp}"
    if parallel.pp_size > 1:
        prefix += f" PP{parallel.pp_rank}"
    if parallel.attn_cp_size > 1:
        prefix += f" ATTN_CP{parallel.attn_cp_rank}"
    if parallel.moe_dp_size > 1:
        prefix += f" MOE_DP{parallel.moe_dp_rank}"
    if parallel.tp_size > 1:
        prefix += f" TP{shown_tp}"
    if parallel.ep_size > 1:
        prefix += f" EP{shown_moe_ep}"

    # Config the process
    setproctitle.setproctitle(f"sglang::scheduler{prefix.replace(' ', '_')}")
    faulthandler.enable()

    # The PID suffix is parsed by debug_utils/log_parser.py; keep them in sync.
    configure_logger(server_args, prefix=f"{prefix} PID%(process)d")
    suppress_other_loggers()

    # Set cpu affinity to this gpu process
    if envs.SGLANG_SET_CPU_AFFINITY.get():
        set_gpu_proc_affinity(gpu_id)
    if envs.SGLANG_DISABLE_THP.get():
        disable_transparent_hugepages()
    if not envs.SGLANG_NUMA_BIND_V2.get():
        numa_node = get_numa_node_if_available(server_args, gpu_id)
        if numa_node is not None:
            numa_bind_to_node(numa_node)


def run_scheduler_process(
    server_args: ServerArgs,
    port_args: PortArgs,
    gpu_id: int,
    tp_rank: int,
    pp_rank: int,
    dp_rank: Optional[int],
    pipe_writer,
    display_tp_rank: Optional[int] = None,
    display_dp_rank: Optional[int] = None,
    display_moe_ep_rank: Optional[int] = None,
):
    # Load plugins so hooks can override Scheduler and its dependencies.
    load_plugins()
    # Foundry CUDA graph persistence (--cuda-graph-persistence) for this rank.
    activate_foundry(server_args)
    dp_rank = resolve_spawn_dp_rank(dp_rank)
    # Placement is needed before publish(): TP/PP select a WORLD rank;
    # ordinary DP replicas have separate WORLDs and need an explicit DP rank.
    publish(
        server_args,
        role="scheduler",
        ranks=SpawnRanks(
            world_rank=spawn_world_rank(server_args, tp_rank=tp_rank, pp_rank=pp_rank),
            dp_rank=dp_rank,
            gpu_id=gpu_id,
        ),
    )
    configure_scheduler_process(
        server_args,
        gpu_id,
        display_tp_rank=display_tp_rank,
        display_dp_rank=display_dp_rank,
        display_moe_ep_rank=display_moe_ep_rank,
    )
    parent_process = psutil.Process().parent()

    # Set up tracing
    if get_observability().enable_trace:
        process_tracing_init(
            get_observability().otlp_traces_endpoint,
            get_observability().otlp_service_name,
            trace_modules=get_observability().trace_modules,
        )
        thread_label = "Scheduler"
        if get_disagg().disaggregation_mode == "prefill":
            thread_label = "Prefill Scheduler"
        elif get_disagg().disaggregation_mode == "decode":
            thread_label = "Decode Scheduler"
        trace_set_thread_info(thread_label, tp_rank, dp_rank, pp_rank)

    # Create a scheduler and run the event loop
    scheduler = None
    hit_exception = False
    try:
        install_megakernel_hooks(server_args, gpu_id=gpu_id)
        scheduler = Scheduler(server_args, port_args)
        get_foundry_adapter().log_init_summary()

        # Send initialization info back to the parent process
        pipe_writer.send(scheduler.get_init_info())

        # Ex-joiner: server_args is read-only, so override; the offset must stay.
        if scheduler.server_args.ep_join_mode in ("recover", "scale"):
            get_context().override("elastic_ep.joined", ep_join_mode=None)

        # Run the event loop (blocks until a ShutdownReq sets gracefully_exit)
        scheduler.run_event_loop()

    except Exception:
        logger.error(f"Scheduler hit an exception: {traceback.format_exc()}")
        hit_exception = True
        if scheduler is not None:
            scheduler.dump_requests_before_crash()
        parent_process.send_signal(signal.SIGQUIT)
        # Opt-in: SIGKILL the pgroup so sibling ranks don't spew thousands
        # of NCCL/TCPStore tracebacks before they finally die.
        if envs.SGLANG_KILLPG_ON_SCHEDULER_EXCEPTION.get():
            try:
                os.killpg(os.getpgrp(), signal.SIGKILL)
            except Exception:
                pass
    finally:
        if scheduler is not None:
            # FPM has a background ZMQ publisher thread that needs explicit
            # teardown to flush queued metrics and close the socket cleanly.
            scheduler.metrics_reporter._shutdown_fpm()
            # Stop the async D2H copy worker thread if any.
            if scheduler.async_d2h_worker is not None:
                scheduler.async_d2h_worker.shutdown()
                scheduler.async_d2h_worker = None
            # Graceful path only: on the exception path the GPU may be wedged
            # and the synchronize() in destroy() could itself hang.
            if scheduler.gracefully_exit:
                # Captured graphs can hold communicator state: free them first,
                # while every communicator still exists (a platform may tear
                # distributed state down in release_host_resources()). Not after
                # an exception, since freeing synchronizes the device.
                if not hit_exception:
                    try:
                        scheduler.release_all_cuda_graphs()
                    except Exception:
                        logger.exception("Failed to release captured graphs")
                scheduler.release_host_resources()
                close_custom_all_reduce()
                # Last: anything above may still need a working communicator.
                abort_distributed_environment()

    # SubprocessWatchdog treats exit code 0 as a clean shutdown, so a crash must not exit 0.
    if hit_exception:
        sys.exit(1)
