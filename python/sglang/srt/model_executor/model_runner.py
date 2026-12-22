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
"""ModelRunner runs the forward passes of the models."""

from __future__ import annotations

import contextlib
import functools
import gc
import inspect
import logging
import math
import os
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Union

import torch
import torch.distributed as dist

from sglang.srt.beam_search.trie_output_head import configure_model_trie_output_heads
from sglang.srt.configs.draft_parallel import DraftParallelLayout
from sglang.srt.configs.load_config import (
    _DEFAULT_LOAD_GROUP,
    LoadConfig,
    LoadGroup,
)
from sglang.srt.configs.model_config import (
    AttentionArch,
    ModelConfig,
    ModelImpl,
    is_deepseek_dsa,
    is_kimi_k31,
)
from sglang.srt.configs.model_execution import (
    ModelExecutionConfig,
    ModelRole,
    build_moe_backends,
    entry_leaf_values,
    model_execution_config,
)
from sglang.srt.configs.update_config import adjust_config_with_unaligned_cpu_tp
from sglang.srt.debug_utils.dumper import dumper
from sglang.srt.distributed import bootstrap
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.elastic_ep.elastic_ep import (
    ElasticEPStateManager,
    _lowest_survivor,
    clear_expert_map_inbox,
    clear_recover_cohort,
    cohort_vote_via_store,
    get_healthy_expert_location_src_rank,
    get_scale_cohort,
    join_faulted_rank_process_groups,
    join_process_groups,
    join_scale_process_group,
    maybe_rebalance_after_rank_fault,
    mooncake_world_settle_probe,
    register_recover_cohort,
    register_scale_cohort,
    reset_barriers_after_failure,
    scale_ready_barrier_via_store,
    seed_barrier_epochs,
    sync_random_seed_via_store,
    try_admit_scale_ranks,
    try_recover_faulted_ranks,
    try_recover_ranks,
    update_dp_attention_for_elastic_ep,
    validate_scale_cohort_topology,
)
from sglang.srt.elastic_ep.expert_backup_client import ExpertBackupClient
from sglang.srt.elastic_ep.expert_map_repair import (
    local_relabelled_logicals,
    shrink_expert_metadata,
)
from sglang.srt.elastic_ep.scale_down_driver import ScaleDownDriver, advance_scale_down
from sglang.srt.elastic_ep.scale_down_finalizer import (
    finalize_scale_down,
    retire_and_exit,
)
from sglang.srt.elastic_ep.topology import (
    attn_replica_size,
    physical_ep_size_to_dp_size,
)
from sglang.srt.environ import envs
from sglang.srt.eplb.eplb_manager import EPLBManager
from sglang.srt.eplb.expert_distribution import (
    ExpertDistributionMetrics,
    ExpertDistributionRecorder,
    get_global_expert_distribution_recorder,
    set_global_expert_distribution_recorder,
    should_advance_eplb_counter,
)
from sglang.srt.eplb.expert_location import (
    ExpertLocationMetadata,
    append_trivial_expert_slots,
    broadcast_global_expert_location_metadata,
    compute_initial_expert_location_metadata,
    format_expert_location_layout,
    get_global_expert_location_metadata,
    set_global_expert_location_metadata,
)
from sglang.srt.eplb.expert_location_updater import ExpertLocationUpdater
from sglang.srt.kernel_plugins.amd.binding import (
    install_monokernel_forward,
)
from sglang.srt.kernel_plugins.nvidia.binding import (
    install_megakernel,
    megakernel_state,
)
from sglang.srt.kv_canary.api import install_canary
from sglang.srt.kv_canary.runner.canary_manager import CanaryManager, context_tuple
from sglang.srt.kv_canary.token_oracle.install import install_token_oracle_from_env
from sglang.srt.layers import deep_gemm_wrapper, model_parallel
from sglang.srt.layers.attention.dsa.utils import is_dsa_enable_prefill_cp
from sglang.srt.layers.attention.linear.verify_scratch_writers import (
    check_verify_scratch_writers,
)
from sglang.srt.layers.cp.padding import get_cp_padding_align_size
from sglang.srt.layers.cp.utils import (
    get_cp_strategy,
    is_cp_active,
    is_mla_cp_enabled,
)
from sglang.srt.layers.dcp.prefill_route import init_dcp_prefill_crossover
from sglang.srt.layers.dp_attention import (
    get_dp_tp_group,
    require_gathered_buffer,
    require_mlp_sync,
)
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.moe.mega_moe import allocate_mega_moe_buffers
from sglang.srt.layers.offloader import (
    OffloaderContext,
    create_offloader,
    finalize_weight_placement,
    set_offloader,
)
from sglang.srt.layers.sampler import create_sampler
from sglang.srt.lora.lora_manager import LoRAManager, init_lora_cuda_graph_moe_buffers
from sglang.srt.lora.lora_registry import LoRARef
from sglang.srt.managers.req_types import sanity_check_mm_pad_shift_value
from sglang.srt.mem_cache import kv_cache_dtype
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.mem_cache.kv.decl import STATE_PART
from sglang.srt.mem_cache.kv_cache_configurator import (
    KVCacheConfigurator,
)
from sglang.srt.mem_cache.kv_weight_version_tracker import KvWeightVersionRecord
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
    cuda_graph_fully_disabled,
)
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    PPProxyTensors,
    resolve_moe_skips_dp_pad_rows,
)
from sglang.srt.model_executor.forward_context import (
    ForwardContext,
    forward_context,
    get_forward_context,
    has_forward_context,
)
from sglang.srt.model_executor.forward_observer import ForwardObserver
from sglang.srt.model_executor.graph_memory_usage import (
    replace_graph_memory_usage,
    replace_graph_time_usage,
)
from sglang.srt.model_executor.graph_shared_output import GraphSharedOutput
from sglang.srt.model_executor.model_runner_components import misc_utils
from sglang.srt.model_executor.model_runner_components.attention_backend_setup import (
    build_attention_backends,
    configure_aux_hidden_state_capture,
    get_attention_backend,
    resolve_attention_backend_strs,
)
from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
    capture_cuda_graphs,
    capture_decode_graph,
    capture_prefill_graph,
    drop_elastic_cuda_graph_state,
    finalize_cuda_graph_capture,
    recapture_elastic_cuda_graph,
    release_decode_cuda_graph,
    resolve_elastic_cuda_graph_config,
    sync_elastic_cuda_graph_config,
    validate_elastic_cuda_graph_recapture,
)
from sglang.srt.model_executor.model_runner_components.kv_pool_runtime import (
    compute_post_capture_kv_resize,
    is_post_capture_kv_active,
)
from sglang.srt.model_executor.model_runner_components.layer_setup import (
    AttentionAndMoeLayers,
    ModelLayerInfo,
    check_layer_types_hybrid_swa_split,
    compute_attention_and_moe_layers,
    resolve_layer_indices,
)
from sglang.srt.model_executor.model_runner_components.load_model_utils import (
    build_load_config,
    load_kv_cache_scales,
    load_model_with_memory_saver,
    maybe_downgrade_dtype_for_legacy_gpu,
    maybe_enable_ipc_weight_cache,
    maybe_precompile_model_kernels_after_loading,
    maybe_register_debug_tensor_dump_hook,
    maybe_trigger_remote_instance_nccl_send_group,
    report_online_quantization,
    reserve_rope_cache_for_long_sequences,
    resolve_sliding_window_size,
    sync_after_load,
    sync_before_load,
)
from sglang.srt.model_executor.model_runner_components.moe_ep_setup import (
    check_quantized_moe_compatibility,
    init_lplb_solvers,
    prebuild_deepep_v2_buffer,
    prepare_moe_topk,
)
from sglang.srt.model_executor.model_runner_components.ngram_embedding_manager import (
    NgramEmbeddingManager,
)
from sglang.srt.model_executor.model_runner_components.remote_instance_weight_transporter import (
    RemoteInstanceWeightTransporter,
)
from sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state import (
    SpecAuxHiddenStateConfig,
    resolve_spec_aux_hidden_state_config,
)
from sglang.srt.model_executor.model_runner_components.weight_exporter import (
    WeightExporter,
)
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    WeightUpdater,
)
from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig
from sglang.srt.model_executor.runner import (
    BaseRunner,
    DecodeCudaGraphRunner,
    EagerRunner,
    PrefillCudaGraphRunner,
    get_batch_sizes_to_capture,
)
from sglang.srt.model_executor.weight_checker import WeightChecker
from sglang.srt.models.unlimited_ocr_v2_support.greedy_graph import UocrGreedyGraph
from sglang.srt.observability.profile_utils import build_step_span_name
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import (
    assert_published,
    get_context,
    get_device,
    get_exec,
    get_forward,
    get_global_dwdp_manager,
    get_lora,
    get_memory,
    get_model,
    get_parallel,
    get_schedule,
    get_spec,
    max_speculative_num_draft_tokens,
    remote_instance_transfer_engine_enabled,
    set_global_dwdp_manager,
)
from sglang.srt.sampling.sampling_observer import SamplingObserver
from sglang.srt.sampling.sampling_params_pool import SamplingParamsPool
from sglang.srt.sampling.sampling_pipeline import SamplingPipeline
from sglang.srt.sampling.watermarking.interface import WatermarkEngine
from sglang.srt.sampling.watermarking.runtime import make_watermark_engine
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.adaptive_spec_params import (
    resolve_candidate_steps_from_config,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_utils import resolve_num_tokens_per_req
from sglang.srt.state_capturer.base import TopkCaptureOutput
from sglang.srt.state_capturer.indexer_topk import (
    create_indexer_capturer,
    get_global_indexer_capturer,
    set_global_indexer_capturer,
)
from sglang.srt.state_capturer.routed_experts import (
    RoutedExpertsCapturer,
    disable_routed_experts_capture_for_draft,
    get_global_experts_capturer,
    set_global_experts_capturer,
)
from sglang.srt.utils import (
    get_available_gpu_memory,
    is_npu,
    set_cuda_arch,
    slow_rank_detector,
)
from sglang.srt.utils.aiter_tuned_tables import install_aiter_tuned_tables
from sglang.srt.utils.common import ceil_align
from sglang.srt.utils.device_timer import device_timer_ctx
from sglang.srt.utils.nvtx_pytorch_hooks import PytHooks
from sglang.srt.utils.nvtx_utils import forward_nvtx_range
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

_is_npu = is_npu()

if _is_npu:
    from sglang.srt.hardware_backend.npu.utils import init_npu_backend

    init_npu_backend()
elif current_platform.is_out_of_tree():
    current_platform.init_backend()


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SamplingPrewarmResult:
    """Memory requirements observed while pre-warming a sampling path."""

    sampling_input_bytes: int = 0
    sampling_headroom_bytes: int = 0


def _prefill_cuda_graph_allows_context_parallel(
    prefill_runner, forward_batch: ForwardBatch
) -> bool:
    """Allow CP only through a runner that captured the validated CP body."""
    return get_cp_strategy() is None or (
        bool(getattr(prefill_runner, "enable_cp_bcg_capture", False))
        and is_cp_active(forward_batch)
    )


def _prefill_cuda_graph_allows_pooled_positions(
    prefill_runner, forward_batch: ForwardBatch
) -> bool:
    """Replay a read at token_indices_to_pool only where the LM head runs on the
    live batch with every token's hidden state."""
    if forward_batch.token_indices_to_pool is None:
        return True
    parallel = get_parallel()
    return (
        # A packed decision read plans its attention per batch, outside the graph.
        forward_batch.decision_layouts is None
        and isinstance(prefill_runner, PrefillCudaGraphRunner)
        and prefill_runner.model_runner.is_generation
        # The breakable graph runs the head on its static batch, without the positions.
        and prefill_runner._is_full_backend
        # A sequence-sharded body returns one rank's share of the hidden states;
        # tp_size, not the attention TP size, which is 1 under attention DP and CP.
        and parallel.tp_size == 1
        # Not validated under pipeline parallelism.
        and parallel.pp_size == 1
    )


def _all_ranks(values: list[int], *, op: dist.ReduceOp) -> list[int]:
    """``values`` reduced with ``op`` over every launch rank (identity alone)."""
    if get_parallel().launch_world_size == 1 or get_exec().moe.is_ep_offset_joiner:
        return list(values)
    reduced = torch.tensor([int(v) for v in values], dtype=torch.int64)
    dist.all_reduce(reduced, op=op, group=get_parallel().world_group.cpu_group)
    return reduced.tolist()


@dataclass
class ModelRunnerOutput:
    logits_output: Union[LogitsProcessorOutput, PPProxyTensors]
    can_run_graph: bool
    expert_distribution_metrics: Optional[ExpertDistributionMetrics] = None
    routed_experts_output: Optional[TopkCaptureOutput] = None
    indexer_topk_output: Optional[TopkCaptureOutput] = None
    kv_weight_version_record: Optional[KvWeightVersionRecord] = None


def resolve_draft_attention_backend(
    *,
    draft_attention_backend: Optional[str],
    is_draft_worker: bool,
) -> Optional[str]:
    """The attention backend a runner uses because it is a draft runner.

    ``None`` for a target runner. For a draft: the backend the algorithm that
    built it resolved (the supported-backend fallback in
    ``build_draft_tp_worker``), else ``--speculative-draft-attention-backend``.
    It belongs to the runner, not the process: target and draft coexist.
    """
    if not is_draft_worker:
        return None
    return draft_attention_backend or get_spec().speculative_draft_attention_backend


def _in_model_scope(method):
    """Run a ModelRunner phase inside the runner's ``model_context()``."""

    @functools.wraps(method)
    def wrapper(self, *args, **kwargs):
        with self.model_context():
            return method(self, *args, **kwargs)

    return wrapper


class ModelRunner:
    """ModelRunner runs the forward passes of the models."""

    watermark: Optional[WatermarkEngine] = None
    # Set by __init__; a runner is the target's unless built as a draft.
    is_draft_worker: bool = False
    # Unlimited-OCR v2 only; see maybe_init_uocr_greedy_graph.
    uocr_greedy_graph: Optional[UocrGreedyGraph] = None
    canary_manager: Optional[CanaryManager] = None
    # Set by init_cuda_graphs(); a runner that never captured holds no graphs.
    prefill_cuda_graph_runner: Optional[BaseRunner] = None
    decode_cuda_graph_runner: Optional[BaseRunner] = None

    @property
    def sampling_observer(self) -> Optional[SamplingObserver]:
        return self._sampling_observer

    @sampling_observer.setter
    def sampling_observer(self, observer: Optional[SamplingObserver]) -> None:
        if observer is not None and not self.supports_sampling_observer():
            raise ValueError(
                "sampling observers are not supported by the configured sampling path"
            )
        self._sampling_observer = observer

    def supports_sampling_observer(self) -> bool:
        """Whether this runner's sampling path publishes observer output."""
        return get_exec().dllm.dllm_algorithm is None and self.spec_algorithm.is_none()

    @property
    def forward_observer(self) -> Optional[ForwardObserver]:
        return self._forward_observer

    @forward_observer.setter
    def forward_observer(self, observer: Optional[ForwardObserver]) -> None:
        if observer is not None and not self.supports_forward_observer():
            raise ValueError(
                "forward observers are not supported by the configured forward path"
            )
        self._forward_observer = observer

    def supports_forward_observer(self) -> bool:
        """Whether this runner's forward path publishes forward-observer output."""
        from sglang.srt.hardware_backend.mlx.runtime import use_mlx

        return (
            not self.is_draft_worker
            and self.is_generation
            and not use_mlx()
            and get_exec().dllm.dllm_algorithm is None
            and self.spec_algorithm.is_none()
            and get_parallel().pp_size == 1
        )

    def __init__(
        self,
        model_config: ModelConfig,
        mem_fraction_static: float,
        gpu_id: int,
        nccl_port: int,
        server_args: ServerArgs,
        is_draft_worker: bool = False,
        req_to_token_pool: Optional[ReqToTokenPool] = None,
        token_to_kv_pool_allocator: Optional[BaseTokenToKVPoolAllocator] = None,
        memory_pool_config: Optional[MemoryPoolConfig] = None,
        draft_model_idx: Optional[int] = None,
        draft_attention_backend: Optional[str] = None,
        load_group: LoadGroup = _DEFAULT_LOAD_GROUP,
    ):
        # Parse args
        self.mem_fraction_static = mem_fraction_static
        self.load_group = load_group
        # Set on target by `_resolve_memory_pool_config`; passed in for draft
        # workers so they reuse target's resolved sizes (replaces legacy
        # `server_args._draft_pool_config` mutation hack).
        self.memory_pool_config = memory_pool_config
        self.gpu_id = gpu_id
        self.model_config = model_config
        self.dist_port = nccl_port
        self.server_args = server_args
        self.is_draft_worker = is_draft_worker
        # The process entry published; a draft runner is not one (it must not
        # clobber the target's config), so only the target checks.
        if not is_draft_worker:
            assert_published(server_args, role="scheduler")
        # Set by maybe_init_lora_manager; stays None when LoRA is off and on
        # draft runners, which serve adapters' target model unadapted.
        self.lora_manager: Optional[LoRAManager] = None
        self.device = get_device().device
        self.draft_attention_backend = resolve_draft_attention_backend(
            draft_attention_backend=draft_attention_backend,
            is_draft_worker=is_draft_worker,
        )
        # This runner's own load format, resolved before anything keys off it:
        # the remote-instance transfer engine is initialized at the top of
        # initialize(), long before the weights are loaded.
        self.draft_load_format = self._resolve_draft_load_format()
        self.is_generation = model_config.is_generation
        self.device_timer = None
        self.is_multimodal = model_config.is_multimodal
        self.spec_algorithm = SpeculativeAlgorithm.from_string(
            get_spec().speculative_algorithm
        )
        self.capture_tail_hooks = []
        # Called as hook(graph_runner, forward_batch) first inside each decode graph capture.
        self.capture_head_hooks = []
        # A DecodeCudaGraphRunner subclass a megakernel runtime installs for its graphs.
        self.decode_graph_runner_cls = None
        self.page_size = get_schedule().page_size
        self.req_to_token_pool = req_to_token_pool
        # Set with req_to_token_pool by alloc_memory_pool; a draft runner's is the
        # target's.
        self.sampling_params_pool: Optional[SamplingParamsPool] = None
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        self.mtp_draft_device_pools = ()
        self.mtp_draft_mamba_pools = ()
        self.is_hybrid_swa = model_config.is_hybrid_swa
        self.is_hybrid_swa_compress = model_config.is_hybrid_swa_compress
        self.use_mla_backend = self.model_config.attention_arch == AttentionArch.MLA
        self.attention_chunk_size = model_config.attention_chunk_size
        self.enable_elastic_ep = get_exec().moe.elastic_ep_backend is not None
        self.forward_pass_id = 0
        self._pending_elastic_scale_update = None
        self._elastic_pending_graph_recapture = False
        # Set by the scheduler, which owns the retiree's terminal park.
        self.elastic_park_hook: Optional[Callable[[], None]] = None
        self.init_new_workspace = False
        self.draft_model_idx = draft_model_idx
        # HiSparse owns target KV only. Draft KV keeps its logical GPU page
        # space and must not construct a second sparse coordinator.
        self.enable_hisparse = get_memory().enable_hisparse and not is_draft_worker
        self._sampling_observer: Optional[SamplingObserver] = None
        self._forward_observer: Optional[ForwardObserver] = None
        self.sampling_prewarm_result = SamplingPrewarmResult()
        self.post_capture_transient_bytes = 0
        self.post_capture_unreplayable_shapes: list[tuple[str, int]] = []
        # Largest captured decode batch size, recorded with the transient.
        self.post_capture_decode_max_bs: Optional[int] = None

        self.init_startup_observability()

        self.init_remote_instance_weight_transporter()

        self.init_msprobe()

        # Auxiliary hidden capture: from the draft, or --enable-return-aux-hidden-states.
        self.init_spec_aux_hidden_state()

        misc_utils.maybe_disable_chunked_prefix_cache(
            use_mla_backend=self.use_mla_backend,
            is_draft_worker=self.is_draft_worker,
        )

        # Set float32 matmul precision
        if get_exec().features.enable_tf32_matmul:
            torch.set_float32_matmul_precision("high")

        # Set the device before TransferEngine init. MPS has one implicit device.
        is_mps_device = str(self.device).split(":", 1)[0] == "mps"
        if is_mps_device:
            from sglang.srt.hardware_backend.mlx.runtime import use_mlx

            if not use_mlx():
                # Direct ModelRunner construction bypasses the ServerArgs gate.
                from sglang.srt.hardware_backend.mps.runtime import (
                    validate_mps_runtime,
                )

                validate_mps_runtime()
        try:
            if not is_mps_device:
                torch.get_device_module(self.device).set_device(get_device().gpu_id)
        except Exception:
            import os

            logger.warning(
                f"Context: {self.device=} {get_device().gpu_id=} {os.environ.get('CUDA_VISIBLE_DEVICES')=} {get_parallel().tp_rank=} {get_parallel().tp_size=}"
            )
            raise

        # Get available memory before model loading.
        # Stored for later use by alloc_memory_pool().
        self.init_torch_distributed()

        self._announce_recover_join_width()

        # Init forward stream for overlap schedule
        self.forward_stream = torch.get_device_module(self.device).Stream(
            priority=envs.SGLANG_PLB_STREAM_PRIORITY.get()
        )

        # Read-done mailbox: the scheduler's WAR barrier reads it from the runner
        # its worker names, and treats None as the coarse whole-forward fence.
        self.shared_read_done_event: Optional[torch.cuda.Event] = None
        # Set by the scheduler when every KV offload copy waits for forward_stream.
        self.kv_offload_fenced_on_forward_stream = False

        self.init_offloader()

        self._weight_checker = WeightChecker(get_model=lambda: self.model)

        if envs.SGLANG_DETECT_SLOW_RANK.get():
            slow_rank_detector.execute()

        # Init mindspore running environment when model impl is "mindspore"
        self.init_mindspore_runner()

        # Update deep gemm configure
        if deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
            deep_gemm_wrapper.update_deep_gemm_config(gpu_id)

        # For hisparse (must be set before initialize() so CUDA graph capture can see it)
        self.hisparse_coordinator = None

        # The native overlap path replaces this during load_model(). Keep the
        # no-pending-work invariant for lightweight backends that override the
        # base initialization and weight-loading flow.
        self.startup_weight_load = None

        # Load model weights and configure
        self.initialize()
        self.check_quantized_moe_compatibility()

        # Before the joiner hook, which fetches weights through the weight updater.
        self.init_weight_updater()
        self._initialize_elastic_ep_joiner()

        if self.is_multimodal:
            sanity_check_mm_pad_shift_value(self.model_config.vocab_size)

        # Temporary cached values
        self.support_pp = (
            "pp_proxy_tensors" in inspect.signature(self.model.forward).parameters
        )

        if get_parallel().pp_size > 1:
            if not (envs.SGLANG_ENABLE_PP_SPEC.get() and self.is_draft_worker):
                assert self.support_pp, (
                    "Pipeline Parallel is not compatible with this model."
                )

        # For weight updates
        self.init_weight_exporter()

    def init_startup_observability(self) -> None:
        self.weight_load_time = 0.0
        self.graph_memory_usage: dict[str, float] = {}
        self.graph_time_usage: dict[str, float] = {}

    def _announce_recover_join_width(self) -> None:
        """Publish a recover joiner's width ahead of weight load; grows plan from it."""
        moe, parallel = get_exec().moe, get_parallel()
        if (
            moe.elastic_ep_backend is not None
            and moe.is_ep_offset_joiner
            and not moe.is_ep_scale_joiner
            and parallel.tp_rank == 0
        ):
            offset = parallel.ep_join_rank_offset
            register_recover_cohort(offset, offset + parallel.tp_size, parallel.tp_size)

    def _initialize_elastic_ep_joiner(self) -> None:
        # Offset-0 recovery rejoins later; a second rendezvous here goes unanswered.
        if (
            get_exec().moe.elastic_ep_backend is None
            or not get_exec().moe.is_ep_offset_joiner
        ):
            return
        is_scale = get_exec().moe.is_ep_scale_joiner
        parallel = get_parallel()
        offset = parallel.ep_join_rank_offset
        width = offset + parallel.tp_size
        # Ahead of the announce below, which is what lets survivors write our inbox.
        clear_expert_map_inbox(parallel.tp_rank + offset)
        # Before the announce, so every epoch minted for this grow sits above our floor;
        # seeding later lets this rank adopt a stale epoch and cross a barrier alone.
        seed_barrier_epochs()
        if is_scale:
            dist.barrier(group=parallel.tp_group.cpu_group)
            if parallel.tp_rank == 0:
                register_scale_cohort(offset, width, self._elastic_cuda_graph_enabled())
            join_scale_process_group()
            get_context().override("elastic_ep.scale_join", ep_size=width)
        else:
            join_process_groups()

        global_ep_rank = parallel.tp_rank + offset
        # What our weights were loaded against; the broadcast overwrites it in place.
        prior = get_global_expert_location_metadata().physical_to_logical_map.clone()
        # src 0 matches survivors' _lowest_survivor unless rank 0 is itself a retiree.
        self._broadcast_expert_location(src_rank=0)
        # Survivors cannot write our tensors: reload any slot the cohort relabelled.
        metadata = get_global_expert_location_metadata()
        self._reload_relabelled_expert_weights(
            local_relabelled_logicals(
                prior,
                metadata.physical_to_logical_map,
                num_local=metadata.num_local_physical_experts,
                ep_rank=global_ep_rank,
            )
        )
        self._reinit_expert_distribution_recorder()

        from sglang.srt.layers.dp_attention import enable_joiner_all_gather

        enable_joiner_all_gather()
        self._apply_dp_size(width, global_ep_rank)
        if self.eplb_manager is not None:
            self.eplb_manager.disable_rebalance(
                "EPLB rebalance is disabled while elastic EP scale-up "
                "is being finalized"
            )
        state = ElasticEPStateManager.instance()
        if state is not None:
            state.effective_ep_size = width
            state.reset()
            state.scale_phase = "syncing_new_world"
        # Recover seeds over TCPStore: partial-recover retirees may have left WORLD.
        if not is_scale:
            sync_random_seed_via_store(is_source=False)
        if not self._joiner_ready_is_deferred():
            self._finish_joiner_ready(width)

    def _joiner_ready_is_deferred(self) -> bool:
        """Defer ready to capture; it resolves the graph config survivors all-gather."""
        return (
            get_exec().moe.is_ep_offset_joiner
            and not self.is_draft_worker
            and self._elastic_cuda_graph_enabled()
        )

    def _finish_joiner_ready(self, width: int) -> None:
        try:
            self._elastic_scale_ready_barrier(target_size=width, log_tag="JOINER")
        except Exception as exc:
            # Only a scale-requested regrow posts this; offset+tp_size is a tail width.
            raise RuntimeError(
                f"Joiner rendezvous at width {width} failed ({exc}). "
                "Recovery into a slot must be driven by /scale_elastic_ep; recovering a "
                "mid-cohort slot from a bare fault is unsupported."
            ) from exc
        if ElasticEPStateManager.instance() is not None:
            # Not serving_expanded yet: prefill kernels JIT on the first forward.
            ElasticEPStateManager.mark_warming_up()
        # rebalance() is collective: a joiner left disabled hangs the next EPLB round.
        self._rearm_eplb_after_elastic_scale()

    def init_msprobe(self):
        self.msprobe_debugger = misc_utils.create_msprobe_debugger()

    def init_offloader(self) -> None:
        self.offloader = create_offloader(
            OffloaderContext(
                device=self.device,
                gpu_id=self.gpu_id,
                tp_rank=get_parallel().tp_rank,
                model_config=self.model_config,
                is_draft_worker=self.is_draft_worker,
            )
        )
        set_offloader(self.offloader)

    def init_weight_updater(self):
        self.weight_updater = WeightUpdater(
            tp_rank=get_parallel().tp_rank,
            device=self.device,
            gpu_id=self.gpu_id,
            model_config=self.model_config,
            custom_weight_loaders=get_model().custom_weight_loader,
            get_model=lambda: self.model,
            update_model_fields=self.update_model_fields,
            recapture_cuda_graph=self.recapture_decode_cuda_graph,
            get_model_runner=lambda: self,
            weight_scope=self.weight_update_scope,
        )

    def init_spec_aux_hidden_state(self):
        self.spec_aux_config: SpecAuxHiddenStateConfig = (
            resolve_spec_aux_hidden_state_config(
                server_args=self.server_args,
                model_config=self.model_config,
                spec_algorithm=self.spec_algorithm,
                is_draft_worker=self.is_draft_worker,
            )
        )

    def init_weight_exporter(self):
        self.weight_exporter = WeightExporter(
            tp_rank=get_parallel().tp_rank,
            tp_size=get_parallel().tp_size,
            gpu_id=self.gpu_id,
            get_model_path=lambda: self.model_config.model_path,
            get_model=lambda: self.model,
        )

    def init_remote_instance_weight_transporter(self):
        self.remote_instance_weight_transporter = RemoteInstanceWeightTransporter(
            get_model=lambda: self.model,
            gpu_id=self.gpu_id,
        )

    def init_ngram_embedding_manager(self):
        self.ngram_embedding_manager = NgramEmbeddingManager.from_model(
            model=self.model,
            model_config=self.model_config,
            req_to_token_pool=self.req_to_token_pool,
            max_running_requests=self.max_running_requests,
            device=self.device,
        )

    def maybe_init_watermark(self):
        self.watermark = (
            make_watermark_engine(
                max_num_reqs=self.req_to_token_pool.req_to_token.shape[0],
                max_contexts_per_req=self.req_to_token_pool.row_width,
                vocab_size=self.model_config.vocab_size,
                device=self.device,
            )
            if not self.is_draft_worker
            else None
        )

    def init_sampling_pipeline(self):
        self.sampling_pipeline = SamplingPipeline(
            sampler=self.sampler, watermark=self.watermark
        )

    def init_kv_cache_configurator(
        self, draft_parallel_layout: DraftParallelLayout | None = None
    ):
        # The replica count that shares this KV budget is the deployment's, not
        # the one a draft scope reports; the pool is allocated outside any scope,
        # so the PP width comes from the runner's own group.
        own_state = megakernel_state(self.model)
        self.kv_cache_configurator = KVCacheConfigurator(
            device=self.device,
            gpu_id=self.gpu_id,
            attn_dp_size=get_parallel().attn_dp_size,
            pp_size=self.pp_group.world_size,
            pp_group=self.pp_group,
            model=self.model,
            model_config=self.model_config,
            server_args=self.server_args,
            kv_cache_dtype=self.kv_cache_dtype,
            kv_cache_dtype_str=self.kv_cache_dtype_str,
            model_dtype=self.dtype,
            page_size=self.page_size,
            sliding_window_size=self.sliding_window_size,
            spec_algorithm=self.spec_algorithm,
            is_draft_worker=self.is_draft_worker,
            post_capture_kv_active=is_post_capture_kv_active(
                server_args=self.server_args,
                is_draft_worker=self.is_draft_worker,
                spec_algorithm=self.spec_algorithm,
                token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            ),
            spec_aux_config=self.spec_aux_config,
            draft_parallel_layout=draft_parallel_layout,
            is_hybrid_swa=self.is_hybrid_swa,
            is_hybrid_swa_compress=self.is_hybrid_swa_compress,
            use_mla_backend=self.use_mla_backend,
            layer_info=self.layer_info,
            forward_stream=self.forward_stream,
            req_to_token_pool=self.req_to_token_pool,
            sampling_params_pool=self.sampling_params_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            memory_pool_config=self.memory_pool_config,
            draft_model_idx=self.draft_model_idx,
            extra_mamba_cache_bytes_per_req=(
                0 if own_state is None else own_state.state_bytes_per_slot
            ),
            extra_mamba_cache_bytes_per_request_row=(
                0 if own_state is None else own_state.state_bytes_per_request_row
            ),
            allocate_intermediate_ssm=own_state is None or own_state.keeps_draft_ssm,
        )

    def init_mindspore_runner(self):
        # Init the mindspore runner
        # for now, there is only some communication initialization work
        if get_model().model_impl.lower() == ModelImpl.MINDSPORE and _is_npu:
            from sglang.srt.model_executor.mindspore_runner import init_ms_distributed

            parallel = get_parallel()
            init_ms_distributed(
                world_size=parallel.tp_size * parallel.pp_size,
                rank=parallel.tp_size * parallel.pp_rank + parallel.tp_rank,
                local_rank=self.gpu_id,
                port=self.dist_port,
            )

    def initialize(self):
        self.init_memory_saver_adapter()
        self.maybe_init_remote_instance_transfer_engine()
        self.maybe_init_expert_location_metadata()
        self.maybe_init_lplb_solvers()
        self.maybe_init_eplb_manager()
        self.expert_location_updater = ExpertLocationUpdater()
        self.maybe_init_elastic_ep()
        self.init_token_oracle()
        self.sampler = create_sampler()
        self.load_model()
        self._prepare_loaded_model()

    @_in_model_scope
    def _prepare_loaded_model(self):
        """Everything ``initialize`` does to the model once it is loaded."""
        if self.model_config.is_layer_types_hybrid_swa:
            check_layer_types_hybrid_swa_split(
                model=self.model, model_config=self.model_config
            )
        prepare_moe_topk(model=self.model, model_config=self.model_config)
        self.maybe_warmup_bf16_gemms()

        self.maybe_init_dwdp()

        # Must run before backend/graph init so no draft graph records a
        # routed-experts capture-write kernel.
        if self.is_draft_worker:
            disable_routed_experts_capture_for_draft(self.model)
        self.maybe_init_expert_backup_client()
        self.remote_instance_weight_transporter.maybe_register_and_publish_weight_info()
        self.layer_info: ModelLayerInfo = resolve_layer_indices(
            model=self.model,
            model_config=self.model_config,
            is_draft_worker=self.is_draft_worker,
            draft_model_idx=self.draft_model_idx,
        )
        self.maybe_apply_post_load_model_transforms()
        self.maybe_init_lora_manager()
        self.beam_trie_compact_enabled = configure_model_trie_output_heads(
            self.model,
            self.model_config,
            self.device,
            lora_enabled=self.lora_manager is not None,
        )
        self.maybe_enable_batch_invariant_mode()
        self.configure_kv_cache_dtype()
        # after every post-load change to the model, before the KV cache is sized
        install_megakernel(
            model=self.model,
            hf_config=self.model_config.hf_config,
            capture_tail_hooks=self.capture_tail_hooks,
            is_draft=self.is_draft_worker,
            launch_provider=getattr(
                self.server_args, "_nvidia_megakernel_provider", None
            ),
        )
        allocate_mega_moe_buffers(self.model)

    def init_memory_saver_adapter(self):
        self.memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=get_exec().features.enable_memory_saver
        )

    def maybe_init_remote_instance_transfer_engine(self):
        if remote_instance_transfer_engine_enabled(load_format=self.draft_load_format):
            self.remote_instance_weight_transporter.init_engine()

    def maybe_init_expert_location_metadata(self):
        if self.is_draft_worker:
            return
        expert_rank = get_parallel().moe_ep_rank + (
            get_parallel().ep_join_rank_offset
            if get_exec().moe.is_ep_offset_joiner
            else 0
        )
        set_global_expert_location_metadata(
            compute_initial_expert_location_metadata(
                model_config=self.model_config,
                moe_ep_rank=expert_rank,
            )
        )
        if (
            get_parallel().tp_rank == 0
            and envs.SGLANG_LOG_EXPERT_LOCATION_METADATA.get()
        ):
            logger.info(
                "Initial expert_location_metadata:\n%s",
                format_expert_location_layout(get_global_expert_location_metadata()),
            )
        set_global_expert_distribution_recorder(
            ExpertDistributionRecorder.init_new(
                get_global_expert_location_metadata(),
                rank=expert_rank,
            )
        )

    def maybe_init_lplb_solvers(self):
        if get_exec().moe.ep_dispatch_algorithm == "lp" and not self.is_draft_worker:
            init_lplb_solvers(model_config=self.model_config)

    def maybe_init_eplb_manager(self):
        self.eplb_manager = (
            EPLBManager(
                model_config=self.model_config,
                get_model=lambda: self.model,
                get_expert_location_updater=lambda: self.expert_location_updater,
                get_expert_backup_client=lambda: self.expert_backup_client,
                get_weight_updater=lambda: self.weight_updater,
            )
            if get_exec().moe.enable_eplb and (not self.is_draft_worker)
            else None
        )

    def maybe_init_elastic_ep(self):
        if get_exec().moe.elastic_ep_backend:
            ElasticEPStateManager.init(self.server_args)

    def init_token_oracle(self):
        # The oracle sampler is process-wide, so a draft would overwrite the
        # target's with its own vocab -- which a DFlash draft does not have.
        if self.is_draft_worker:
            self._token_oracle_manager = None
            return
        self._token_oracle_manager = install_token_oracle_from_env(
            vocab_size=self.model_config.vocab_size,
        )

    def maybe_init_expert_backup_client(self):
        self.expert_backup_client = (
            ExpertBackupClient(
                model_config=self.model_config,
                get_model=lambda: self.model,
            )
            if (
                get_exec().moe.enable_elastic_expert_backup
                and get_exec().moe.elastic_ep_backend is not None
            )
            else None
        )

    def maybe_apply_post_load_model_transforms(self):
        supports_torch_tp = getattr(self.model, "supports_torch_tp", False)
        if get_parallel().tp_size > 1 and supports_torch_tp:
            self.apply_torch_tp()

    def maybe_init_lora_manager(self):
        if self.spec_algorithm.is_uno():
            from sglang.srt.speculative.uno_lora import init_uno_lora_manager

            self.lora_manager, self.uno_lora_id = init_uno_lora_manager(self)
            return

        # Adapters apply to the target model only; the draft runs unadapted.
        if get_lora().enable_lora and not self.is_draft_worker:
            self.init_lora_manager()

    def maybe_enable_batch_invariant_mode(self):
        if get_exec().deterministic.enable_deterministic_inference:
            from sglang.srt.batch_invariant_ops import enable_batch_invariant_mode

            enable_batch_invariant_mode()

    def get_pp_proxy_dspark_hidden_size(self) -> int:
        # Graph recapture reaches this outside the draft PP scope, so read the
        # runner's own PP group.
        return misc_utils.resolve_pp_proxy_dspark_hidden_size(
            model=self.model,
            pp_size=self.pp_group.world_size,
            pp_rank=self.pp_group.rank_in_group,
        )

    def get_aux_hidden_states_width(self) -> int:
        return misc_utils.resolve_aux_hidden_states_width(
            model=self.model,
            spec_algorithm=self.spec_algorithm,
            is_draft_worker=self.is_draft_worker,
        )

    def get_pp_proxy_topk_size(self) -> Optional[int]:
        return misc_utils.resolve_pp_proxy_topk_size(
            model_config=self.model_config,
            start_layer=self.layer_info.start_layer,
        )

    def get_pp_proxy_residual_num_blocks(self) -> Optional[int]:
        return misc_utils.resolve_pp_proxy_residual_num_blocks(
            model_config=self.model_config,
            start_layer=self.layer_info.start_layer,
        )

    def decode_num_tokens_per_req(
        self, *, num_draft_tokens: Optional[int] = None
    ) -> int:
        """Logits rows per decode batch slot."""
        if self.spec_algorithm.is_speculative():
            if self.spec_algorithm.is_dspark() and self.is_draft_worker:
                from sglang.srt.speculative.dspark_components.dspark_config import (
                    get_dspark_sample_from_anchor,
                )

                if not get_dspark_sample_from_anchor(self.model_config.hf_config):
                    if num_draft_tokens is None:
                        num_draft_tokens = get_spec().speculative_num_draft_tokens
                    return int(num_draft_tokens)
            return resolve_num_tokens_per_req(
                phase="target_verify",
                spec_algorithm=self.spec_algorithm,
                is_draft_worker=self.is_draft_worker,
                num_draft_tokens=num_draft_tokens,
            )
        dllm_config = DllmConfig.from_server_args(self.server_args)
        return dllm_config.block_size if dllm_config is not None else 1

    def decode_graph_gather_requirements(self) -> tuple[bool, bool]:
        """MLP and attention gathers required by this runner's decode graphs."""
        return self._decode_cuda_graph_runner_cls().decode_graph_gather_requirements(
            self
        )

    def _decode_draft_token_counts(self) -> list[Optional[int]]:
        # Resolution can turn speculative_adaptive off, so the effective value
        # lives in the bags while the startup record keeps the CLI input.
        spec = get_spec()
        draft_token_counts: list[Optional[int]] = [max_speculative_num_draft_tokens()]
        if spec.speculative_adaptive:
            draft_token_counts.extend(
                steps + 1
                for steps in resolve_candidate_steps_from_config(
                    spec.speculative_adaptive_config
                )
            )
        return draft_token_counts

    def max_decode_logits_rows(self) -> int:
        """Rows the shared logits buffer needs."""
        max_rows = 0
        for draft_tokens in self._decode_draft_token_counts():
            num_tokens_per_req = self.decode_num_tokens_per_req(
                num_draft_tokens=draft_tokens
            )
            capture_bs, _ = get_batch_sizes_to_capture(
                self,
                num_tokens_per_req,
                gathered_buffer_required=any(self.decode_graph_gather_requirements()),
            )
            max_rows = max(max_rows, max(capture_bs) * num_tokens_per_req)
        return max_rows

    def _max_decode_capture_tokens(self) -> int:
        mlp_sync = require_mlp_sync()
        attn_tp_size = get_parallel().attn_tp_size if mlp_sync else 1
        cp_align = get_cp_padding_align_size() if mlp_sync else 1
        spec_algo = getattr(self, "spec_algorithm", None)
        is_dspark = spec_algo is not None and spec_algo.is_dspark()
        max_tokens = 0
        for draft_tokens in self._decode_draft_token_counts():
            width = self.decode_num_tokens_per_req(num_draft_tokens=draft_tokens)
            tokens = self.max_running_requests * width
            if mlp_sync:
                align = (
                    math.lcm(attn_tp_size, width)
                    if is_dspark and width > 1
                    else attn_tp_size
                )
                tokens = ceil_align(ceil_align(tokens, align), cp_align)
            max_tokens = max(max_tokens, tokens)
        graph_cfg = get_exec().graph.cuda_graph_config
        if (
            not get_exec().graph.disable_cuda_graph
            and graph_cfg is not None
            and graph_cfg.decode.backend != Backend.DISABLED
            and graph_cfg.decode.bs
        ):
            max_tokens = max(max_tokens, self.max_decode_logits_rows())
        return max_tokens

    @property
    def preloaded_weights_bytes(self) -> int:
        value = self.loader.preloaded_weights_bytes
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(
                "ModelLoader.preloaded_weights_bytes must be a non-negative int, "
                f"got {value!r}"
            )
        return value

    def account_preloaded_weights(self, preloaded_weights_bytes: int) -> None:
        # Dist-init sampled B after the daemon already held weights, so slack
        # (B * (1 - mem_fraction_static)) is too small. Add those bytes back
        # onto the existing MIN'd baseline. Skip when nothing was preloaded.
        if preloaded_weights_bytes == 0:
            return
        self.pre_model_load_memory += preloaded_weights_bytes / (1 << 30)

    def init_runner_ids(self):
        """The one object that converts KV ids for this runner: attention
        backends build their read indices from the table it hands them instead
        of probing the pool's id spaces themselves."""
        self.runner_ids = RunnerIds(
            req_to_token=self.req_to_token_pool.req_to_token,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            token_to_kv_pool=self.token_to_kv_pool,
            page_size=self.page_size or 1,
            device=self.device,
            is_draft_worker=self.is_draft_worker,
        )

    def max_shared_logits_buffer_rows(self) -> int:
        """Maximum rows in the persistent logits buffer used by graph runners.

        This includes outputs produced inside a graph as well as eager logits
        tails that reuse the runner-owned buffer after graph replay.
        """
        return self.max_decode_logits_rows()

    def alloc_memory_pool(
        self,
        memory_pool_config: Optional[MemoryPoolConfig] = None,
        *,
        draft_parallel_layout: DraftParallelLayout | None = None,
    ):
        """Allocate KV cache memory pools only (no backends or cuda graphs)."""
        if memory_pool_config is not None:
            self.memory_pool_config = memory_pool_config

        self.init_kv_cache_configurator(draft_parallel_layout)
        expert_slots = None
        if get_exec().moe.enable_paged_experts and (
            get_exec().moe.paged_experts_num_resident in (None, "auto")
        ):
            # --paged-experts-num-resident auto: the KV cache first, then the expert slots.
            from sglang.srt.layers.moe.paged_experts.sizing import ExpertSlotSizing

            expert_slots = ExpertSlotSizing.for_model(
                self.model, self.kv_cache_configurator, self.pre_model_load_memory
            )
        result = self.kv_cache_configurator.configure(
            pre_model_load_memory=self.pre_model_load_memory
        )
        if expert_slots is not None:
            expert_slots.size(result.max_total_num_tokens)
        self.max_total_num_tokens = result.max_total_num_tokens
        self.max_running_requests = result.max_running_requests
        self.req_to_token_pool = result.req_to_token_pool
        self.sampling_params_pool = result.sampling_params_pool
        self.token_to_kv_pool = result.token_to_kv_pool
        self.fused_sparse_kv_manager = None
        self.token_to_kv_pool_allocator = result.token_to_kv_pool_allocator
        self.memory_pool_config = result.memory_pool_config
        if self.is_hybrid_swa:
            self.full_max_total_num_tokens = result.full_max_total_num_tokens
            self.swa_max_total_num_tokens = result.swa_max_total_num_tokens

        self._init_post_memory_pool_components()

    def _init_post_memory_pool_components(self):
        """Post-pool component wiring, split out of alloc_memory_pool so forks
        that build bespoke memory pools can reuse it after allocating them."""
        self.init_runner_ids()

        # Must be called AFTER init_memory_pool so the pool object exists for
        # canary to monkey-patch, and BEFORE init_decode_cuda_graph so warmup
        # forwards captured into the graph see the patched pool methods.
        self.canary_manager = install_canary(
            model_runner=self,
            token_oracle_manager=self._token_oracle_manager,
        )

        # Init ngram embedding token table
        self.init_ngram_embedding_manager()
        self.maybe_init_watermark()
        self.init_sampling_pipeline()

        self.maybe_init_hisparse_coordinator()

        self.init_routed_experts_capturer()
        self.init_indexer_capturer()

        self.graph_shared_output = None
        # Set once real decode CUDA graphs are captured (makes on-flip role-switch
        # capture idempotent).
        self.decode_cuda_graph_captured = False
        # Captured decode bs; exposed via /get_server_info for role-switch queries.
        self.decode_cuda_graph_capture_bs: list[int] = []

    def maybe_init_hisparse_coordinator(self):
        if not self.enable_hisparse:
            return
        from sglang.srt.managers.hisparse_coordinator import (
            HiSparseCoordinator,
            resolve_shared_index_layers,
        )
        from sglang.srt.mem_cache.sparsity import parse_hisparse_config

        hisparse_cfg = parse_hisparse_config()
        hisparse_top_k = getattr(
            self.model_config.hf_text_config, "index_topk", hisparse_cfg.top_k
        )
        self.hisparse_coordinator = HiSparseCoordinator(
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            top_k=hisparse_top_k,
            device_buffer_size=hisparse_cfg.device_buffer_size,
            device=self.device,
            tp_group=get_dp_tp_group().cpu_group,
            host_to_device_ratio=hisparse_cfg.host_to_device_ratio,
            swap_in_block_size=hisparse_cfg.swap_in_block_size,
            shared_index_layers=resolve_shared_index_layers(
                hf_text_config=self.model_config.hf_text_config,
            ),
            num_draft_tokens=(
                0
                if self.spec_algorithm.is_none()
                else get_spec().speculative_num_draft_tokens or 0
            ),
        )

    def replay_post_capture_shape(
        self, phase: str, *, replay_graph: bool = True
    ) -> None:
        """Replay the largest captured ``"decode"`` batch or ``"prefill"`` bucket once
        as a served batch.

        ``replay_graph=False`` replays the prefill chunk eagerly (under DP
        attention, one rank that cannot replay the prefill graph makes every
        rank run that step eagerly). Every rank replays a graph probe only when
        every rank can (MIN over launch ranks), so no rank waits in a
        collective another skipped."""
        pp_proxy_tensors = None
        if phase == "decode":
            runner = self.decode_cuda_graph_runner
            if not isinstance(runner, DecodeCudaGraphRunner):
                return
            size = runner.max_bs
            self.post_capture_decode_max_bs = size
            forward_batch, pp_proxy_tensors = runner.served_replay_batch(size)
        else:
            runner = self.prefill_cuda_graph_runner
            if not isinstance(runner, PrefillCudaGraphRunner):
                return
            size = max(runner.capture_num_tokens)
            forward_batch = runner.served_replay_batch(size, replay_graph=replay_graph)
            if not replay_graph:
                self.forward(forward_batch)
                return
        # A rank that skips a probe the others replay would leave them waiting
        # in its collectives; replay a shape only where every rank can.
        (can_run,) = _all_ranks(
            [runner.can_run_graph(forward_batch)], op=dist.ReduceOp.MIN
        )
        if not can_run:
            # Post-capture sizing assumes every shape replays a graph; this one
            # does not, so the resize keeps the eager activation reserve.
            self.post_capture_unreplayable_shapes.append((phase, size))
            logger.warning(
                "Post-capture KV sizing: the %s CUDA graph rejected its largest "
                "captured shape (%d) as a served batch (can_run_graph=False: "
                "forward_mode=%s, batch_size=%d, num_tokens=%d, input_embeds=%s, "
                "replace_embeds=%s, return_logprob=%s, dp_global_num_tokens=%s); "
                "keeping the eager activation reserve",
                phase,
                size,
                forward_batch.forward_mode,
                forward_batch.batch_size,
                len(forward_batch.input_ids),
                forward_batch.input_embeds is not None,
                forward_batch.replace_embeds is not None,
                forward_batch.return_logprob,
                forward_batch.global_num_tokens_cpu,
            )
            return
        output = self.forward(forward_batch, pp_proxy_tensors=pp_proxy_tensors)
        if not output.can_run_graph:
            logger.warning(
                "Post-capture KV sizing: %s warmup at size %d ran eagerly; "
                "the measured transient includes eager activations",
                phase,
                size,
            )

    def post_capture_resize_kv_pool(self, *, draft_runners=()):
        resize = compute_post_capture_kv_resize(self, draft_runners=draft_runners)
        self.max_total_num_tokens = resize.max_total_num_tokens
        if self.is_hybrid_swa:
            self.full_max_total_num_tokens = resize.full_max_total_num_tokens
            self.swa_max_total_num_tokens = resize.swa_max_total_num_tokens
        if self.memory_pool_config is not None:
            self.memory_pool_config.max_total_num_tokens = resize.max_total_num_tokens
            self.memory_pool_config.full_max_total_num_tokens = (
                resize.full_max_total_num_tokens
            )
            self.memory_pool_config.swa_max_total_num_tokens = (
                resize.swa_max_total_num_tokens
            )
            self.memory_pool_config.unified_memory_pool_bytes = (
                resize.unified_memory_pool_bytes
            )
        if resize.capped_max_running_requests is not None:
            self.max_running_requests = resize.capped_max_running_requests
            if self.memory_pool_config is not None:
                self.memory_pool_config.max_running_requests = (
                    resize.capped_max_running_requests
                )

    def post_capture_elastic_ep_recover(self):
        join_faulted_rank_process_groups()

        global_ep_rank = get_parallel().tp_rank + get_parallel().ep_join_rank_offset
        broadcast_global_expert_location_metadata(
            model_config=self.model_config,
            moe_ep_rank=global_ep_rank,
            src_rank=get_healthy_expert_location_src_rank(
                invoked_in_elastic_ep_rejoin_path=True
            ),
        )
        set_global_expert_distribution_recorder(
            ExpertDistributionRecorder.init_new(
                get_global_expert_location_metadata(),
                rank=global_ep_rank,
            )
        )

        ElasticEPStateManager.instance().reset()

    def get_or_create_fused_sparse_kv_manager(self, sparse_topk: int):
        if not (
            envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD.get()
            and envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.get()
        ):
            return None

        if self.fused_sparse_kv_manager is None:
            pool = self.token_to_kv_pool
            if pool.sparse_kv_budget_plan.uses_fp8_kv:
                from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fp8_kv_manager import (
                    FP8SparseKVCacheManager,
                )

                manager_type = FP8SparseKVCacheManager
            else:
                from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload.fused_manager import (
                    FusedSparseKVCacheManager,
                )

                manager_type = FusedSparseKVCacheManager
            manager = manager_type(
                self.req_to_token_pool, sparse_topk, index_k_pool=pool
            )
            pool.pd_host_pool = manager.host_pool
            self.fused_sparse_kv_manager = manager
        return self.fused_sparse_kv_manager

    @_in_model_scope
    def init_attention_backends(self):
        """Initialize attention backends only (no cuda graph capture)."""
        # Must be called BEFORE init_decode_cuda_graph() so CUDA graph capture
        # runs with aux hidden state capture enabled.
        configure_aux_hidden_state_capture(
            model=self.model,
            eagle_use_aux_hidden_state=self.spec_aux_config.eagle_use_aux_hidden_state,
            eagle_aux_hidden_state_layer_ids=self.spec_aux_config.eagle_aux_hidden_state_layer_ids,
            dflash_use_aux_hidden_state=self.spec_aux_config.dflash_use_aux_hidden_state,
            dflash_target_layer_ids=self.spec_aux_config.dflash_target_layer_ids,
            is_dspark=self.spec_aux_config.is_dspark,
        )
        # Resolve before building: backends read the pair off the runner while
        # they construct (the FlashInfer KV-access check).
        resolved = resolve_attention_backend_strs(model_runner=self)
        self.prefill_attention_backend_str = resolved.prefill
        self.decode_attention_backend_str = resolved.decode
        backends = build_attention_backends(model_runner=self)
        self.attn_backend = backends.attn_backend
        self.runner_ids.bind_and_verify_backends([self.attn_backend])
        check_verify_scratch_writers(self)

        if get_parallel().dcp_enabled and get_parallel().dcp_replicate_q_proj:
            self._prepare_replicated_q_proj()
        if get_parallel().dcp_enabled:
            # The owned route reads the replicated buffers prepared above.
            init_dcp_prefill_crossover(
                model=self.model,
                attn_backend=self.attn_backend,
                partial_dtype=self.dtype,
            )

    def _prepare_replicated_q_proj(self) -> None:
        # --dcp-replicate-q-proj: gather each rank's attn_tp head-shard of
        # q_b_proj / w_kc into full-head buffers once here (pre-capture) so the
        # MLA decode path can skip the per-layer Q all-gather.
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
        from sglang.srt.utils import is_gfx95_supported

        dcp_group = get_parallel().dcp_group
        if dcp_group.world_size <= 1:
            return
        if _is_npu:
            if self.is_draft_worker:
                return

            from sglang.srt.hardware_backend.npu.attention import dcp as npu_dcp
            from sglang.srt.hardware_backend.npu.attention.mla_preprocess import (
                NPUFusedMLAPreprocess,
                is_mla_preprocess_enabled,
            )

        use_mla_preprocess = _is_npu and is_mla_preprocess_enabled()
        if use_mla_preprocess and not is_deepseek_dsa(self.model_config.hf_config):
            # Only the DSA preprocessing path consumes replicated Q weights.
            return

        fp8_dtypes = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)

        def absorb_weight_16bit(w: torch.Tensor, w_scale) -> Optional[torch.Tensor]:
            # Per-tensor fp8 absorb weights (GLM kv_b_proj on gfx95) carry a
            # rank-local scale, so they are dequantized before the gather.
            if w.dtype in (torch.bfloat16, torch.float16):
                return w.contiguous()
            if w.dtype in fp8_dtypes and (
                isinstance(w_scale, (int, float)) or w_scale.numel() == 1
            ):
                return (w.to(torch.bfloat16) * w_scale).contiguous()
            return None

        n_prepared = 0
        for m in self.model.modules():
            if (
                not getattr(m, "supports_dcp_replicated_q_proj", False)
                or m.w_kc is None
                or (
                    use_mla_preprocess
                    and not npu_dcp.can_replicate_q_with_mla_preprocess(m)
                )
            ):
                continue
            qp = m.q_b_proj if m.has_q_b_proj else m.q_proj
            # q-replicate needs a 16-bit or per-tensor fp8 absorb weight;
            # anything else keeps the per-layer Q all-gather.
            w_kc = absorb_weight_16bit(m.w_kc, m.w_scale)
            if w_kc is None:
                logger.warning("dcp_replicate_q_proj: skipping unsupported w_kc")
                continue
            if isinstance(qp.quant_method, UnquantizedLinearMethod):
                local = qp.weight.data
                qrep = dcp_group.all_gather(local.contiguous(), dim=0)
                # The local q_b_proj rows are this rank's slice of the replica;
                # alias them so the replica does not double the q_b_proj
                # footprint.
                rows = local.shape[0]
                r = dcp_group.rank_in_group
                # On gfx950 DSA NoPE layers, merge [q_b_proj_qrep | indexer.wq_b]
                # into one contiguous weight buffer (0 extra HBM) so DCP decode
                # computes both projections in one GEMM on q_lora.
                idx = getattr(m, "indexer", None)
                if (
                    is_gfx95_supported()
                    and getattr(m, "use_dsa", False)
                    and idx is not None
                    and getattr(idx, "skip_rope", False)
                    and getattr(idx, "rocm_nope_prologue", None) is not None
                    and isinstance(idx.wq_b.quant_method, UnquantizedLinearMethod)
                    and qrep.dtype == torch.bfloat16
                    and idx.wq_b.weight.dtype == torch.bfloat16
                    and qrep.shape[1] == idx.wq_b.weight.shape[1]
                ):
                    qrep_rows = qrep.shape[0]
                    merged = torch.cat([qrep, idx.wq_b.weight.data], dim=0)
                    m.q_b_wq_b_qrep_weight = merged
                    m.q_b_proj_qrep_weight = merged[:qrep_rows]
                    idx.wq_b.weight.data = merged[qrep_rows:]
                else:
                    m.q_b_proj_qrep_weight = qrep
                if not (
                    use_mla_preprocess and NPUFusedMLAPreprocess.uses_bf16_mlaprolog(m)
                ):
                    rows = local.shape[0]
                    r = dcp_group.rank_in_group
                    qp.weight.data = m.q_b_proj_qrep_weight[r * rows : (r + 1) * rows]
            elif _is_block_fp8(qp):
                m.q_b_proj_qrep = _gather_block_fp8_linear(qp, dcp_group)
            elif _is_npu:
                if not (
                    npu_dcp.is_modelslim_dynamic_int8(qp)
                    or npu_dcp.is_modelslim_mxfp8(qp)
                ):
                    continue
                m.q_b_proj_qrep = npu_dcp.gather_modelslim_q_proj(qp, dcp_group)
            else:
                logger.warning("dcp_replicate_q_proj: skipping unsupported q-proj")
                continue
            # Store w_kc_qrep / w_vc_qrep K-contiguous so torch.bmm dispatches
            # to bmm_tn (0 extra VRAM, exact same logical shape [H, K, N]).
            m.w_kc_qrep = (
                dcp_group.all_gather(w_kc, dim=0)
                .transpose(1, 2)
                .contiguous()
                .transpose(1, 2)
            )
            if not _is_npu:
                w_vc = absorb_weight_16bit(m.w_vc, m.w_scale)
                if w_vc is not None:
                    m.w_vc_qrep = (
                        dcp_group.all_gather(w_vc, dim=0)
                        .transpose(1, 2)
                        .contiguous()
                        .transpose(1, 2)
                    )
            n_prepared += 1
        logger.info(
            "dcp_replicate_q_proj: prepared full-head Q weights for %d MLA layers",
            n_prepared,
        )

    def prewarm_sampling(self) -> SamplingPrewarmResult:
        """Warm the sampling path after graph initialization."""
        self.sampling_prewarm_result = SamplingPrewarmResult()
        return self.sampling_prewarm_result

    @_in_model_scope
    def init_cuda_graphs(self, capture_decode_cuda_graph: bool = True):
        # from sglang.srt.layers.moe.utils import get_moe_runner_backend

        # if get_moe_runner_backend().is_flashinfer_megamoe():
        #     # Warmup's dummy batches aren't guaranteed to route through every
        #     # MoE layer; a layer that first builds mid-capture instead of
        #     # during warmup hits a hard RuntimeError (capture forbids the
        #     # lazy build's blocking device sync). Force every layer to build
        #     # here, eagerly, outside any graph.
        #     from sglang.srt.layers.moe.flashinfer_megamoe import (
        #         warmup_all_flashinfer_megamoe_layers,
        #     )

        #     warmup_all_flashinfer_megamoe_layers(self.model)
        is_scale_joiner = (
            get_exec().moe.is_ep_offset_joiner and not self.is_draft_worker
        )
        defer_decode_capture = (
            is_scale_joiner
            and capture_decode_cuda_graph
            and self._elastic_cuda_graph_enabled()
        )
        if is_scale_joiner:
            self._validate_elastic_cuda_graph_recapture()
        capture = capture_cuda_graphs(
            model_runner=self,
            capture_decode_cuda_graph=(
                capture_decode_cuda_graph and not defer_decode_capture
            ),
            finalize=not defer_decode_capture,
            defer_distributed_setup=defer_decode_capture,
        )
        self.eager_runner = capture.eager_runner
        self.prefill_cuda_graph_runner = capture.prefill.runner
        self.decode_cuda_graph_runner = capture.decode.runner
        # Reuse startup decode graphs on a subsequent PD role switch.
        self.decode_cuda_graph_captured = self.decode_cuda_graph_runner is not None
        self.decode_cuda_graph_capture_bs = list(
            getattr(self.decode_cuda_graph_runner, "capture_bs", []) or []
        )
        self.graph_memory_usage = capture.memory_usage
        self.graph_time_usage = capture.time_usage

        # Must match the joiner init's predicate exactly: a second post waits forever.
        if self._joiner_ready_is_deferred():
            if defer_decode_capture:
                self._recapture_elastic_cuda_graphs()
                finalize_cuda_graph_capture(self)
            self._finish_joiner_ready(
                get_parallel().ep_join_rank_offset + get_parallel().tp_size
            )

        prebuild_deepep_v2_buffer(model=self.model)

    @_in_model_scope
    def init_routed_experts_capturer(self):
        if self.is_draft_worker:
            # Capture is target-only. The draft worker runs in the same process
            # as its target and inits after it, so installing a capturer here
            # would overwrite the target's process-global one.
            return

        set_global_experts_capturer(
            RoutedExpertsCapturer.create(
                model_config=self.model_config,
                num_tokens=self.runner_ids.capture_token_capacity(
                    self.max_token_pool_size
                ),
                max_running_requests=self.max_running_requests,
                stage_start_layer=self.layer_info.start_layer,
                stage_end_layer=self.layer_info.end_layer,
                device=self.device,
                max_decode_tokens=self._max_decode_capture_tokens(),
            )
        )

    def init_indexer_capturer(self):
        set_global_indexer_capturer(
            create_indexer_capturer(
                model_config=self.model_config,
                num_tokens=self.runner_ids.capture_token_capacity(
                    self.max_token_pool_size
                ),
                max_running_requests=self.max_running_requests,
                device=self.device,
            )
        )

    def check_quantized_moe_compatibility(self):
        check_quantized_moe_compatibility(
            model_config=self.model_config,
            tp_size=get_parallel().tp_size,
            moe_ep_size=get_parallel().moe_ep_size,
            moe_dp_size=get_parallel().moe_dp_size,
        )

    def init_torch_distributed(self):
        self.pre_model_load_memory = bootstrap.measure_pre_model_load_memory(
            device=self.device, is_draft_worker=self.is_draft_worker
        )
        # Draft forwards run without the pipeline scope the draft is built in,
        # so keep the PP group it was built with; read every other placement
        # value from the context where it is used.
        self.pp_group = get_parallel().pp_group

    def maybe_warmup_bf16_gemms(self):
        """Load cuBLASLt's kernel libraries, which CUDA_MODULE_LOADING=EAGER does not
        cover; a first load during a PP prefill can hang in cuLibraryLoadData."""
        max_m = envs.SGLANG_WARMUP_BF16_GEMM_MAX_M.get()
        if max_m is None:
            # ROCm also spells its torch device "cuda", but has no cuBLASLt
            # libraries to preload. An explicit sweep remains available there.
            max_m = (
                16384
                if not current_platform.is_rocm()
                and is_kimi_k31(self.model_config.hf_config)
                else 0
            )
        if max_m <= 0 or self.device != "cuda":
            return
        from sglang.srt.layers.quantization.unquant import warmup_bf16_gemms

        warmup_bf16_gemms(self.model, max_m)

    def load_model(self):
        tic_total = time.perf_counter()
        before_avail_memory = get_available_gpu_memory(self.device, self.gpu_id)
        logger.info(
            f"Load weight begin. avail mem={get_available_gpu_memory(self.device, self.gpu_id):.2f} GB"
        )

        # This can reduce thread conflicts and speed up weight loading.
        if self.device != "cpu":
            torch.set_num_threads(1)
        if self.device == "cuda":
            maybe_downgrade_dtype_for_legacy_gpu(model_config=self.model_config)

        set_cuda_arch()
        # before the model looks up an aiter GEMM or fused-MoE config
        install_aiter_tuned_tables()

        draft_load_format = self.draft_load_format
        self.load_config = build_load_config(
            server_args=self.server_args,
            load_format=draft_load_format,
            tp_rank=get_parallel().tp_rank,
            remote_instance_weight_transporter_engine=self.remote_instance_weight_transporter.engine,
            remote_instance_weight_transporter_session_id=self.remote_instance_weight_transporter.session_id,
            draft_model_idx=self.draft_model_idx,
            weight_cache_mode=get_model().weight_cache_mode,
            weight_cache_socket=get_model().weight_cache_socket,
            weight_cache_transport=get_model().weight_cache_transport,
            load_group=self.load_group,
        )

        maybe_enable_ipc_weight_cache(
            load_config=self.load_config,
        )
        if self.device == "cpu":
            self.model_config = adjust_config_with_unaligned_cpu_tp(
                self.model_config, self.load_config, get_parallel().tp_size
            )

        sync_before_load(model_config=self.model_config, load_config=self.load_config)
        maybe_trigger_remote_instance_nccl_send_group(
            tp_rank=get_parallel().tp_rank,
            load_format=draft_load_format,
        )

        if model_execution_config(self.model_role) is None:
            from sglang.srt.model_loader.loader import resolve_model_shared_experts

            moe_backends = build_moe_backends(self.model_role)
            with get_model().override(moe_backends=moe_backends):
                shared_experts = resolve_model_shared_experts(
                    self.model_config, self.load_config
                )
            self._unresolved_role_config = ModelExecutionConfig(
                moe_backends=moe_backends,
                shared_experts=shared_experts,
                quantization=self.model_config.quantization,
            )
        try:
            with self._load_format_scope(draft_load_format), self.model_context():
                loaded = load_model_with_memory_saver(
                    model_config=self.model_config,
                    load_config=self.load_config,
                    device=self.device,
                    gpu_id=self.gpu_id,
                    memory_saver_adapter=self.memory_saver_adapter,
                    is_draft_worker=self.is_draft_worker,
                )
        finally:
            if get_exec().moe.enable_paged_experts:
                from sglang.srt.layers.moe.paged_experts import expert_cache

                expert_cache.loading_done()
        self.loader = loaded.loader
        self.model = loaded.model
        current_platform.post_load_model(self.model)
        self.startup_weight_load = loaded.startup_weight_load
        if loaded.remote_instance_weight_info is not None:
            self.remote_instance_weight_transporter.weight_info = (
                loaded.remote_instance_weight_info
            )
        # A placement provider may replace the model. Do not retain the old
        # model through the load result while measuring the final placement.
        del loaded

        if not self.is_draft_worker:
            self.model = finalize_weight_placement(
                offloader=self.offloader, model=self.model
            )

        self.moe_skips_dp_pad_rows = resolve_moe_skips_dp_pad_rows(self.model)
        self.maybe_precompile_model_kernels_after_loading()
        install_monokernel_forward(
            model=self.model,
            hf_config=self.model_config.hf_config,
            capture_tail_hooks=self.capture_tail_hooks,
        )

        # Register model for layerwise NVTX profiling if enabled
        if get_exec().comm.enable_layerwise_nvtx_marker:
            pyt_hooks = PytHooks()
            pyt_hooks.register_hooks(self.model, module_prefix="model")

        with sync_after_load(
            load_group=self.load_group, deferred=self.startup_weight_load is not None
        ):
            self._finish_model_load(
                tic_total=tic_total, before_avail_memory=before_avail_memory
            )

    def _finish_model_load(
        self, *, tic_total: float, before_avail_memory: float
    ) -> None:
        # Same leaf `configure_kv_cache_dtype` reads: the bag, not the startup
        # record, so the FP8 gate and the pool cannot disagree after an
        # override. (The runner's own stamp is not set yet -- load_model runs
        # before configure_kv_cache_dtype.)
        load_kv_cache_scales(
            model=self.model,
            kv_cache_dtype=get_model().kv_cache_dtype,
            device=self.device,
        )

        self.sliding_window_size = resolve_sliding_window_size(
            self.model, self.model_config
        )

        self.prefill_aware_swa = (
            hasattr(self.model, "is_prefill_aware_swa")
            and self.model.is_prefill_aware_swa()
        )

        self.dtype = self.model_config.dtype

        after_avail_memory = get_available_gpu_memory(self.device, self.gpu_id)
        self.weight_load_mem_usage = before_avail_memory - after_avail_memory
        self.weight_load_time = time.perf_counter() - tic_total
        # Get quantization config from ModelConfig
        # This handles both config.json (standard) and hf_quant_config.json (ModelOpt)
        quant_str = self.model_config.get_quantization_config_log_str()

        if self.startup_weight_load is None:
            logger.info(
                f"Load weight end. "
                f"elapsed={self.weight_load_time:.2f} s, "
                f"type={type(self.model).__name__}, "
                f"{quant_str + ', ' if quant_str else ''}"
                f"avail mem={after_avail_memory:.2f} GB, "
                f"mem usage={self.weight_load_mem_usage:.2f} GB."
            )

        report_online_quantization(
            model=self.model,
        )

        maybe_register_debug_tensor_dump_hook(
            model=self.model,
            spec_algorithm=self.spec_algorithm,
            is_draft_worker=self.is_draft_worker,
            tp_size=get_parallel().tp_size,
            tp_rank=get_parallel().tp_rank,
            pp_rank=get_parallel().pp_rank,
        )

        if dumper.may_enable:
            dumper.apply_source_patches()
            dumper.register_non_intrusive_dumper(self.model)

        # Pre-expand RoPE cache before CUDA Graph capture
        reserve_rope_cache_for_long_sequences(self.model, self.model_config)

    def start_startup_weight_load(self) -> None:
        assert self.startup_weight_load is not None
        self.startup_weight_load.start_prefetch()

    def finalize_startup_weight_load(self) -> None:
        """Report readiness only after replacing and validating the sentinels."""
        assert self.startup_weight_load is not None
        with sync_after_load(load_group=self.load_group):
            self.startup_weight_load.finalize()
        self.startup_weight_load = None

    def maybe_precompile_model_kernels_after_loading(self) -> None:
        maybe_precompile_model_kernels_after_loading(self.model, self.device)

    def _uses_cpu_graph_attention_backend(self) -> bool:
        return (
            self.device == "cpu"
            and self.prefill_attention_backend_str == "intel_amx"
            and self.decode_attention_backend_str == "intel_amx"
        )

    def maybe_init_dwdp(self):
        if self.is_draft_worker:
            return
        if get_parallel().dwdp_size <= 1:
            return
        from sglang.srt.layers.moe.dwdp import DwdpManager

        manager = DwdpManager(self.server_args)
        set_global_dwdp_manager(manager)
        manager.setup(self.model)

    def init_lora_manager(self):
        self.lora_manager = LoRAManager(
            base_model=self.model,
            base_hf_config=self.model_config.hf_config,
            max_device_loras=get_lora().max_device_loras,
            load_config=self.load_config,
            dtype=self.dtype,
            server_args=self.server_args,
            lora_backend=get_lora().lora_backend,
            max_lora_rank=get_lora().max_lora_rank,
            target_modules=get_lora().lora_target_modules,
            lora_paths=get_lora().lora_paths,
        )
        if not cuda_graph_fully_disabled():
            init_lora_cuda_graph_moe_buffers(
                model=self.model,
                lora_manager=self.lora_manager,
                dtype=self.dtype,
            )

    def load_lora_adapter(self, lora_ref: LoRARef):
        """Load a new lora adapter from disk or huggingface."""
        return self.lora_manager.load_lora_adapter(lora_ref)

    def load_lora_adapter_from_tensors(
        self, lora_ref: LoRARef, tensors, config_dict, added_tokens_config=None
    ):
        return self.lora_manager.load_lora_adapter_from_tensors(
            lora_ref, tensors, config_dict, added_tokens_config
        )

    def unload_lora_adapter(self, lora_ref: LoRARef):
        """Unload a lora adapter that was previously loaded during initialization or dynamic loading."""
        return self.lora_manager.unload_lora_adapter(lora_ref)

    @property
    def logical_max_total_num_tokens(self):
        """Request-token capacity in logical tokens, not per-rank DCP rows."""
        return self.req_to_token_pool.schedulable_token_capacity(
            self.kv_cache_configurator.logical_token_capacity(
                max_total_num_tokens=self.max_total_num_tokens
            )
        )

    @property
    def effective_logical_max_total_num_tokens(self):
        """Logical request limit, preserving hybrid SWA's separate pool bounds."""
        if self.is_hybrid_swa:
            return self.effective_max_total_num_tokens
        return self.logical_max_total_num_tokens

    @property
    def effective_max_total_num_tokens(self):
        """Return the max token pool size considering hybrid swa settings."""
        if self.is_hybrid_swa:
            capacity = self.kv_cache_configurator.hybrid_swa_token_capacity(
                allocator=self.token_to_kv_pool_allocator,
                full_capacity=self.full_max_total_num_tokens,
                swa_capacity=self.swa_max_total_num_tokens,
            )
        else:
            capacity = self.max_total_num_tokens
        if (req_to_token_pool := getattr(self, "req_to_token_pool", None)) is not None:
            return req_to_token_pool.schedulable_token_capacity(capacity)
        return capacity

    @property
    def max_token_pool_size(self):
        """Return the max token pool size considering hybrid swa and hisparse settings."""
        if self.enable_hisparse:
            # HiSparse uses the host-backed full pool capacity.
            size_full = getattr(self.token_to_kv_pool_allocator, "size_full", None)
            if size_full is not None:
                return size_full
        return self.effective_max_total_num_tokens

    @property
    def model_role(self) -> ModelRole:
        """Which of the process's models this runner builds and executes."""
        return ModelRole.DRAFT if self.is_draft_worker else ModelRole.TARGET

    def model_context(self):
        """Select this runner's resolved entry and restore prior values on exit, even on error."""
        return get_model().override(**entry_leaf_values(self._execution_config()))

    def weight_update_scope(self):
        """Select this runner's model values for weight restore, loading, and post-processing."""
        return self.model_context()

    # Resolved here, once, only for a runner whose process installed no table
    # (tools and tests that build a runner without a scheduler).
    _unresolved_role_config: Optional[ModelExecutionConfig] = None

    def _execution_config(self) -> Optional[ModelExecutionConfig]:
        entry = model_execution_config(self.model_role)
        return entry if entry is not None else self._unresolved_role_config

    def _load_format_scope(self, load_format: Optional[str]):
        """Make this runner's load format the published one while it loads.

        Model code reads it off the bag during construction (Inkling replaces
        per-element noise in its shared-expert scales under dummy loading), so a
        draft loading a different way than the target needs its own value live
        for the load, and the target's back afterwards.
        """
        if load_format is None:
            return contextlib.nullcontext()
        return get_model().override(load_format=load_format)

    def _resolve_draft_load_format(self) -> Optional[str]:
        """``--speculative-draft-load-format``, for a draft runner only.

        The draft loads its own checkpoint, so its load format is this runner's
        own resolved value; the target keeps ``--load-format``.
        """
        if not self.is_draft_worker:
            return None
        load_format = get_spec().speculative_draft_load_format
        if load_format is not None:
            logger.info(f"Using draft model load_format: '{load_format}'")
        return load_format

    def configure_kv_cache_dtype(self):
        spec_algorithm = getattr(self, "spec_algorithm", None)
        # Backends read this runner's own label, not get_model().kv_cache_dtype:
        # a draft runner does not publish its args, so that would be the target's.
        self.kv_cache_dtype_str, self.kv_cache_dtype = (
            kv_cache_dtype.configure_kv_cache_dtype(
                server_args_kv_cache_dtype=get_model().kv_cache_dtype,
                quant_config=getattr(
                    getattr(self, "model", None), "quant_config", None
                ),
                model_dtype=getattr(self, "dtype", torch.bfloat16),
                is_draft_worker=getattr(self, "is_draft_worker", False),
                is_dflash=(
                    spec_algorithm.is_dflash_family()
                    if spec_algorithm is not None
                    else False
                ),
                speculative_draft_attention_backend=self.draft_attention_backend,
                speculative_draft_kv_cache_dtype=get_spec().speculative_draft_kv_cache_dtype,
                model_config=getattr(self, "model_config", None),
            )
        )

    @_in_model_scope
    def _get_attention_backend(self, init_new_workspace: bool = False):
        return get_attention_backend(
            model_runner=self, init_new_workspace=init_new_workspace
        )

    def _decode_cuda_graph_runner_cls(self):
        """Decode CUDA-graph runner class to construct.

        Subclasses can override this to install specialized decode graph runners.
        """
        if self.decode_graph_runner_cls is not None:
            return self.decode_graph_runner_cls

        if self.spec_algorithm.is_uno():
            from sglang.srt.speculative.uno_cuda_graph_runner import (
                UnoDecodeCudaGraphRunner,
            )

            return UnoDecodeCudaGraphRunner

        from sglang.srt.beam_search.beam_decode_cuda_graph_runner import (
            BeamDecodeCudaGraphRunner,
        )

        if BeamDecodeCudaGraphRunner.enabled(self.spec_algorithm):
            return BeamDecodeCudaGraphRunner

        from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
            DecodeCudaGraphRunner,
        )

        return DecodeCudaGraphRunner

    def get_cuda_graph_layers(self, layer_model) -> AttentionAndMoeLayers:
        """Return the model layers used by prefill CUDA graph execution."""
        return compute_attention_and_moe_layers(layer_model)

    def maybe_init_uocr_greedy_graph(self) -> None:
        """Record greedy argmax inside Unlimited-OCR v2 decode graph capture."""
        # A recapture keeps the recorder and its one registered hook.
        if self.uocr_greedy_graph is not None:
            return
        self.uocr_greedy_graph = UocrGreedyGraph.maybe_create(
            model_config=self.model_config,
            max_running_requests=get_schedule().max_running_requests,
            device=self.device,
        )
        if self.uocr_greedy_graph is not None:
            self.capture_tail_hooks.append(self.uocr_greedy_graph.capture_tail_hook)

    @_in_model_scope
    def init_decode_cuda_graph(self):
        release_decode_cuda_graph(
            decode_runner=self.decode_cuda_graph_runner, eager_runner=self.eager_runner
        )
        self.decode_cuda_graph_runner = None
        capture = capture_decode_graph(model_runner=self)
        self.decode_cuda_graph_runner = capture.runner
        self.graph_memory_usage = replace_graph_memory_usage(
            self.graph_memory_usage,
            capture.memory_usage,
            phases=("decode", "target_verify", "draft_decode"),
        )
        self.graph_time_usage = replace_graph_time_usage(
            self.graph_time_usage,
            capture.time_usage,
            phases=("decode", "target_verify", "draft_decode"),
        )
        # Bookkeeping for the PD role switch: mark the graphs as captured (makes
        # the on-flip capture idempotent) and record the captured bs so it can be
        # queried via /get_server_info.
        self.decode_cuda_graph_captured = self.decode_cuda_graph_runner is not None
        self.decode_cuda_graph_capture_bs = list(
            getattr(self.decode_cuda_graph_runner, "capture_bs", []) or []
        )

    def recapture_decode_cuda_graph(self):
        # A spec worker that captures its draft's graphs inside the draft
        # placement scopes leaves the draft runner holding its eager runner in
        # place of a decode graph. Recapturing here runs outside those scopes,
        # and for a draft the capture raises after clearing the eager runner.
        owns_no_decode_graph = (
            self.decode_cuda_graph_runner is None
            or self.decode_cuda_graph_runner is self.eager_runner
        )
        if self.is_draft_worker and owns_no_decode_graph:
            return
        self.init_decode_cuda_graph()

    def reload_monokernel(
        self,
        buckets: Optional[list[int]] = None,
        recapture_graphs: bool = True,
        workers: Optional[int] = None,
    ) -> dict:
        """Hot-reload AMD monokernel Python modules, recompile updated kernels,
        and cleanly tear down + recapture decode/target-verify CUDA graphs
        without reloading model weights."""
        if getattr(self, "device", "cpu") != "cpu":
            current_platform.synchronize()

        try:
            from sgl_amd_mono.kimi_k31.wide import hot_reload_monokernel

            res = hot_reload_monokernel(self, buckets=buckets, workers=workers)
        except Exception as exc:
            logger.exception("Monokernel hot-reload failed")
            res = {
                "success": False,
                "message": f"{type(exc).__name__}: {exc}",
                "compile_s": 0.0,
                "reloaded_modules": [],
            }

        # Synchronize reload status across TP ranks before graph recapture so
        # no rank enters a collective capture after a peer failed.
        try:
            tp_group = get_parallel().tp_group
            if (
                torch.distributed.is_initialized()
                and tp_group is not None
                and tp_group.world_size > 1
            ):
                statuses = [None] * tp_group.world_size
                torch.distributed.all_gather_object(
                    statuses,
                    (bool(res.get("success", False)), str(res.get("message", ""))),
                    group=tp_group.cpu_group,
                )
                failed = [
                    f"rank {r}: {msg}"
                    for r, (ok, msg) in enumerate(statuses)
                    if not ok
                ]
                if failed:
                    res["success"] = False
                    res["message"] = " | ".join(failed)
        except Exception:
            # Single-process / unit-test contexts without published runtime parallel config.
            pass

        recapture_s = 0.0
        if recapture_graphs and res.get("success", False):
            owns_decode_graph = (
                getattr(self, "decode_cuda_graph_runner", None) is not None
                and self.decode_cuda_graph_runner
                is not getattr(self, "eager_runner", None)
            )
            if owns_decode_graph:
                t_cap = time.perf_counter()
                try:
                    release_decode_cuda_graph(
                        decode_runner=self.decode_cuda_graph_runner,
                        eager_runner=self.eager_runner,
                    )
                    self.decode_cuda_graph_runner = None
                    gc.collect()
                    if getattr(self, "device", "cpu") != "cpu":
                        current_platform.empty_cache()
                    self.init_decode_cuda_graph()
                    recapture_s = time.perf_counter() - t_cap
                except Exception as exc:
                    logger.exception("CUDA graph recapture after monokernel reload failed")
                    recapture_s = time.perf_counter() - t_cap
                    res["success"] = False
                    res["message"] = (
                        f"Monokernel reloaded, but CUDA graph recapture failed: "
                        f"{type(exc).__name__}: {exc}"
                    )

        return {
            "success": bool(res.get("success", False)),
            "message": str(res.get("message", "")),
            "compile_s": float(res.get("compile_s", 0.0)),
            "recapture_s": float(recapture_s),
            "reloaded_modules": list(res.get("reloaded_modules", ())),
        }

    def ensure_decode_cuda_graphs(self, capture_bs: Optional[list[int]] = None):
        """Idempotently capture decode CUDA graphs after startup.

        Used by the PD role switch: an instance launched as prefill runs fully
        eager (decode CUDA graph disabled). On the first flip to decode we
        enable the decode CUDA graph and capture it here, so the flipped
        instance replays decode graphs instead of running eager.
        """
        if self.decode_cuda_graph_captured:
            logger.info("Decode CUDA graphs already captured; skipping re-capture.")
            return

        cfg = get_exec().graph.cuda_graph_config
        was_disabled = cfg is not None and cfg.decode.backend == Backend.DISABLED
        if was_disabled:
            # Prefill was launched with the decode CUDA graph disabled; enable it
            # for the decode role.
            logger.info(
                "Enabling decode CUDA graph on role switch (was disabled at startup)."
            )
            cfg.decode.backend = Backend.FULL
            get_context().override(
                "model_runner.ensure_decode_cuda_graphs", disable_cuda_graph=False
            )

        if capture_bs:
            # Capture-to-fit: only the requested (router-sized) batch sizes.
            filtered_bs = sorted({int(b) for b in capture_bs if int(b) > 0})
            if filtered_bs:
                cfg.decode.bs = filtered_bs

        if was_disabled:
            # graph_shared_output is skipped at startup when decode is disabled,
            # so build it now (before the decode runner reads its logits buffer).
            self.graph_shared_output = GraphSharedOutput.create_for_model_runner(self)

        self.init_decode_cuda_graph()

    @_in_model_scope
    def init_prefill_cuda_graph(self, force_for_draft_worker: bool = False):
        self.prefill_cuda_graph_runner = None
        capture = capture_prefill_graph(
            model_runner=self,
            eager_runner=self.eager_runner,
            force_for_draft_worker=force_for_draft_worker,
        )
        self.prefill_cuda_graph_runner = capture.runner
        self.graph_memory_usage = replace_graph_memory_usage(
            self.graph_memory_usage,
            capture.memory_usage,
            phases=("prefill", "draft_prefill"),
        )
        self.graph_time_usage = replace_graph_time_usage(
            self.graph_time_usage,
            capture.time_usage,
            phases=("prefill", "draft_prefill"),
        )

    def apply_torch_tp(self):
        model_parallel.apply_torch_tp(
            model=self.model, device=self.device, tp_size=get_parallel().tp_size
        )

    def prepare_dummy_forward_batch(self, forward_batch: ForwardBatch) -> ForwardBatch:
        """Customize a runner-created dummy batch before attention metadata initialization."""
        # Dummy runs bypass the MLP-sync/scatter passes that stamp real batches.
        forward_batch.attn_tp_sequence_sharded = self.attn_tp_sequence_sharded(
            forward_batch._forward_num_tokens()
        )
        return forward_batch

    def attn_tp_sequence_sharded(self, num_tokens: int) -> bool:
        """Whether this forward (``num_tokens`` tokens) is attn-TP sharded (SP).
        Extension point for per-forward SP gating; the default behavior shards iff
        it holds a gathered buffer.
        """
        return require_gathered_buffer()

    def _prepare_eager_forward_batch(self, forward_batch: ForwardBatch) -> None:
        """Pad / normalize a batch for the eager (non-cuda-graph) forward.

        Runs the DP/MLP-sync padding, the attn-tp num_token_non_padded
        normalization, and the hisparse-coordinator refresh that the eager
        forward path needs — the cuda-graph path does the equivalent inside the
        runner's capture/replay, so this is skipped there.
        """
        # For MLP sync
        if forward_batch.global_num_tokens_cpu is not None:
            forward_batch.prepare_mlp_sync_batch(self)
        else:
            forward_batch.prepare_attn_tp_scatter_input(self)
        if self.lora_manager is not None and self.lora_manager.attn_dp_enabled:
            self.lora_manager.prepare_lora_batch(forward_batch)

        # Derive the LOCAL num_token_non_padded from the GLOBAL scalar. sharded is
        # cleared for DSA and MLA prefill CP: those flavors
        # already feed a zigzag-split rank-local layout whose token count should
        # not be further divided by attn_tp_size, so they keep the full count.
        # MHA-arch prefill CP (Qwen3/Qwen2 MoE) keeps the attn_tp-replicated
        # layout and wants sharding to apply — see docs/design/prefill-cp-mla.md
        # §Phase 5.
        if forward_batch.global_num_token_non_padded is not None:
            forward_batch.set_local_num_token_non_padded(
                sharded=(
                    forward_batch.attn_tp_sequence_sharded
                    and not is_dsa_enable_prefill_cp()
                    and not is_mla_cp_enabled()
                ),
            )

        # Hisparse coordinator — backends now read it from self.model_runner.
        if self.hisparse_coordinator is not None:
            self.hisparse_coordinator.num_real_reqs.fill_(forward_batch.batch_size)

    def _pp_kwargs(self, pp_proxy_tensors) -> dict:
        """Build the pp_proxy_tensors forward kwarg, in one place.

        Pipeline-parallel proxy tensors are threaded into model.forward only
        when the model accepts them (``support_pp``).
        """
        return {"pp_proxy_tensors": pp_proxy_tensors} if self.support_pp else {}

    def _extend_forward_kwargs(
        self, forward_batch: ForwardBatch, pp_proxy_tensors
    ) -> dict:
        """Build the extend/prefill model.forward kwargs (pp_proxy_tensors +
        input_embeds / replace_embeds overrides + get_embedding), shared by the
        prefill cuda-graph path and the EagerRunner's eager extend path."""
        kwargs = self._pp_kwargs(pp_proxy_tensors)
        if forward_batch.input_embeds is not None:
            kwargs["input_embeds"] = forward_batch.input_embeds.to(self.dtype)
        if (
            forward_batch.replace_embeds is not None
            and forward_batch.replace_positions is not None
        ):
            # Token embedding overrides: get base embeddings, scatter replacements
            if "input_embeds" not in kwargs:
                embed_layer = self.model.get_input_embeddings()
                kwargs["input_embeds"] = embed_layer(forward_batch.input_ids)
            kwargs["input_embeds"][forward_batch.replace_positions] = (
                forward_batch.replace_embeds.to(kwargs["input_embeds"].dtype)
            )
        if not self.is_generation:
            kwargs["get_embedding"] = True
        return kwargs

    def forward(
        self,
        forward_batch: ForwardBatch,
        skip_attn_backend_init: Optional[bool] = None,  # deprecated
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> ModelRunnerOutput:
        err = getattr(getattr(self, "model", None), "_weights_invalid_error", None)
        if isinstance(err, str):
            raise RuntimeError(err)
        # Deprecated kwarg: pre-planners mark the batch themselves now.
        forward_batch.apply_deprecated_skip_attn_backend_init(skip_attn_backend_init)

        self.forward_pass_id += 1

        # On the forward stream, outside every CUDA graph: orders a reused row's
        # reset after its previous request's last forward.
        self._reset_new_request_rows()

        # Try msprob debugger
        if self.msprobe_debugger is not None:
            rank_id = self.gpu_id if get_parallel().dp_size > 1 else None
            self.msprobe_debugger.start(model=self.model, rank_id=rank_id)

        # Step span
        step_span_ctx = forward_nvtx_range(
            build_step_span_name(
                forward_batch,
                is_draft_worker=self.is_draft_worker,
                forward_id=self.forward_pass_id,
            )
        )

        canary_ctx = (
            context_tuple(
                c.with_ops_outside_graph(
                    single_forward_indices=[0],
                    maybe_inaccurate_forward_batch=forward_batch,
                ),
                c.with_active_single_forward_manager(0),
            )
            if not self.is_draft_worker and ((c := self.canary_manager) is not None)
            else contextlib.nullcontext()
        )

        recorder = get_global_expert_distribution_recorder()
        # Draft batches can also use TARGET_VERIFY; ownership comes from the runner.
        record_ctx = (
            recorder.disable_this_region()
            if self.is_draft_worker
            else contextlib.nullcontext()
        )

        with (
            canary_ctx,
            step_span_ctx,
            record_ctx,
            recorder.with_forward_pass(
                self.forward_pass_id,
                forward_batch,
            ) as recorder_outputs,
            get_forward().scoped(forward_batch=forward_batch),
        ):
            output = self._forward_raw(forward_batch, pp_proxy_tensors)
            if self.enable_elastic_ep:
                output = self._maybe_rebalance_after_rank_fault(
                    output, forward_batch, pp_proxy_tensors
                )
        output.expert_distribution_metrics = recorder_outputs.get("metrics")
        if isinstance(output.logits_output, LogitsProcessorOutput):
            output.logits_output.own_customized_info()
        if (
            not self.is_draft_worker
            and (placement := getattr(self.model, "expert_placement", None)) is not None
        ):
            placement.on_forward_end(forward_batch)

        if (
            not self.is_draft_worker
            and (experts_capturer := get_global_experts_capturer()) is not None
        ):
            output.routed_experts_output = experts_capturer.on_forward_end(
                forward_batch=forward_batch,
                can_run_graph=output.can_run_graph,
                cuda_graph_batch=getattr(self.decode_cuda_graph_runner, "bs", None),
            )

        if (indexer_capturer := get_global_indexer_capturer()) is not None:
            output.indexer_topk_output = indexer_capturer.on_forward_end(
                forward_batch=forward_batch,
                can_run_graph=output.can_run_graph,
                cuda_graph_batch=getattr(self.decode_cuda_graph_runner, "bs", None),
            )

        output.kv_weight_version_record = KvWeightVersionRecord.maybe_capture(
            model_runner=self, forward_batch=forward_batch
        )

        # should_advance_eplb_counter is always True on non-hip platform
        if self.eplb_manager is not None and should_advance_eplb_counter(forward_batch):
            self.eplb_manager.on_forward_pass_end()

        if dumper.may_enable:
            dumper.step()

        if self.msprobe_debugger is not None:
            self.msprobe_debugger.stop()
            self.msprobe_debugger.step()

        if (
            get_exec().moe.elastic_ep_backend is not None
            and not self._elastic_cuda_graph_enabled()
        ):
            self.maybe_join_ep_ranks()

        return output

    def _reset_new_request_rows(self) -> None:
        if self.req_to_token_pool is None or self.token_to_kv_pool_allocator is None:
            return
        kv_storage_of(
            self.req_to_token_pool, self.token_to_kv_pool_allocator
        ).reset_new_rows()

    def _maybe_execute_deferred_mamba_cow_and_clear(
        self, forward_batch: ForwardBatch
    ) -> None:
        """Run deferred clear/COW on the forward stream, before the mamba layers
        read the pool, so the copies don't race the scheduler copy stream.

        No-op unless this is an extend forward on a mamba model's target worker;
        COW/clear only happen at prefix match on extend.
        """
        pool = self.req_to_token_pool
        if (
            not pool.holds_state_slots
            or self.is_draft_worker
            or not forward_batch.forward_mode.is_extend()
            or forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        ):
            return
        if (
            forward_batch.mamba_clear_indices is not None
            and len(forward_batch.mamba_clear_indices) > 0
        ):
            # mamba_pool is a pure PHYSICAL store; translate before zeroing or
            # clear_slots zeroes the wrong physical slots.
            self.token_to_kv_pool_allocator.state.pool.clear_slots(
                self.runner_ids.state_ids(pool.state_sub_pool).ids(
                    forward_batch.mamba_clear_indices
                )
            )
        if (
            forward_batch.mamba_cow_src_indices is not None
            and len(forward_batch.mamba_cow_src_indices) > 0
        ):
            state = self.token_to_kv_pool_allocator.state
            if state.ckpt_pool is not None:
                # int8 checkpoints: dequantize src int8 ckpt slot into the active bf16 dst.
                state.ckpt_pool.load_to_active(
                    state.pool,
                    forward_batch.mamba_cow_src_indices,
                    forward_batch.mamba_cow_dst_indices,
                )
            else:
                # mamba_pool is a pure PHYSICAL store; translate both COW slot ids.
                state_ids = self.runner_ids.state_ids(pool.state_sub_pool)
                # The copy reads every state layer of the source slot.
                self.token_to_kv_pool.layer_router.wait_for_part(STATE_PART)
                state.copy(
                    state_ids.ids(forward_batch.mamba_cow_src_indices),
                    state_ids.ids(forward_batch.mamba_cow_dst_indices),
                )
        own_state = self.token_to_kv_pool_allocator.state.own_state
        if own_state is not None:
            # On the forward stream, graphed extend or not.
            own_state.reset_state_slots(
                self.runner_ids.state_ids(pool.state_sub_pool).ids(
                    pool.get_mamba_indices(forward_batch.req_pool_indices)
                ),
                forward_batch.req_pool_indices,
            )
        forward_batch.mamba_clear_indices = None
        forward_batch.mamba_cow_src_indices = None
        forward_batch.mamba_cow_dst_indices = None

    @_in_model_scope
    def _forward_raw(
        self,
        forward_batch: ForwardBatch,
        pp_proxy_tensors: Optional[PPProxyTensors],
    ) -> ModelRunnerOutput:
        err = getattr(getattr(self, "model", None), "_weights_invalid_error", None)
        if isinstance(err, str):
            raise RuntimeError(err)
        # The model's hooks must see this model's values.
        prepare = getattr(self.model, "prepare_for_forward", None)
        if prepare is not None:
            prepare(forward_batch)
        if has_forward_context():
            ctx_mgr = forward_context(
                get_forward_context(), forward_batch=forward_batch
            )
        else:
            ctx_mgr = forward_context(
                ForwardContext(attn_backend=self.attn_backend),
                forward_batch=forward_batch,
            )
        with ctx_mgr:
            mode_check = (
                forward_batch.forward_mode.is_cpu_graph
                if self.device == "cpu"
                else forward_batch.forward_mode.is_cuda_graph
            )
            can_run_graph = bool(
                mode_check()
                and self.decode_cuda_graph_runner
                and self.decode_cuda_graph_runner.can_run_graph(forward_batch)
            )

            if (
                forward_batch.forward_mode.is_decode()
                and self.hisparse_coordinator is not None
            ):
                forward_batch.hisparse_coordinator = self.hisparse_coordinator
                self.hisparse_coordinator.wait_for_pending_backup()
                self.hisparse_coordinator.num_real_reqs.fill_(forward_batch.batch_size)

            if self.uocr_greedy_graph is not None:
                self.uocr_greedy_graph.before_forward(
                    forward_batch,
                    replays_graph=can_run_graph,
                    decode_graph_runner=self.decode_cuda_graph_runner,
                )

            # Replay cuda graph if applicable
            if can_run_graph:
                ret = self.decode_cuda_graph_runner.execute(
                    forward_batch,
                    pp_proxy_tensors=pp_proxy_tensors,
                )
                return ModelRunnerOutput(logits_output=ret, can_run_graph=can_run_graph)

            # DP / MLP-sync padding + attn-tp normalization. Only the decode
            # cuda-graph path above pre-pads its static buffers and returns
            # early; the prefill cuda graph and the eager forward both run the
            # live batch and need this first -- it sets global_dp_buffer_len /
            # padded token counts that graph eligibility and the collectives
            # depend on.
            self._prepare_eager_forward_batch(forward_batch)

            # Deferred mamba COW/clear on the forward stream, before the extend
            # dispatch below reads the pool.
            self._maybe_execute_deferred_mamba_cow_and_clear(forward_batch)

            dwdp_mgr = get_global_dwdp_manager()
            if dwdp_mgr is not None:
                dwdp_mgr.prefetch_first_layers()

            if (
                forward_batch.forward_mode.is_extend(include_draft_extend_v2=True)
                and not isinstance(self.prefill_cuda_graph_runner, EagerRunner)
                and self.prefill_cuda_graph_runner is not None
                and self.prefill_cuda_graph_runner.can_run_graph(forward_batch)
                and _prefill_cuda_graph_allows_pooled_positions(
                    self.prefill_cuda_graph_runner, forward_batch
                )
                and _prefill_cuda_graph_allows_context_parallel(
                    self.prefill_cuda_graph_runner, forward_batch
                )
            ):
                # Prefill cuda graph (piecewise).
                kwargs = self._extend_forward_kwargs(forward_batch, pp_proxy_tensors)
                category = (
                    "target_verify"
                    if forward_batch.forward_mode.is_target_verify()
                    else "extend"
                )
                # TODO: the timing here is too broad -- it also includes
                # load_batch time. Move it into the prefill cuda graph runner
                # to capture only the model.forward part.
                with device_timer_ctx(self.device_timer, category):
                    ret = self.prefill_cuda_graph_runner.execute(
                        forward_batch, **kwargs
                    )
                can_run_graph = True
            else:
                # Eager: decode / extend / idle dispatched inside the runner.
                ret = self.eager_runner.execute(
                    forward_batch, pp_proxy_tensors=pp_proxy_tensors
                )
                if (
                    current_platform.is_rocm()
                    and self.device == "cuda"
                    and forward_batch.forward_mode.is_extend()
                    and forward_batch.seq_lens_cpu is not None
                    and not torch.cuda.is_current_stream_capturing()
                    and (
                        (
                            forward_batch.input_ids is not None
                            and forward_batch.input_ids.shape[0] >= 4096
                        )
                        or int(forward_batch.seq_lens_cpu.sum().item()) >= 500_000
                    )
                ):
                    self._maybe_release_rocm_fragmented_cache()

            if (
                forward_batch.global_num_tokens_cpu is not None
                and self.pp_group.is_last_rank
            ):
                forward_batch.post_forward_mlp_sync_batch(ret)

            return ModelRunnerOutput(logits_output=ret, can_run_graph=can_run_graph)

    def _maybe_release_rocm_fragmented_cache(self) -> None:
        """Coordinate HIP caching-allocator cleanup across all TP ranks when
        VRAM headroom is low or cached-free fragmentation exceeds the high
        watermark.

        Gating avoids draining the GPU (`torch.cuda.synchronize`) and churning
        `hipFree`/`hipMalloc` + reusable prefill slabs on every steady-state
        prefill chunk when driver-level free VRAM is already healthy.

        Env knobs (in GiB):
          - ``SGLANG_ROCM_EMPTY_CACHE_FREE_VRAM_GB`` (default ``6.0``):
            trigger cleanup when any TP rank's free VRAM drops below this and
            any rank holds ``>= SGLANG_ROCM_EMPTY_CACHE_MIN_CACHED_GB`` cached
            free segments (or unconditionally at emergency ``< 0.5x`` free VRAM).
          - ``SGLANG_ROCM_EMPTY_CACHE_MIN_CACHED_GB`` (default ``5.0``):
            minimum cross-rank max cached-free segments under low-VRAM trigger.
          - ``SGLANG_ROCM_EMPTY_CACHE_HIGH_WATERMARK_GB`` (default ``12.0``):
            unconditionally reclaim cached-free fragmentation above this even
            when free VRAM is healthy, preventing unbounded fragmentation.

        Unsynchronized empty_cache() triggers hipFree() while peers still run
        in-flight collectives or launch the next step's collectives (e.g.,
        DFlash project_target_hidden), deadlocking ROCm event waits. All TP
        ranks reduce `[cached_free, -free_vram]` via one CPU Gloo all-reduce so
        every rank makes the exact same release decision, and fence both sides
        of `empty_cache()` with `torch.cuda.synchronize()` + CPU Gloo barriers.
        """
        device = torch.cuda.current_device()
        free_vram, _ = torch.cuda.mem_get_info(device)
        free_vram = int(free_vram)
        cached_free = int(
            torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        )
        parallel = get_parallel()
        cpu_group = (
            parallel.tp_group.cpu_group
            if parallel.tp_size > 1 and parallel.tp_group is not None
            else None
        )
        max_cached_free = cached_free
        min_free_vram = free_vram
        if cpu_group is not None:
            t = torch.tensor([cached_free, -free_vram], dtype=torch.int64)
            dist.all_reduce(t, op=dist.ReduceOp.MAX, group=cpu_group)
            max_cached_free = int(t[0].item())
            min_free_vram = int(-t[1].item())

        gib = 1024**3
        low_vram_bytes = int(
            float(os.environ.get("SGLANG_ROCM_EMPTY_CACHE_FREE_VRAM_GB", "6.0")) * gib
        )
        min_cached_bytes = int(
            float(os.environ.get("SGLANG_ROCM_EMPTY_CACHE_MIN_CACHED_GB", "5.0")) * gib
        )
        high_watermark_bytes = int(
            float(
                os.environ.get("SGLANG_ROCM_EMPTY_CACHE_HIGH_WATERMARK_GB", "12.0")
            )
            * gib
        )
        emergency_vram_bytes = low_vram_bytes // 2

        need_release = (
            (high_watermark_bytes > 0 and max_cached_free >= high_watermark_bytes)
            or (
                low_vram_bytes > 0
                and min_free_vram < low_vram_bytes
                and (
                    max_cached_free >= min_cached_bytes
                    or min_free_vram < emergency_vram_bytes
                )
            )
        )
        if not need_release:
            return
        torch.cuda.synchronize(device)
        if cpu_group is not None:
            dist.barrier(group=cpu_group)
        if torch.version.hip is not None:
            from sglang.kernels.ops.attention.dsa.dcp_prefill_gather_hip import (
                release_dcp_kv_send_slab,
            )
            from sglang.kernels.ops.attention.dsa.prefill_filter_topk_fp4_hip import (
                release_prefill_filter_fp4_workspace,
            )

            dev = torch.device("cuda", device)
            release_dcp_kv_send_slab(dev)
            release_prefill_filter_fp4_workspace(dev)
        torch.cuda.empty_cache()
        if cpu_group is not None:
            dist.barrier(group=cpu_group)

    def sample(
        self,
        logits_output: LogitsProcessorOutput,
        forward_batch: ForwardBatch,
        *,
        uncommitted_output_ids: Optional[List[List[int]]] = None,
    ) -> torch.Tensor:
        """Sample and compute logprobs and update logits_output.

        Args:
            logits_output: The logits output from the model forward
            forward_batch: The forward batch that generates logits_output
            uncommitted_output_ids: Per row, the output ids not yet in req.output_ids

        Returns:
            A list of next_token_ids
        """
        # LogitsProcessorOutput is normally invocation-scoped, but CUDA graph
        # runners may reuse backing objects. Never leak an auxiliary result from
        # a previous replay into a request with no observer state.
        logits_output.auxiliary_device_output = None
        next_token_ids = self.sampling_pipeline.sample(
            logits_output,
            forward_batch,
            uncommitted_output_ids=uncommitted_output_ids,
            observer=self.sampling_observer,
            graph_token_ids=(
                self.uocr_greedy_graph.recorded_ids(logits_output, forward_batch)
                if self.uocr_greedy_graph is not None
                else None
            ),
        )
        if (c := self.canary_manager) is not None:
            c.on_sampled(
                logits_output=logits_output,
                forward_batch=forward_batch,
                next_token_ids=next_token_ids,
            )
        self.ngram_embedding_manager.update_after_decode(
            next_token_ids=next_token_ids,
            forward_batch=forward_batch,
        )
        return next_token_ids

    def compute_logprobs_only(
        self,
        logits_output: LogitsProcessorOutput,
        forward_batch: ForwardBatch,
    ) -> None:
        """
        Compute token_ids_logprobs without performing sampling.

        Optimized path for prefill-only requests that need token_ids_logprobs but don't
        require next token generation. Skips expensive sampling operations
        while still providing requested probability information.

        Args:
            logits_output: The logits output from the model forward
            forward_batch: The forward batch that generates logits_output
        """
        logits_output.auxiliary_device_output = None
        self.sampling_pipeline.compute_logprobs_only(logits_output, forward_batch)

    def check_weights(
        self,
        action: str,
        allow_quant_error: bool = False,
        skip_tensor_list: Optional[List[str]] = None,
        names: Optional[List[str]] = None,
        *,
        role: str,
    ):
        return self._weight_checker.handle(
            action=action,
            allow_quant_error=allow_quant_error,
            skip_tensor_list=skip_tensor_list,
            role=role,
            names=names,
        )

    def _expand_eplb_metadata_for_scale(
        self,
        from_ep_size: int,
        effective_size: int,
    ) -> None:
        metadata = get_global_expert_location_metadata()
        if metadata is None:
            return
        old_num_physical = metadata.num_physical_experts
        num_local = old_num_physical // from_ep_size
        added = num_local * effective_size - old_num_physical
        if added <= 0:
            return

        initial_ep_size = get_parallel().elastic_ep_initial_size
        assert initial_ep_size is not None
        get_context().override("elastic_ep.scale", ep_size=effective_size)

        expanded_p2l = append_trivial_expert_slots(
            metadata.physical_to_logical_map,
            added,
            metadata.num_logical_experts,
            start=old_num_physical - num_local * initial_ep_size,
        )
        new_metadata = ExpertLocationMetadata.init_by_mapping(
            self.model_config,
            physical_to_logical_map=expanded_p2l,
            moe_ep_rank=self._elastic_global_rank(),
        )
        metadata.adopt_scaled_in_place(new_metadata)

    def _elastic_global_rank(self) -> int:
        return get_parallel().tp_rank + get_parallel().ep_join_rank_offset

    def _rearm_eplb_after_elastic_scale(self) -> None:
        if self.eplb_manager is None:
            return
        recorder = get_global_expert_distribution_recorder()
        if not recorder.recording:
            recorder.start_record()
        self.eplb_manager.enable_rebalance()

    def _reset_eplb_after_elastic_scale_failure(self) -> None:
        if self.eplb_manager is None:
            return
        set_global_expert_distribution_recorder(
            ExpertDistributionRecorder.init_new(
                get_global_expert_location_metadata(),
                rank=self._elastic_global_rank(),
            )
        )
        self._rearm_eplb_after_elastic_scale()

    def _reinit_expert_distribution_recorder(self, keep_gatherers=False) -> None:
        previous = get_global_expert_distribution_recorder()
        recorder = ExpertDistributionRecorder.init_new(
            get_global_expert_location_metadata(), rank=self._elastic_global_rank()
        )
        if keep_gatherers:
            recorder.adopt_single_pass_gatherers(previous)
        set_global_expert_distribution_recorder(recorder)

    def _broadcast_expert_location(self, src_rank: int) -> None:
        broadcast_global_expert_location_metadata(
            model_config=self.model_config,
            moe_ep_rank=self._elastic_global_rank(),
            src_rank=src_rank,
        )

    def _apply_dp_size(self, physical_ep_size: int, physical_ep_rank: int) -> int:
        return update_dp_attention_for_elastic_ep(
            physical_ep_size=physical_ep_size, physical_ep_rank=physical_ep_rank
        )

    def _report_elastic_scale_failure(self, error: str, effective_size: int) -> None:
        # Global rank 0 only (ex-joiners also have tp_rank==0).
        if self._elastic_global_rank() != 0:
            return
        from sglang.srt.managers.io_struct import ElasticScaleUpdateReq

        self._pending_elastic_scale_update = ElasticScaleUpdateReq(
            success=False,
            effective_ep_size=effective_size,
            error=error,
        )

    def _elastic_scale_ready_barrier(self, target_size: int, log_tag: str) -> None:
        if get_parallel().tp_rank == 0:
            logger.debug(
                "[Elastic EP][scale] %s entering post-scale WORLD barrier "
                "(target_ep_size=%d)",
                log_tag,
                target_size,
            )
        # Store, not dist.barrier(WORLD): that races Mooncake digesting retirees' links.
        scale_ready_barrier_via_store(target_size=target_size)
        # Converge the bitmap here, or Mooncake refuses the next dp_attn collective.
        mooncake_world_settle_probe(cohort_size=target_size)
        if get_parallel().tp_rank == 0:
            logger.debug(
                "[Elastic EP][scale] %s passed post-scale WORLD barrier "
                "(target_ep_size=%d)",
                log_tag,
                target_size,
            )

    def _finalize_scale_up(
        self,
        ranks_to_join: list[int],
        target_size: int,
        effective_size: int,
        is_recover: bool = False,
    ) -> None:
        self.forward_pass_id = 0
        ElasticEPStateManager.mark_configuring_data_plane()

        state = ElasticEPStateManager.instance()
        state.activate_ranks(ranks_to_join)
        if self.eplb_manager is not None:
            self.eplb_manager.reset_generator()

        self._expand_eplb_metadata_for_scale(
            from_ep_size=effective_size,
            effective_size=target_size,
        )
        # Recover grows into a retired slot, where rank 0 may have exited WORLD.
        self._broadcast_expert_location(
            _lowest_survivor(set(ranks_to_join)) if is_recover else 0
        )

        ElasticEPStateManager.on_scale(effective_size, target_size)
        self._reinit_expert_distribution_recorder()

        if self.eplb_manager is not None:
            self.eplb_manager.disable_rebalance(
                "EPLB rebalance is disabled while elastic EP scale-up "
                "is being finalized"
            )

        replica_size = attn_replica_size()
        effective_dp_size = physical_ep_size_to_dp_size(effective_size, replica_size)
        target_dp_size = self._apply_dp_size(target_size, self._elastic_global_rank())

        if is_recover and self._elastic_global_rank() == 0:
            # Single-writer store: rank 0 publishes the seed the joiner waits on.
            sync_random_seed_via_store(is_source=True)

        recapture_cuda_graph = self._elastic_cuda_graph_enabled()
        if recapture_cuda_graph:
            self._recapture_elastic_cuda_graphs()
        ElasticEPStateManager.mark_syncing_new_world()
        # Commit before the barrier (see shrink finalizer note).
        ElasticEPStateManager.commit_scale()
        self._elastic_scale_ready_barrier(target_size=target_size, log_tag="PRIMARY")
        self._rearm_eplb_after_elastic_scale()

        # A survivor drops the announce, not the joiner: a joiner that dies mid-join
        # would leave the next grow onto these slots planned off a stale width.
        if is_recover and self._elastic_global_rank() == _lowest_survivor(
            set(ranks_to_join)
        ):
            for slot in ranks_to_join:
                clear_recover_cohort(slot)

        if self._elastic_global_rank() == 0:
            from sglang.srt.managers.io_struct import ElasticScaleUpdateReq

            # Mixed grows are rejected, so a recover batch is the contiguous tail too.
            self._pending_elastic_scale_update = ElasticScaleUpdateReq(
                success=True,
                effective_ep_size=target_size,
                slot_offset=effective_dp_size,
                slot_count=target_dp_size - effective_dp_size,
                direction="grow",
            )
            logger.info(
                "[Elastic EP] Scale completed: old_ep_size=%d "
                "new_ep_size=%d joined_ranks=%s",
                effective_size,
                target_size,
                ranks_to_join,
            )

    def _elastic_cuda_graph_enabled(self) -> bool:
        parallel = get_parallel()
        return (
            get_exec().moe.elastic_ep_backend is not None
            and parallel.max_ep_size is not None
            and parallel.max_ep_size > parallel.tp_size
            and check_cuda_graph_backend(Phase.DECODE, Backend.FULL)
        )

    def _validate_elastic_cuda_graph_recapture(self) -> None:
        if not self._elastic_cuda_graph_enabled():
            return

        validate_elastic_cuda_graph_recapture()
        self.attn_backend.validate_elastic_cuda_graph_recapture()

    def maybe_recapture_elastic_graphs(self) -> None:
        """Rebuild decode graphs a shrink deferred. Runs between forward passes: a
        capture at the tail of forward() frees the pool its output points into."""
        if not self._elastic_pending_graph_recapture:
            return
        self._elastic_pending_graph_recapture = False
        # Not _elastic_cuda_graph_enabled(): shrink-only cohorts keep stale graphs too.
        if not (
            get_exec().moe.elastic_ep_backend is not None
            and not self.is_draft_worker
            and check_cuda_graph_backend(Phase.DECODE, Backend.FULL)
            and self.decode_cuda_graph_runner is not None
        ):
            return
        # No config verify: its all-gather runs over WORLD, which counts departed ranks.
        self._recapture_elastic_cuda_graphs(after_shrink=True)

    def _recapture_elastic_cuda_graphs(self, *, after_shrink: bool = False) -> None:
        if not after_shrink and not self._elastic_cuda_graph_enabled():
            return
        tic = time.perf_counter()
        if not after_shrink:
            sync_elastic_cuda_graph_config(
                config=resolve_elastic_cuda_graph_config(self),
                device=self.device,
                world_group=dist.group.WORLD,
            )
        drop_elastic_cuda_graph_state(
            decode_runner=self.decode_cuda_graph_runner,
            eager_runner=self.eager_runner,
        )
        self.decode_cuda_graph_runner = None
        capture = recapture_elastic_cuda_graph(model_runner=self)
        self.decode_cuda_graph_runner = capture.runner
        self.decode_cuda_graph_capture_bs = list(capture.runner.capture_bs)
        self.graph_memory_usage = replace_graph_memory_usage(
            self.graph_memory_usage,
            capture.memory_usage,
            phases=("decode", "target_verify", "draft_decode"),
        )
        self.graph_time_usage = replace_graph_time_usage(
            self.graph_time_usage,
            capture.time_usage,
            phases=("decode", "target_verify", "draft_decode"),
        )
        logger.info(
            "[Elastic EP] decode CUDA graphs rebuilt in %.2f s",
            time.perf_counter() - tic,
        )

    def _fail_scale(self, error: str, effective_size: int) -> None:
        ElasticEPStateManager.fail_scale(error)
        reset_barriers_after_failure()
        self._reset_eplb_after_elastic_scale_failure()
        # Report the reconciled width: the tokenizer sizes its control fan-out from it.
        reconciled = ElasticEPStateManager.get_effective_ep_size() or effective_size
        self._narrow_to_reconciled_width(reconciled)
        # A failure after the mask flip can narrow this rank under graphs captured at
        # the old width. Read after the narrowing, which may itself have failed.
        runner = self.decode_cuda_graph_runner
        if runner is not None and runner.num_dp_ranks != get_parallel().num_dp_ranks:
            self._elastic_pending_graph_recapture = True
        self._report_elastic_scale_failure(error, reconciled)
        if self._elastic_global_rank() == 0:
            logger.error("[Elastic EP] %s", error)

    def _narrow_to_reconciled_width(self, reconciled: int) -> None:
        """Finish narrowing num_dp_ranks and the expert map to fail_scale's width: the
        mask flip cannot be undone, and mlp_sync rejects a mismatched num_dp_ranks."""
        applied = get_parallel().num_dp_ranks * attn_replica_size()
        if reconciled >= applied:
            return
        try:
            shrink_expert_metadata(
                model_config=self.model_config,
                from_ep_size=applied,
                effective_size=reconciled,
                moe_ep_rank=self._elastic_global_rank(),
                reload_relabelled=self._reload_relabelled_expert_weights,
            )
            self._apply_dp_size(reconciled, self._elastic_global_rank())
        except Exception:
            logger.error(
                "[Elastic EP] could not narrow dp_size/expert map to the reconciled "
                "width %d after a failed scale; this rank is inconsistent and a "
                "later scale is refused until it is recovered.",
                reconciled,
                exc_info=True,
            )

    def maybe_join_ep_ranks(self) -> None:
        if not ElasticEPStateManager.is_scaling():
            return

        state = ElasticEPStateManager.instance()
        effective_size = ElasticEPStateManager.get_effective_ep_size()
        pending_size = ElasticEPStateManager.get_pending_ep_size()

        if pending_size is None:
            if state is not None and state.has_scaled:
                # Silent: marking the state failed would block every future scale.
                return
            # Fault recovery is Mooncake's peer-state path; nixl only reports the fault.
            if get_exec().moe.elastic_ep_backend != "mooncake":
                return
            active_cpu = state.active_ranks_cpu.detach().numpy()
            ranks_to_recover = [i for i in range(effective_size) if not active_cpu[i]]
            if not ranks_to_recover:
                return
            current_platform.synchronize()
            if try_recover_faulted_ranks(ranks_to_recover):
                self._finalize_recovered_ep_ranks(ranks_to_recover)
            return

        # Shrinks run from is_shrink_pending(), whose timeout also abandons the FSM;
        # voting here would stall peers' mlp_sync.
        if pending_size < effective_size:
            return

        if (
            state.pending_since is not None
            and time.monotonic() - state.pending_since
            > self.server_args.elastic_ep_scale_timeout
        ):
            error = f"Timed out waiting for ranks to join target EP size {pending_size}"
            self._fail_scale(error, effective_size)
            return

        # Grow into a retired slot: survivors take try_recover_ranks and skip the cohort
        # rendezvous, since Mooncake peer-state polling replaces admit-side sync.
        pending_recover = list(state.pending_recover_ranks)

        if state.scale_phase == "waiting_for_cohort":
            # Only survivors vote: the tally is sized by the voter's own width, so a
            # rank already at the target counts in a namespace nobody reads.
            if not pending_recover:
                cohort = get_scale_cohort(effective_size)
                # Survivors read the cohort key microseconds apart, so one can
                # branch into the scale path while peers post another mlp_sync.
                # Branch together or not at all, under a sub-watchdog budget.
                budget = float(self.server_args.elastic_ep_scale_timeout)
                if state.pending_since is not None:
                    budget -= time.monotonic() - state.pending_since
                budget = max(1.0, min(budget, self.server_args.watchdog_timeout / 3.0))
                try:
                    unanimous = cohort_vote_via_store(
                        cohort is not None,
                        effective_size,
                        tag=f"admit{pending_size}",
                        timeout_s=budget,
                    )
                except RuntimeError as exc:
                    logger.warning("[Elastic EP] cohort vote not settled yet (%s)", exc)
                    return
                if not unanimous:
                    return
                try:
                    if cohort.target_ep_size != pending_size:
                        raise ValueError(
                            f"Requested target EP size {pending_size} does not match "
                            f"joining cohort target {cohort.target_ep_size}"
                        )
                    validate_scale_cohort_topology(cohort)
                    if cohort.cuda_graph_enabled != self._elastic_cuda_graph_enabled():
                        raise ValueError(
                            "Primary and joining cohort must use the same CUDA graph "
                            "configuration for Elastic EP scale-up"
                        )
                    self._validate_elastic_cuda_graph_recapture()
                except ValueError as exc:
                    self._fail_scale(str(exc), effective_size)
                    return
            if not ElasticEPStateManager.begin_scale():
                return

        ranks_to_join = list(pending_recover or range(effective_size, pending_size))
        if not ranks_to_join:
            return

        current_platform.synchronize()
        ElasticEPStateManager.mark_joining()
        admit = try_recover_ranks if pending_recover else try_admit_scale_ranks
        try:
            if admit(ranks_to_join):
                self._finalize_scale_up(
                    ranks_to_join=ranks_to_join,
                    target_size=pending_size,
                    effective_size=effective_size,
                    is_recover=bool(pending_recover),
                )
        except Exception as exc:
            error = (
                f"scale finalize failed target={pending_size} join={ranks_to_join}: "
                f"{type(exc).__name__}: {exc}"
            )
            # Log on every rank: this one will be missing from the ready barrier.
            logger.exception(
                "[Elastic EP] rank=%d %s", self._elastic_global_rank(), error
            )
            self._fail_scale(error, effective_size)

    def _maybe_rebalance_after_rank_fault(
        self,
        output: ModelRunnerOutput,
        forward_batch: ForwardBatch,
        pp_proxy_tensors: Optional[PPProxyTensors],
    ) -> ModelRunnerOutput:
        if maybe_rebalance_after_rank_fault(eplb_manager=self.eplb_manager):
            output = self._forward_raw(forward_batch, pp_proxy_tensors)
        return output

    def update_model_fields(
        self,
        new_model: torch.nn.Module,
        *,
        model_path: str,
        load_format: str,
        load_config: LoadConfig,
    ) -> None:
        self.model = new_model
        self.moe_skips_dp_pad_rows = resolve_moe_skips_dp_pad_rows(new_model)
        # The record says what model this PROCESS serves; a draft's weight
        # update is not that (its own state is on the runner).
        if not self.is_draft_worker:
            get_context().override(
                "model_runner.update_model_fields",
                model_path=model_path,
                load_format=load_format,
            )
        self.load_config = load_config

    def _finalize_recovered_ep_ranks(self, ranks_to_recover: list[int]) -> None:
        self.forward_pass_id = 0
        if self.eplb_manager is not None:
            self.eplb_manager.reset_generator()
        # Collective, not _lowest_survivor: the rejoining rank elects over WORLD too.
        self._broadcast_expert_location(
            get_healthy_expert_location_src_rank(
                invoked_in_elastic_ep_rejoin_path=False
            )
        )
        self._reinit_expert_distribution_recorder()
        ElasticEPStateManager.instance().reset()
        reset_barriers_after_failure()
        # Every survivor, verbatim: test_elastic_recover.py counts one per survivor.
        logger.info("[Elastic EP] recover ranks %s done", ranks_to_recover)

    def maybe_retire_ep_ranks(self, is_idle: Optional[Callable] = None) -> None:
        """Advance a Mooncake-native scale-down one step, from tick_elastic_scale only so
        every backend shares one stage cadence."""
        if (
            self.server_args.elastic_ep_backend != "mooncake"
            or not ElasticEPStateManager.is_shrink_pending()
        ):
            return
        self._scale_down_sm = advance_scale_down(
            sm=getattr(self, "_scale_down_sm", None),
            driver=ScaleDownDriver(
                self._finalize_scale_down,
                lambda: retire_and_exit(
                    my_global_rank=self._elastic_global_rank(),
                    park_hook=self.elastic_park_hook,
                ),
                is_idle,
            ),
            pending_size=ElasticEPStateManager.get_pending_ep_size(),
            effective_size=ElasticEPStateManager.get_effective_ep_size(),
            pending_since=ElasticEPStateManager.instance().pending_since,
            my_global_rank=self._elastic_global_rank(),
            scale_timeout=self.server_args.elastic_ep_scale_timeout,
            fail_scale=self._fail_scale,
        )

    def _reload_relabelled_expert_weights(self, layers: dict[int, list[int]]) -> None:
        """Fetch weights for logicals whose slot does not hold them yet."""
        from sglang.srt.eplb.eplb_manager import reload_missing_expert_weights

        if not layers:
            return
        reload_missing_expert_weights(
            layers,
            model=self.model,
            expert_backup_client=self.expert_backup_client,
            update_weights_from_disk_callable=self.weight_updater.update_weights_from_disk,
        )

    def _finalize_scale_down(
        self, ranks_to_retire: list[int], target_size: int, effective_size: int
    ) -> None:
        result = finalize_scale_down(
            model_config=self.model_config,
            moe_ep_rank=self._elastic_global_rank(),
            eplb=self.eplb_manager,
            reload_relabelled=self._reload_relabelled_expert_weights,
            apply_dp_size=self._apply_dp_size,
            scale_ready_barrier=self._elastic_scale_ready_barrier,
            init_lplb_solvers=self.maybe_init_lplb_solvers,
            reinit_recorder=self._reinit_expert_distribution_recorder,
            rearm_eplb=self._rearm_eplb_after_elastic_scale,
            ranks_to_retire=ranks_to_retire,
            target_size=target_size,
            effective_size=effective_size,
        )
        self.forward_pass_id = 0
        self._elastic_pending_graph_recapture |= result.request_graph_recapture
        if result.scale_update is not None:
            self._pending_elastic_scale_update = result.scale_update


def _is_block_fp8(layer: torch.nn.Module) -> bool:
    from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod

    method = layer.quant_method
    return (
        isinstance(method, Fp8LinearMethod)
        and not method.use_mxfp8
        and not method.use_marlin
        and method.weight_block_size == [128, 128]
        and layer.weight.dtype == torch.float8_e4m3fn
        # An aiter-preshuffled weight is no longer row-major, so it cannot be
        # gathered along the output dim.
        and not getattr(layer, "aiter_bpreshuffled", False)
    )


def _gather_block_fp8_linear(layer: torch.nn.Module, group) -> torch.nn.Module:
    """Gather a column-sharded block-FP8 linear and re-run its post-load step."""
    from sglang.srt.layers.quantization.fp8_utils import (
        inverse_transform_scale_ue8m0,
        transform_scale_ue8m0,
    )

    scale = layer.weight_scale_inv.data
    packed_ue8m0 = scale.dtype == torch.int32  # DeepGEMM layout
    if packed_ue8m0:
        scale = inverse_transform_scale_ue8m0(scale, mn=layer.weight.shape[0])
    replica = torch.nn.Module()
    replica.weight = torch.nn.Parameter(
        group.all_gather(layer.weight.data, dim=0), requires_grad=False
    )
    scale = group.all_gather(scale, dim=0)
    if packed_ue8m0:
        # The shards' weights are already requantized against these UE8M0
        # scales. Re-pack instead of letting the post-load step requantize
        # again: that pass is not idempotent (a block whose amax sits at a
        # power-of-two boundary halves its scale), so the replica would not
        # match the shards bit for bit.
        scale = transform_scale_ue8m0(scale, mn=replica.weight.shape[0])
    replica.weight_scale_inv = torch.nn.Parameter(scale, requires_grad=False)
    replica.weight_scale_inv.format_ue8m0 = packed_ue8m0
    # The attributes Fp8LinearMethod's post-load step reads off a LinearBase,
    # copied so the replica picks the same kernel (UE8M0 requant, MXFP8 view).
    replica.orig_dtype = getattr(layer, "orig_dtype", None)
    replica.deepgemm_mxfp8_input = getattr(layer, "deepgemm_mxfp8_input", False)
    replica.keep_plain_weight_layout = getattr(layer, "keep_plain_weight_layout", False)
    replica.prefix = f"{getattr(layer, 'prefix', 'q_b_proj')}.dcp_replica"
    replica.quant_method = layer.quant_method
    layer.quant_method.process_weights_after_loading(replica)
    return replica
