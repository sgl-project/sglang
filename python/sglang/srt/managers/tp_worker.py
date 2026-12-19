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
"""A tensor parallel worker."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Callable, Dict, List, Optional, Tuple

import torch

from sglang.srt.beam_search.batch_tail import is_beam_only_batch
from sglang.srt.beam_search.logits_capture import capture_pre_sample_logits
from sglang.srt.configs.draft_parallel import DraftParallelLayout
from sglang.srt.configs.load_config import _DEFAULT_LOAD_GROUP, LoadGroup
from sglang.srt.configs.nemotron_decision import is_nemotron_decision
from sglang.srt.environ import envs
from sglang.srt.hf_transformers import (
    get_processor,
    get_tokenizer,
    get_tokenizer_from_processor,
)
from sglang.srt.layers.cp.base import is_cp_sharded_padded
from sglang.srt.layers.cp.utils import from_cp_sharded
from sglang.srt.managers.io_struct import (
    DestroyWeightsUpdateGroupReqInput,
    GetWeightsByNameReqInput,
    InitWeightsSendGroupForRemoteInstanceReqInput,
    InitWeightsUpdateGroupReqInput,
    LoadLoRAAdapterFromTensorsReqInput,
    LoadLoRAAdapterReqInput,
    SendWeightsToRemoteInstanceReqInput,
    UnloadLoRAAdapterReqInput,
)
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.utils import (
    MM_EMBEDDING_ERRORS_KEY,
    GenerationBatchResult,
    compute_num_reserved_tokens,
    get_request_length_limits,
    merge_mm_embedding_error_tensors,
    synchronize_mm_embedding_errors,
)
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.allocator.page_interleave import page_interleave_shard_size
from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch, PPProxyTensors
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.model_executor.graph_memory_usage import (
    merge_graph_memory_usage,
    merge_graph_time_usage,
)
from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig
from sglang.srt.runtime_context import (
    get_device,
    get_exec,
    get_model,
    get_parallel,
    get_schedule,
    get_serving,
    get_spec,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.state_capturer.routed_experts import (
    PP_ROUTED_EXPERTS_KEY,
    merge_relayed_routed_experts,
)
from sglang.srt.utils import MultiprocessingSerializer, broadcast_pyobj, set_random_seed
from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions
from sglang.srt.weight_sync.tensor_bucket import FlattenedTensorBucket

if TYPE_CHECKING:
    from sglang.srt.managers.cache_controller import LayerDoneCounter
    from sglang.srt.managers.req import Req
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.pool_configurator import MemoryPoolConfig
    from sglang.srt.sampling.sampling_params_pool import SamplingParamsPool

logger = logging.getLogger(__name__)


def _mm_embedding_validation_indices(
    batch: Optional[ScheduleBatch], forward_batch: ForwardBatch
) -> List[int]:
    if batch is not None:
        return batch.mm_embedding_validation_indices()
    if not forward_batch.forward_mode.is_extend_without_speculative():
        return []
    return [
        i
        for i, mm_input in enumerate(forward_batch.mm_inputs or [])
        if mm_input is not None
    ]


class BaseTpWorker(ABC):
    @abstractmethod
    def forward_batch_generation(self, forward_batch: ForwardBatch):
        pass

    @property
    @abstractmethod
    def model_runner(self) -> ModelRunner:
        pass

    def on_verify_complete_cpu(
        self, num_correct_drafts_per_req: list[int], batch_size: int = 0
    ) -> None:
        """No-op mirror of BaseSpecWorker's hook: PP+spec non-last stages
        process relayed spec results through a plain worker."""

    @property
    def last_shared_read_runner(self):
        # The runner that runs the step's LAST shared-buffer-reading phase --
        # it owns the read-done event the scheduler's WAR barrier waits on.
        # For a plain worker that's its own runner.
        return self.model_runner

    @property
    def sliding_window_size(self) -> Optional[int]:
        return self.model_runner.sliding_window_size

    @property
    def is_hybrid_swa(self) -> bool:
        return self.model_runner.is_hybrid_swa

    def get_tokens_per_layer_info(self):
        return (
            self.model_runner.full_max_total_num_tokens,
            self.model_runner.swa_max_total_num_tokens,
        )

    @property
    def graph_memory_usage(self) -> dict[str, float]:
        runners = self.model_runner_list or [self.model_runner]
        return merge_graph_memory_usage(
            *(runner.graph_memory_usage for runner in runners)
        )

    @property
    def graph_time_usage(self) -> dict[str, float]:
        runners = self.model_runner_list or [self.model_runner]
        return merge_graph_time_usage(*(runner.graph_time_usage for runner in runners))

    @property
    def weight_load_time(self) -> float:
        runners = self.model_runner_list or [self.model_runner]
        return sum(runner.weight_load_time for runner in runners)

    @property
    def preloaded_weights_bytes(self) -> int:
        runners = self.model_runner_list or [self.model_runner]
        return sum(runner.preloaded_weights_bytes for runner in runners)

    def cuda_graph_runners(self) -> list:
        """The graph runners init_cuda_graphs() captured, for release at shutdown."""
        return [
            graph_runner
            for runner in self.model_runner_list or [self.model_runner]
            for graph_runner in (
                runner.prefill_cuda_graph_runner,
                runner.decode_cuda_graph_runner,
            )
        ]

    def get_pad_input_ids_func(self):
        return getattr(self.model_runner.model, "pad_input_ids", None)

    def get_memory_pool(
        self,
    ) -> Tuple[ReqToTokenPool, BaseTokenToKVPoolAllocator, SamplingParamsPool]:
        return (
            self.model_runner.req_to_token_pool,
            self.model_runner.token_to_kv_pool_allocator,
            self.model_runner.sampling_params_pool,
        )

    def init_weights_update_group(self, recv_req: InitWeightsUpdateGroupReqInput):
        success, message = self.model_runner.weight_updater.init_weights_update_group(
            recv_req.master_address,
            recv_req.master_port,
            recv_req.rank_offset,
            recv_req.world_size,
            recv_req.group_name,
            recv_req.backend,
        )
        return success, message

    def destroy_weights_update_group(self, recv_req: DestroyWeightsUpdateGroupReqInput):
        success, message = (
            self.model_runner.weight_updater.destroy_weights_update_group(
                recv_req.group_name,
            )
        )
        return success, message

    def init_weights_send_group_for_remote_instance(
        self, recv_req: InitWeightsSendGroupForRemoteInstanceReqInput
    ):
        success, message = (
            self.model_runner.weight_exporter.init_weights_send_group_for_remote_instance(
                recv_req.master_address,
                recv_req.ports,
                recv_req.group_rank,
                recv_req.world_size,
                recv_req.group_name,
                recv_req.backend,
            )
        )
        return success, message

    def send_weights_to_remote_instance(
        self, recv_req: SendWeightsToRemoteInstanceReqInput
    ):
        success, message = (
            self.model_runner.weight_exporter.send_weights_to_remote_instance(
                recv_req.master_address,
                recv_req.ports,
                recv_req.group_name,
            )
        )
        return success, message

    def deserialize_own_rank(self, serialized_named_tensors):
        """Each rank deserializes only its own payload, at its engine world rank
        (tp_size * pp_rank + tp_rank); deserializing another rank's copy would
        break producer-side CUDA-IPC refcounting."""
        parallel = get_parallel()
        monkey_patch_torch_reductions()
        return MultiprocessingSerializer.deserialize(
            serialized_named_tensors[
                parallel.tp_size * parallel.pp_rank + parallel.tp_rank
            ]
        )

    def get_weights_by_name(self, recv_req: GetWeightsByNameReqInput):
        parameter = self.model_runner.weight_exporter.get_weights_by_name(
            recv_req.name, recv_req.truncate_size
        )
        return parameter

    def load_lora_adapter(self, recv_req: LoadLoRAAdapterReqInput):
        result = self.model_runner.load_lora_adapter(recv_req.to_ref())
        return result

    def unload_lora_adapter(self, recv_req: UnloadLoRAAdapterReqInput):
        result = self.model_runner.unload_lora_adapter(recv_req.to_ref())
        return result

    def load_lora_adapter_from_tensors(
        self, recv_req: LoadLoRAAdapterFromTensorsReqInput
    ):
        # The LoRA code handles TP sharding internally using slice_lora_a_weights
        # and slice_lora_b_weights methods (see lora/layers.py and mem_pool.py).
        data = self.deserialize_own_rank(recv_req.serialized_named_tensors)
        if recv_req.load_format == "flattened_bucket":
            bucket = FlattenedTensorBucket(
                flattened_tensor=data["flattened_tensor"],
                metadata=data["metadata"],
            )
            tensors = dict(bucket.reconstruct_tensors())
        else:
            tensors = data
        if recv_req.expected_checksums is not None:
            import hashlib

            exp = recv_req.expected_checksums
            mismatch, missing = [], []
            for name, want in exp.items():
                if name not in tensors:
                    missing.append(name)
                    continue
                got = hashlib.sha256(
                    tensors[name]
                    .detach()
                    .cpu()
                    .contiguous()
                    .flatten()
                    .view(torch.uint8)
                    .numpy()
                    .tobytes()
                ).hexdigest()
                if got != want:
                    mismatch.append(name)
            extra = [n for n in tensors if n not in exp]
            if mismatch or missing or extra:
                raise RuntimeError(
                    f"[LORA-CHECK] rank{get_parallel().tp_rank} adapter sync MISMATCH of {len(exp)} expected: "
                    f"{len(mismatch)} value-diff {mismatch[:5]}, {len(missing)} missing {missing[:5]}, "
                    f"{len(extra)} extra {extra[:5]}"
                )
            logger.info(
                f"[LORA-CHECK] rank{get_parallel().tp_rank} adapter sync OK: {len(exp)}/{len(exp)} tensors match (sha256)"
            )
        result = self.model_runner.load_lora_adapter_from_tensors(
            recv_req.to_ref(),
            tensors,
            recv_req.config_dict,
            recv_req.added_tokens_config,
        )
        return result

    def forward_batch_embedding(self, batch: ScheduleBatch):
        forward_batch = ForwardBatch.init_new(
            batch,
            self.model_runner,
            return_hidden_states_before_norm=False,
        )
        validated_indices = batch.mm_embedding_validation_indices()
        output = self.model_runner.forward(forward_batch)
        if validated_indices:
            output.mm_embedding_errors = synchronize_mm_embedding_errors(
                output.mm_embedding_errors,
                len(batch.reqs),
                torch.device(self.device),
                validated_indices,
            )
        return (
            output.logits_output,
            output.can_run_graph,
            output.mm_embedding_errors,
        )


class TpModelWorker(BaseTpWorker):
    """A tensor parallel model worker."""

    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        nccl_port: int,
        is_draft_worker: bool = False,
        req_to_token_pool: Optional[ReqToTokenPool] = None,
        token_to_kv_pool_allocator: Optional[BaseTokenToKVPoolAllocator] = None,
        memory_pool_config: Optional[MemoryPoolConfig] = None,
        is_multi_layer_eagle: bool = False,
        context_length: Optional[int] = None,
        draft_attention_backend: Optional[str] = None,
        random_seed: Optional[int] = None,
        load_group: LoadGroup = _DEFAULT_LOAD_GROUP,
        sampling_barrier: Optional[Callable[[], Dict[Req, List[int]]]] = None,
    ):
        # Parse args
        self.server_args = server_args
        self.load_group = load_group
        self.gpu_id = gpu_id
        self.nccl_port = nccl_port
        self.is_draft_worker = is_draft_worker
        self.is_multi_layer_eagle = is_multi_layer_eagle
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        # Draft worker: target's resolved MemoryPoolConfig (forwarded to ModelRunner).
        self.memory_pool_config = memory_pool_config
        # Draft worker: target's effective context length; the draft runs at
        # absolute target positions. None keeps server_args.context_length.
        self.context_length = context_length
        # Draft worker: the attention backend the algorithm resolved for it.
        self.draft_attention_backend = draft_attention_backend
        # The scheduler's, on an overlap target worker whose sample or verify calls it.
        self.sampling_barrier = sampling_barrier

        # MTP model runners
        self.model_runner_list: List[ModelRunner] = []

        self._init_model_config()
        if get_exec().dllm.dllm_algorithm == "NemotronFastDiffuser":
            from sglang.srt.dllm.algorithm.nemotron_fast_diffuser import (
                NemotronFastDiffuser,
            )

            NemotronFastDiffuser.validate_worker_device(self.server_args, self.gpu_id)
        self._init_model_runner()

        if is_multi_layer_eagle:
            self._init_multi_layer_eagle_model_runners()

        self._init_dllm_algorithm()

        if get_serving().skip_tokenizer_init or self.is_draft_worker:
            # A draft worker's tokenizer would only duplicate the target's:
            # tokenizer_path always points at the target model.
            self.tokenizer = self.processor = None
        else:
            if self.model_config.is_multimodal:
                self.processor = get_processor(
                    get_serving().tokenizer_path,
                    tokenizer_mode=get_serving().tokenizer_mode,
                    trust_remote_code=get_model().trust_remote_code,
                    revision=get_model().revision,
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
        self.device = self.model_runner.device

        # Init nccl groups
        self.pp_group = get_parallel().pp_group
        self.world_group = get_parallel().world_group

        # Sync random seed across TP workers.
        # Elastic joiners and last-stage-only draft workers cannot enter the WORLD
        # broadcast, so they reuse the target's already-broadcast seed.
        if random_seed is not None:
            self.random_seed = random_seed
        elif get_exec().moe.is_ep_joiner:
            self.random_seed = get_device().random_seed
        elif (
            envs.SGLANG_ENABLE_PP_SPEC.get()
            and is_draft_worker
            and get_parallel().pp_size > 1
        ):
            # PP+spec: the draft worker exists only on the last PP stage, so a
            # world-group broadcast here would deadlock (first-stage ranks never
            # join). Sync within the stage's TP group instead — that is exactly
            # the set of ranks holding a draft worker. The draft worker is
            # constructed with pp_rank=0, so derive the caller's global rank
            # from the TP group rather than tp_size * pp_rank + tp_rank.
            tp_group = get_parallel().tp_group
            self.random_seed = broadcast_pyobj(
                [get_device().random_seed],
                tp_group.ranks[tp_group.rank_in_group],
                tp_group.cpu_group,
                src=tp_group.ranks[0],
            )[0]
        else:
            self.random_seed = broadcast_pyobj(
                [get_device().random_seed],
                get_parallel().tp_size * get_parallel().pp_rank
                + get_parallel().tp_rank,
                self.world_group.cpu_group,
                src=self.world_group.ranks[0],
            )[0]
        set_random_seed(self.random_seed)

        self.enable_spec = get_spec().speculative_algorithm is not None
        self.hicache_layer_transfer_counter = None

    def alloc_memory_pool(
        self,
        memory_pool_config: Optional[MemoryPoolConfig] = None,
        req_to_token_pool: Optional[ReqToTokenPool] = None,
        token_to_kv_pool_allocator: Optional[BaseTokenToKVPoolAllocator] = None,
        sampling_params_pool: Optional[SamplingParamsPool] = None,
        *,
        draft_parallel_layout: DraftParallelLayout | None = None,
    ):
        """Allocate KV cache pools only (no backends or cuda graphs)."""
        if req_to_token_pool is not None:
            self.req_to_token_pool = req_to_token_pool
            self.model_runner.req_to_token_pool = req_to_token_pool
        if sampling_params_pool is not None:
            self.model_runner.sampling_params_pool = sampling_params_pool
        if token_to_kv_pool_allocator is not None:
            self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
            self.model_runner.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        self.model_runner.alloc_memory_pool(
            memory_pool_config, draft_parallel_layout=draft_parallel_layout
        )
        for mr in self.model_runner_list[1:]:
            mr.req_to_token_pool = self.req_to_token_pool
            mr.sampling_params_pool = self.model_runner.sampling_params_pool
            mr.token_to_kv_pool_allocator = self.token_to_kv_pool_allocator
            mr.alloc_memory_pool(
                memory_pool_config, draft_parallel_layout=draft_parallel_layout
            )

        # Validation
        assert self.model_runner.max_running_requests > 0, "max_running_request is zero"
        assert (
            min(
                self.model_config.context_len,
                self.model_runner.effective_logical_max_total_num_tokens,
            )
            > 1
        ), "Memory pool size is too small"

    def init_attention_backends(self):
        """Initialize attention backends for all model runners."""
        self.model_runner.init_attention_backends()
        for mr in self.model_runner_list[1:]:
            mr.init_attention_backends()

    def init_cuda_graphs(self, capture_decode_cuda_graph: bool = True):
        """Capture cuda graphs for all model runners."""
        self.model_runner.init_cuda_graphs(
            capture_decode_cuda_graph=capture_decode_cuda_graph
        )
        for mr in self.model_runner_list[1:]:
            mr.init_cuda_graphs(capture_decode_cuda_graph=capture_decode_cuda_graph)

    def ensure_decode_cuda_graphs(self, capture_bs: Optional[List[int]] = None):
        """Idempotently capture decode cuda graphs for all model runners (used
        for the on-flip capture during a runtime PD role switch)."""
        self.model_runner.ensure_decode_cuda_graphs(capture_bs)
        for mr in self.model_runner_list[1:]:
            mr.ensure_decode_cuda_graphs(capture_bs)

    def get_decode_cuda_graph_bs(self) -> List[int]:
        """Decode bs captured as CUDA graphs (empty on a not-yet-flipped prefill,
        or on a runner that never allocates a KV pool, e.g. the MLX stub)."""
        return list(getattr(self.model_runner, "decode_cuda_graph_capture_bs", []))

    def start_startup_weight_load(self) -> None:
        """Start deferred checkpoint prefetching for all model runners."""
        self.model_runner.start_startup_weight_load()
        for mr in self.model_runner_list[1:]:
            mr.start_startup_weight_load()

    def finalize_startup_weight_load(self) -> None:
        """Commit deferred startup weights for all model runners."""
        self.model_runner.finalize_startup_weight_load()
        for mr in self.model_runner_list[1:]:
            mr.finalize_startup_weight_load()

    def _init_model_config(self):
        from sglang.srt.configs.model_config import ModelConfig

        self.model_config = ModelConfig.from_server_args(
            self.server_args,
            model_path=(
                get_model().model_path
                if not self.is_draft_worker
                else get_spec().speculative_draft_model_path
            ),
            model_revision=(
                get_model().revision
                if not self.is_draft_worker
                else get_spec().speculative_draft_model_revision
            ),
            is_draft_model=self.is_draft_worker,
            context_length=self.context_length,
        )

    def _init_model_runner(self):
        from sglang.srt.model_executor.model_runner import ModelRunner

        self._model_runner = ModelRunner(
            model_config=self.model_config,
            mem_fraction_static=get_schedule().mem_fraction_static,
            gpu_id=self.gpu_id,
            nccl_port=self.nccl_port,
            server_args=self.server_args,
            is_draft_worker=self.is_draft_worker,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            memory_pool_config=self.memory_pool_config,
            draft_attention_backend=self.draft_attention_backend,
            draft_model_idx=0 if self.is_multi_layer_eagle else None,
            load_group=self.load_group,
        )

    def _init_multi_layer_eagle_model_runners(self):
        from sglang.srt.model_executor.model_runner import ModelRunner

        self.model_runner_list.append(self.model_runner)
        for i in range(1, get_spec().speculative_num_steps):
            self.model_runner_list.append(
                ModelRunner(
                    model_config=self.model_config,
                    mem_fraction_static=get_schedule().mem_fraction_static,
                    gpu_id=self.gpu_id,
                    nccl_port=self.nccl_port,
                    server_args=self.server_args,
                    is_draft_worker=self.is_draft_worker,
                    req_to_token_pool=self.req_to_token_pool,
                    token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
                    memory_pool_config=self.memory_pool_config,
                    draft_attention_backend=self.draft_attention_backend,
                    draft_model_idx=i,
                    load_group=self.load_group,
                )
            )

    def _init_dllm_algorithm(self):
        from sglang.srt.dllm.algorithm.base import DllmAlgorithm

        if get_exec().dllm.dllm_algorithm is not None:
            self.dllm_algorithm = DllmAlgorithm.from_server_args(self.server_args)
        else:
            self.dllm_algorithm = None

    @property
    def model_runner(self) -> ModelRunner:
        return self._model_runner

    def weight_update_runners(self) -> List[Tuple[str, ModelRunner]]:
        """(role, runner) pairs weight ops apply to; the target worker owns one."""
        return [("target", self._model_runner)]

    def register_hicache_layer_transfer_counter(self, counter: LayerDoneCounter):
        self.hicache_layer_transfer_counter = counter

    def set_hicache_consumer(self, consumer_index: int):
        if self.hicache_layer_transfer_counter is not None:
            self.hicache_layer_transfer_counter.set_consumer(consumer_index)

    def get_worker_info(self):
        # The runner already reports logical DCP capacity.
        allocator = self.model_runner.token_to_kv_pool_allocator
        kv_shard_size = page_interleave_shard_size(allocator)
        kv_capacity = (
            self.model_runner.effective_logical_max_total_num_tokens * kv_shard_size
        )
        if is_cp_sharded_padded():
            kv_capacity = from_cp_sharded(kv_capacity)
        # Not an error: a deployment that never sends max-length requests may
        # want a small pool. Checked here because this is the final served value.
        if kv_capacity < self.model_config.context_len:
            logger.warning(
                "KV pool holds %d tokens, fewer than --context-length %d. One "
                "full-length request cannot fit, so long requests will be "
                "refused or truncated at serving time. Lower --context-length, "
                "raise --mem-fraction-static, or free memory taken before the "
                "pool is sized.",
                kv_capacity,
                self.model_config.context_len,
            )
        is_beam_classifier = set(self.model_config.hf_config.architectures or ()) == {
            "BeamForTokenClassification"
        }
        single_token_read = (
            is_nemotron_decision(self.model_config.hf_config) or is_beam_classifier
        )
        kv_page_overhead = 1
        if single_token_read and isinstance(allocator, BaseTokenToKVPoolAllocator):
            kv_page_overhead = allocator.page_size * kv_shard_size
            if is_cp_sharded_padded():
                kv_page_overhead = from_cp_sharded(kv_page_overhead)
        max_req_len, max_req_input_len = get_request_length_limits(
            self.model_config.context_len,
            kv_capacity,
            dllm_block_size=(
                self.dllm_algorithm.block_size if self.dllm_algorithm is not None else 0
            ),
            num_reserved_tokens=compute_num_reserved_tokens(),
            single_token_read=single_token_read,
            kv_page_overhead=kv_page_overhead,
        )
        if (
            is_beam_classifier
            and isinstance(allocator, SWATokenToKVPoolAllocator)
            and not allocator.swa_req_ring
        ):
            swa_capacity = allocator.size_swa * kv_shard_size
            swa_page_size = allocator.page_size * kv_shard_size
            if is_cp_sharded_padded():
                swa_capacity = from_cp_sharded(swa_capacity)
                swa_page_size = from_cp_sharded(swa_page_size)
            swa_input_limit = (
                (swa_capacity - 1) // swa_page_size
            ) * swa_page_size - swa_page_size
            max_req_input_len = min(max_req_input_len, swa_input_limit)
        assert max_req_input_len >= 1, (
            f"No prompt fits: max_req_input_len={max_req_input_len} from "
            f"context_len={self.model_config.context_len} and "
            f"kv_capacity={kv_capacity}; raise the context length or the KV pool size."
        )
        return (
            self.model_runner.logical_max_total_num_tokens,
            get_schedule().max_prefill_tokens,
            self.model_runner.max_running_requests,
            get_schedule().max_queued_requests,
            max_req_len,
            max_req_input_len,
            self.random_seed,
            self.device,
            self.model_runner.forward_stream,
            self.model_runner.req_to_token_pool.size,
            self.model_runner.req_to_token_pool.row_width,
            self.model_runner.token_to_kv_pool.size,
        )

    def is_dllm(self):
        return self.dllm_algorithm is not None

    def _forward_batch_generation_dllm(
        self,
        forward_batch: ForwardBatch,
        batch: Optional[ScheduleBatch] = None,
    ) -> GenerationBatchResult:
        algo_states = None
        if self.dllm_algorithm.fdfo and batch is not None:
            algo_states = [req.dllm_algo_state for req in batch.reqs]

        (
            logits_output,
            next_token_ids,
            accept_length_per_req_cpu,
            dllm_algo_state,
            can_run_cuda_graph,
        ) = self.dllm_algorithm.run(self.model_runner, forward_batch, algo_states)

        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=next_token_ids,
            accept_length_per_req_cpu=accept_length_per_req_cpu,
            dllm_algo_state=dllm_algo_state,
            can_run_cuda_graph=can_run_cuda_graph,
        )

    def _maybe_finalize_elastic_cuda_graph_scale(self) -> None:
        if self.model_runner._elastic_cuda_graph_enabled():
            self.model_runner.maybe_join_ep_ranks()

    def _samples_behind_barrier(
        self, batch: Optional[ScheduleBatch], forward_batch: ForwardBatch
    ) -> bool:
        """Whether the sample first calls the sampling barrier: a decode row's
        queued result appends tokens its grammar or custom logit processor reads."""
        if self.sampling_barrier is None or batch is None:
            return False
        facts = forward_batch.sampling_info.facts
        if self.enable_spec:
            # A speculative mixed step's processors sync instead of reading
            # uncommitted output ids.
            return batch.forward_mode.is_mixed() and facts.grammar
        return batch.num_prefill_rows() < len(batch.reqs) and (
            facts.grammar or facts.custom_logit_processor
        )

    def forward_batch_generation(
        self,
        batch: Optional[ScheduleBatch],
        forward_batch: Optional[ForwardBatch] = None,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
        is_verify: bool = False,
        skip_attn_backend_init: Optional[bool] = None,  # deprecated
        *,
        capture_hidden_mode: Optional[CaptureHiddenMode] = None,
        pp_loras: Optional[set[Optional[str]]] = None,
        return_iteration_ids: bool = False,
        input_ids_from_graph: bool = False,
    ) -> GenerationBatchResult:
        # Get forward batch from schedule batch
        folded = None
        if batch is not None:
            # update the consumer index of hicache to the running batch
            self.set_hicache_consumer(batch.hicache_consumer_index)

            if get_exec().features.enable_encoder_swa_bounded_replay:
                from sglang.srt.model_executor.encoder_swa_replay import (
                    apply_folded_extend,
                    fold_encoder_swa_replay,
                    run_encoder_swa_replay,
                )

                if self.model_runner.attn_backend.folds_encoder_swa_replay:
                    # Hits extend from their replay start, rebuilding the window in-pass.
                    folded = fold_encoder_swa_replay(self, batch)
                else:
                    # Replay reads restored main/indexer KV before the normal extend.
                    run_encoder_swa_replay(self, batch)

            forward_batch = ForwardBatch.init_new(
                batch if folded is None else folded.batch,
                self.model_runner,
                capture_hidden_mode=capture_hidden_mode,
                return_hidden_states_before_norm=False,
                input_ids_from_graph=input_ids_from_graph,
                pp_loras=pp_loras,
            )
            if folded is not None:
                apply_folded_extend(folded, forward_batch)
        else:
            # FIXME(lsyin): unify the interface of forward_batch
            assert forward_batch is not None
            assert capture_hidden_mode is None, (
                "capture_hidden_mode override requires a ScheduleBatch input"
            )

        # Deprecated kwarg: pre-planners mark the batch themselves now.
        forward_batch.apply_deprecated_skip_attn_backend_init(skip_attn_backend_init)

        if self.is_dllm():
            return self._forward_batch_generation_dllm(forward_batch, batch)

        batch_size = len(batch.reqs) if batch is not None else forward_batch.batch_size
        validated_indices = _mm_embedding_validation_indices(batch, forward_batch)
        has_mm_inputs = bool(validated_indices)
        # Taken out before the forward: the model and its CUDA graphs only
        # handle the proxy keys they allocate buffers for.
        relayed_routed_experts = (
            None
            if pp_proxy_tensors is None
            else pp_proxy_tensors.tensors.pop(PP_ROUTED_EXPERTS_KEY, None)
        )
        pp_embedding_errors = (
            None
            if pp_proxy_tensors is None
            else pp_proxy_tensors.tensors.pop(MM_EMBEDDING_ERRORS_KEY, None)
        )

        if self.pp_group.is_last_rank:
            out = self.model_runner.forward(
                forward_batch,
                pp_proxy_tensors=pp_proxy_tensors,
            )
            local_mm_embedding_errors = None
            if has_mm_inputs:
                local_mm_embedding_errors = synchronize_mm_embedding_errors(
                    out.mm_embedding_errors,
                    batch_size,
                    torch.device(self.device),
                    validated_indices,
                )
            mm_embedding_errors = merge_mm_embedding_error_tensors(
                pp_embedding_errors, local_mm_embedding_errors
            )
            logits_output, can_run_cuda_graph = out.logits_output, out.can_run_graph
            if folded is not None:
                from sglang.srt.model_executor.encoder_swa_replay import (
                    drop_folded_rows,
                )

                tail = self.model_runner.attn_backend.tail_forward_metadata
                drop_folded_rows(
                    logits_output=logits_output,
                    folded=folded,
                    tail_lens=(
                        None
                        if tail is None
                        else tail.late_layer_tail.extend_seq_lens_cpu
                    ),
                )
            batch_result = GenerationBatchResult(
                logits_output=logits_output,
                can_run_cuda_graph=can_run_cuda_graph,
                expert_distribution_metrics=out.expert_distribution_metrics,
                routed_experts_output=merge_relayed_routed_experts(
                    output=out.routed_experts_output, relayed=relayed_routed_experts
                ),
                indexer_topk_output=out.indexer_topk_output,
                mm_embedding_errors=mm_embedding_errors,
                iteration_ids=(
                    None
                    if not return_iteration_ids
                    # A folded forward also wrote the replay rows; the caller's
                    # plan covers the batch it scheduled.
                    else forward_batch.iteration_ids
                    if folded is None
                    else self.model_runner.runner_ids.own_plan(batch)
                ),
                kv_weight_version_record=out.kv_weight_version_record,
            )
            if (
                batch is not None
                and (observer := self.model_runner.forward_observer) is not None
            ):
                batch_result.forward_auxiliary_output = observer.after_forward(
                    batch,
                    forward_batch,
                    logits_output,
                    can_run_graph=can_run_cuda_graph,
                )

            capture_pre_sample_logits(batch, forward_batch, logits_output)

            if is_verify:
                # Skip sampling; spec_v2 worker fires its own publish post-verify.
                return batch_result

            if batch is not None and is_beam_only_batch(batch):
                # The beam coordinator selects the tokens. The placeholder sets
                # has_sampled_token_ids, which gates the scheduler's relay, CPU
                # copy and result processing; beam reqs never read its values.
                batch_result.next_token_ids = torch.zeros(
                    len(batch.reqs), dtype=torch.int64
                )
                self._maybe_finalize_elastic_cuda_graph_scale()
                return batch_result

            if not forward_batch.is_prefill_only:
                uncommitted_output_ids = None
                if self._samples_behind_barrier(batch, forward_batch):
                    pending_output_ids = self.sampling_barrier()
                    if forward_batch.sampling_info.facts.custom_logit_processor:
                        uncommitted_output_ids = [
                            pending_output_ids.get(req, []) for req in batch.reqs
                        ]
                # For normal requests, sample the next token ids.
                batch_result.next_token_ids = self.model_runner.sample(
                    logits_output,
                    forward_batch,
                    uncommitted_output_ids=uncommitted_output_ids,
                )
            else:
                # For prefill-only requests, create dummy token IDs on CPU
                # The size should match the batch size (number of sequences), not total tokens
                batch_result.next_token_ids = torch.zeros(
                    len(forward_batch.seq_lens),
                    dtype=torch.long,
                    device=forward_batch.input_ids.device,
                )
                if (
                    forward_batch.return_logprob
                    and logits_output.next_token_logits is not None
                ):
                    # NOTE: Compute logprobs without full sampling
                    self.model_runner.compute_logprobs_only(
                        logits_output, forward_batch
                    )

            self._maybe_finalize_elastic_cuda_graph_scale()
            return batch_result
        else:
            out = self.model_runner.forward(
                forward_batch,
                pp_proxy_tensors=pp_proxy_tensors,
            )
            pp_proxy_tensors, can_run_cuda_graph = out.logits_output, out.can_run_graph
            local_mm_embedding_errors = None
            if has_mm_inputs:
                local_mm_embedding_errors = synchronize_mm_embedding_errors(
                    out.mm_embedding_errors,
                    batch_size,
                    torch.device(self.device),
                    validated_indices,
                )
            mm_embedding_errors = merge_mm_embedding_error_tensors(
                pp_embedding_errors, local_mm_embedding_errors
            )
            if mm_embedding_errors is not None:
                pp_proxy_tensors.tensors[MM_EMBEDDING_ERRORS_KEY] = mm_embedding_errors
            routed_experts_output = merge_relayed_routed_experts(
                output=out.routed_experts_output, relayed=relayed_routed_experts
            )
            if routed_experts_output is not None:
                pp_proxy_tensors[PP_ROUTED_EXPERTS_KEY] = routed_experts_output.topk
            return GenerationBatchResult(
                pp_hidden_states_proxy_tensors=pp_proxy_tensors,
                can_run_cuda_graph=can_run_cuda_graph,
                expert_distribution_metrics=out.expert_distribution_metrics,
                mm_embedding_errors=mm_embedding_errors,
                routed_experts_output=routed_experts_output,
            )
