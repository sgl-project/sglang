from __future__ import annotations

import functools
import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Optional, Protocol

import torch

from sglang.srt.arg_groups.choices import (
    DFLASH_MLA_ONLY_DRAFT_BACKENDS,
    DRAFT_ATTENTION_BACKEND_CHOICES,
)
from sglang.srt.configs.load_config import _DEFAULT_LOAD_GROUP, LoadGroup
from sglang.srt.layers.attention.attention_registry import (
    NONCAUSAL_DRAFT_ATTENTION_BACKENDS,
    NonCausalDraftAttention,
)
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.runtime_context import (
    attention_backends,
    get_exec,
    get_memory,
    get_platform,
    get_schedule,
    get_spec,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.kv_cache_configurator import MemoryPoolConfig
    from sglang.srt.mem_cache.memory_pool import KVCache, ReqToTokenPool
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
    from sglang.srt.sampling.sampling_params_pool import SamplingParamsPool

logger = logging.getLogger(__name__)


def select_draft_worker_attention_backend(
    *,
    draft_backend: Optional[str],
    fallback_backend: Optional[str],
    algo_label: Optional[str] = None,
    is_xpu: bool,
    is_hip: bool,
) -> str:
    # FlashInfer is CUDA-only; fall back to triton on XPU and ROCm.
    platform_fallback = "triton" if (is_xpu or is_hip) else "flashinfer"
    selected = draft_backend if draft_backend is not None else fallback_backend
    if selected is None:
        return platform_fallback
    if algo_label == "DFLASH" and selected in DFLASH_MLA_ONLY_DRAFT_BACKENDS:
        return selected
    if selected not in DRAFT_ATTENTION_BACKEND_CHOICES:
        if algo_label is not None:
            logger.warning(
                "%s draft worker only supports attention_backend in %s for now, "
                "but got %r. Falling back to '%s'.",
                algo_label,
                DRAFT_ATTENTION_BACKEND_CHOICES,
                selected,
                platform_fallback,
            )
        return platform_fallback
    return selected


def resolve_draft_worker_attention_backend(*, algo_label: Optional[str] = None) -> str:
    """The attention backend `build_draft_model_runner` gives a draft runner
    when the caller names an `algo_label` without an override, from the
    published leaves.

    `spec.speculative_draft_attention_backend` when the operator named one,
    otherwise the process's prefill backend. Both are resolution's answers, so
    they come from the bags. A backend the draft worker does not support falls
    back to the platform default, with a warning when ``algo_label`` names the
    caller. A backend that declared ``NonCausalDraftAttention`` serves a DSpark
    draft only when named for it, and a named one that cannot run the draft raises.
    """
    draft_backend = get_spec().speculative_draft_attention_backend
    noncausal_draft = NONCAUSAL_DRAFT_ATTENTION_BACKENDS.get(draft_backend)
    if noncausal_draft is not None and _is_dspark() and not _draft_is_compressed_kv():
        reject_reason = _dspark_draft_reject_reason(noncausal_draft)
        if reject_reason is not None:
            raise ValueError(
                f"--speculative-draft-attention-backend {draft_backend} cannot run "
                f"this DSpark draft: {reject_reason}. Pass "
                "--speculative-draft-attention-backend triton instead."
            )
        return draft_backend
    prefill_backend = None
    if draft_backend is None:
        prefill_backend, _ = attention_backends()
    return select_draft_worker_attention_backend(
        draft_backend=draft_backend,
        fallback_backend=prefill_backend,
        algo_label=algo_label,
        is_xpu=get_platform().is_xpu,
        is_hip=bool(torch.version.hip),
    )


def _is_dspark() -> bool:
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    return SpeculativeAlgorithm.from_string(
        get_spec().speculative_algorithm
    ).is_dspark()


def _draft_is_compressed_kv() -> bool:
    from sglang.srt.speculative.dspark_components.dspark_config import (
        draft_uses_compressed_kv_attention,
    )

    return draft_uses_compressed_kv_attention()


def _dspark_draft_reject_reason(
    noncausal_draft: NonCausalDraftAttention,
) -> Optional[str]:
    from sglang.srt.speculative.dspark_components.dspark_config import (
        runtime_draft_attention_traits,
    )

    is_mla, has_sliding_window = runtime_draft_attention_traits()
    return noncausal_draft.reject_reason(
        draft_is_mla=is_mla,
        draft_has_sliding_window=has_sliding_window,
        enable_unified_memory=get_memory().enable_unified_memory,
        enable_deterministic_inference=(
            get_exec().deterministic.enable_deterministic_inference
        ),
    )


def _build_draft_model_config(
    *,
    server_args: ServerArgs,
    target_model_config: ModelConfig,
) -> ModelConfig:
    from sglang.srt.configs.model_config import ModelConfig

    return ModelConfig.from_server_args(
        server_args,
        model_path=get_spec().speculative_draft_model_path,
        model_revision=get_spec().speculative_draft_model_revision,
        is_draft_model=True,
        # The draft runs at absolute target positions.
        context_length=target_model_config.context_len,
    )


def _create_draft_model_runner(
    *,
    model_config: ModelConfig,
    server_args: ServerArgs,
    gpu_id: int,
    nccl_port: int,
    draft_attention_backend: Optional[str] = None,
    draft_model_idx: Optional[int] = None,
    load_group: LoadGroup = _DEFAULT_LOAD_GROUP,
) -> ModelRunner:
    from sglang.srt.model_executor.model_runner import ModelRunner

    return ModelRunner(
        model_config=model_config,
        mem_fraction_static=get_schedule().mem_fraction_static,
        gpu_id=gpu_id,
        nccl_port=nccl_port,
        server_args=server_args,
        is_draft_worker=True,
        draft_attention_backend=draft_attention_backend,
        draft_model_idx=draft_model_idx,
        load_group=load_group,
    )


def build_draft_model_runner(
    *,
    server_args: ServerArgs,
    gpu_id: int,
    nccl_port: int,
    target_model_config: ModelConfig,
    algo_label: Optional[str] = None,
    attention_backend_override: Optional[str] = None,
    load_group: LoadGroup = _DEFAULT_LOAD_GROUP,
) -> ModelRunner:
    # None leaves backend selection to ModelRunner (--speculative-draft-attention-backend
    # or the target's hybrid prefill/decode pair); an override skips algo_label checks.
    if attention_backend_override is not None:
        draft_backend = attention_backend_override
    elif algo_label is not None:
        draft_backend = resolve_draft_worker_attention_backend(algo_label=algo_label)
    else:
        draft_backend = None
    from sglang.srt.configs.model_execution import draft_model_scope

    # Draft construction runs under the draft role's MoE/execution config,
    # matching the scope its captures and forwards run with.
    with draft_model_scope():
        model_config = _build_draft_model_config(
            server_args=server_args,
            target_model_config=target_model_config,
        )
        draft_model_runner = _create_draft_model_runner(
            model_config=model_config,
            server_args=server_args,
            gpu_id=gpu_id,
            nccl_port=nccl_port,
            draft_attention_backend=draft_backend,
            load_group=load_group,
        )

    # DFlash drafts have no vocab; borrow the target's.
    if draft_model_runner.model_config.vocab_size is None:
        draft_model_runner.model_config.vocab_size = target_model_config.vocab_size
    return draft_model_runner


def build_draft_model_runners(
    *,
    num_runners: int,
    server_args: ServerArgs,
    gpu_id: int,
    nccl_port: int,
    target_model_config: ModelConfig,
) -> list[ModelRunner]:
    from sglang.srt.configs.model_execution import draft_model_scope

    with draft_model_scope():
        model_config = _build_draft_model_config(
            server_args=server_args,
            target_model_config=target_model_config,
        )
        return [
            _create_draft_model_runner(
                model_config=model_config,
                server_args=server_args,
                gpu_id=gpu_id,
                nccl_port=nccl_port,
                draft_model_idx=i,
            )
            for i in range(num_runners)
        ]


def alloc_draft_runner_memory_pool(
    runners: ModelRunner | Sequence[ModelRunner],
    *,
    memory_pool_config: Optional[MemoryPoolConfig] = None,
    req_to_token_pool: Optional[ReqToTokenPool] = None,
    token_to_kv_pool_allocator: Optional[BaseTokenToKVPoolAllocator] = None,
    sampling_params_pool: Optional[SamplingParamsPool] = None,
    token_to_kv_pool: Optional[KVCache] = None,
) -> None:
    from sglang.srt.mem_cache.kv_cache_configurator import allocate_runner_memory_pool

    runner_list = runners if isinstance(runners, Sequence) else (runners,)
    if not runner_list:
        return
    first = runner_list[0]
    for i, mr in enumerate(runner_list):
        if req_to_token_pool is not None:
            mr.req_to_token_pool = req_to_token_pool
        resolved_sampling_pool = (
            sampling_params_pool if i == 0 else first.sampling_params_pool
        )
        if resolved_sampling_pool is not None:
            mr.sampling_params_pool = resolved_sampling_pool
        if token_to_kv_pool_allocator is not None:
            mr.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        if token_to_kv_pool is not None:
            mr.token_to_kv_pool = token_to_kv_pool
        mr.bind_memory_pool(allocate_runner_memory_pool(mr, memory_pool_config))

    assert first.max_running_requests > 0, "max_running_request is zero"
    assert (
        min(
            first.model_config.context_len,
            first.effective_logical_max_total_num_tokens,
        )
        > 1
    ), "Memory pool size is too small"


def collect_cuda_graph_runners(runners: ModelRunner | Sequence[ModelRunner]) -> list:
    runner_list = runners if isinstance(runners, Sequence) else (runners,)
    return [
        graph_runner
        for runner in runner_list
        for graph_runner in (
            runner.prefill_cuda_graph_runner,
            runner.decode_cuda_graph_runner,
        )
    ]


@functools.lru_cache(maxsize=64)
def _zero_width_relay_fields(
    bs: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # Zero-width (no elements): nothing can be written into them, so one set per
    # (bs, device) serves every step's draft input.
    return (
        torch.empty((bs, 0), device=device, dtype=torch.float32),
        torch.empty((bs, 0), device=device, dtype=torch.int64),
        torch.empty((bs, 0), device=device, dtype=torch.float16),
    )


def make_draft_input_v2(
    *,
    bonus_tokens: torch.Tensor,
    new_seq_lens: torch.Tensor,
) -> DFlashDraftInputV2:
    bs = int(new_seq_lens.numel())
    topk_p, topk_index, hidden_states = _zero_width_relay_fields(
        bs, bonus_tokens.device
    )
    return DFlashDraftInputV2(
        topk_p=topk_p,
        topk_index=topk_index,
        bonus_tokens=bonus_tokens.to(dtype=torch.int64),
        new_seq_lens=new_seq_lens.to(dtype=torch.int64),
        hidden_states=hidden_states,
    )


def make_draft_block_spec_info(
    *,
    draft_token_num: int,
    device: torch.device,
    draft_context_window_size: Optional[int] = None,
) -> DFlashVerifyInput:
    return DFlashVerifyInput(
        draft_token=torch.empty((0,), dtype=torch.long, device=device),
        positions=torch.empty((0,), dtype=torch.int64, device=device),
        draft_token_num=int(draft_token_num),
        draft_context_window_size=draft_context_window_size,
        custom_mask=None,
        capture_hidden_mode=CaptureHiddenMode.NULL,
    )


class DraftSampler(Protocol):
    """A draft sampler run as the draft cuda graph's tail."""

    def prepare_step(self, *, bs: int, sampling_info: SamplingBatchInfo) -> None:
        """Called before each draft forward, graph or eager: sets what the replay
        reads from outside the batch's slots."""

    def __call__(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        req_pool_indices: torch.Tensor,
    ) -> None:
        """The graph's tail. At capture, ``req_pool_indices`` is the graph's
        buffer, which each replay fills."""


def make_draft_sampler_capture_hook(draft_sampler: DraftSampler):

    def capture_hook(runner, out, forward_batch, num_tokens):
        del runner, num_tokens
        if not isinstance(out, LogitsProcessorOutput) or out.hidden_states is None:
            raise RuntimeError(
                "draft sampler set but the draft forward has no "
                "hidden_states to capture into the graph."
            )
        draft_sampler(
            out.hidden_states, forward_batch.input_ids, forward_batch.req_pool_indices
        )

    return capture_hook


def build_block_pos_offsets(*, length: int, device: torch.device) -> torch.Tensor:
    return torch.arange(int(length), device=device, dtype=torch.int64)
