from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING, Optional, Protocol

import msgspec
import torch

from sglang.srt.arg_groups.choices import (
    DFLASH_MLA_ONLY_DRAFT_BACKENDS,
    DRAFT_ATTENTION_BACKEND_CHOICES,
)
from sglang.srt.configs.load_config import _DEFAULT_LOAD_GROUP, LoadGroup
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.runtime_context import attention_backends, get_platform, get_spec
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.utils import cpu_has_amx_support, is_cpu

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo

logger = logging.getLogger(__name__)


class DraftWorkerBundle(msgspec.Struct, frozen=True):
    draft_worker: TpModelWorker
    draft_model_runner: ModelRunner
    draft_model: torch.nn.Module
    resolved_attention_backend: str


def select_draft_worker_attention_backend(
    *,
    draft_backend: Optional[str],
    fallback_backend: Optional[str],
    algo_label: Optional[str] = None,
    is_xpu: bool,
    is_hip: bool,
    is_cpu: bool = False,
    has_amx: bool = False,
) -> str:
    def _platform_fallback() -> str:
        # FlashInfer is CUDA-only; fall back to triton on XPU and ROCm,
        # and to intel_amx on AMX-capable CPU.
        if is_cpu:
            if has_amx:
                return "intel_amx"
            raise ValueError(
                "Draft worker on CPU requires Intel AMX support "
                "(intel_amx attention backend)."
            )
        if is_xpu or is_hip:
            return "triton"
        return "flashinfer"

    selected = draft_backend if draft_backend is not None else fallback_backend
    if selected is None:
        return _platform_fallback()
    if algo_label == "DFLASH" and selected in DFLASH_MLA_ONLY_DRAFT_BACKENDS:
        return selected
    if selected not in DRAFT_ATTENTION_BACKEND_CHOICES or (
        selected == "intel_amx" and not has_amx
    ):
        fallback = _platform_fallback()
        if algo_label is not None:
            logger.warning(
                "%s draft worker only supports attention_backend in %s for now, "
                "but got %r. Falling back to '%s'.",
                algo_label,
                DRAFT_ATTENTION_BACKEND_CHOICES,
                selected,
                fallback,
            )
        return fallback
    return selected


def resolve_draft_worker_attention_backend(*, algo_label: Optional[str] = None) -> str:
    """The attention backend `build_draft_tp_worker` gives a draft worker when
    the caller names none, from the published leaves.

    `spec.speculative_draft_attention_backend` when the operator named one,
    otherwise the process's prefill backend. Both are resolution's answers, so
    they come from the bags. A backend the draft worker does not support falls
    back to the platform default, with a warning when ``algo_label`` names the
    caller.
    """
    draft_backend = get_spec().speculative_draft_attention_backend
    prefill_backend = None
    if draft_backend is None:
        prefill_backend, _ = attention_backends()
    selected = draft_backend if draft_backend is not None else prefill_backend
    is_cpu_platform = is_cpu()
    has_amx = (
        cpu_has_amx_support() if (is_cpu_platform or selected == "intel_amx") else False
    )
    return select_draft_worker_attention_backend(
        draft_backend=draft_backend,
        fallback_backend=prefill_backend,
        algo_label=algo_label,
        is_xpu=get_platform().is_xpu,
        is_hip=bool(torch.version.hip),
        is_cpu=is_cpu_platform,
        has_amx=has_amx,
    )


def build_draft_tp_worker(
    *,
    server_args: ServerArgs,
    gpu_id: int,
    nccl_port: int,
    target_model_config: ModelConfig,
    algo_label: str,
    attention_backend_override: Optional[str] = None,
    draft_worker_cls: type[TpModelWorker] = TpModelWorker,
    random_seed: Optional[int] = None,
    load_group: LoadGroup = _DEFAULT_LOAD_GROUP,
) -> DraftWorkerBundle:
    # An override names a draft-specific backend the caller has already
    # validated (e.g. a self-drafting architecture); it skips the generic
    # supported-backend fallback below.
    draft_backend = attention_backend_override or (
        resolve_draft_worker_attention_backend(algo_label=algo_label)
    )
    from sglang.srt.configs.model_execution import draft_model_scope

    # These workers' drafts keep the target's MoE runner and all-to-all
    # backend, which their forwards run with too.
    with draft_model_scope():
        draft_worker = draft_worker_cls(
            server_args=server_args,
            gpu_id=gpu_id,
            nccl_port=nccl_port,
            is_draft_worker=True,
            random_seed=random_seed,
            load_group=load_group,
            # The draft runs at absolute target positions.
            context_length=target_model_config.context_len,
            draft_attention_backend=draft_backend,
        )

    draft_model_runner = draft_worker.model_runner
    draft_worker.draft_runner = draft_model_runner

    # DFlash drafts have no vocab; borrow the target's.
    if draft_model_runner.model_config.vocab_size is None:
        draft_model_runner.model_config.vocab_size = target_model_config.vocab_size
    return DraftWorkerBundle(
        draft_worker=draft_worker,
        draft_model_runner=draft_model_runner,
        draft_model=draft_model_runner.model,
        resolved_attention_backend=draft_backend,
    )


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
) -> DFlashVerifyInput:
    return DFlashVerifyInput(
        draft_token=torch.empty((0,), dtype=torch.long, device=device),
        positions=torch.empty((0,), dtype=torch.int64, device=device),
        draft_token_num=int(draft_token_num),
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
