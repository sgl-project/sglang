from __future__ import annotations

import contextlib
import logging
from typing import TYPE_CHECKING, Any, Callable, Optional

import msgspec
import torch

from sglang.kernels.ops.speculative.topk1 import draft_topk1_argmax_only
from sglang.srt.configs.model_config import get_dsa_mtp_topk_width
from sglang.srt.distributed.device_communicators.vocab_exchange import (
    distributed_argmax,
)
from sglang.srt.environ import envs
from sglang.srt.kv_canary.runner.canary_manager import context_tuple
from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend
from sglang.srt.layers.attention.qwen_sparse_attn_backend import QwenSparseAttnBackend
from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend
from sglang.srt.layers.attention.trtllm_mla_backend import TRTLLMMLABackend
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.graph_memory_usage import measure_graph_capture
from sglang.srt.model_executor.runner import (
    BaseRunner,
    PrefillCudaGraphRunner,
    get_batch_sizes_to_capture,
)
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_exec, get_model, get_parallel, get_spec
from sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner import (
    DraftExtendLogitsOutput,
    EAGLEDraftExtendCudaGraphRunner,
)
from sglang.srt.speculative.eagle_info import EagleDraftExtendInput, EagleDraftInput
from sglang.srt.speculative.eagle_utils import (
    _eagle_prefill_tail_tokens,
    should_split_prefill_draft_extend,
    split_prefill_draft_extend,
)
from sglang.srt.speculative.eagle_worker_common import prepare_for_draft_extend
from sglang.srt.speculative.pp_draft_embedding import (
    resolve_draft_embed_and_head_for_runners,
)
from sglang.srt.speculative.spec_utils import (
    draft_top1_proposal,
    load_token_map,
    renorm_draft_probs,
    sample_draft_proposal,
)
from sglang.srt.utils.async_probe import maybe_detect_inf, maybe_detect_nan
from sglang.srt.utils.common import fast_topk
from sglang.srt.utils.device import (
    is_cpu,
    is_cuda,
    is_hip,
    is_mlu,
    is_musa,
    is_npu,
    is_xpu,
)
from sglang.srt.utils.log_utils import log_info_on_rank0

_is_cpu = is_cpu()
_is_npu = is_npu()
_is_cuda = is_cuda()
_is_musa = is_musa()
_is_hip = is_hip()
_is_mlu = is_mlu()
_is_xpu = is_xpu()

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.managers.utils import GenerationBatchResult
    from sglang.srt.mem_cache.kv.alloc.iteration_ids import Cols, IterationIds
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.eagle_megakernel import EagleDraftRuntime
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


class DSAIndexShareState(msgspec.Struct, frozen=True):
    """Per-runner DSA index-sharing settings derived from the draft hf_config."""

    enabled: bool
    seed_topk_width: Optional[int]
    seed_from_draft_extend: bool


class DraftExtendHost(msgspec.Struct, frozen=True):
    """Graph-capture host contract for EAGLEDraftExtendCudaGraphRunner."""

    draft_runner: Any
    draft_extend_attn_backend: Any
    speculative_algorithm: Any
    topk: int
    hot_token_id: Optional[torch.Tensor]
    draft_runtime: Any
    seed_dsa_topk_from_draft_extend: bool
    dsa_seed_topk_width: Optional[int]
    vocab_shard_draft: bool = False


def init_dsa_index_share_state(
    draft_runner: ModelRunner,
    *,
    topk: int,
) -> DSAIndexShareState:
    hf_config = draft_runner.model_config.hf_config
    # Reuse the first draft step's DSA indexer topk across the rest;
    # topk == 1 only (select_top_k_tokens reorders rows, desyncing indices).
    enabled = bool(
        getattr(hf_config, "index_share_for_mtp_iteration", False) and topk == 1
    )
    # GLM-5.2 MTP IndexShare: seed reused indexer top-k from draft-extend
    # (last verified token), not draft-decode step 0.
    index_topk = getattr(hf_config, "index_topk", None)
    seed_topk_width = (
        get_dsa_mtp_topk_width(hf_config)
        if enabled and index_topk is not None
        else None
    )
    seed_from_draft_extend = enabled and seed_topk_width is not None
    return DSAIndexShareState(
        enabled=enabled,
        seed_topk_width=seed_topk_width,
        seed_from_draft_extend=seed_from_draft_extend,
    )


def select_spec_graph_runner_cls(
    *,
    builtin_runner_cls: Callable[[], Optional[type]],
    oot_runner_cls: Callable[[], Optional[type]],
) -> Optional[type]:
    """Each callable runs only on its own kind of platform; None skips capture."""
    if not current_platform.is_out_of_tree():
        return builtin_runner_cls()
    if not current_platform.capabilities.graph_capture:
        return None
    return oot_runner_cls()


def _select_draft_extend_graph_runner_cls(
    *,
    target_device: str,
    speculative_algorithm: SpeculativeAlgorithm,
    draft_attn_backend: Any,
    draft_extend_attn_backend: Any,
) -> Optional[type]:
    device_to_extend_runner = {
        "xpu": EAGLEDraftExtendCudaGraphRunner,
        "npu": EAGLEDraftExtendCudaGraphRunner,
        "cuda": EAGLEDraftExtendCudaGraphRunner,
        "musa": EAGLEDraftExtendCudaGraphRunner,
        "mlu": EAGLEDraftExtendCudaGraphRunner,
    }
    supports_hip_draft_extend_graph = False
    if _is_hip:
        # Keep imports local so non-HIP environments do not require these.
        # aiter packs draft-extend support into the decode (multi-step)
        # backend; DSV4 exposes it on the draft-extend backend itself.
        from sglang.srt.layers.attention.aiter_backend import (
            AiterMultiStepDraftBackend,
        )
        from sglang.srt.layers.attention.deepseek_v4_backend_hip_radix import (
            DeepseekV4HipRadixBackend,
        )
        from sglang.srt.layers.attention.dsa_backend import (
            DeepseekSparseAttnBackend,
        )

        supports_hip_draft_extend_graph = (
            isinstance(draft_attn_backend, AiterMultiStepDraftBackend)
            or isinstance(draft_extend_attn_backend, DeepseekV4HipRadixBackend)
            or isinstance(draft_extend_attn_backend, DeepseekSparseAttnBackend)
            or isinstance(draft_extend_attn_backend, QwenSparseAttnBackend)
        )

        # The vectorized_5d KV layout shuffles the cache as
        # (block, page, head, dim). A captured draft-extend graph bakes in
        # the capture-time gather length; on replay with a longer prompt the
        # attention reads the live KV offsets, desyncing the page/token
        # mapping and mixing token positions. Fall back to eager draft
        # extend (which re-reads live offsets each call) for this opt-in
        # layout; every other layout keeps the graph.
        if supports_hip_draft_extend_graph and (
            getattr(draft_extend_attn_backend, "kv_cache_is_vectorized_5d", False)
            or any(
                getattr(b, "kv_cache_is_vectorized_5d", False)
                for b in getattr(draft_attn_backend, "attn_backends", [])
            )
        ):
            supports_hip_draft_extend_graph = False

    graph_supported_backend_types = [
        TritonAttnBackend,
        TRTLLMMLABackend,
        TRTLLMHAAttnBackend,
        FlashInferAttnBackend,
        QwenSparseAttnBackend,
    ]
    if _is_mlu:
        from sglang.srt.hardware_backend.mlu.attention.base_backend import (
            MLUAttentionBackend,
        )

        graph_supported_backend_types.append(MLUAttentionBackend)
    if _is_cuda or _is_musa:
        # DSA is CUDA-only; import lazily so non-CUDA builds don't pull in
        # deep_gemm and the rest of the sparse-attention stack at import time.
        from sglang.srt.layers.attention.dsa_backend import (
            DeepseekSparseAttnBackend,
        )

        graph_supported_backend_types.append(DeepseekSparseAttnBackend)
        from sglang.srt.layers.attention.deepseek_v4_backend import (
            DeepseekV4AttnBackend,
        )

        graph_supported_backend_types.append(DeepseekV4AttnBackend)
    if _is_cuda:
        # FlashAttention is CUDA-only here; import lazily so MUSA and NPU
        # builds don't pull sgl_kernel in at import time.
        from sglang.srt.layers.attention.flashattention_backend import (
            FlashAttentionBackend,
        )

        graph_supported_backend_types.append(FlashAttentionBackend)
        # FlashMLA is CUDA-only; import lazily so CPU builds don't pull
        # FlashMLA at import time.
        from sglang.srt.layers.attention.flashmla_backend import FlashMLABackend
        from sglang.srt.layers.attention.sparse_mqa_backend import (
            SparseMqaAttnBackend,
        )

        graph_supported_backend_types.extend((FlashMLABackend, SparseMqaAttnBackend))

    graph_supported_backend = isinstance(
        draft_extend_attn_backend,
        tuple(graph_supported_backend_types),
    )
    supports_builtin_draft_extend_graph = (
        _is_cuda or _is_musa or _is_mlu
    ) and graph_supported_backend
    return select_spec_graph_runner_cls(
        builtin_runner_cls=lambda: (
            device_to_extend_runner[target_device]
            if (
                _is_npu
                or _is_xpu
                or supports_builtin_draft_extend_graph
                or supports_hip_draft_extend_graph
            )
            else None
        ),
        oot_runner_cls=lambda: current_platform.get_speculative_graph_runner_cls(
            algorithm=speculative_algorithm.name, phase="draft_extend"
        ),
    )


def capture_draft_extend_cuda_graph(
    graph_host: DraftExtendHost,
    *,
    target_device: str,
    device: str,
    gpu_id: int,
    draft_attn_backend: Any,
    speculative_num_draft_tokens: int,
    capture_bs: Optional[list[int]] = None,
) -> Optional[BaseRunner]:
    if _is_cpu or check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED):
        return None
    if get_model().model_impl == "mindspore":
        return None
    draft_extend_attn_backend = graph_host.draft_extend_attn_backend
    if (
        not draft_extend_attn_backend
        or envs.SGLANG_DISABLE_DRAFT_EXTEND_CUDA_GRAPH.get()
    ):
        return None

    extend_runner_cls = _select_draft_extend_graph_runner_cls(
        target_device=target_device,
        speculative_algorithm=graph_host.speculative_algorithm,
        draft_attn_backend=draft_attn_backend,
        draft_extend_attn_backend=draft_extend_attn_backend,
    )
    if extend_runner_cls is None:
        return None

    decode_backend = get_exec().graph.cuda_graph_config.decode.backend
    if capture_bs is None:
        capture_bs, _ = get_batch_sizes_to_capture(graph_host.draft_runner)
    with measure_graph_capture("draft_extend", device, gpu_id) as capture:
        log_info_on_rank0(
            logger,
            f"Capture draft extend CUDA graph begin. backend={decode_backend}, "
            f"num_tokens_per_req={speculative_num_draft_tokens}, "
            f"bs={capture_bs}, avail mem={capture.before_mem_gb:.2f} GB",
        )
        # draft_extend is the step's last shared-buffer-reading phase; its
        # read-done event is what the scheduler's WAR barrier waits on.
        runner = extend_runner_cls(graph_host)
    runner.capture_usage = capture.usage
    log_info_on_rank0(
        logger,
        "Capture draft extend CUDA graph end. "
        f"elapsed={capture.usage.time_s:.2f} s, "
        f"mem usage={capture.usage.memory_gb:.2f} GB, "
        f"avail mem={capture.after_mem_gb:.2f} GB.",
    )
    return runner


def ensure_dsa_extend_topk_buf(
    buf: Optional[torch.Tensor],
    *,
    num_tokens: int,
    width: int,
    device: torch.device | str,
) -> torch.Tensor:
    if buf is None or buf.shape[0] < num_tokens:
        buf = torch.full(
            (num_tokens, width),
            -1,
            dtype=torch.int32,
            device=device,
        )
    return buf


def init_draft_token_map(
    speculative_algorithm: SpeculativeAlgorithm,
) -> Optional[torch.Tensor]:
    token_map = get_spec().speculative_token_map
    if token_map is None:
        return None
    if speculative_algorithm.is_eagle3():
        logger.warning(
            "Speculative token map specified, but EAGLE3 models already have this. "
            "Ignoring the specified token map."
        )
        return None
    return load_token_map(token_map)


def bind_shared_draft_embed_and_head(
    *,
    target_worker: TpModelWorker,
    draft_runner: ModelRunner,
    speculative_algorithm: SpeculativeAlgorithm,
    hot_token_id: Optional[torch.Tensor],
) -> tuple[Optional[torch.Tensor], bool]:
    """Bind target embeddings/lm_head onto a single draft runner.

    Returns ``(hot_token_id, draft_lm_head_nvfp4)``.
    """
    from sglang.srt.lora.layers import unwrap_lora_layer

    target_runner = target_worker.model_runner
    embed, head = resolve_draft_embed_and_head_for_runners(target_runner, draft_runner)
    target_lm_head = unwrap_lora_layer(getattr(target_runner.model, "lm_head", None))

    def maybe_share_target_lm_head():
        if (
            target_lm_head is not None
            and hot_token_id is None
            and getattr(draft_runner.model, "hot_token_id", None) is None
            and hasattr(draft_runner.model, "set_lm_head_from_target")
        ):
            draft_runner.model.set_lm_head_from_target(target_lm_head)

    if speculative_algorithm.is_eagle3():
        # Most EAGLE3 models keep their own lm_head; a few (e.g. gpt-oss-120b-Eagle3)
        # share the target's.
        if (
            hasattr(draft_runner.model, "load_lm_head_from_target")
            and draft_runner.model.load_lm_head_from_target
        ):
            draft_runner.model.set_embed_and_head(embed, head)
            maybe_share_target_lm_head()
        else:
            draft_runner.model.set_embed(embed)

        if draft_runner.model.hot_token_id is not None:
            hot_token_id = draft_runner.model.hot_token_id.to(embed.device)
        return hot_token_id, False

    if hot_token_id is not None and head is not None:
        head = head.clone()
        hot_token_id = hot_token_id.to(head.device)
        head.data = head.data[hot_token_id]

    draft_runner.model.set_embed_and_head(embed, head)
    maybe_share_target_lm_head()

    from sglang.srt.speculative.draft_lm_head_nvfp4 import (
        make_nvfp4_draft_lm_head,
        nvfp4_draft_lm_head_applies,
    )

    draft_model = draft_runner.model
    if not nvfp4_draft_lm_head_applies(draft_model.lm_head):
        return hot_token_id, False
    draft_model.lm_head = make_nvfp4_draft_lm_head(
        draft_model.lm_head,
        memory_saver_adapter=draft_runner.memory_saver_adapter,
    )
    return hot_token_id, True


def refresh_nvfp4_draft_lm_head_copy(
    *,
    draft_lm_head_nvfp4: bool,
    draft_runner: Optional[ModelRunner],
    target_worker: TpModelWorker,
    hot_token_id: Optional[torch.Tensor],
) -> None:
    if not draft_lm_head_nvfp4 or draft_runner is None:
        return
    from sglang.srt.speculative.draft_lm_head_nvfp4 import (
        refresh_draft_lm_head_from_target,
    )

    refresh_draft_lm_head_from_target(
        head=draft_runner.model.lm_head,
        target_model=target_worker.model_runner.model,
        hot_token_id=hot_token_id,
    )


def _prefill_graph_max_tokens(graph_runner: Optional[BaseRunner]) -> int:
    """Largest prefill batch this runner captured a graph for; 0 for eager."""
    if isinstance(graph_runner, PrefillCudaGraphRunner):
        return graph_runner.max_num_tokens
    return 0


def can_split_prefill_draft_extend(draft_runner: ModelRunner) -> bool:
    if not _is_cuda:
        return False
    supports_forward_kv_only = getattr(
        draft_runner.model, "supports_forward_kv_only", None
    )
    kv_cache_dtype = draft_runner.kv_cache_dtype
    return (
        supports_forward_kv_only is not None
        and supports_forward_kv_only(kv_cache_dtype=kv_cache_dtype)
        # With an FP8 cache and no prefix, these DSA prefills read fresh KV,
        # while the last-token pass reads the cache; flashmla_auto may pick one.
        and not (
            kv_cache_dtype == torch.float8_e4m3fn
            and get_exec().kernel.dsa_prefill_backend
            in (
                "flashmla_sparse",
                "flashmla_sparse_q8",
                "triton_sparse_mla",
                "flashmla_auto",
            )
        )
        and not get_parallel().attn_dp_enabled
        and not get_parallel().enable_prefill_cp
        # The split is not validated with decode context parallel's KV layout.
        and not get_parallel().dcp_enabled
        # The indexer top-k capturer copies the top-k rows per forward; the KV-only
        # pass computes none. Read the flag: this runs before the capturer exists.
        and not get_exec().features.enable_return_indexer_topk
    )


def _draft_canary_ctx(draft_runner: ModelRunner, forward_batch: ForwardBatch):
    if (c := draft_runner.canary_manager) is None:
        return contextlib.nullcontext()
    return context_tuple(
        c.with_ops_outside_graph(
            single_forward_indices=[0],
            maybe_inaccurate_forward_batch=forward_batch,
        ),
        c.with_active_single_forward_manager(0),
    )


def draft_extend_for_prefill(
    batch: ScheduleBatch,
    *,
    draft_runner: ModelRunner,
    target_worker: TpModelWorker,
    target_hidden_states: torch.Tensor,
    next_token_ids: torch.Tensor,
    speculative_algorithm: SpeculativeAlgorithm,
    topk: int,
    use_fused_draft_sample: bool,
    draft_runtime: EagleDraftRuntime,
    can_split_prefill: bool,
    seed_dsa_topk_from_draft_extend: bool = False,
    get_dsa_extend_topk_buf: Optional[Callable[[int], torch.Tensor]] = None,
    mm_input_embeds: Optional[torch.Tensor] = None,
    iteration_ids: Optional[IterationIds] = None,
) -> EagleDraftInput:
    """Run single-runner draft extend after target prefill to populate draft KV."""
    draft_runtime.note_draft_extend()
    if can_split_prefill and should_split_prefill_draft_extend(
        batch,
        mm_input_embeds=mm_input_embeds,
        draft_prefill_graph_max_tokens=_prefill_graph_max_tokens(
            draft_runner.prefill_cuda_graph_runner
        ),
        target_prefill_graph_max_tokens=_prefill_graph_max_tokens(
            target_worker.model_runner.prefill_cuda_graph_runner
        ),
    ):
        return _draft_extend_for_prefill_split(
            batch,
            draft_runner=draft_runner,
            target_hidden_states=target_hidden_states,
            next_token_ids=next_token_ids,
            speculative_algorithm=speculative_algorithm,
            topk=topk,
            use_fused_draft_sample=use_fused_draft_sample,
            seed_dsa_topk_from_draft_extend=seed_dsa_topk_from_draft_extend,
            get_dsa_extend_topk_buf=get_dsa_extend_topk_buf,
            mm_input_embeds=mm_input_embeds,
            iteration_ids=iteration_ids,
        )

    if not batch.forward_mode.is_idle():
        tail_tokens = _eagle_prefill_tail_tokens(batch, next_token_ids)

        new_input_ids = torch.empty_like(batch.input_ids)
        if mm_input_embeds is not None:
            # Rotate mm embeddings the same way as input_ids: shift left by
            # one per request so they stay aligned with the rotated ids. The
            # last position per request is filled by the draft model's own
            # embed_tokens lookup on next_token_ids (see DeepseekModelNextN).
            rotated_mm = torch.empty_like(mm_input_embeds)
        pt = 0
        for i, extend_len in enumerate(batch.extend_lens):
            input_ids = batch.input_ids[pt : pt + extend_len]
            new_input_ids[pt : pt + extend_len].copy_(
                torch.cat((input_ids[1:], tail_tokens[i].reshape(1)))
            )
            if mm_input_embeds is not None:
                rotated_mm[pt : pt + extend_len - 1].copy_(
                    mm_input_embeds[pt + 1 : pt + extend_len]
                )
            pt += extend_len
        assert pt == batch.input_ids.numel()
        batch.input_ids = new_input_ids
        if mm_input_embeds is not None:
            mm_input_embeds = rotated_mm

    return _run_draft_extend_for_prefill(
        batch,
        draft_runner=draft_runner,
        target_hidden_states=target_hidden_states,
        next_token_ids=next_token_ids,
        speculative_algorithm=speculative_algorithm,
        topk=topk,
        use_fused_draft_sample=use_fused_draft_sample,
        seed_dsa_topk_from_draft_extend=seed_dsa_topk_from_draft_extend,
        get_dsa_extend_topk_buf=get_dsa_extend_topk_buf,
        mm_input_embeds=mm_input_embeds,
        iteration_ids=iteration_ids,
    )


def _draft_extend_for_prefill_split(
    batch: ScheduleBatch,
    *,
    draft_runner: ModelRunner,
    target_hidden_states: torch.Tensor,
    next_token_ids: torch.Tensor,
    speculative_algorithm: SpeculativeAlgorithm,
    topk: int,
    use_fused_draft_sample: bool,
    seed_dsa_topk_from_draft_extend: bool = False,
    get_dsa_extend_topk_buf: Optional[Callable[[int], torch.Tensor]] = None,
    mm_input_embeds: Optional[torch.Tensor],
    iteration_ids: Optional[IterationIds],
) -> EagleDraftInput:
    """Write the draft KV of every request's tokens but its last without attention
    or MoE, then run the full draft layer on the last tokens."""
    tail_tokens = _eagle_prefill_tail_tokens(batch, next_token_ids)
    kv_batch, last_batch, kv_rows, last_rows = split_prefill_draft_extend(
        batch, tail_tokens=tail_tokens
    )

    kv_batch.spec_info = EagleDraftExtendInput(
        hidden_states=target_hidden_states[kv_rows],
        num_tokens_per_req=1,
        num_tokens_for_logprob_per_req=1,
        kv_only=True,
    )
    forward_batch = ForwardBatch.init_new(
        kv_batch,
        draft_runner,
        capture_hidden_mode=CaptureHiddenMode.NULL,
        return_hidden_states_before_norm=False,
        iteration_ids=iteration_ids,
        write_cols=None if iteration_ids is None else kv_rows,
    )
    if mm_input_embeds is not None:
        forward_batch.mm_input_embeds = mm_input_embeds[kv_rows + 1]
    with _draft_canary_ctx(draft_runner, forward_batch):
        draft_runner.forward(forward_batch)

    # The draft model embeds each last row from its tail token.
    return _run_draft_extend_for_prefill(
        last_batch,
        draft_runner=draft_runner,
        target_hidden_states=target_hidden_states[last_rows],
        next_token_ids=next_token_ids,
        speculative_algorithm=speculative_algorithm,
        topk=topk,
        use_fused_draft_sample=use_fused_draft_sample,
        seed_dsa_topk_from_draft_extend=seed_dsa_topk_from_draft_extend,
        get_dsa_extend_topk_buf=get_dsa_extend_topk_buf,
        mm_input_embeds=(
            None if mm_input_embeds is None else mm_input_embeds[last_rows]
        ),
        iteration_ids=iteration_ids,
        write_cols=None if iteration_ids is None else last_rows,
    )


def _run_draft_extend_for_prefill(
    batch: ScheduleBatch,
    *,
    draft_runner: ModelRunner,
    target_hidden_states: torch.Tensor,
    next_token_ids: torch.Tensor,
    speculative_algorithm: SpeculativeAlgorithm,
    topk: int,
    use_fused_draft_sample: bool,
    seed_dsa_topk_from_draft_extend: bool = False,
    get_dsa_extend_topk_buf: Optional[Callable[[int], torch.Tensor]] = None,
    mm_input_embeds: Optional[torch.Tensor],
    iteration_ids: Optional[IterationIds] = None,
    write_cols: Optional[Cols] = None,
) -> EagleDraftInput:
    batch.spec_info = EagleDraftExtendInput(
        hidden_states=target_hidden_states,
        num_tokens_per_req=1,
        num_tokens_for_logprob_per_req=1,
    )

    capture_hidden_mode = (
        CaptureHiddenMode.NULL
        if speculative_algorithm.is_standalone()
        else CaptureHiddenMode.LAST
    )
    forward_batch = ForwardBatch.init_new(
        batch,
        draft_runner,
        capture_hidden_mode=capture_hidden_mode,
        return_hidden_states_before_norm=False,
        iteration_ids=iteration_ids,
        write_cols=write_cols,
    )
    forward_batch.return_logprob = False
    if mm_input_embeds is not None:
        forward_batch.mm_input_embeds = mm_input_embeds

    # The last-token MTP body is selected only for eager draft prefill.
    if (
        _is_npu
        and envs.SGLANG_OPT_NPU_MTP_KV_ONLY_PREFILL.get()
        and draft_runner.prefill_cuda_graph_runner is None
        and forward_batch.forward_mode == ForwardMode.EXTEND
        and len(forward_batch.input_ids) >= 512
        and draft_runner.lora_manager is None
        and not forward_batch.contains_mm_inputs()
        and forward_batch.input_embeds is None
        and forward_batch.replace_embeds is None
        and mm_input_embeds is None
        and all(length > 0 for length in forward_batch.extend_seq_lens_cpu)
    ):
        supports = getattr(draft_runner.model, "supports_npu_last_token_prefill", None)
        if callable(supports) and supports(kv_cache_dtype=draft_runner.kv_cache_dtype):
            forward_batch._qwen_mtp_last_token_only = True

    # Seed the first draft-decode loop from each request's last prefill
    # position. Gather last-per-req before the copy (prefill can be long).
    seed_from_extend = (
        seed_dsa_topk_from_draft_extend and not forward_batch.forward_mode.is_idle()
    )
    dsa_capture_buf = None
    if seed_from_extend:
        bs = forward_batch.batch_size
        dsa_capture_buf = get_dsa_extend_topk_buf(bs)
        forward_batch.spec_info.dsa_seed_topk_capture = dsa_capture_buf
        forward_batch.spec_info.dsa_seed_topk_select = (
            torch.cumsum(forward_batch.extend_seq_lens, dim=0) - 1
        ).long()

    with _draft_canary_ctx(draft_runner, forward_batch):
        logits_output = draft_runner.forward(forward_batch).logits_output
    maybe_detect_nan(logits_output.next_token_logits, "draft_extend_for_prefill")
    maybe_detect_inf(logits_output.next_token_logits, "draft_extend_for_prefill")

    prefill_dsa_topk = None
    if seed_from_extend:
        prefill_dsa_topk = dsa_capture_buf.clone()

    use_rejection_sampling = get_spec().speculative_use_rejection_sampling
    if use_rejection_sampling and logits_output.next_token_logits.device.type == "mlu":
        from sglang.srt.hardware_backend.mlu.speculative.sampling import (
            sample_draft_proposal as mlu_sample_draft_proposal,
        )

        probs, topk_p, topk_index = mlu_sample_draft_proposal(
            logits_output.next_token_logits,
            batch.sampling_info,
            batch.seq_lens,
            fused=use_fused_draft_sample,
        )
    elif use_rejection_sampling:
        probs, topk_p, topk_index = sample_draft_proposal(
            logits_output.next_token_logits,
            batch.sampling_info.temperatures,
            # Greedy argmax is free in the fused kernel; the stock chain would add a full-vocab one.
            batch.sampling_info.top_ks if use_fused_draft_sample else None,
            sampling_seeds=batch.sampling_info.sampling_seeds,
            positions=batch.seq_lens,
            fused=use_fused_draft_sample,
        )
    else:
        probs = renorm_draft_probs(
            logits_output.next_token_logits, batch.sampling_info, False
        )
        topk_p, topk_index = fast_topk(probs, topk, dim=-1)
    return EagleDraftInput(
        topk_p=topk_p,
        topk_index=topk_index,
        draft_probs=probs if use_rejection_sampling else None,
        hidden_states=logits_output.hidden_states,
        bonus_tokens=next_token_ids,
        num_tokens_per_req=1,
        num_tokens_for_logprob_per_req=1,
        dsa_topk_indices=prefill_dsa_topk,
        cuda_graph_compatible=not (seed_from_extend and prefill_dsa_topk is None),
    )


def draft_extend_for_decode(
    batch: ScheduleBatch,
    batch_result: GenerationBatchResult,
    *,
    draft_runner: ModelRunner,
    cuda_graph_runner_for_draft_extend: Optional[BaseRunner],
    cuda_graph_runner: Optional[BaseRunner] = None,
    speculative_num_draft_tokens: int,
    topk: int,
    device: str,
    plan_stream: Any,
    plan_stream_ctx: Any,
    use_fused_draft_sample: bool,
    draft_runtime: EagleDraftRuntime,
    seed_dsa_topk_from_draft_extend: bool = False,
    get_dsa_extend_topk_buf: Optional[Callable[[int], torch.Tensor]] = None,
    vocab_shard_draft: bool = False,
    iteration_ids: Optional[IterationIds] = None,
) -> None:
    draft_runtime.note_draft_extend()
    # Cast to int64 before entering plan stream to avoid cross-stream
    # synchronization issues with .to() inside the plan stream context.
    if batch_result.prepared_draft_extend_inputs is not None:
        num_correct_drafts, select_index, next_token_ids = (
            batch_result.prepared_draft_extend_inputs
        )
    elif batch_result.accept_lens.is_cuda:
        from sglang.kernels.ops.speculative.eagle import prepare_draft_extend_inputs

        num_correct_drafts, select_index, next_token_ids = prepare_draft_extend_inputs(
            batch_result.accept_lens,
            batch_result.next_token_ids,
            speculative_num_draft_tokens,
        )
    else:
        num_correct_drafts = batch_result.accept_lens - 1
        select_index = (
            torch.arange(
                0,
                len(batch.seq_lens) * speculative_num_draft_tokens,
                speculative_num_draft_tokens,
                device=device,
            )
            + batch_result.accept_lens
            - 1
        )
        next_token_ids = batch_result.next_token_ids.to(torch.int64)

    draft_extend_input = EagleDraftExtendInput(
        hidden_states=batch_result.logits_output.hidden_states,
        # accept_lens includes the bonus token; correct drafts exclude it.
        num_correct_drafts=num_correct_drafts,
        num_accept_tokens=batch_result.accept_lens,
        # Draft-extend fills the whole tree width (num_draft_tokens) per req,
        # not num_steps + 1, so DP MLP-sync padding stays consistent for topk > 1.
        num_tokens_per_req=speculative_num_draft_tokens,
        num_tokens_for_logprob_per_req=speculative_num_draft_tokens,
    )
    if plan_stream:
        plan_stream.wait_stream(torch.get_device_module(device).current_stream())
    with plan_stream_ctx:
        forward_batch = prepare_for_draft_extend(
            draft_extend_input,
            batch,
            next_token_ids,
            speculative_num_draft_tokens,
            draft_runner,
            cuda_graph_runner_for_draft_extend,
            return_hidden_states_before_norm=False,
            iteration_ids=iteration_ids,
        )

    if plan_stream:
        torch.get_device_module(device).current_stream().wait_stream(plan_stream)

    can_run_decode_cuda_graph = (
        cuda_graph_runner_for_draft_extend
        and cuda_graph_runner_for_draft_extend.can_run_graph(forward_batch)
    )

    # Eager path publishes the indexer top-k into a worker buffer (the graph
    # path uses the runner's static buffer). Gathered at select_index below.
    if seed_dsa_topk_from_draft_extend and not can_run_decode_cuda_graph:
        forward_batch.spec_info.dsa_seed_topk_capture = get_dsa_extend_topk_buf(
            forward_batch.input_ids.shape[0]
        )

    with _draft_canary_ctx(draft_runner, forward_batch):
        if can_run_decode_cuda_graph:
            draft_logits_output = cuda_graph_runner_for_draft_extend.execute(
                forward_batch, select_index
            )
        else:
            draft_logits_output = draft_runner.forward(forward_batch).logits_output

    maybe_detect_nan(
        draft_logits_output.next_token_logits,
        f"draft_extend_for_decode (cuda_graph={can_run_decode_cuda_graph})",
    )
    maybe_detect_inf(
        draft_logits_output.next_token_logits,
        f"draft_extend_for_decode (cuda_graph={can_run_decode_cuda_graph})",
    )

    # The replay may also have computed the top-1 proposal and the seed rows
    # (EAGLEDraftExtendCudaGraphRunner.captures_top1); graph-owned, the overlap
    # scheduler copies them right after the forward.
    top1_from_graph = (
        can_run_decode_cuda_graph
        and isinstance(draft_logits_output, DraftExtendLogitsOutput)
        and draft_logits_output.topk_index is not None
    )

    # Gather the per-request last-position indexer top-k as the next loop's
    # seed (select_index already picks the last accepted position per req).
    dsa_seed_topk_indices = None
    if seed_dsa_topk_from_draft_extend and top1_from_graph:
        dsa_seed_topk_indices = draft_logits_output.dsa_seed_topk
    elif seed_dsa_topk_from_draft_extend:
        if can_run_decode_cuda_graph:
            dsa_extend_topk_capture = (
                cuda_graph_runner_for_draft_extend.buffers.dsa_seed_topk_capture
            )
        else:
            dsa_extend_topk_capture = forward_batch.spec_info.dsa_seed_topk_capture
        dst_seed = (
            cuda_graph_runner.buffers.dsa_seed_topk
            if (
                can_run_decode_cuda_graph
                and cuda_graph_runner_for_draft_extend.keep_hidden_in_place
                and cuda_graph_runner is not None
            )
            else None
        )
        if dst_seed is not None and select_index.shape[0] <= dst_seed.shape[0]:
            dsa_seed_topk_indices = dst_seed[: select_index.shape[0]]
            torch.index_select(
                dsa_extend_topk_capture, 0, select_index, out=dsa_seed_topk_indices
            )
        else:
            dsa_seed_topk_indices = dsa_extend_topk_capture[select_index]

    if not can_run_decode_cuda_graph:
        if draft_logits_output.next_token_logits is not None:
            draft_logits_output.next_token_logits = (
                draft_logits_output.next_token_logits[select_index]
            )
        if draft_logits_output.hidden_states is not None:
            draft_logits_output.hidden_states = draft_logits_output.hidden_states[
                select_index
            ]

    def stock_extend_tokens():
        if can_run_decode_cuda_graph and vocab_shard_draft:
            runner = cuda_graph_runner_for_draft_extend
            ret_topk_index = runner.buffers.vocab_shard_topk_index[
                : runner.raw_bs
            ].clone()
            return (
                None,
                torch.ones_like(ret_topk_index, dtype=torch.float32),
                ret_topk_index,
            )
        if get_spec().speculative_use_rejection_sampling:
            if draft_logits_output.next_token_logits.device.type == "mlu":
                from sglang.srt.hardware_backend.mlu.speculative.sampling import (
                    sample_draft_proposal as mlu_sample_draft_proposal,
                )

                return mlu_sample_draft_proposal(
                    draft_logits_output.next_token_logits,
                    batch.sampling_info,
                    batch_result.new_seq_lens,
                    fused=use_fused_draft_sample,
                )
            return sample_draft_proposal(
                draft_logits_output.next_token_logits,
                batch.sampling_info.temperatures,
                batch.sampling_info.top_ks,
                sampling_seeds=batch.sampling_info.sampling_seeds,
                positions=batch_result.new_seq_lens,
                fused=use_fused_draft_sample,
            )
        if topk == 1 and draft_logits_output.next_token_logits_layout is not None:
            ret_topk_index = distributed_argmax(
                draft_logits_output.next_token_logits,
                draft_logits_output.next_token_logits_layout,
            )
            ret_topk_p = torch.ones_like(ret_topk_index, dtype=torch.float32)
        elif topk == 1 and _is_hip:
            ret_topk_p, ret_topk_index = draft_topk1_argmax_only(
                draft_logits_output.next_token_logits
            )
        elif topk == 1:
            # Gated to CUDA: see #26358 -- ROCm's argmax tie-break corrupts
            # MTP draft selection on FP8 logits.
            ret_topk_p, ret_topk_index = draft_top1_proposal(
                draft_logits_output.next_token_logits
            )
        else:
            probs = renorm_draft_probs(
                draft_logits_output.next_token_logits,
                batch.sampling_info,
                get_spec().speculative_use_rejection_sampling,
            )
            ret_topk_p, ret_topk_index = fast_topk(probs, topk, dim=-1)
        return None, ret_topk_p, ret_topk_index

    if top1_from_graph:
        ret_draft_probs, ret_topk_p, ret_topk_index = (
            None,
            draft_logits_output.topk_p,
            draft_logits_output.topk_index,
        )
    else:
        ret_draft_probs, ret_topk_p, ret_topk_index = draft_runtime.extend_tokens(
            runner=cuda_graph_runner_for_draft_extend,
            batch=batch,
            stock=stock_extend_tokens,
            active=can_run_decode_cuda_graph,
        )
    ret_hidden_states = draft_logits_output.hidden_states

    next_draft_input = batch_result.next_draft_input
    (
        next_draft_input.topk_p,
        next_draft_input.topk_index,
        next_draft_input.hidden_states,
    ) = (
        ret_topk_p,
        ret_topk_index,
        ret_hidden_states,
    )
    if get_spec().speculative_use_rejection_sampling:
        next_draft_input.draft_probs = ret_draft_probs
    if seed_dsa_topk_from_draft_extend:
        next_draft_input.dsa_topk_indices = dsa_seed_topk_indices
    next_draft_input.cuda_graph_compatible = not (
        seed_dsa_topk_from_draft_extend and dsa_seed_topk_indices is None
    )
