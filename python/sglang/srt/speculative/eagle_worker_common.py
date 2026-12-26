from __future__ import annotations

import functools
import inspect
import logging
from typing import TYPE_CHECKING, Any, Optional

import torch

from sglang.kernels.ops.speculative.cache_locs import (
    assign_draft_cache_locs_contiguous_func,
)
from sglang.kernels.ops.speculative.eagle import (
    build_chain_tree,
    fill_bonus_tokens_func,
    prepare_draft_extend_layout,
    prepare_draft_extend_lengths,
    prepare_verify_commit_outputs,
)
from sglang.kernels.ops.speculative.spec_tree import TreeMaskMode
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.nvidia.speculative_runtime import (
    STOCK_SPECULATIVE_RUNTIME_HOOKS,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    PPProxyTensors,
    draft_input_position_shift,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.runtime_context import (
    get_exec,
    get_parallel,
    get_schedule,
    mamba_track_grid,
)
from sglang.srt.sampling.host_verify_tree import HostVerifyTree
from sglang.srt.sampling.verify_accept import TreeAccept
from sglang.srt.sampling.verify_rows import VerifyRows
from sglang.srt.speculative.eagle_info import EagleDraftInput, EagleVerifyInput
from sglang.srt.speculative.eagle_post_verify_graphs import EaglePostVerifyGraphs
from sglang.srt.speculative.eagle_utils import (
    build_tree_kernel_efficient,
    compact_verify_max_top_k,
    eagle_prepare_for_verify,
    eagle_sample,
)
from sglang.srt.speculative.spec_utils import (
    commit_mamba_states_after_verify,
    move_accept_tokens_to_target_kvcache,
    record_stream_each,
    record_stream_for_v2_verify,
    simulated_acc_len_generator,
)
from sglang.srt.utils import is_cpu
from sglang.srt.utils.async_probe import maybe_detect_oob
from sglang.srt.utils.device import is_cuda, is_npu

_is_cpu = is_cpu()
_is_cuda = is_cuda()
_is_npu = is_npu()

logger = logging.getLogger(__name__)


def qsa_index_share_requested(hf_config) -> bool:
    """--json-model-override-args writes top-level hf_config attributes, while
    checkpoint configs carry the flag on the nested text_config; read both."""
    text_config = getattr(hf_config, "text_config", hf_config)
    return bool(
        getattr(
            text_config,
            "index_share_for_mtp_iteration",
            getattr(hf_config, "index_share_for_mtp_iteration", False),
        )
    )


def init_eagle_post_verify_graphs(
    target_worker: TpModelWorker,
    *,
    topk: int,
    speculative_runtime_hooks: Any,
) -> tuple[Optional[EaglePostVerifyGraphs], Optional[torch.Generator]]:
    """Build post-verify CUDA graphs and their shared forced-length RNG."""
    # A key is captured at its first rounds, which attention-DP ranks do not reach
    # together, and a capture may end in a collective over the TP group.
    if not _is_cuda or topk != 1 or get_parallel().attn_dp_enabled:
        logger.warning(
            "The EAGLE post-verify graphs are disabled: they need CUDA, a chain "
            "draft (topk 1) and no DP attention"
        )
        return None, None
    # One stream of forced acceptance lengths, from which the post-verify
    # graphs and the eager verify both draw; the global CPU RNG otherwise.
    simulated_acc_len_rng = simulated_acc_len_generator(target_worker.random_seed)
    post_verify_graphs = EaglePostVerifyGraphs(
        target_worker=target_worker,
        simulated_acc_len_rng=simulated_acc_len_rng,
        speculative_runtime_hooks=speculative_runtime_hooks,
    )
    return post_verify_graphs, simulated_acc_len_rng


@functools.cache
def _has_position_shift_param(fn: Any) -> bool:
    try:
        return "position_shift" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


_SHARDED_VERIFY_TARGET_MODEL_CLASSES = frozenset(
    {
        "GlmLoopForConditionalGeneration",
        "Qwen3_5ForCausalLM",
        "Qwen3_5MoeForCausalLM",
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
    }
)

_SHARDED_DRAFT_TOPK1_MODEL_CLASSES = frozenset(
    {
        "GlmLoopForConditionalGenerationNextN",
    }
)


def bind_eagle_draft_sharded_topk1(
    draft_runner: Any,
    *,
    supports_sharded_draft_topk1: bool,
) -> None:
    model = getattr(draft_runner, "model", None)
    if (
        not supports_sharded_draft_topk1
        or model is None
        or type(model).__name__ not in _SHARDED_DRAFT_TOPK1_MODEL_CLASSES
    ):
        return
    from sglang.srt.layers.logits_processor import LogitsProcessor

    processors = [
        module for module in model.modules() if isinstance(module, LogitsProcessor)
    ]
    if len(processors) == 1:
        enable = getattr(processors[0], "enable_sharded_draft_topk1", None)
        if callable(enable):
            enable()


def bind_eagle_runtime_hooks(
    target_worker: Any,
    *,
    supports_sharded_verify: bool,
) -> Any:
    """Bind once after target initialization and before any EAGLE graph capture."""
    # Without a target model there is nothing to bind; the stock hooks apply.
    model = getattr(target_worker.model_runner, "model", None)
    if model is None:
        return STOCK_SPECULATIVE_RUNTIME_HOOKS
    from sglang.srt.kernel_plugins.nvidia.binding import (
        bind_speculative_runtime_hooks,
    )
    from sglang.srt.layers.logits_processor import LogitsProcessor

    hooks = bind_speculative_runtime_hooks(model, STOCK_SPECULATIVE_RUNTIME_HOOKS)

    processors = [
        module for module in model.modules() if isinstance(module, LogitsProcessor)
    ]
    if (
        supports_sharded_verify
        and type(model).__name__ in _SHARDED_VERIFY_TARGET_MODEL_CLASSES
        and len(processors) == 1
    ):
        # Only callers whose post-verify consumer understands the shard marker
        # and validated outer target models opt in. Exact class-name matching
        # deliberately excludes MTP draft models and unvalidated subclasses.
        processors[0].enable_sharded_verify(
            # A provider's local keys; the stock policy declines every
            # temperature row.
            temperature_keys=hooks.local_keys
            is not STOCK_SPECULATIVE_RUNTIME_HOOKS.local_keys
        )
    return hooks


def init_eagle_verify_runtime(
    target_worker: TpModelWorker,
    *,
    topk: int,
    enable_post_verify_graphs: bool,
) -> tuple[Any, Optional[EaglePostVerifyGraphs], Optional[torch.Generator]]:
    hooks = bind_eagle_runtime_hooks(target_worker, supports_sharded_verify=topk == 1)
    if (
        enable_post_verify_graphs
        and envs.SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH.get()
    ):
        post_verify_graphs, simulated_acc_len_rng = init_eagle_post_verify_graphs(
            target_worker,
            topk=topk,
            speculative_runtime_hooks=hooks,
        )
        return hooks, post_verify_graphs, simulated_acc_len_rng
    return hooks, None, None


if TYPE_CHECKING:
    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds
    from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
    from sglang.srt.speculative.eagle_draft_cuda_graph_runner import (
        EAGLEDraftCudaGraphRunner,
    )
    from sglang.srt.speculative.eagle_info import EagleDraftExtendInput


def check_draft_branch_tail_copy(token_to_kv_pool, topk: int, page_size: int) -> None:
    # duplicate_prefix_tail_to_draft_branches addresses slots raw, but DCP-collapsed
    # rows live at loc // dcp_size: the tail page would land in rows the draft never reads.
    if topk > 1 and page_size > 1 and token_to_kv_pool.rows_are_dcp_collapsed:
        raise ValueError(
            "--speculative-eagle-topk > 1 with --page-size > 1 does not support "
            "a draft KV pool with DCP-collapsed rows; run with "
            "--speculative-eagle-topk 1."
        )


def build_topk1_chain_buffers(
    *,
    topk: int,
    num_steps: int,
    num_draft_tokens: int,
    device: torch.device | str,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    # For topk=1 the tree is a runtime-invariant chain; callers must
    # rebuild after any change to num_steps / num_draft_tokens.
    if topk != 1:
        return None, None
    # _override_worker_state can set both directly, bypassing the hook that
    # pins this relation; the fast path is only valid when it holds.
    assert num_draft_tokens == num_steps + 1, (
        "topk=1 requires speculative_num_draft_tokens == speculative_num_steps + 1, "
        f"got {num_draft_tokens} and {num_steps}"
    )
    decode_max_bs = (
        get_exec().graph.cuda_graph_config.decode.max_bs
        if get_exec().graph.cuda_graph_config is not None
        else None
    )
    max_bs = max(
        decode_max_bs or 0,
        get_schedule().max_running_requests or 0,
        1,
    )
    # A single-step chain has no parent entries (slow path drops the last
    # step). repeat (not expand): the kernel reads these as contiguous.
    parent_width = num_steps if num_steps > 1 else 0
    parents_prealloc = torch.arange(
        -1, parent_width - 1, dtype=torch.long, device=device
    ).repeat(max_bs, 1)
    score_indices_prealloc = torch.arange(
        num_steps, dtype=torch.long, device=device
    ).repeat(max_bs, 1)
    return parents_prealloc, score_indices_prealloc


def duplicate_prefix_tail_to_draft_branches(
    token_to_kv_pool,
    rows: torch.Tensor,
    prefix_base: torch.Tensor,
    last_page: torch.Tensor,
    num_new_pages: torch.Tensor,
    topk: int,
    page_size: int,
) -> None:
    """Copy the prefix partial-tail page into each branch's first-page holes (page>1 + topk>1).

    The draft-decode expand pass reads each branch's own draft page by block id
    (cache_loc // page_size), so branch b>=1's hole slots [0, last_page) must hold the
    real prefix tail (branch 0's first page already is it). Mirrors V1 #7725.
    """
    if topk <= 1:
        return
    bs = rows.shape[0]
    page_off = torch.arange(page_size, device=rows.device, dtype=torch.int64)
    branches = torch.arange(1, topk, device=rows.device, dtype=torch.int64).view(
        1, topk - 1, 1
    )
    # Source: the prefix tail page [prefix_base, prefix_base + page_size), one per branch.
    src_pos = (prefix_base.view(bs, 1, 1) + page_off.view(1, 1, page_size)).expand(
        bs, topk - 1, page_size
    )
    # Target: branch b's first page [prefix_base + b*num_new_pages*page, + page_size).
    tgt_pos = (
        prefix_base.view(bs, 1, 1)
        + branches * (num_new_pages.view(bs, 1, 1) * page_size)
        + page_off.view(1, 1, page_size)
    )
    # Only [0, last_page) holds real prefix KV; [last_page, page_size) are the branch's
    # own draft slots and must not be overwritten.
    vmask = (page_off.view(1, 1, page_size) < last_page.view(bs, 1, 1)).expand(
        bs, topk - 1, page_size
    )
    src_slots = torch.gather(rows, 1, src_pos.reshape(bs, -1)).reshape(
        bs, topk - 1, page_size
    )[vmask]
    tgt_slots = torch.gather(rows, 1, tgt_pos.reshape(bs, -1)).reshape(
        bs, topk - 1, page_size
    )[vmask]
    if src_slots.numel() > 0:
        token_to_kv_pool.move_kv_cache(tgt_slots, src_slots)


def init_draft_extend_metadata(
    forward_batch: ForwardBatch, backend: AttentionBackend
) -> None:
    """Plan eager draft extend before DP padding, including any wrapper sidecars."""
    backend.init_forward_metadata(forward_batch)
    if is_npu():
        # NPU rebuilds the block table in the post-padding forward.
        return

    # A wrapper can own per-token metadata independently of SWA write locations.
    # Keep DSA's pre-pad indexer schedule intact (#27091).
    replan = getattr(backend, "replan_draft_extend_after_padding", False)
    if hasattr(backend, "resolve"):
        backend = backend.resolve(forward_batch.forward_mode)
    forward_batch.mark_forward_metadata_ready(
        replan_equivalent=bool(
            replan or getattr(backend, "use_sliding_window_kv_pool", False)
        )
    )


def prepare_for_draft_extend(
    draft_extend_input: EagleDraftExtendInput,
    batch: ScheduleBatch,
    predict: torch.Tensor,
    num_draft_tokens: int,
    draft_model_runner: Any,
    cuda_graph_runner: Any,
    *,
    return_hidden_states_before_norm: bool,
    widened_out_cache_loc: Optional[torch.Tensor] = None,
    widened_positions: Optional[torch.Tensor] = None,
    iteration_ids: Optional[IterationIds] = None,
):
    """``iteration_ids``: the iteration's plan, whose window the draft extend
    writes again (the verify window); a widened window plans its own."""
    bs = len(batch.seq_lens)
    # Optional window widening (num_front_tokens=0 -> off): prepend that many
    # rows below the boundary. Locs/positions arrive precomputed; token/hidden
    # buffers are zeroed placeholders the caller fills after the plan-stream join.
    num_front_tokens = draft_extend_input.num_front_tokens
    widen = num_front_tokens > 0 and not batch.forward_mode.is_idle()
    front_offset = num_front_tokens if widen else 0
    num_window_tokens = num_draft_tokens + front_offset
    extend_num_tokens = bs * num_window_tokens
    # When seq_lens_cpu is absent, stay on GPU-only path -- no .tolist()/.cpu().
    gpu_only = batch.seq_lens_cpu is None

    batch.spec_info = draft_extend_input
    # Do NOT cast predict dtype here. The caller (e.g., _draft_extend_for_decode)
    # may run this under a plan stream; casting inside the plan stream creates a
    # cross-stream dependency that can lead to data races and break MTP acceptance.
    # The caller should cast to int64 before entering the plan stream context.
    if widen:
        assert widened_out_cache_loc is not None and widened_positions is not None
        batch.input_ids = predict.new_zeros((extend_num_tokens,))
        batch.out_cache_loc = widened_out_cache_loc
        # init_new adopts spec_info.positions when present.
        draft_extend_input.positions = widened_positions
        # Placeholder for the widened hidden window, filled by the worker.
        if draft_extend_input.hidden_states is not None:
            draft_extend_input.hidden_states = (
                draft_extend_input.hidden_states.new_empty(
                    (extend_num_tokens, draft_extend_input.hidden_states.shape[1])
                )
            )
    else:
        batch.input_ids = predict
    maybe_detect_oob(
        batch.input_ids,
        0,
        batch.model_config.vocab_size,
        "v2 prepare_for_draft_extend input_ids",
    )
    # init_new requires both list or both Tensor;
    # gpu_only emits device tensors to skip H2D.
    fused_lengths = gpu_only and batch.seq_lens.is_cuda
    extend_position_info = None
    draft_extend_mode = (
        ForwardMode.IDLE
        if batch.forward_mode.is_idle()
        else ForwardMode.DRAFT_EXTEND_V2
    )
    extend_pos_shift = 0
    has_ext_pos_shift = False
    if fused_lengths and not widen and draft_extend_input.positions is None:
        extend_pos_shift = draft_input_position_shift(
            draft_model_runner, draft_extend_mode
        )
        has_ext_pos_shift = _has_position_shift_param(prepare_draft_extend_layout)
        ext_kwargs = {"position_shift": extend_pos_shift} if has_ext_pos_shift else {}
        batch.prefix_lens, batch.extend_lens, post_seq_lens, extend_position_info = (
            prepare_draft_extend_layout(
                batch.seq_lens,
                num_draft_tokens,
                draft_model_runner.model_config.model_is_mrope
                and all(x is None for x in batch.multimodal_inputs),
                **ext_kwargs,
            )
        )
    elif fused_lengths:
        batch.prefix_lens, batch.extend_lens, post_seq_lens = (
            prepare_draft_extend_lengths(batch.seq_lens, num_draft_tokens, front_offset)
        )
    elif gpu_only:
        batch.prefix_lens = (batch.seq_lens - front_offset).clamp(min=0).to(torch.int32)
        batch.extend_lens = torch.full(
            (bs,), num_window_tokens, dtype=torch.int32, device=batch.seq_lens.device
        )
    else:
        batch.prefix_lens = [
            max(int(x) - front_offset, 0) for x in batch.seq_lens_cpu.tolist()
        ]
        batch.extend_lens = [num_window_tokens] * bs
    batch.extend_num_tokens = extend_num_tokens
    capture_mode = (
        CaptureHiddenMode.NULL
        if draft_model_runner.spec_algorithm.is_standalone()
        else CaptureHiddenMode.FULL
    )
    batch.forward_mode = draft_extend_mode
    forward_batch = ForwardBatch.init_new(
        batch,
        draft_model_runner,
        capture_hidden_mode=capture_mode,
        return_hidden_states_before_norm=return_hidden_states_before_norm,
        extend_position_info=extend_position_info,
        draft_position_shift_applied=extend_position_info is not None
        and extend_pos_shift != 0
        and has_ext_pos_shift,
        iteration_ids=None if widen else iteration_ids,
    )
    # Forward sees post-write length (draft extend writes num_draft_tokens
    # slots); mutation stays on forward_batch to preserve SB.seq_lens.
    forward_batch.seq_lens = (
        post_seq_lens if fused_lengths else forward_batch.seq_lens + num_draft_tokens
    )
    if not gpu_only:
        forward_batch.seq_lens_cpu = forward_batch.seq_lens_cpu + num_draft_tokens
        forward_batch.seq_lens_sum = int(forward_batch.seq_lens_cpu.sum())
    else:
        # Supply CPU mirror (extend_seq_lens are all num_window_tokens) so
        # backend max() reads from list without a per-iter D2H sync.
        forward_batch.extend_seq_lens_cpu = [num_window_tokens] * bs
    can_run_decode_cuda_graph = cuda_graph_runner and cuda_graph_runner.can_run_graph(
        forward_batch
    )
    if not batch.forward_mode.is_idle() and not can_run_decode_cuda_graph:
        init_draft_extend_metadata(forward_batch, draft_model_runner.attn_backend)
    return forward_batch


def prepare_for_draft(
    draft_input: EagleDraftInput,
    req_to_token_pool: ReqToTokenPool,
    batch: ScheduleBatch,
    cuda_graph_runner: Optional[EAGLEDraftCudaGraphRunner],
    draft_model_runner: ModelRunner,
    topk: int,
    num_steps: int,
    *,
    target_translator: Optional[RunnerIds] = None,
    num_draft_tokens: Optional[int] = None,
) -> tuple[ForwardBatch, bool, Optional[IterationIds]]:
    """The draft-decode batch. With ``target_translator``, a chain draft plans
    the iteration's whole write window (the ``num_draft_tokens`` slots past
    ``seq_lens`` that verify and draft extend also write) and writes its first
    ``num_steps`` columns; that plan is returned, else None."""
    prepared_positions = None
    prepared_mrope_positions = None
    draft_pos_shift = 0
    has_draft_pos_shift = False
    iteration_ids = None
    if not batch.forward_mode.is_idle():
        bs = len(batch.seq_lens)

        # Assign cache locations (draft-write targets).
        page_size = batch.token_to_kv_pool_allocator.page_size
        plans_window = (
            target_translator is not None
            and topk == 1
            and num_draft_tokens is not None
            and num_draft_tokens > num_steps
            and not _is_cpu
        )
        # A chain draft's slots lead the iteration's window: gather the whole
        # window in the same launch.
        window_cols = num_draft_tokens if plans_window else num_steps
        if page_size == 1 or topk == 1:
            batch.out_cache_loc = torch.empty(
                (bs * topk * window_cols,),
                dtype=torch.int64,
                device=batch.device,
            )
            if batch.seq_lens.is_cuda and topk == 1:
                prepared_positions = torch.empty_like(batch.seq_lens)
                draft_pos_shift = draft_input_position_shift(
                    draft_model_runner, batch.forward_mode
                )
                if draft_model_runner.model_config.model_is_mrope and all(
                    x is None for x in batch.multimodal_inputs
                ):
                    prepared_mrope_positions = torch.empty(
                        (3, bs), dtype=torch.int64, device=batch.device
                    )
            # TODO(lsyin): align with the default code path
            has_draft_pos_shift = _has_position_shift_param(
                assign_draft_cache_locs_contiguous_func
            )
            draft_kwargs = (
                {"position_shift": draft_pos_shift} if has_draft_pos_shift else {}
            )
            assign_draft_cache_locs_contiguous_func(
                batch.req_pool_indices,
                req_to_token_pool.req_to_token,
                batch.seq_lens,
                batch.out_cache_loc,
                topk,
                window_cols,
                positions=prepared_positions,
                mrope=prepared_mrope_positions,
                **draft_kwargs,
            )
            if plans_window:
                iteration_ids = target_translator.plan(
                    req_pool_indices=batch.req_pool_indices,
                    seq_lens=batch.seq_lens,
                    seq_lens_cpu=batch.seq_lens_cpu,
                    write_virtual=batch.out_cache_loc,
                    read_extent=num_draft_tokens,
                )
        else:
            # page_size > 1 + topk > 1: per-branch page-aligned draft pages.
            # Reduce out_cache_loc from the page-aligned tree region down to the
            # dense draft slots (skip each branch's duplicated prefix-tail slots
            # and trailing padding), matching generate_draft_decode_kv_indices'
            # paged read formula: prefix_base + t*num_new_pages*page + last_page + s.
            # base is batch.seq_lens (== KV-ready committed prefix at draft time;
            # the bonus is the tree root written by verify, not part of [0:seq_lens]).
            rows = req_to_token_pool.req_to_token[batch.req_pool_indices.long()]
            seq_lens = batch.seq_lens.to(torch.int64)
            last_page = seq_lens % page_size
            prefix_base = seq_lens - last_page
            num_new_pages = (last_page + num_steps + page_size - 1) // page_size
            topk_ids = torch.arange(topk, device=rows.device, dtype=torch.int64).view(
                1, topk
            )
            starts = (
                prefix_base.view(bs, 1)
                + topk_ids * (num_new_pages.view(bs, 1) * page_size)
                + last_page.view(bs, 1)
            )
            steps = torch.arange(num_steps, device=rows.device, dtype=torch.int64).view(
                1, 1, num_steps
            )
            pos = (starts.view(bs, topk, 1) + steps).reshape(bs, topk * num_steps)
            batch.out_cache_loc = torch.gather(rows, 1, pos).reshape(-1).contiguous()

            # Each branch's page-aligned region starts with `last_page` hole slots
            # overlapping the prefix tail page; duplicate the real prefix-tail KV
            # into them so whole-page reads stay coherent (see helper docstring).
            duplicate_prefix_tail_to_draft_branches(
                draft_model_runner.token_to_kv_pool,
                rows,
                prefix_base,
                last_page,
                num_new_pages,
                topk,
                page_size,
            )

    # Get a forward batch
    # Actual width of the next draft-decode forward: topk tokens per req.
    draft_input.num_tokens_per_req = topk
    draft_input.num_tokens_for_logprob_per_req = topk
    capture_mode = (
        CaptureHiddenMode.NULL
        if draft_model_runner.spec_algorithm.is_standalone()
        else CaptureHiddenMode.LAST
    )
    draft_input.positions = (
        prepared_positions
        if prepared_positions is not None
        else batch.seq_lens.repeat_interleave(topk, dim=0)
    )
    forward_batch = ForwardBatch.init_new(
        batch,
        draft_model_runner,
        capture_hidden_mode=capture_mode,
        return_hidden_states_before_norm=False,
        spec_mrope_positions=prepared_mrope_positions,
        draft_position_shift_applied=prepared_positions is not None
        and draft_pos_shift != 0
        and has_draft_pos_shift,
        iteration_ids=iteration_ids,
        write_cols=None if iteration_ids is None else slice(0, num_steps),
    )
    can_run_decode_cuda_graph = cuda_graph_runner and cuda_graph_runner.can_run_graph(
        forward_batch
    )
    return forward_batch, can_run_decode_cuda_graph, iteration_ids


def build_eagle_verify_input(
    batch: ScheduleBatch,
    draft_input: EagleDraftInput,
    parent_list: torch.Tensor,
    top_scores_index: torch.Tensor,
    draft_tokens: torch.Tensor,
    draft_probs: Optional[torch.Tensor],
    *,
    target_worker: TpModelWorker,
    topk: int,
    num_steps: int,
    num_draft_tokens: int,
    tree_mask_mode: TreeMaskMode,
    device: str,
    skip_cache_loc: bool = False,
) -> EagleVerifyInput:
    """Shared draft() tail: idle input, tree-mask build, EagleVerifyInput assembly.

    ``draft_probs`` is the caller's source of draft distributions (single-layer
    eagle: this round's draft_forward output; multi-layer eagle: the ones the
    draft input carried).
    Set ``skip_cache_loc`` when the caller supplies the draft's planned verify slots.
    """
    if batch.forward_mode.is_idle():
        return EagleVerifyInput.create_idle_input(
            topk,
            num_steps,
            num_draft_tokens,
            device,
        )

    # Write straight into the backend's buffer when it owns one and this batch
    # fits; an eager batch past the captured max_bs falls back to allocating.
    bs = batch.seq_lens.shape[0]
    target_attn_backend = target_worker.model_runner.attn_backend
    verify_mask = target_attn_backend.verify_mask
    if verify_mask is None:
        tree_mask_buf, mask_mode, fill_mask = None, tree_mask_mode, True
    else:
        mask_mode, fill_mask = verify_mask.mode, verify_mask.is_read
        tree_mask_buf = verify_mask.buffer if verify_mask.fits(bs) else None

    # build_tree_kernel uses seq_lens_sum only to size the (non-preallocated)
    # FULL_MASK tree mask; over-size is safe. Skip per-iter .sum().item() D2H via UB.
    seq_lens_sum = batch.seq_lens_sum
    if seq_lens_sum is None:
        if tree_mask_buf is not None or mask_mode == TreeMaskMode.QLEN_ONLY:
            # Preallocated, or a QLEN_ONLY allocation sized off bs alone.
            seq_lens_sum = 0
        else:
            seq_lens_sum = bs * target_worker.model_runner.req_to_token_pool.row_width

    prepared_out_cache_loc = None
    prepared_mrope_positions = None
    if (
        (batch.seq_lens.is_cuda or batch.seq_lens.device.type == "mlu")
        and topk == 1
        and num_draft_tokens == num_steps + 1
        and draft_tokens.shape == (bs, num_steps)
        and mask_mode == TreeMaskMode.QLEN_ONLY
    ):
        tree_outputs = build_chain_tree(
            draft_input.bonus_tokens,
            draft_tokens,
            batch.seq_lens,
            tree_mask_buf,
            req_pool_indices=batch.req_pool_indices,
            req_to_token=(
                None if skip_cache_loc else batch.req_to_token_pool.req_to_token
            ),
            with_mrope=target_worker.model_runner.model_config.model_is_mrope
            and all(x is None for x in batch.multimodal_inputs),
        )
        prepared_out_cache_loc, prepared_mrope_positions = tree_outputs[6:]
        tree_outputs = tree_outputs[:6]
    else:
        tree_outputs = build_tree_kernel_efficient(
            draft_input.bonus_tokens,
            parent_list,
            top_scores_index,
            draft_tokens,
            batch.seq_lens,
            seq_lens_sum,
            topk,
            num_steps,
            num_draft_tokens,
            mask_mode,
            tree_mask_buf,
            fill_prefix_mask=fill_mask,
        )
    (
        tree_mask,
        position,
        retrieve_index,
        retrieve_next_token,
        retrieve_next_sibling,
        draft_tokens,
    ) = tree_outputs

    return EagleVerifyInput(
        draft_token=draft_tokens,
        custom_mask=tree_mask,
        positions=position,
        retrieve_index=retrieve_index,
        retrieve_next_token=retrieve_next_token,
        retrieve_next_sibling=retrieve_next_sibling,
        retrieve_cum_len=None,
        spec_steps=num_steps,
        topk=topk,
        draft_token_num=num_draft_tokens,
        capture_hidden_mode=None,
        seq_lens_sum=None,
        seq_lens_cpu=None,
        draft_probs=draft_probs,
        prepared_out_cache_loc=prepared_out_cache_loc,
        prepared_mrope_positions=prepared_mrope_positions,
    )


def build_trivial_verify_input(
    batch: ScheduleBatch,
    *,
    attn_backend: Any,
    topk: int,
    device: torch.device | str,
    req_to_token_pool: Optional[ReqToTokenPool] = None,
) -> EagleVerifyInput:
    """Build a 1-node EagleVerifyInput rooted at the previous bonus token.

    Used when ``speculative_num_steps == 0`` to skip drafting while still
    routing through the existing TARGET_VERIFY graph captured at
    ``draft_token_num=1``: the kernel always accepts the root and samples
    one new bonus token from target logits -- functionally a plain decode.
    """
    if batch.forward_mode.is_idle():
        return EagleVerifyInput.create_idle_input(
            topk=topk, spec_steps=0, num_verify_tokens=1, device=device
        )

    draft_input: EagleDraftInput = batch.spec_info
    bs = batch.seq_lens.shape[0]

    retrieve_index = torch.arange(bs, dtype=torch.long, device=device).unsqueeze(1)
    retrieve_next_token = torch.full((bs, 1), -1, dtype=torch.long, device=device)
    retrieve_next_sibling = torch.full((bs, 1), -1, dtype=torch.long, device=device)

    verify_mask = attn_backend.verify_mask
    # Every position in a 1-node tree is visible, so an all-True fill is
    # correct under either layout.
    if verify_mask is not None and verify_mask.fits(bs):
        custom_mask = verify_mask.buffer
        custom_mask.fill_(True)
    else:
        if batch.seq_lens_sum is not None:
            seq_lens_sum = batch.seq_lens_sum
        elif batch.seq_lens_cpu is not None:
            seq_lens_sum = int(batch.seq_lens_cpu.sum())
        else:
            assert req_to_token_pool is not None
            seq_lens_sum = bs * req_to_token_pool.row_width
        custom_mask = torch.ones(seq_lens_sum + bs, dtype=torch.bool, device=device)

    positions = batch.seq_lens.to(torch.int64)

    return EagleVerifyInput(
        # bonus_tokens is int32; both verify kernels take int64 candidates.
        draft_token=draft_input.bonus_tokens.to(torch.int64),
        custom_mask=custom_mask,
        positions=positions,
        retrieve_index=retrieve_index,
        retrieve_next_token=retrieve_next_token,
        retrieve_next_sibling=retrieve_next_sibling,
        retrieve_cum_len=None,
        spec_steps=0,
        topk=topk,
        draft_token_num=1,
        capture_hidden_mode=CaptureHiddenMode.FULL,
        seq_lens_sum=None,
        seq_lens_cpu=None,
    )


def _finalize_accept_tree_path(
    batch: ScheduleBatch,
    accept_index: torch.Tensor,
    accept_lens: torch.Tensor,
    predict: torch.Tensor,
    logits_output: Any,
    bs: int,
    *,
    token_to_kv_pool_allocator: Any,
    num_draft_tokens: int,
) -> torch.Tensor:
    """Tree drafting (topk > 1): move the accepted path -- KV slots, predict,
    hidden_states -- to the contiguous front of each per-req block, which the
    downstream chain-layout code (draft-extend select_index, committed-KV reads)
    assumes. Returns compacted predict; mutates logits_output.hidden_states
    (moved only when present)."""
    move_accept_tokens_to_target_kvcache(
        batch, accept_index, accept_lens - 1, token_to_kv_pool_allocator
    )
    predict = _compact_accept_to_front(
        predict, accept_index, bs, num_draft_tokens=num_draft_tokens
    )
    if logits_output.hidden_states is not None:
        logits_output.hidden_states = _compact_accept_to_front(
            logits_output.hidden_states,
            accept_index,
            bs,
            num_draft_tokens=num_draft_tokens,
        )
    return predict


def _compact_accept_to_front(
    x: torch.Tensor,
    accept_index: torch.Tensor,
    bs: int,
    *,
    num_draft_tokens: int,
) -> torch.Tensor:
    """Gather the accepted tree path to the front of each per-req block.

    ``x`` is node-indexed over the whole tree (``[bs * num_draft_tokens, ...]``),
    ``accept_index`` is ``[bs, spec_steps + 1]`` global node indices (-1 padded).
    Padded entries clamp to node 0 but land past accept_lens (never read);
    trailing unaccepted slots stay and are freed as overshoot.
    """
    nd = num_draft_tokens
    s1 = accept_index.shape[1]  # spec_steps + 1
    safe = accept_index.to(torch.int64).clamp(min=0).reshape(-1)
    gathered = x[safe]
    out = x.clone()
    out.view(bs, nd, *x.shape[1:])[:, :s1] = gathered.view(bs, s1, *x.shape[1:])
    return out


def accept_draft_tree(
    batch: ScheduleBatch,
    logits: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    *,
    watermark: bool,
    verify_input: Any,
    logits_output: Any,
    speculative_runtime_hooks: Any,
    post_verify_graphs: Optional[EaglePostVerifyGraphs] = None,
    uno_target_max_top_k: Optional[int] = None,
    simulated_acc_len_rng: Optional[torch.Generator] = None,
    sparse_bonus_argmax: bool = False,
) -> TreeAccept:
    """eagle_sample, with the runtime hooks' local keys under the NV mega runtime."""
    local_keys = None
    simulated_acc_len = None
    # Custom logit processor rounds keep the forced length drawn on the host, and
    # need no local keys: verify gathers the logits a stage edits.
    if (
        envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get()
        and not sampling_info.facts.custom_logit_processor
    ):
        local_keys = speculative_runtime_hooks.local_keys
        # Without its forced length on the device, eagle_sample would leave the fused
        # chain for the tree kernels and draw the length on the host instead.
        if post_verify_graphs is not None and not batch.forward_mode.is_idle():
            simulated_acc_len = post_verify_graphs.eager_simulated_accept_length(
                max_tree_depth=verify_input.max_tree_depth, device=batch.device
            )
    predict, accept_lens, accept_index = eagle_sample(
        verify_input,
        batch,
        logits_output,
        logits,
        sampling_info,
        watermark=watermark,
        uno_target_max_top_k=uno_target_max_top_k,
        simulated_acc_len=simulated_acc_len,
        simulated_acc_len_rng=simulated_acc_len_rng,
        sparse_bonus_argmax=sparse_bonus_argmax,
        local_keys=local_keys,
    )
    return TreeAccept(
        tokens=predict, accept_lens=accept_lens, accept_index=accept_index
    )


def run_eagle_verify(
    batch: ScheduleBatch,
    *,
    speculative_runtime_hooks: Any,
    target_worker: TpModelWorker,
    req_to_token_pool: ReqToTokenPool,
    token_to_kv_pool_allocator: Any,
    plan_stream: Any,
    plan_stream_ctx: Any,
    topk: int,
    num_draft_tokens: int,
    device: str,
    finalize_tree_path: bool,
    pp_proxy_tensors: Optional[PPProxyTensors] = None,
    sampling_barrier=None,
    uno_target_max_top_k: Optional[int] = None,
    post_verify_graphs: Optional[EaglePostVerifyGraphs] = None,
    simulated_acc_len_rng: Optional[torch.Generator] = None,
    sparse_bonus_argmax: bool = False,
) -> GenerationBatchResult:
    """Shared verify step: target-verify forward, sampling, acceptance bookkeeping.

    The single-layer eagle verify body is the source of truth (superset). One
    switch encodes the multi-layer worker's preserved-verbatim difference:

    - ``finalize_tree_path``: single-layer compacts the accepted tree path to
      the front of each per-req block for topk > 1; multi-layer has never run
      this compaction.
    """
    fwd_stream = torch.get_device_module(device).current_stream()
    verify_input: EagleVerifyInput = batch.spec_info
    record_stream_for_v2_verify(batch, verify_input, fwd_stream)

    bs = len(batch.seq_lens)

    attn_verify_mask = target_worker.model_runner.attn_backend.verify_mask
    verify = target_worker.model_runner.sampling_pipeline.bind_verify(
        batch,
        VerifyRows.tree(
            verify_input,
            full_mask=(
                attn_verify_mask is None
                or attn_verify_mask.mode == TreeMaskMode.FULL_MASK
            ),
        ),
    )

    # Batch 1: Target verify
    # Prepare for target verify in a separate stream
    with plan_stream_ctx:
        if plan_stream is not None:
            # Verify prep copies draft-produced tree metadata on the plan stream,
            # so it must not start before the draft frontier.
            plan_stream.wait_stream(fwd_stream)
        verify_forward_batch, can_run_cuda_graph = eagle_prepare_for_verify(
            verify_input,
            req_to_token_pool,
            batch,
            target_worker,
        )

    # Cover post-prepare rebinds: draft_token, plan_stream-allocated out_cache_loc.
    record_stream_each((batch.input_ids, batch.out_cache_loc), fwd_stream)

    # Correct some buffers due to the overlap plan
    if plan_stream:
        torch.get_device_module(device).current_stream().wait_stream(plan_stream)
        if (
            _is_npu
            and target_worker.model_runner.model_config.model_is_mrope
            and batch.spec_info is not None
            and getattr(batch.spec_info, "positions", None) is not None
            and not batch.forward_mode.is_idle()
        ):
            # mrope_position depends on draft output in default stream and is computed in plan stream,
            # causing errors. Compute it here for correct values.
            verify_forward_batch.compute_spec_mrope_positions(
                target_worker.model_runner, batch
            )

        # Some values such as custom_mask and position depend on the output of draft,
        # so the previous plan step used the wrong values. Here, we need to run the related
        # computation again to update them to the correct values.
        target_worker.model_runner.attn_backend.update_verify_buffers_to_fill_after_draft(
            verify_input,
            (
                target_worker.model_runner.decode_cuda_graph_runner.bs
                if can_run_cuda_graph
                else None
            ),
        )

    # Must stay ahead of the target verify launch below.
    host_tree = (
        HostVerifyTree.from_device(
            verify_input.retrieve_next_token,
            verify_input.retrieve_next_sibling,
            verify_input.draft_token.view(verify_input.retrieve_next_token.shape),
        )
        if verify.needs_host_tree
        else None
    )

    # Run target verify batch in the main compute stream (GPU compute).
    # Metadata init is skipped iff cuda-graph already ran load_batch —
    # eagle_prepare_for_verify marked the batch in exactly that case; the
    # non-cuda-graph path stays unmarked and gets forward_extend's init
    # (post-pad).
    forward_batch_output = target_worker.forward_batch_generation(
        batch=None,
        forward_batch=verify_forward_batch,
        is_verify=True,
        pp_proxy_tensors=pp_proxy_tensors,
    )
    logits_output = forward_batch_output.logits_output

    kvcache = token_to_kv_pool_allocator.get_kvcache()
    clears_c128 = isinstance(kvcache, DeepSeekV4TokenToKVPool)

    logits, sampling_info = verify.adjust(
        logits_output, host_tree=host_tree, barrier=sampling_barrier
    )
    # The post-verify graphs skip the c128 cleanup below. They replay only rounds
    # no stage edits, so commit never cuts their accept.
    post = None
    if post_verify_graphs is not None and not clears_c128:
        post = post_verify_graphs.run(
            batch=batch,
            verify_input=verify_input,
            logits_output=logits_output,
            can_run_cuda_graph=can_run_cuda_graph,
            max_top_k=uno_target_max_top_k,
        )
    if post is not None:
        predict, accept_lens, accept_index, new_seq_lens, bonus_tokens, extend = post
        assert not batch.sampling_info.facts.edits_logits
        accept = verify.commit(
            TreeAccept(
                tokens=predict, accept_lens=accept_lens, accept_index=accept_index
            ),
            logits_output=logits_output,
        )
        predict, accept_lens, accept_index = (
            accept.tokens,
            accept.accept_lens,
            accept.accept_index,
        )
        if (c := target_worker.model_runner.canary_manager) is not None:
            c.on_verify_accept(
                logits_output=logits_output,
                verify_forward_batch=verify_forward_batch,
                predict=predict,
                accept_lens=accept_lens,
                num_draft_tokens=num_draft_tokens,
            )
        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=predict,
            can_run_cuda_graph=can_run_cuda_graph,
            speculative_num_draft_tokens=num_draft_tokens,
            next_draft_input=EagleDraftInput(bonus_tokens=bonus_tokens),
            accept_lens=accept_lens,
            accept_index=accept_index,
            new_seq_lens=new_seq_lens,
            routed_experts_output=forward_batch_output.routed_experts_output,
            indexer_topk_output=forward_batch_output.indexer_topk_output,
            kv_weight_version_record=forward_batch_output.kv_weight_version_record,
            extra_keep_alive_refs=[verify_forward_batch],
            prepared_draft_extend_inputs=extend,
        )

    accept = accept_draft_tree(
        batch,
        logits,
        sampling_info,
        watermark=verify.watermark is not None,
        verify_input=verify_input,
        logits_output=logits_output,
        speculative_runtime_hooks=speculative_runtime_hooks,
        post_verify_graphs=post_verify_graphs,
        uno_target_max_top_k=uno_target_max_top_k,
        simulated_acc_len_rng=simulated_acc_len_rng,
        sparse_bonus_argmax=sparse_bonus_argmax,
    )
    accept = verify.commit(accept, logits_output=logits_output)
    predict, accept_lens, accept_index = (
        accept.tokens,
        accept.accept_lens,
        accept.accept_index,
    )
    fused_commit_outputs = predict.is_cuda and not batch.forward_mode.is_idle()
    prepared_commit_steps = prepared_draft_inputs = None
    if fused_commit_outputs and topk == 1:
        track_interval = (
            mamba_track_grid(batch.tree_cache.page_size)
            if batch.mamba_track_indices is not None
            else 0
        )
        new_seq_lens, bonus_tokens, prepared_commit_steps, prepared_draft_inputs = (
            prepare_verify_commit_outputs(
                predict,
                accept_index,
                accept_lens,
                batch.seq_lens,
                num_draft_tokens=num_draft_tokens,
                mamba_track_interval=track_interval,
            )
        )
    elif fused_commit_outputs:
        new_seq_lens, bonus_tokens = prepare_verify_commit_outputs(
            predict, accept_index, accept_lens, batch.seq_lens
        )
    else:
        new_seq_lens = batch.seq_lens + accept_lens
    if batch.hisparse_coordinator is not None:
        batch.hisparse_coordinator.commit_spec_accept_tokens(
            batch=batch,
            accept_indices=accept_index,
        )
    if clears_c128 and not batch.forward_mode.is_idle():
        kvcache.clear_unaccepted_c128_draft_states(
            batch.req_pool_indices,
            batch.seq_lens,
            accept_lens,
            num_draft_tokens,
        )

    # Update mamba state for hybrid GDN models after verification
    commit_mamba_states_after_verify(
        target_worker,
        batch,
        accept_lens,
        accept_index,
        num_draft_tokens,
        prepared_step_indices=prepared_commit_steps,
    )

    if not fused_commit_outputs and not batch.forward_mode.is_idle():
        accept_tokens = predict[accept_index]
        bonus_tokens = torch.empty_like(accept_lens, dtype=torch.int32)
        # stride = accept_tokens per-req width = accept_index.shape[1]
        # (spec_steps + 1); NOT num_draft_tokens, wrong for topk > 1 trees.
        fill_bonus_tokens_func(
            accept_tokens,
            accept_lens,
            bonus_tokens,
            accept_index.shape[1],
            bs,
        )
    elif batch.forward_mode.is_idle():
        bonus_tokens = torch.empty((0,), device=device, dtype=torch.int32)

    if finalize_tree_path and not batch.forward_mode.is_idle() and topk > 1:
        # topk == 1 needs nothing here: the accepted path is already the front
        # chain, so the whole compaction is an identity transform.
        predict = _finalize_accept_tree_path(
            batch,
            accept_index,
            accept_lens,
            predict,
            logits_output,
            bs,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
            num_draft_tokens=num_draft_tokens,
        )

    if (c := target_worker.model_runner.canary_manager) is not None:
        c.on_verify_accept(
            logits_output=logits_output,
            verify_forward_batch=verify_forward_batch,
            predict=predict,
            accept_lens=accept_lens,
            num_draft_tokens=num_draft_tokens,
        )

    next_draft_input = EagleDraftInput(bonus_tokens=bonus_tokens)

    # verify_forward_batch transitively holds verify-time GPU tensors
    # (draft_token / out_cache_loc / ...) that must outlive the imminent
    # batch.input_ids rebind in prepare_for_draft_extend.
    # Scheduler pins it in batch_record_buf for the 2-iter window.
    return GenerationBatchResult(
        logits_output=logits_output,
        next_token_ids=predict,
        can_run_cuda_graph=can_run_cuda_graph,
        speculative_num_draft_tokens=num_draft_tokens,
        next_draft_input=next_draft_input,
        accept_lens=accept_lens,
        accept_index=accept_index,
        new_seq_lens=new_seq_lens,
        routed_experts_output=forward_batch_output.routed_experts_output,
        indexer_topk_output=forward_batch_output.indexer_topk_output,
        kv_weight_version_record=forward_batch_output.kv_weight_version_record,
        extra_keep_alive_refs=[verify_forward_batch],
        prepared_draft_extend_inputs=prepared_draft_inputs,
    )


def run_eagle_worker_verify(
    worker: Any,
    batch: ScheduleBatch,
    *,
    pp_proxy_tensors: Optional[PPProxyTensors] = None,
    finalize_tree_path: bool = True,
    use_compact_verify: bool = True,
    post_verify_graphs: Optional[EaglePostVerifyGraphs] = None,
    simulated_acc_len_rng: Optional[torch.Generator] = None,
) -> GenerationBatchResult:
    max_top_k = compact_verify_max_top_k(batch) if use_compact_verify else None
    return run_eagle_verify(
        batch,
        speculative_runtime_hooks=worker._speculative_runtime_hooks,
        pp_proxy_tensors=pp_proxy_tensors,
        target_worker=worker.target_worker,
        req_to_token_pool=worker.req_to_token_pool,
        token_to_kv_pool_allocator=worker.token_to_kv_pool_allocator,
        plan_stream=worker.plan_stream,
        plan_stream_ctx=worker.plan_stream_ctx,
        topk=worker.topk,
        num_draft_tokens=worker.speculative_num_draft_tokens,
        device=worker.device,
        finalize_tree_path=finalize_tree_path,
        sampling_barrier=worker.target_worker.sampling_barrier,
        uno_target_max_top_k=max_top_k,
        post_verify_graphs=post_verify_graphs,
        simulated_acc_len_rng=simulated_acc_len_rng,
        sparse_bonus_argmax=max_top_k is not None,
    )
