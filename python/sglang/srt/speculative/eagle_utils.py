from __future__ import annotations

import copy
import logging
import math
from contextlib import contextmanager
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, List, Optional, Tuple

import torch

from sglang.kernels.ops.sampling import argmax as sampling_argmax
from sglang.kernels.ops.sampling import softmax as sampling_softmax
from sglang.kernels.ops.speculative.spec_tree import (
    TreeMaskMode,
    build_tree_kernel_efficient_func,
    verify_tree_greedy_func,
)
from sglang.kernels.ops.speculative.verify_sampling import (
    chain_speculative_sampling_triton,
    tree_speculative_sampling_target_only,
)
from sglang.kernels.plugin_kernels.nvidia.spec import ShardedLogitsView
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.dsv4.dsv4_common_hooks import (
    maybe_build_dsv4_verify_bundle,
)
from sglang.srt.layers.sampling_renorm import (
    min_p_renorm_prob,
    top_k_renorm_prob,
    top_p_renorm_prob,
)
from sglang.srt.mem_cache.allocation import alloc_for_spec_decode
from sglang.srt.mem_cache.allocation_sizing import decode_alloc_targets
from sglang.srt.runtime_context import get_exec, get_spec
from sglang.srt.speculative.sharded_verify import (
    VocabShard,
    key_splits,
    reduce_sharded_token_keys,
    sampling_allows_vocab_shards,
    sharded_target_tokens,
    spec_allows_vocab_shards,
)
from sglang.srt.utils import (
    is_cpu,
    is_cuda,
    is_hip,
    is_npu,
    is_xpu,
)
from sglang.srt.utils.async_probe import maybe_detect_nan, maybe_detect_oob
from sglang.srt.utils.device import is_pin_memory_available

if TYPE_CHECKING:
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
    from sglang.srt.sampling.sampling_pipeline import VerifyStep
    from sglang.srt.speculative.eagle_info import EagleVerifyInput

_is_cuda = is_cuda()
_is_hip = is_hip()
_is_npu = is_npu()
_is_xpu = is_xpu()
_is_cpu = is_cpu()
_COMPACT_VERIFY_SAMPLING = envs.SGLANG_OPT_SPEC_COMPACT_VERIFY_SAMPLING.get()
_PACKED_VERIFY_BCAST = envs.SGLANG_OPT_SPEC_PACKED_VERIFY_BCAST.get()

LocalKeysFn = Callable[[Any], Optional[torch.Tensor]]

logger = logging.getLogger(__name__)


class SpecSamplingOpError(RuntimeError):
    """A speculative verify sampling op failed (e.g. a flashinfer JIT build).

    Raised in place of the raw error so the scheduler can abort only the
    affected batch's requests instead of the whole server process
    (sglang#43412).
    """


# Set once a flashinfer verify-renorm failure has been observed in this
# process. flashinfer does not cache failed JIT builds, so without this flag
# every subsequent non-greedy verify batch would re-run the failing compile
# under the flashinfer filelock. Later batches either fail fast (default) or
# degrade to the in-tree triton renorm (--speculative-sampling-renorm-fallback).
_verify_sampling_ops_failed = False


def mark_verify_sampling_ops_failed():
    """Record that the flashinfer verify sampling ops failed in this process."""
    global _verify_sampling_ops_failed
    _verify_sampling_ops_failed = True


def verify_sampling_ops_failed() -> bool:
    return _verify_sampling_ops_failed


def _triton_renorm_impls():
    # Same names, same contract: dflash_utils.py aliases these too.
    from sglang.kernels.ops.sampling.renorm_triton import (
        top_k_renorm_probs_triton,
        top_p_renorm_probs_triton,
    )

    return top_k_renorm_probs_triton, top_p_renorm_probs_triton


def resolve_verify_renorm_impls():
    """Pick the renorm kernels for the non-greedy verify path.

    The sglang.srt.layers.sampling_renorm policy wrappers are the default
    (deterministic flashinfer variants whenever more than one rank samples
    the same batch; per-platform fast kernels otherwise), but a pytorch
    sampling backend or an armed fallback (after a flashinfer JIT failure)
    routes to the in-tree triton renorm kernels instead — the same kernels
    HIP already uses, so the degraded path introduces no new numerics
    (sglang#43412).
    """
    if _is_hip:
        return _triton_renorm_impls()
    if _is_cuda:
        degrade = get_exec().kernel.sampling_backend == "pytorch" or (
            _verify_sampling_ops_failed
            and get_spec().speculative_sampling_renorm_fallback
        )
        if degrade:
            return _triton_renorm_impls()
        # After a failure without the fallback flag, still resolve the
        # sglang.srt.layers.sampling_renorm policy wrappers here: the
        # fail-fast lives in _renorm_verify_probs, which only raises for
        # batches that actually need renorm (temperature-only batches stay
        # servable). The wrappers pick the deterministic flashinfer
        # variants whenever more than one rank samples the same batch and
        # the per-platform fast kernels otherwise; they still JIT-compile
        # flashinfer underneath on CUDA, so the startup warm-up and the
        # failure containment stay load-bearing.
        return top_k_renorm_prob, top_p_renorm_prob
    # Other non-NPU devices: the same policy wrappers already route to the
    # per-platform kernels (sgl_kernel on MUSA/XPU). NPU imports its own
    # renorm in the caller.
    return top_k_renorm_prob, top_p_renorm_prob


def _renorm_verify_probs(
    target_probs,
    sampling_info,
    verify_input,
    top_k_renorm_prob,
    top_p_renorm_prob,
):
    """Apply top-p / top-k renorm to the verify target probs.

    The renorm math is _apply_joint_top_k_top_p, shared with the rest of the
    file. flashinfer JIT-compiles these ops on first use; a compile failure (e.g.
    the bundled-cccl vs pip-toolkit header mismatch in sglang#43412) must
    fail these requests, not the server. On failure the backend is marked
    failed; with --speculative-sampling-renorm-fallback the renorm is retried
    on the in-tree triton kernels, otherwise SpecSamplingOpError is raised
    for the scheduler to convert into per-request aborts.
    """
    global _verify_sampling_ops_failed

    renorm_input = target_probs
    # min_p renorm is a plain tensor op; only top-k / top-p can JIT-compile.
    need_renorm = sampling_info.facts.need_top_k or sampling_info.facts.need_top_p
    if (
        need_renorm
        and _verify_sampling_ops_failed
        and not get_spec().speculative_sampling_renorm_fallback
    ):
        # Fail fast instead of re-running the failing JIT build on every
        # request (flashinfer does not cache failed builds). Only batches
        # that actually renorm fail; temperature-only batches stay servable.
        raise SpecSamplingOpError(
            "The flashinfer verify sampling ops previously failed in "
            "this process; aborting without retrying the compile. Set "
            "--sampling-backend pytorch or "
            "--speculative-sampling-renorm-fallback to serve non-greedy "
            "speculative traffic without flashinfer."
        )
    try:
        # The renorm math itself is shared with the rest of the file: top-p
        # applied to the original distribution before the top-k renorm.
        return _apply_joint_top_k_top_p(
            target_probs,
            sampling_info,
            verify_input.draft_token_num,
            top_k_renorm_prob,
            top_p_renorm_prob,
        )
    except torch.cuda.OutOfMemoryError:
        # Memory pressure is not a backend/JIT failure: do not poison the
        # failed-backend flag (a retry after the OOM passes would succeed),
        # and keep the pre-existing crash semantics for OOM.
        raise
    except (RuntimeError, FileNotFoundError) as e:
        _verify_sampling_ops_failed = True
        if get_spec().speculative_sampling_renorm_fallback:
            logger.warning(
                "flashinfer verify renorm failed; degrading to the in-tree "
                "triton renorm for the rest of this process (%s)",
                e,
            )
            top_k_renorm_prob, top_p_renorm_prob = _triton_renorm_impls()
            try:
                return _apply_joint_top_k_top_p(
                    renorm_input,
                    sampling_info,
                    verify_input.draft_token_num,
                    top_k_renorm_prob,
                    top_p_renorm_prob,
                )
            except torch.cuda.OutOfMemoryError:
                raise
            except (RuntimeError, FileNotFoundError) as fallback_error:
                raise SpecSamplingOpError(
                    "The speculative verify sampling op failed on both the "
                    "flashinfer and the triton fallback kernels. Greedy and "
                    "non-speculative requests are unaffected. Original "
                    f"fallback error: {fallback_error}",
                ) from fallback_error
        raise SpecSamplingOpError(
            "The speculative verify sampling op failed to build or launch "
            "(flashinfer JIT). Greedy and non-speculative requests are "
            "unaffected. Set --sampling-backend pytorch or "
            "--speculative-sampling-renorm-fallback to serve non-greedy "
            f"speculative traffic without flashinfer. Original error: {e}",
        ) from e


def warm_verify_renorm_ops(device: str = "cuda") -> None:
    """Warm the currently resolved verify renorm kernels with tiny dummies.

    Both flashinfer (nvcc/ninja) and triton JIT-compile on first use; doing
    it here at startup means the compile cost and any failure surface before
    serving instead of on the first non-greedy request (sglang#43412).
    Raises on failure so startup fails fast with the compiler log.
    """
    top_k_renorm_prob, top_p_renorm_prob = resolve_verify_renorm_impls()
    probs = torch.full((1, 8), 1.0 / 8, dtype=torch.float32, device=device)
    top_ks = torch.full((1, 1), 4, dtype=torch.int32, device=device)
    top_ps = torch.full((1, 1), 0.9, dtype=torch.float32, device=device)
    top_k_renorm_prob(probs, top_ks)
    top_p_renorm_prob(probs, top_ps)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def preflight_verify_sampling_ops() -> None:
    """Startup preflight for the speculative verify sampling path (#43412).

    Clears a poisoned flashinfer JIT cache (a failed compile leaves
    build.ninja + partial objects with no sampling.so, turning every restart
    into the same crash), then warms the renorm kernels that will actually
    serve. On a flashinfer failure: with --speculative-sampling-renorm-fallback
    the process degrades to the triton renorm and keeps starting; otherwise
    startup fails with the full compiler log.
    """
    if not _is_cuda:
        # HIP already uses the triton renorm; NPU/other devices use sgl_kernel.
        # Scoping the preflight to CUDA keeps this PR at the reported failure
        # class (pip CUDA bundles with no prebuilt flashinfer coverage).
        return

    if get_exec().kernel.sampling_backend == "pytorch":
        # The verify path degrades statically; warm the triton renorm only.
        warm_verify_renorm_ops()
        return

    from sglang.srt.layers.flashinfer_jit_preflight import (
        preflight_flashinfer_sampling_ops,
    )

    ok, detail = preflight_flashinfer_sampling_ops()
    if ok:
        return

    if get_spec().speculative_sampling_renorm_fallback:
        logger.warning(
            "flashinfer sampling op preflight failed; degrading speculative "
            "verify to the in-tree triton renorm (--speculative-sampling-"
            "renorm-fallback). Detail: %s",
            detail,
        )
        mark_verify_sampling_ops_failed()
        warm_verify_renorm_ops()
        return

    raise RuntimeError(
        "flashinfer sampling ops failed to build at startup. The server "
        "refuses to start so the failure surfaces here with the compiler "
        "log instead of killing the process on the first non-greedy "
        "speculative request. Fix the toolchain (see #43591), or start with "
        "--sampling-backend pytorch / --speculative-sampling-renorm-fallback "
        f"to serve without flashinfer sampling. Detail: {detail}"
    )


def _fused_accept_enabled() -> bool:
    return envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get()


def per_step_draft_out_cache_loc(
    out_cache_loc: torch.Tensor,
    batch_size: int,
    topk: int,
    num_steps: int,
) -> torch.Tensor:
    """Per-step slice of the multi-step EAGLE draft out_cache_loc buffer.

    Single source of truth for the layout shared by EagleWorkerV2.draft_forward
    (per-step write target) and DeepseekV4AttnBackend (per-step compression
    write target baked into metadata).
    """
    expected = batch_size * topk * num_steps
    assert out_cache_loc.shape[0] == expected, (
        f"out_cache_loc.shape[0]={out_cache_loc.shape[0]} != "
        f"batch_size * topk * num_steps = {batch_size}*{topk}*{num_steps}={expected}"
    )
    # Contiguous so each step's row is a dense loc: the KV write and metadata
    # kernels read locs by flat offset, ignoring strides.
    return (
        out_cache_loc.view(batch_size, topk, num_steps)
        .permute(2, 0, 1)
        .reshape(num_steps, -1)
        .contiguous()
    )


@contextmanager
def draft_step_writes(
    forward_batch, step: int, *, topk: int, num_steps: int, enabled: bool
):
    """Bind draft step ``step``'s slice of the batch's write ids, as
    `EagleWorkerV2.draft_forward` slices them, and its columns of the
    iteration's write window, while a per-step backend derives its write
    targets (the window ids included) from the batch. A no-op unless
    ``enabled`` (the step's backend writes a window sub-pool)."""
    loc, cols = forward_batch.out_cache_loc, forward_batch.iteration_cols
    if loc is None or not enabled:
        yield
        return
    if cols is None:
        # The draft's own window, each row laid out (topk, num_steps).
        step_cols = slice(step, None, num_steps)
    else:
        # A chain draft writes the leading columns of the verify window.
        assert topk == 1 and isinstance(cols, slice) and cols.step is None
        step_cols = slice(cols.start + step, cols.start + step + 1)
    forward_batch.out_cache_loc = per_step_draft_out_cache_loc(
        loc, forward_batch.batch_size, topk, num_steps
    )[step]
    forward_batch.iteration_cols = step_cols
    try:
        yield
    finally:
        forward_batch.out_cache_loc, forward_batch.iteration_cols = loc, cols


def _eagle_prefill_tail_tokens(
    batch: ScheduleBatch, next_token_ids: torch.Tensor
) -> torch.Tensor:
    """Per-seq tail token for EAGLE prefill rotation; uses next prompt token for
    non-final chunks (chunked-prefill chain consistency, see PR #26329)."""
    tail_tokens = next_token_ids.to(batch.input_ids.dtype)
    next_prompt_token = batch.chunked_req_next_prompt_token
    if next_prompt_token is not None:
        for i, r in enumerate(batch.reqs):
            if r is batch.chunked_req:
                tail_tokens = tail_tokens.clone()
                # Keep the scalar as a kernel argument. Assigning a Python scalar
                # through scalar indexing issues a pageable H2D copy and
                # synchronizes the current CUDA stream before draft extend.
                tail_tokens[i : i + 1].fill_(next_prompt_token)
                break
    return tail_tokens


# Measured on H200 with GLM-5.3-Flash: the KV-only pass is one more eager draft forward,
# a fixed CPU cost that batches of at most this many KV-only tokens did not win back.
_MAX_UNSPLIT_PREFILL_DRAFT_EXTEND_TOKENS = 4096


def should_split_prefill_draft_extend(
    batch: ScheduleBatch,
    *,
    mm_input_embeds: Optional[torch.Tensor],
    draft_prefill_graph_max_tokens: int,
    target_prefill_graph_max_tokens: int,
) -> bool:
    """Whether the draft extend after this prefill runs as a KV-only pass over
    every request's tokens but its last, plus a pass over the last tokens."""
    from sglang.srt.model_executor.forward_mode import ForwardMode

    return (
        batch.forward_mode == ForwardMode.EXTEND
        and batch.input_embeds is None
        and batch.replace_embeds is None
        and batch.tbo_split_seq_index is None
        # The KV-only pass embeds token ids, which do not cover image tokens.
        and (
            mm_input_embeds is not None
            or all(req.multimodal_inputs is None for req in batch.reqs)
        )
        # The KV-only batch would get an empty extend, which the kpool planner rejects.
        and min(batch.extend_lens) > 1
        # DSA attends to requests no longer than this densely, which costs little to skip;
        # the last-token pass would also read their prefixes back from the cache.
        and batch.seq_lens_cpu.max().item()
        > envs.SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD.get()
        # A captured draft prefill graph replays the full layer for batches it fits.
        and batch.extend_num_tokens - len(batch.extend_lens)
        > max(_MAX_UNSPLIT_PREFILL_DRAFT_EXTEND_TOKENS, draft_prefill_graph_max_tokens)
        # 0 = the target captured no prefill graph. A batch above that bound can
        # replay none of them, and splitting those measured slower on B300.
        and (
            target_prefill_graph_max_tokens == 0
            or batch.extend_num_tokens <= target_prefill_graph_max_tokens
        )
    )


def split_prefill_draft_extend(
    batch: ScheduleBatch, *, tail_tokens: torch.Tensor
) -> Tuple[ScheduleBatch, ScheduleBatch, torch.Tensor, torch.Tensor]:
    """Split the prefill's draft extend into a batch of every request's tokens but
    its last and a batch of the last tokens; also return the prefill rows of each."""
    extend_lens = batch.extend_lens
    bs = len(extend_lens)
    last_rows = torch.tensor(extend_lens, dtype=torch.int64).cumsum(0) - 1
    keep = torch.ones(batch.extend_num_tokens, dtype=torch.bool)
    keep[last_rows] = False
    kv_rows = keep.nonzero().squeeze(1)

    device = batch.input_ids.device
    if is_pin_memory_available(device):
        kv_rows, last_rows = kv_rows.pin_memory(), last_rows.pin_memory()
    kv_rows = kv_rows.to(device, non_blocking=True)
    last_rows = last_rows.to(device, non_blocking=True)

    # The draft input at a prompt row is the next prompt token.
    kv_batch = copy.copy(batch)
    kv_batch.input_ids = batch.input_ids[kv_rows + 1]
    kv_batch.out_cache_loc = batch.out_cache_loc[kv_rows]
    kv_batch.extend_lens = [n - 1 for n in extend_lens]
    kv_batch.extend_num_tokens = batch.extend_num_tokens - bs
    kv_batch.seq_lens = batch.seq_lens - 1
    kv_batch.seq_lens_cpu = batch.seq_lens_cpu - 1
    kv_batch.seq_lens_sum = (
        batch.seq_lens_sum - bs if batch.seq_lens_sum is not None else None
    )

    last_batch = copy.copy(batch)
    last_batch.input_ids = tail_tokens
    last_batch.out_cache_loc = batch.out_cache_loc[last_rows]
    last_batch.prefix_lens = [
        p + n - 1 for p, n in zip(batch.prefix_lens, extend_lens, strict=True)
    ]
    last_batch.extend_lens = [1] * bs
    last_batch.extend_num_tokens = bs

    for sub_batch in (kv_batch, last_batch):
        # The draft never returns logprobs; the per-token logprob inputs
        # describe the full prefill rows.
        sub_batch.return_logprob = False
        sub_batch.extend_input_logprob_token_ids = None
        # With MLP sync but no attention DP, each list holds this rank's token
        # count; a pass padded to the whole prefill would compute all its rows.
        if batch.global_num_tokens is not None:
            sub_batch.global_num_tokens = [sub_batch.extend_num_tokens]
            sub_batch.global_num_tokens_for_logprob = [bs]
        if batch.draft_global_num_tokens is not None:
            sub_batch.draft_global_num_tokens = [sub_batch.extend_num_tokens]
            sub_batch.draft_global_num_tokens_for_logprob = [bs]
    return kv_batch, last_batch, kv_rows, last_rows


def organize_draft_results(
    score_list: List[torch.Tensor],
    token_list: List[torch.Tensor],
    parents_list: List[torch.Tensor],
    num_draft_token: int,
):
    # b, n, topk; n = 1 + (num_steps-1) * topk
    score_list = torch.cat(score_list, dim=1).flatten(1)
    # b, (topk + (num_steps-1) * topk)
    ss_token_list = torch.cat(token_list, dim=1)
    top_scores = torch.topk(score_list, num_draft_token - 1, dim=-1)
    top_scores_index = top_scores.indices
    top_scores_index = torch.sort(top_scores_index).values
    maybe_detect_oob(
        top_scores_index,
        0,
        ss_token_list.shape[1],
        "organize_draft_results: top_scores_index OOB for gather on ss_token_list",
    )
    draft_tokens = torch.gather(ss_token_list, index=top_scores_index, dim=1)

    if len(parents_list) > 1:
        parent_list = torch.cat(parents_list[:-1], dim=1)
    else:
        batch_size = parents_list[0].shape[0]
        parent_list = torch.empty(
            batch_size, 0, dtype=torch.long, device=parents_list[0].device
        )

    return parent_list, top_scores_index, draft_tokens


def default_tree_mask_mode() -> TreeMaskMode:
    # The CPU verify attention kernel (intel_amx) consumes the qlen x qlen
    # QLEN_ONLY tree mask directly; FULL_MASK is for the GPU kernels.
    return TreeMaskMode.QLEN_ONLY if _is_cpu else TreeMaskMode.FULL_MASK


def build_tree_kernel_efficient(
    bonus_tokens: torch.Tensor,
    parent_list: List[torch.Tensor],
    top_scores_index: torch.Tensor,
    draft_tokens: torch.Tensor,
    seq_lens: torch.Tensor,
    seq_lens_sum: int,
    topk: int,
    spec_steps: int,
    num_verify_tokens: int,
    tree_mask_mode: TreeMaskMode = TreeMaskMode.FULL_MASK,
    tree_mask_buf: Optional[torch.Tensor] = None,
    fill_prefix_mask: bool = True,
):
    draft_tokens = torch.cat((bonus_tokens.unsqueeze(1), draft_tokens), dim=1).flatten()

    # seq_lens_sum == sum(seq_lens); seq_lens: sequence length without draft tokens
    bs = seq_lens.numel()
    device = seq_lens.device
    # e.g. for bs=1, tree_mask: num_draft_token, seq_lens_sum + num_draft_token (flattened)
    # where each row indicates the attending pattern of each draft token
    # if use_partial_packed_tree_mask is True, tree_mask: num_draft_token (flattened, packed)
    if tree_mask_buf is not None:
        tree_mask = tree_mask_buf
        if tree_mask_mode == TreeMaskMode.QLEN_ONLY:
            tree_mask.fill_(True)
        elif tree_mask_mode == TreeMaskMode.QLEN_ONLY_BITPACKING:
            tree_mask.fill_(0)
        elif tree_mask_mode == TreeMaskMode.FULL_MASK:
            # Only the [0, seq_len) prefix columns depend on this fill; the
            # kernel below writes every tree cell itself. Skip the (up to
            # 100s of MB) per-step memset when nothing reads the mask.
            if fill_prefix_mask:
                tree_mask.fill_(True)
        else:
            raise NotImplementedError(f"Invalid tree mask: {tree_mask_mode=}")
    elif tree_mask_mode == TreeMaskMode.QLEN_ONLY:
        tree_mask = torch.full(
            (num_verify_tokens * bs * num_verify_tokens,),
            True,
            dtype=torch.bool,
            device=device,
        )
    elif tree_mask_mode == TreeMaskMode.QLEN_ONLY_BITPACKING:
        packed_dtypes = [torch.uint8, torch.uint16, torch.uint32]
        packed_dtype_idx = int(math.ceil(math.log2((num_verify_tokens + 7) // 8)))
        tree_mask = torch.zeros(
            (num_verify_tokens * bs,),
            dtype=packed_dtypes[packed_dtype_idx],
            device=device,
        )
    elif tree_mask_mode == TreeMaskMode.FULL_MASK:
        mask_shape = (
            seq_lens_sum * num_verify_tokens
            + num_verify_tokens * num_verify_tokens * bs,
        )
        # Same reasoning as the preallocated branch above.
        tree_mask = (
            torch.full(mask_shape, True, dtype=torch.bool, device=device)
            if fill_prefix_mask
            else torch.empty(mask_shape, dtype=torch.bool, device=device)
        )
    else:
        raise NotImplementedError(f"Invalid tree mask: {tree_mask_mode=}")

    # TODO: make them torch.empty and fuse them into `sgl_build_tree_kernel`
    retrieve_buf = torch.full(
        (3, bs, num_verify_tokens), -1, device=device, dtype=torch.long
    )
    retrieve_index, retrieve_next_token, retrieve_next_sibling = retrieve_buf
    # position: where each token belongs to
    # e.g. if depth of each draft token is [0, 1, 1, 2] and the prompt length is 7
    # then, positions = [7, 8, 8, 9]
    positions = torch.empty((bs * num_verify_tokens,), device=device, dtype=torch.long)

    build_tree_kernel_efficient_func(
        parent_list,
        top_scores_index,
        seq_lens,
        tree_mask,
        positions,
        retrieve_index,
        retrieve_next_token,
        retrieve_next_sibling,
        topk,
        spec_steps,
        num_verify_tokens,
        tree_mask_mode,
    )
    return (
        tree_mask,
        positions,
        retrieve_index,
        retrieve_next_token,
        retrieve_next_sibling,
        draft_tokens,
    )


def get_draft_input_from_target_hidden_dim(model_runner: ModelRunner) -> int:
    """Width of the target hidden states fed into the draft model.

    This is the single source of truth and is derived entirely from config: for
    EAGLE3 aux mode the draft consumes `num_aux` concatenated target layers
    (each `target_hidden_size` wide); every other arch consumes the per-layer
    `spec_hidden_size`.

    Do NOT read this off a draft projection's `in_features` (e.g. an `fc`
    layer): that width is arch-specific.

    Note: read entirely from the *draft* `model_runner`'s config. The non-aux
    branch assumes the draft's `spec_hidden_size` equals the target hidden width
    fed to the draft (true for standard EAGLE, where the draft mirrors the
    target hidden size); aux mode reads the explicit `target_hidden_size`.
    """
    model_config = model_runner.model_config
    hf_config = model_config.hf_config
    eagle_config = getattr(hf_config, "eagle_config", None) or {}
    get_eagle_config = (
        eagle_config.get
        if isinstance(eagle_config, dict)
        else lambda key, default=None: getattr(eagle_config, key, default)
    )
    use_aux = get_eagle_config("use_aux_hidden_state", True)
    spec_algorithm = model_runner.spec_algorithm

    if not (spec_algorithm is not None and spec_algorithm.is_eagle3() and use_aux):
        return model_config.spec_hidden_size

    target_hidden = getattr(hf_config, "target_hidden_size", None)
    if target_hidden is None:
        target_hidden = model_config.hidden_size
    num_aux = getattr(hf_config, "num_aux_hidden_states", None)
    if num_aux is None:
        layer_ids = get_eagle_config("eagle_aux_hidden_state_layer_ids", None)
        if layer_ids is None:
            layer_ids = getattr(hf_config, "eagle_aux_hidden_state_layer_ids", None)
        num_aux = len(layer_ids) if layer_ids else 3
    return target_hidden * num_aux


def get_draft_recurrent_hidden_state_spec_from_config(
    model_config, spec_algorithm
) -> tuple[Optional[int], Optional[torch.dtype]]:
    """Return hidden_states width/dtype carried between draft decode steps.

    Config-only so callers without a draft runner can reach it: prefill-side PP
    builds the draft on the last stage alone, but the PD metadata wire schema it
    feeds has to come out identical on every rank.
    """
    if spec_algorithm.is_standalone():
        return None, None
    return model_config.spec_hidden_size, model_config.dtype


def get_draft_recurrent_hidden_state_spec(
    model_runner: ModelRunner,
) -> tuple[Optional[int], Optional[torch.dtype]]:
    """Return hidden_states width/dtype carried between draft decode steps."""
    return get_draft_recurrent_hidden_state_spec_from_config(
        model_runner.model_config, model_runner.spec_algorithm
    )


_PREPARE_FOR_VERIFY_DEPS = None


def eagle_prepare_for_verify(
    verify_input: EagleVerifyInput,
    req_to_token_pool: ReqToTokenPool,
    batch: ScheduleBatch,
    target_worker: TpModelWorker,
):
    # Imports must stay lazy (import-cycle safety) but only need to resolve
    # once, not on every decode cycle of this hot path.
    global _PREPARE_FOR_VERIFY_DEPS
    if _PREPARE_FOR_VERIFY_DEPS is None:
        from sglang.kernels.ops.speculative.cache_locs import (
            assign_extend_cache_locs_uniform_func,
        )
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.model_executor.forward_mode import (
            CaptureHiddenMode,
            ForwardMode,
        )
        from sglang.srt.speculative.spec_utils import prepare_mamba_track_for_verify

        _PREPARE_FOR_VERIFY_DEPS = (
            assign_extend_cache_locs_uniform_func,
            CaptureHiddenMode,
            ForwardBatch,
            ForwardMode,
            prepare_mamba_track_for_verify,
        )
    (
        assign_extend_cache_locs_uniform_func,
        CaptureHiddenMode,
        ForwardBatch,
        ForwardMode,
        prepare_mamba_track_for_verify,
    ) = _PREPARE_FOR_VERIFY_DEPS

    if not batch.forward_mode.is_idle():
        # Assign cache locations
        bs = len(batch.req_pool_indices)
        # Host upper bound of this batch's final KV lengths: bounds the
        # backend's replay page-table copies in mirrorless mode without a D2H sync.
        batch.max_seq_len_host = (
            max((req.seqlen for req in batch.reqs), default=0)
            + verify_input.draft_token_num
        )
        batch.input_ids = verify_input.draft_token
        maybe_detect_oob(
            batch.input_ids,
            0,
            batch.model_config.vocab_size,
            "v2 prepare_for_verify input_ids",
        )
        device = batch.device
        # Uniform variant: end offsets (= start + draft_token_num) are computed
        # inside the kernel, keeping the eager `seq_lens + N` add off the host
        # critical path (bs=1 MTP inter-phase seam).
        if verify_input.prepared_out_cache_loc is not None:
            batch.out_cache_loc = verify_input.prepared_out_cache_loc
        else:
            batch.out_cache_loc = assign_extend_cache_locs_uniform_func(
                req_pool_indices=batch.req_pool_indices,
                req_to_token=req_to_token_pool.req_to_token,
                start_offset=batch.seq_lens,
                batch_size=bs,
                draft_token_num=verify_input.draft_token_num,
                device=device,
            )
        if batch.hisparse_coordinator is not None:
            batch.hisparse_coordinator.prepare_spec_verify(batch)

        batch.out_cache_loc_dsv4 = maybe_build_dsv4_verify_bundle(
            batch, verify_input.draft_token_num
        )

        prepare_mamba_track_for_verify(batch)

        # TBO's split_spec_info reads these; no-verify-sync leaves both None.
        verify_input.seq_lens_cpu = batch.seq_lens_cpu
        verify_input.seq_lens_sum = (
            int(batch.seq_lens_cpu.sum()) if batch.seq_lens_cpu is not None else None
        )

    # Get a forward batch
    batch.forward_mode = (
        ForwardMode.IDLE if batch.forward_mode.is_idle() else ForwardMode.TARGET_VERIFY
    )
    capture_mode = (
        CaptureHiddenMode.NULL
        if target_worker.model_runner.spec_algorithm.is_standalone()
        else CaptureHiddenMode.FULL
    )
    verify_forward_batch = ForwardBatch.init_new(
        batch,
        target_worker.model_runner,
        capture_hidden_mode=capture_mode,
        return_hidden_states_before_norm=False,
        spec_mrope_positions=verify_input.prepared_mrope_positions,
        iteration_ids=verify_input.iteration_ids,
    )

    # Run attention backend plan and cuda graph preparation
    can_run_cuda_graph = bool(
        target_worker.model_runner.decode_cuda_graph_runner
        and target_worker.model_runner.decode_cuda_graph_runner.can_run_graph(
            verify_forward_batch
        )
    )
    if can_run_cuda_graph:
        target_worker.model_runner.decode_cuda_graph_runner.load_batch(
            verify_forward_batch
        )
        verify_forward_batch.mark_forward_metadata_ready()
    # Non-cuda-graph: defer init to forward_extend, which runs after
    # `_forward_raw -> prepare_mlp_sync_batch` pads the batch. Initing
    # here would use pre-pad shapes and trip DSv4 indexer shape match.

    return verify_forward_batch, can_run_cuda_graph


def _seeded_verify_coins(
    *,
    sampling_seed: torch.Tensor,
    seq_lens: torch.Tensor,
    draft_token_num: int,
    device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Derive deterministic verify-side coins from per-request sampling seeds.

    Mirrors the main seeded-sampling path: murmur_hash32(seed, seq_lens,
    column) mapped to [0, 1). Columns [0, draft_token_num) drive the
    per-draft rejection coins; column draft_token_num drives the final
    fallback-sampling coin.

    Draft proposal draws use a separate domain-separated seeded stream in
    ``fast_sample``. Keeping the streams separate preserves the independence
    required by rejection sampling.
    """
    from sglang.kernels.ops.sampling.murmur_hash import murmur_hash32

    cols = torch.arange(draft_token_num + 1, device=device, dtype=torch.int64)
    hashed = murmur_hash32(
        sampling_seed.to(torch.uint64), seq_lens.to(torch.uint64), cols
    )
    uniforms = hashed.to(torch.float64) / torch.iinfo(torch.uint32).max
    # The float32 cast rounds the top 129 uint32 hashes to exactly 1.0, but
    # the sampling kernels expect half-open [0, 1) coins: a 1.0 coin walks
    # past the last CDF bucket and can return a zero-probability token.
    # Clamp to the largest float32 below one; every other coin value is
    # untouched, so previously verified bitwise baselines stay intact.
    max_coin = 1.0 - 2**-24
    coins = (
        uniforms[:, :draft_token_num].to(torch.float32).clamp_(max=max_coin)
    ).contiguous()
    coins_for_final_sampling = (
        uniforms[:, draft_token_num].to(torch.float32).clamp_(max=max_coin)
    ).contiguous()
    return coins, coins_for_final_sampling


def _verify_coins(
    *,
    sampling_info: SamplingBatchInfo,
    seq_lens: torch.Tensor,
    draft_token_num: int,
    candidates: torch.Tensor,
    device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rejection and final-sampling coins for verify: deterministic seeded
    coins when sampling_seed is set (see _seeded_verify_coins), torch.rand
    otherwise.
    """
    if sampling_info.sampling_seed is not None:
        return _seeded_verify_coins(
            sampling_seed=sampling_info.sampling_seed,
            seq_lens=seq_lens,
            draft_token_num=draft_token_num,
            device=device,
        )
    # coins for rejection sampling
    coins = torch.rand_like(candidates, dtype=torch.float32, device=device)
    # coins for final sampling
    coins_for_final_sampling = torch.rand(
        (candidates.shape[0],), dtype=torch.float32, device=device
    )
    return coins, coins_for_final_sampling


def _verify_uses_greedy(
    *,
    is_all_greedy: bool,
    is_cpu: bool,
    is_hip: bool,
    is_xpu: bool,
    use_rejection_sampling: bool,
) -> bool:
    """Whether EAGLE verify must commit argmax instead of taking the sampling path.

    HIP has no CUDA/MUSA sampling-verify kernels, so it used to be listed here
    unconditionally. Rejection sampling routes it through the pure-Triton chain
    sampler instead, so only a HIP run without that still has to go greedy. Every
    other platform reduces to the original predicate.
    """
    return is_all_greedy or is_cpu or is_xpu or (is_hip and not use_rejection_sampling)


def _can_use_sparse_uno_tree_target_sampling(
    max_top_k: Optional[int],
    sampling_info: SamplingBatchInfo,
) -> bool:
    if max_top_k is None:
        return False

    from sglang.srt.speculative.uno_utils import _SPARSE_TOP_K_LIMIT

    return bool(
        _is_cuda
        and max_top_k <= _SPARSE_TOP_K_LIMIT
        and not sampling_info.facts.seeded
        and not sampling_info.facts.need_min_p
        and not get_spec().speculative_use_rejection_sampling
    )


def _apply_joint_top_k_top_p(
    probs: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    draft_token_num: int,
    top_k_renorm_prob,
    top_p_renorm_prob,
) -> torch.Tensor:
    """Apply top-p to the original distribution before top-k renormalization."""
    if sampling_info.facts.need_top_p:
        probs = top_p_renorm_prob(
            probs,
            torch.repeat_interleave(sampling_info.top_ps, draft_token_num, dim=0),
        )
        maybe_detect_nan(probs, "verify: target_probs after top_p_renorm")
    if sampling_info.facts.need_top_k:
        probs = top_k_renorm_prob(
            probs,
            torch.repeat_interleave(sampling_info.top_ks, draft_token_num, dim=0),
        )
        maybe_detect_nan(probs, "verify: target_probs after top_k_renorm")
    return probs


def compact_verify_max_top_k(batch: ScheduleBatch) -> Optional[int]:
    """The support for eagle_sample's compact top-k branch under
    SGLANG_OPT_SPEC_COMPACT_VERIFY_SAMPLING, or None for the dense branch: every
    request must sample with a finite top-k within the compact limit."""
    if not _COMPACT_VERIFY_SAMPLING or batch.forward_mode.is_idle():
        return None
    from sglang.srt.speculative.uno_utils import _SPARSE_TOP_K_LIMIT

    top_ks = [req.sampling_params.top_k for req in batch.reqs]
    if not top_ks or any(k <= 1 or k > _SPARSE_TOP_K_LIMIT for k in top_ks):
        return None
    return max(top_ks)


def _sharded_tokens(
    logits: torch.Tensor,
    vocab_shard: VocabShard,
    *,
    local_keys: Optional[LocalKeysFn],
    temperatures: Optional[torch.Tensor] = None,
    seeds: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Use a local key policy while keeping every cross-rank step in runtime."""
    from sglang.srt.runtime_context import get_parallel

    tp_group = get_parallel().tp_group
    if local_keys is None:
        # Runtime's built-in key path is greedy-only.  A temperature policy must
        # come through ``local_keys`` and may decline before stock sampling draws.
        if temperatures is not None:
            return None
        return sharded_target_tokens(logits, vocab_shard, tp_group)

    # Runtime selects a rank-uniform collective shape.  The final TP rank may
    # have a shorter valid vocabulary tail, while its padded local logits width
    # remains identical to every other rank.
    splits = key_splits(logits.shape[-1])
    keys = local_keys(
        ShardedLogitsView(
            values=logits,
            shard=vocab_shard,
            temperatures=temperatures,
            seeds=seeds,
            splits=splits,
        )
    )
    if keys is None:
        return None
    if not isinstance(keys, torch.Tensor):
        raise TypeError("local keys must be a torch.Tensor or None")
    expected_shape = (logits.shape[0],) if splits == 1 else (logits.shape[0], splits)
    if tuple(keys.shape) != expected_shape:
        raise ValueError(
            f"local keys have shape {tuple(keys.shape)}, expected {expected_shape}"
        )
    if keys.device != logits.device:
        raise ValueError(
            f"local keys are on {keys.device}, expected logits device {logits.device}"
        )
    return reduce_sharded_token_keys(keys, tp_group, splits=splits)


def _sharded_sampling_applies(
    *,
    verify_input: EagleVerifyInput,
    verify: VerifyStep,
    has_local_keys: bool,
) -> bool:
    """Whether this verify can consume vocabulary-sharded logits directly.

    Greedy rows are bitwise-preserving and dispatch automatically. Temperature-only
    rows require a local key policy; a policy that declines returns to the stock
    gathered path before sampling. Anything that reads or edits full logits also
    stays on the stock gathered path. A padded CUDA-graph replay keeps the shards
    whatever the facts say, so this gate still gathers them.
    """
    return (
        _is_cuda
        and verify_input.tree_topk == 1
        and sampling_allows_vocab_shards(
            verify.facts,
            return_logprob=verify.batch.return_logprob,
            has_local_keys=has_local_keys,
        )
        and spec_allows_vocab_shards(get_spec())
    )


def eagle_sample(
    verify_input: EagleVerifyInput,
    verify: VerifyStep,
    logits_output: LogitsProcessorOutput,
    logits: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    *,
    uno_target_max_top_k: Optional[int] = None,
    simulated_acc_len: Optional[torch.Tensor] = None,
    simulated_acc_len_rng: Optional[torch.Generator] = None,
    sparse_bonus_argmax: bool = False,
    local_keys: Optional[LocalKeysFn] = None,
):
    """
    Verify and find accepted tokens: the tree accept over `logits` and
    `sampling_info` after the stages (the model's own when no stage runs).
    `verify` gives the batch (which contains spec decoding information) and the
    facts the shard gate reads. simulated_acc_len: the injected acceptance
    length already drawn on the host, as a device int64 [1],
    so a CUDA graph can replay the injection. simulated_acc_len_rng: the
    generator to draw it from here otherwise (the global CPU RNG when None).
    sparse_bonus_argmax: an injected acceptance's bonus is the target argmax on
    the compact top-k branch too, as on the dense one.
    """
    batch = verify.batch
    device = batch.device
    if batch.forward_mode.is_idle():
        predict = torch.empty(0, dtype=torch.int32, device=device)
        num_correct_drafts = torch.empty(0, dtype=torch.int32, device=device)
        accept_index = torch.empty(0, dtype=torch.int32, device=device)
        return predict, num_correct_drafts, accept_index

    bs = len(batch.seq_lens)
    vocab_shard = logits_output.next_token_logits_vocab_shard
    if vocab_shard is not None and not _sharded_sampling_applies(
        verify_input=verify_input,
        verify=verify,
        has_local_keys=local_keys is not None,
    ):
        logits = logits_output.gather_vocab_shard()
        vocab_shard = None

    return _tree_accept(
        verify_input=verify_input,
        batch=batch,
        logits_output=logits_output,
        next_token_logits=logits,
        vocab_shard=vocab_shard,
        sampling_info=sampling_info,
        candidates=verify_input.draft_token.reshape(bs, verify_input.draft_token_num),
        uno_target_max_top_k=uno_target_max_top_k,
        watermark=verify.watermark is not None,
        simulated_acc_len=simulated_acc_len,
        simulated_acc_len_rng=simulated_acc_len_rng,
        sparse_bonus_argmax=sparse_bonus_argmax,
        local_keys=local_keys,
    )


def _tree_accept(
    *,
    verify_input: EagleVerifyInput,
    batch: ScheduleBatch,
    logits_output: LogitsProcessorOutput,
    next_token_logits: torch.Tensor,
    vocab_shard: Optional[VocabShard],
    sampling_info: SamplingBatchInfo,
    candidates: torch.Tensor,
    uno_target_max_top_k: Optional[int],
    watermark: bool,
    simulated_acc_len: Optional[torch.Tensor],
    simulated_acc_len_rng: Optional[torch.Generator],
    sparse_bonus_argmax: bool,
    local_keys: Optional[LocalKeysFn],
):
    """A gather it still needs is published to ``logits_output``."""
    from sglang.srt.layers.dp_attention import (
        is_dp_attention_enabled,
    )
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.speculative.spec_utils import (
        SIMULATE_ACC_LEN,
        SIMULATE_ACC_TOKEN_MODE,
        generate_simulated_accept_index,
        generate_simulated_accept_index_device,
    )

    device = batch.device
    bs = len(batch.seq_lens)
    predict_shape = list(next_token_logits.shape)[:-1]
    use_rejection_sampling = get_spec().speculative_use_rejection_sampling
    greedy = _verify_uses_greedy(
        is_all_greedy=sampling_info.facts.all_greedy,
        is_cpu=_is_cpu,
        is_hip=_is_hip,
        is_xpu=_is_xpu,
        use_rejection_sampling=use_rejection_sampling,
    )
    sparse = not greedy and _can_use_sparse_uno_tree_target_sampling(
        uno_target_max_top_k,
        sampling_info,
    )
    sharded_predict = None
    if vocab_shard is not None:
        temperatures = None
        if not greedy:
            temperatures = torch.repeat_interleave(
                sampling_info.temperatures.view(-1),
                verify_input.draft_token_num,
                dim=0,
            )
        sharded_predict = _sharded_tokens(
            next_token_logits,
            vocab_shard,
            local_keys=local_keys,
            temperatures=temperatures,
            seeds=sampling_info.sampling_seed,
        )
        if sharded_predict is None:
            # A local policy declines before consuming RNG. Rebuild the exact stock
            # logits, publish that mutation, and let the stock sampler consume RNG
            # in its original order.
            next_token_logits = logits_output.gather_vocab_shard()
            vocab_shard = None
    # The generic fused chain acceptance writes every verify output itself.
    chain = _chain_accept_applies(
        verify_input=verify_input,
        logits=next_token_logits,
        simulated_acc_len=simulated_acc_len,
        simulate_acc_len=SIMULATE_ACC_LEN,
        simulate_acc_token_mode=SIMULATE_ACC_TOKEN_MODE,
        watermark=watermark,
    )
    fused_verify = chain and (greedy or sparse or vocab_shard is not None)
    predict, accept_index, num_correct_drafts, verify_out = _verify_outputs(
        rows=math.prod(predict_shape),
        bs=bs,
        depth=verify_input.max_tree_depth,
        device=device,
        packed=_PACKED_VERIFY_BCAST,
        init=not fused_verify,
    )

    # Sample tokens
    target_predict = None
    accept_lens = None
    if greedy:
        target_predict = (
            sampling_argmax(next_token_logits)
            if sharded_predict is None
            else sharded_predict
        )
        target_predict = target_predict.reshape(bs, verify_input.draft_token_num)
        if fused_verify:
            accept_lens, accept_index = _chain_accept(
                predict=predict,
                accept_index=accept_index,
                num_correct_drafts=num_correct_drafts,
                candidates=candidates,
                verify_input=verify_input,
                target_predict=target_predict,
                bonus_target=target_predict,
                simulated_acc_len=simulated_acc_len if SIMULATE_ACC_LEN > 0 else None,
                real_draft_tokens=SIMULATE_ACC_TOKEN_MODE == "real-draft-token",
                finish=True,
            )
        else:
            predict, accept_index, num_correct_drafts = verify_tree_greedy_func(
                predicts=predict,  # mutable
                accept_index=accept_index,  # mutable
                accept_token_num=num_correct_drafts,  # mutable
                candidates=candidates,
                retrieve_index=verify_input.retrieve_index,
                retrieve_next_token=verify_input.retrieve_next_token,
                retrieve_next_sibling=verify_input.retrieve_next_sibling,
                target_predict=target_predict,
            )

        if _is_hip:
            # On ROCm, the per-rank draft tokens can differ, so ranks accept a
            # different number of drafts, desynchronize the committed seq_lens, and
            # deadlock the next TP collective. Broadcast from rank 0 to ensure
            # consistency, the same way the sampling branch below does.
            tp_group = (
                get_parallel().attn_tp_group
                if is_dp_attention_enabled()
                else get_parallel().tp_group
            )
            if tp_group.world_size > 1:
                tp_group.broadcast(predict, src=0)
                tp_group.broadcast(accept_index, src=0)
                tp_group.broadcast(num_correct_drafts, src=0)
    elif vocab_shard is not None:
        # temperature-only rows: a Gumbel-max target sample per row, then the greedy
        # check against it (exact for a topk-1 chain, whose drafts are deterministic)
        target_predict = sharded_predict.reshape(bs, verify_input.draft_token_num)
        if fused_verify:
            _chain_accept(
                predict=predict,
                accept_index=accept_index,
                num_correct_drafts=num_correct_drafts,
                candidates=candidates,
                verify_input=verify_input,
                target_predict=target_predict,
                bonus_target=None,
                simulated_acc_len=None,
                real_draft_tokens=False,
                finish=False,
            )
        else:
            predict, accept_index, num_correct_drafts = verify_tree_greedy_func(
                predicts=predict,
                accept_index=accept_index,
                accept_token_num=num_correct_drafts,
                candidates=candidates,
                retrieve_index=verify_input.retrieve_index,
                retrieve_next_token=verify_input.retrieve_next_token,
                retrieve_next_sibling=verify_input.retrieve_next_sibling,
                target_predict=target_predict,
            )
    elif sparse:
        from sglang.srt.speculative.uno_utils import (
            sample_uno_tree_target_tokens,
        )

        target_predict = sample_uno_tree_target_tokens(
            next_token_logits=next_token_logits,
            sampling_info=sampling_info,
            batch_size=bs,
            verify_width=verify_input.draft_token_num,
            max_top_k=uno_target_max_top_k,
        )
        if fused_verify:
            _chain_accept(
                predict=predict,
                accept_index=accept_index,
                num_correct_drafts=num_correct_drafts,
                candidates=candidates,
                verify_input=verify_input,
                target_predict=target_predict,
                bonus_target=None,
                simulated_acc_len=None,
                real_draft_tokens=False,
                finish=False,
            )
        else:
            predict, accept_index, num_correct_drafts = verify_tree_greedy_func(
                predicts=predict,
                accept_index=accept_index,
                accept_token_num=num_correct_drafts,
                candidates=candidates,
                retrieve_index=verify_input.retrieve_index,
                retrieve_next_token=verify_input.retrieve_next_token,
                retrieve_next_sibling=verify_input.retrieve_next_sibling,
                target_predict=target_predict,
            )

        tp_group = (
            get_parallel().attn_tp_group
            if is_dp_attention_enabled()
            else get_parallel().tp_group
        )
        if tp_group.world_size > 1:
            if verify_out is not None:
                tp_group.broadcast(verify_out, src=0)
            else:
                tp_group.broadcast(predict, src=0)
                tp_group.broadcast(accept_index, src=0)
                tp_group.broadcast(num_correct_drafts, src=0)
    else:
        if use_rejection_sampling:
            sampling_fn = chain_speculative_sampling_triton
            if get_spec().speculative_use_block_verification:
                sampling_fn = partial(sampling_fn, block_verification=True)
        else:
            sampling_fn = tree_speculative_sampling_target_only

        if not _is_npu:
            # Resolved per call: on CUDA this consults the sampling backend
            # and the fallback state instead of hardwiring flashinfer, so a
            # JIT failure fails requests rather than the server (#43412).
            top_k_renorm_prob, top_p_renorm_prob = resolve_verify_renorm_impls()
        target_probs = sampling_softmax(
            next_token_logits,
            temperatures=sampling_info.temperatures,
            rows_per_request=verify_input.draft_token_num,
        )  # (bs * num_draft_tokens, vocab_size)
        maybe_detect_nan(target_probs, "v2 verify: target_probs after softmax")
        target_probs = _renorm_verify_probs(
            target_probs,
            sampling_info,
            verify_input,
            top_k_renorm_prob,
            top_p_renorm_prob,
        )
        if sampling_info.facts.need_min_p:
            target_probs = min_p_renorm_prob(
                target_probs,
                torch.repeat_interleave(
                    sampling_info.min_ps, verify_input.draft_token_num, dim=0
                ),
            )
        target_probs = target_probs.reshape(bs, verify_input.draft_token_num, -1)
        draft_probs = (
            verify_input.draft_probs
            if use_rejection_sampling
            else torch.zeros_like(target_probs)
        )
        # Defense-in-depth behind the spec_hook startup allowlist: validate
        # the actual kernel inputs before the Triton kernel.
        if use_rejection_sampling and (
            draft_probs is None or draft_probs.shape[-1] != target_probs.shape[-1]
        ):
            raise ValueError(
                "Rejection sampling requires a target-vocab draft proposal "
                "distribution; the current speculative algorithm/draft worker "
                "does not produce one (draft_probs missing or vocab-mismatched)."
            )

        coins, coins_for_final_sampling = _verify_coins(
            sampling_info=sampling_info,
            seq_lens=batch.seq_lens,
            draft_token_num=verify_input.draft_token_num,
            candidates=candidates,
            device=device,
        )
        sampling_fn(
            predicts=predict,  # mutable
            accept_index=accept_index,  # mutable
            accept_token_num=num_correct_drafts,  # mutable
            candidates=candidates,
            # kwarg LHS retained as `retrive_*` to match sgl_kernel op schema.
            retrive_index=verify_input.retrieve_index,
            retrive_next_token=verify_input.retrieve_next_token,
            retrive_next_sibling=verify_input.retrieve_next_sibling,
            uniform_samples=coins,
            uniform_samples_for_final_sampling=coins_for_final_sampling,
            target_probs=target_probs,
            draft_probs=draft_probs,
            threshold_single=get_spec().speculative_accept_threshold_single,
            threshold_acc=get_spec().speculative_accept_threshold_acc,
            deterministic=True,
        )
        del (
            target_probs,
            draft_probs,
            coins,
            coins_for_final_sampling,
        )

        # Sync sampling results across TP ranks: different GPUs may
        # produce slightly different target_probs due to floating-point
        # non-determinism in softmax/top_k/top_p, causing different
        # sampled tokens. Broadcast from rank 0 to ensure consistency.
        tp_group = (
            get_parallel().attn_tp_group
            if is_dp_attention_enabled()
            else get_parallel().tp_group
        )
        if tp_group.world_size > 1:
            if verify_out is not None:
                tp_group.broadcast(verify_out, src=0)
            else:
                tp_group.broadcast(predict, src=0)
                tp_group.broadcast(accept_index, src=0)
                tp_group.broadcast(num_correct_drafts, src=0)

    if SIMULATE_ACC_LEN > 0 and accept_lens is None:
        # Do simulation. The helper builds (and returns) a replacement
        # accept_index of width spec_steps + 1, so pass max_tree_depth - 1
        # to keep the simulated width identical to the real one.
        if SIMULATE_ACC_TOKEN_MODE not in ("fixed", "real-draft-token"):
            raise ValueError(
                "Invalid SGLANG_SIMULATE_ACC_TOKEN_MODE "
                f"{SIMULATE_ACC_TOKEN_MODE!r}; expected 'fixed' or "
                "'real-draft-token'."
            )

        if SIMULATE_ACC_TOKEN_MODE == "real-draft-token":
            if verify_input.tree_topk != 1:
                raise ValueError(
                    "SGLANG_SIMULATE_ACC_LEN with real draft tokens currently "
                    "requires speculative_eagle_topk=1."
                )

            # Use target argmax as the synthetic bonus for non-greedy requests.
            if target_predict is None or sparse_bonus_argmax or vocab_shard is not None:
                bonus_predict = None
                if vocab_shard is not None:
                    bonus_predict = _sharded_tokens(
                        next_token_logits,
                        vocab_shard,
                        local_keys=local_keys,
                    )
                    if bonus_predict is None:
                        next_token_logits = logits_output.gather_vocab_shard()
                        vocab_shard = None
                if bonus_predict is None:
                    bonus_predict = sampling_argmax(next_token_logits)
                target_predict = bonus_predict.reshape(bs, verify_input.draft_token_num)
        if chain:
            accept_lens, accept_index = _chain_accept(
                predict=predict,
                accept_index=accept_index,
                num_correct_drafts=num_correct_drafts,
                candidates=candidates,
                verify_input=verify_input,
                target_predict=None,
                bonus_target=target_predict,
                simulated_acc_len=simulated_acc_len,
                real_draft_tokens=SIMULATE_ACC_TOKEN_MODE == "real-draft-token",
                finish=True,
            )
        elif simulated_acc_len is not None:
            accept_index = generate_simulated_accept_index_device(
                accept_index=accept_index,
                predict=predict,  # mutable
                num_correct_drafts=num_correct_drafts,  # mutable
                candidates=candidates,
                target_predict=target_predict,
                bs=bs,
                spec_steps=verify_input.max_tree_depth - 1,
                simulate_acc_len=simulated_acc_len,
                simulate_acc_token_mode=SIMULATE_ACC_TOKEN_MODE,
            )
        else:
            accept_index = generate_simulated_accept_index(
                accept_index=accept_index,
                predict=predict,  # mutable
                num_correct_drafts=num_correct_drafts,  # mutable
                candidates=candidates,
                target_predict=target_predict,
                simulate_acc_len=SIMULATE_ACC_LEN,
                simulate_acc_token_mode=SIMULATE_ACC_TOKEN_MODE,
                bs=bs,
                spec_steps=verify_input.max_tree_depth - 1,
                generator=simulated_acc_len_rng,
            )

    # `num_correct_drafts` stays drafts-only inside this function; the returned
    # tensor includes the trailing/bonus token via out-of-place +1 so the
    # name no longer flips semantics mid-function (naming doc C2).
    if accept_lens is None:
        accept_lens = num_correct_drafts + 1
    return predict, accept_lens, accept_index


def _chain_accept_applies(
    *,
    verify_input: EagleVerifyInput,
    logits: torch.Tensor,
    simulated_acc_len: Optional[torch.Tensor],
    simulate_acc_len: float,
    simulate_acc_token_mode: str,
    watermark: bool,
) -> bool:
    """Whether runtime can fuse ``eagle_sample``'s chain tail.

    This requires CUDA, a chain draft whose tree width is the accept width, an
    injected length (if any) already on the device, and no watermark.
    """
    if not _fused_accept_enabled() or not logits.is_cuda or _is_hip or watermark:
        return False
    if verify_input.tree_topk != 1:
        return False
    if verify_input.draft_token_num != verify_input.max_tree_depth:
        return False
    if simulate_acc_len > 0:
        return simulated_acc_len is not None and simulate_acc_token_mode in (
            "fixed",
            "real-draft-token",
        )
    return True


def _chain_accept(
    *,
    predict: torch.Tensor,
    accept_index: torch.Tensor,
    num_correct_drafts: torch.Tensor,
    candidates: torch.Tensor,
    verify_input: EagleVerifyInput,
    target_predict: Optional[torch.Tensor],
    bonus_target: Optional[torch.Tensor],
    simulated_acc_len: Optional[torch.Tensor],
    real_draft_tokens: bool,
    finish: bool,
):
    from sglang.kernels.ops.speculative.eagle import chain_accept

    return chain_accept(
        predict=predict,
        accept_index=accept_index,
        num_correct_drafts=num_correct_drafts,
        candidates=candidates,
        retrieve_index=verify_input.retrieve_index,
        retrieve_next_token=verify_input.retrieve_next_token,
        retrieve_next_sibling=verify_input.retrieve_next_sibling,
        target_predict=target_predict,
        bonus_target=bonus_target,
        simulated_acc_len=simulated_acc_len,
        real_draft_tokens=real_draft_tokens,
        verify=target_predict is not None,
        finish=finish,
    )


def _verify_outputs(
    *, rows: int, bs: int, depth: int, device, packed: bool, init: bool = True
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """predict [rows] (zeros), accept_index [bs, depth] (-1) and num_correct_drafts
    [bs] int32; packed (SGLANG_OPT_SPEC_PACKED_VERIFY_BCAST): views of one buffer,
    returned last so a sampled result goes to the TP group in one broadcast. Without
    init they are left unset, for chain_accept to write whole."""
    if not packed:
        if not init:
            predict = torch.empty((rows,), dtype=torch.int32, device=device)
            accept_index = torch.empty((bs, depth), dtype=torch.int32, device=device)
        else:
            predict = torch.zeros((rows,), dtype=torch.int32, device=device)
            accept_index = torch.full((bs, depth), -1, dtype=torch.int32, device=device)
        num_correct_drafts = torch.empty((bs,), dtype=torch.int32, device=device)
        return predict, accept_index, num_correct_drafts, None
    out = torch.empty((rows + bs * depth + bs,), dtype=torch.int32, device=device)
    predict = out[:rows]
    accept_index = out[rows : rows + bs * depth].view(bs, depth)
    if init:
        predict.zero_()
        accept_index.fill_(-1)
    return predict, accept_index, out[rows + bs * depth :], out


def eagle_prepare_for_decode(batch: ScheduleBatch):
    batch.maybe_evict_swa()

    allocated_lens, target_lens, num_new_tokens = decode_alloc_targets(
        batch.reqs, page_size=batch.token_to_kv_pool_allocator.page_size
    )
    for r in batch.reqs:
        r.decode_batch_idx += 1

    cur_kv_lens_cpu = torch.tensor(allocated_lens, dtype=torch.int32, device="cpu")
    nxt_kv_lens_cpu = torch.tensor(target_lens, dtype=torch.int32, device="cpu")

    # Mirrorless opt-out: publish the host-side max of the page-aligned
    # kv_allocated_len (>= committed + decode-ahead, so it upper-bounds
    # every length attention can read next round) for the NPU backend's
    # D2H-free block-table gather sizing.
    if batch.seq_lens_cpu is None:
        batch.max_seq_len_host = int(cur_kv_lens_cpu.max())

    # non_blocking H2D: a blocking .to() syncs the schedule stream, which the WAR
    # barrier has chained to the prev forward -> host stalls a full forward.
    cur_kv_lens_device = cur_kv_lens_cpu.to(device=batch.device, non_blocking=True)
    nxt_kv_lens_device = nxt_kv_lens_cpu.to(device=batch.device, non_blocking=True)
    tree_cache = batch.tree_cache
    req_to_token_pool = batch.req_to_token_pool
    req_pool_indices = batch.req_pool_indices
    reqs = batch.reqs
    cur_kv_lens = cur_kv_lens_device
    nxt_kv_lens = nxt_kv_lens_device
    alloc_for_spec_decode(
        tree_cache,
        req_to_token_pool,
        reqs=reqs,
        req_pool_indices=req_pool_indices,
        cur_kv_lens=cur_kv_lens,
        cur_kv_lens_cpu=cur_kv_lens_cpu,
        nxt_kv_lens=nxt_kv_lens,
        nxt_kv_lens_cpu=nxt_kv_lens_cpu,
        num_needed_tokens=num_new_tokens,
        batch=batch,
    )
