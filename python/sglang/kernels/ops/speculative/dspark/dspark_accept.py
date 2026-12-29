from __future__ import annotations

import logging
import time
from functools import cache, partial
from typing import TYPE_CHECKING, Optional

import msgspec
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.sampling import argmax as sampling_argmax
from sglang.kernels.ops.speculative.dflash import (
    compute_dflash_correct_drafts_and_bonus,
)
from sglang.kernels.ops.speculative.dspark.dispatch import inputs_on_cuda
from sglang.srt.environ import envs
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dflash_utils import (
    _dflash_top_p_renorm_prob,
    _get_or_create_chain_verify_buffers,
    build_speculative_verify_target_probs,
)
from sglang.srt.utils import is_hip, is_npu
from sglang.srt.utils.device import is_cuda

if TYPE_CHECKING:
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts

try:
    from sglang.kernels.ops.speculative.dspark.dspark_accept_split import (
        chain_speculative_sampling_split,
    )
except ImportError:  # pragma: no cover - a tree without the split kernels
    chain_speculative_sampling_split = None
_SPLIT_ACCEPT = is_hip() and chain_speculative_sampling_split is not None

_is_npu = is_npu()

if _is_npu:
    from sgl_kernel_npu.operators.speculative import (
        chain_speculative_sampling as chain_speculative_sampling_triton,
    )
else:
    from sglang.kernels.ops.speculative.reject_sampling import (
        chain_speculative_sampling_triton,
    )


def accept_sampling(
    *,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    draft_probs: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    draft_input: DFlashDraftInputV2,
    gamma: int,
    verify_num_draft_tokens: int,
    cutoff_verify_lens: Optional[torch.Tensor] = None,
    block_verification: bool = False,
    split_group=None,
    uniform_samples: Optional[torch.Tensor] = None,
    uniform_samples_final: Optional[torch.Tensor] = None,
    target_probs: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _dispatch_accept_sampling(
        gather_bonus=_gather_two_level_bonus_torch,
        candidates=candidates,
        target_logits=target_logits,
        draft_probs=draft_probs,
        sampling_info=sampling_info,
        draft_input=draft_input,
        gamma=gamma,
        verify_num_draft_tokens=verify_num_draft_tokens,
        cutoff_verify_lens=cutoff_verify_lens,
        block_verification=block_verification,
        split_group=split_group,
        uniform_samples=uniform_samples,
        uniform_samples_final=uniform_samples_final,
        target_probs=target_probs,
    )


def accept_sampling_triton(
    *,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    draft_probs: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    draft_input: DFlashDraftInputV2,
    gamma: int,
    verify_num_draft_tokens: int,
    cutoff_verify_lens: Optional[torch.Tensor] = None,
    block_verification: bool = False,
    split_group=None,
    uniform_samples: Optional[torch.Tensor] = None,
    uniform_samples_final: Optional[torch.Tensor] = None,
    target_probs: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _dispatch_accept_sampling(
        gather_bonus=gather_two_level_bonus_triton,
        candidates=candidates,
        target_logits=target_logits,
        draft_probs=draft_probs,
        sampling_info=sampling_info,
        draft_input=draft_input,
        gamma=gamma,
        verify_num_draft_tokens=verify_num_draft_tokens,
        cutoff_verify_lens=cutoff_verify_lens,
        block_verification=block_verification,
        split_group=split_group,
        uniform_samples=uniform_samples,
        uniform_samples_final=uniform_samples_final,
        target_probs=target_probs,
    )


class AcceptSampling:
    @classmethod
    def execute(
        cls, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if inputs_on_cuda(*args, **kwargs):
            return cls.triton(*args, **kwargs)
        return cls.torch(*args, **kwargs)

    torch = staticmethod(accept_sampling)
    triton = staticmethod(accept_sampling_triton)


logger = logging.getLogger(__name__)


@cache
def top_p_one_call() -> bool:
    """Whether a top-p accept row takes softmax, threshold and renorm from the one-call
    kernel (``top_p_probs``). The kernel
    is built against FlashInfer's CUDA sources, so this is the NVIDIA platform with a
    FlashInfer that ships the AIR top-p header; the per-batch checks (top-p only rows,
    FP32 contiguous logits) stay with the caller. Resolved once per process. The
    accept, the simulated-acceptance bonus and the startup prewarm all take it from
    here, so a row's bonus is drawn from the kept set the accept used, and a worker
    without the header never tries to build the module."""
    if not is_cuda():
        return False
    from sglang.kernels.ops.speculative.dspark.top_p_probs import (
        air_top_p_headers_available,
    )

    if not air_top_p_headers_available():
        logger.info(
            "DSpark top-p accept: FlashInfer's AIR top-p header is not installed; "
            "top-p rows use the separate softmax and renorm."
        )
        return False
    return True


def _one_call_takes(logits: torch.Tensor) -> bool:
    """Whether a top-p-only batch with these logits runs on the one-call kernel."""
    if not top_p_one_call():
        return False
    from sglang.kernels.ops.speculative.dspark.top_p_probs import can_top_p_probs

    return can_top_p_probs(logits)


def prewarm_top_p_accept() -> None:
    """At startup: build or load the kernel module the top-p accept would otherwise
    build at its first step. Nothing to do where the one-call accept never runs."""
    if not top_p_one_call():
        return
    from sglang.kernels.ops.speculative.dspark.top_p_probs import prewarm_top_p_probs

    tic = time.perf_counter()
    prewarm_top_p_probs()
    logger.info(
        "DSpark top-p accept: one-call kernel module ready in %.1f s.",
        time.perf_counter() - tic,
    )


def _prepare_uniform_samples(
    uniform_samples: Optional[torch.Tensor],
    uniform_samples_final: Optional[torch.Tensor],
    *,
    bs: int,
    gamma: int,
    uniform_width: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw missing coins and normalize caller-supplied coins for stride-1 kernels."""
    if uniform_samples is not None:
        expected = (
            f"({bs}, {gamma})"
            if uniform_width == gamma
            else f"({bs}, {gamma}) or ({bs}, {uniform_width})"
        )
        if uniform_samples.ndim != 2 or uniform_samples.shape[0] != bs:
            raise ValueError(
                f"uniform_samples must have shape {expected}, "
                f"got {tuple(uniform_samples.shape)}"
            )
        if uniform_samples.shape[1] == gamma and uniform_width > gamma:
            # NPU indexes uniform_samples with stride candidates.shape[1]; trailing
            # slot is unused because candidate slot 0 is the root.
            padded = torch.zeros(
                (bs, uniform_width), dtype=torch.float32, device=device
            )
            padded[:, :gamma].copy_(
                uniform_samples.to(device=device, dtype=torch.float32)
            )
            uniform_samples = padded
        elif uniform_samples.shape[1] != uniform_width:
            raise ValueError(
                f"uniform_samples must have shape {expected}, "
                f"got {tuple(uniform_samples.shape)}"
            )
        else:
            uniform_samples = uniform_samples.to(
                device=device, dtype=torch.float32
            ).contiguous()
    if uniform_samples_final is not None:
        if tuple(uniform_samples_final.shape) != (bs,):
            raise ValueError(
                f"uniform_samples_final must have shape ({bs},), "
                f"got {tuple(uniform_samples_final.shape)}"
            )
        uniform_samples_final = uniform_samples_final.to(
            device=device, dtype=torch.float32
        ).contiguous()
    if uniform_samples is None:
        uniform_samples = torch.rand(
            (bs, uniform_width), dtype=torch.float32, device=device
        )
    if uniform_samples_final is None:
        uniform_samples_final = torch.rand((bs,), dtype=torch.float32, device=device)
    return uniform_samples, uniform_samples_final


def _normalize_target_probs(
    target_probs: torch.Tensor,
    *,
    bs: int,
    verify_num_draft_tokens: int,
    vocab_size: int,
) -> torch.Tensor:
    expected_3d = (bs, verify_num_draft_tokens, vocab_size)
    expected_2d = (bs * verify_num_draft_tokens, vocab_size)
    shape = tuple(target_probs.shape)
    if shape == expected_2d:
        return target_probs.view(bs, verify_num_draft_tokens, vocab_size)
    if shape != expected_3d:
        raise ValueError(
            f"target_probs must have shape {expected_3d} or {expected_2d}, got {shape}"
        )
    return target_probs


def _accept_sampling_core(
    *,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    draft_probs: torch.Tensor,
    sampling_info: SamplingBatchInfo | _RequestSlice,
    draft_input: DFlashDraftInputV2,
    gamma: int,
    verify_num_draft_tokens: int,
    cutoff_verify_lens: Optional[torch.Tensor],
    block_verification: bool,
    uniform_samples: Optional[torch.Tensor] = None,
    uniform_samples_final: Optional[torch.Tensor] = None,
    target_probs: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bs = candidates.shape[0]
    device = candidates.device
    if target_probs is not None:
        target_probs = _normalize_target_probs(
            target_probs,
            bs=bs,
            verify_num_draft_tokens=verify_num_draft_tokens,
            vocab_size=target_logits.shape[-1],
        )
    # The NPU implementation uses the candidate width as its row stride.  The
    # last value is intentionally unused because candidate slot 0 is the root.
    uniform_width = candidates.shape[1] if _is_npu else gamma
    uniform_samples, uniform_samples_final = _prepare_uniform_samples(
        uniform_samples,
        uniform_samples_final,
        bs=bs,
        gamma=gamma,
        uniform_width=uniform_width,
        device=device,
    )
    plain = not sampling_info.facts.truncates
    if (
        _SPLIT_ACCEPT
        and target_probs is None
        and plain
        and not block_verification
        and not _is_npu
        and target_logits.is_cuda
    ):
        assert sampling_info.temperatures is not None
        # the vocabulary split over CTAs (one CTA a request walks 202k twice otherwise:
        # ~340 us a step at any batch size); the softmax is folded in
        (
            retrieve_index,
            _retrieve_next_token,
            _retrieve_next_sibling,
            predicts,
            accept_index,
            accept_token_num,
        ) = _get_or_create_chain_verify_buffers(
            bs=bs,
            draft_token_num=verify_num_draft_tokens,
            device=device,
        )
        chain_speculative_sampling_split(
            predicts=predicts,
            accept_index=accept_index,
            accept_token_num=accept_token_num,
            candidates=candidates,
            retrive_index=retrieve_index,
            uniform_samples=uniform_samples,
            uniform_samples_for_final_sampling=uniform_samples_final,
            target_logits=target_logits,
            temperatures=sampling_info.temperatures,
            draft_probs=draft_probs,
        )
        correct_len = accept_token_num
        if cutoff_verify_lens is not None:
            correct_len, cap_trim_lens = CapCorrectLen.execute(
                correct_len=correct_len, verify_lens=cutoff_verify_lens
            )
        else:
            cap_trim_lens = torch.zeros_like(correct_len)
        return correct_len, cap_trim_lens, accept_index, predicts
    if target_probs is None:
        assert sampling_info.temperatures is not None
        # HIP's softmax_temp_triton splits rows dynamically by num_rows, so keep ROCm
        # top-p on build_speculative_verify_target_probs for row-split bitwise parity.
        if plain or (
            not is_hip()
            and not sampling_info.facts.need_top_k
            and not sampling_info.facts.need_min_p
        ):
            if not plain and _one_call_takes(target_logits):
                # Top-p rows: softmax, threshold and renorm in one host call. The
                # simulated-acceptance bonus reaches the same kernel through
                # build_speculative_verify_target_probs, on the same decision.
                from sglang.kernels.ops.speculative.dspark.top_p_probs import (
                    top_p_probs,
                )

                assert sampling_info.top_ps is not None
                target_probs = top_p_probs(
                    logits=target_logits,
                    temperatures=sampling_info.temperatures,
                    top_ps=sampling_info.top_ps,
                    rows_per_request=verify_num_draft_tokens,
                )
            else:
                target_probs = SoftmaxTemp.execute(
                    logits=target_logits,
                    temperatures=sampling_info.temperatures,
                    rows_per_request=verify_num_draft_tokens,
                )
                if sampling_info.facts.need_top_p:
                    assert sampling_info.top_ps is not None
                    target_probs = _dflash_top_p_renorm_prob(
                        target_probs,
                        torch.repeat_interleave(
                            sampling_info.top_ps, verify_num_draft_tokens, dim=0
                        ),
                    )
            target_probs = target_probs.view(bs, verify_num_draft_tokens, -1)
        else:
            # ROCm, or top-k / min-p rows: the one-call kernel never applies here.
            target_probs = build_speculative_verify_target_probs(
                next_token_logits=target_logits,
                sampling_info=sampling_info,
                draft_token_num=verify_num_draft_tokens,
                bs=bs,
                max_top_k=draft_input.max_top_k,
                uniform_top_k_value=draft_input.uniform_top_k_value,
            )
    (
        retrieve_index,
        retrieve_next_token,
        retrieve_next_sibling,
        predicts,
        accept_index,
        accept_token_num,
    ) = _get_or_create_chain_verify_buffers(
        bs=bs,
        draft_token_num=verify_num_draft_tokens,
        device=device,
    )
    sampling_fn = chain_speculative_sampling_triton
    if block_verification:
        sampling_fn = partial(sampling_fn, block_verification=True)
    sampling_fn(
        predicts=predicts,
        accept_index=accept_index,
        accept_token_num=accept_token_num,
        candidates=candidates,
        retrive_index=retrieve_index,
        retrive_next_token=retrieve_next_token,
        retrive_next_sibling=retrieve_next_sibling,
        uniform_samples=uniform_samples,
        uniform_samples_for_final_sampling=uniform_samples_final,
        target_probs=target_probs,
        draft_probs=draft_probs,
        threshold_single=1.0,
        threshold_acc=1.0,
        deterministic=True,
    )
    correct_len = accept_token_num
    if cutoff_verify_lens is not None:
        correct_len, cap_trim_lens = CapCorrectLen.execute(
            correct_len=correct_len, verify_lens=cutoff_verify_lens
        )
    else:
        cap_trim_lens = torch.zeros_like(correct_len)
    return correct_len, cap_trim_lens, accept_index, predicts


def _dispatch_accept_sampling(
    *,
    gather_bonus,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    draft_probs: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    draft_input: DFlashDraftInputV2,
    gamma: int,
    verify_num_draft_tokens: int,
    cutoff_verify_lens: Optional[torch.Tensor],
    block_verification: bool,
    split_group,
    uniform_samples: Optional[torch.Tensor],
    uniform_samples_final: Optional[torch.Tensor],
    target_probs: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if target_probs is None and _split_eligible(
        group=split_group,
        sampling_info=sampling_info,
        num_logits=target_logits.numel(),
        has_predrawn_coins=(
            uniform_samples is not None or uniform_samples_final is not None
        ),
    ):
        return _accept_sampling_split(
            group=split_group,
            candidates=candidates,
            target_logits=target_logits,
            draft_probs=draft_probs,
            sampling_info=sampling_info,
            draft_input=draft_input,
            gamma=gamma,
            verify_num_draft_tokens=verify_num_draft_tokens,
            cutoff_verify_lens=cutoff_verify_lens,
            block_verification=block_verification,
            gather_bonus=gather_bonus,
        )
    return _accept_sampling_local(
        gather_bonus=gather_bonus,
        candidates=candidates,
        target_logits=target_logits,
        draft_probs=draft_probs,
        sampling_info=sampling_info,
        draft_input=draft_input,
        gamma=gamma,
        verify_num_draft_tokens=verify_num_draft_tokens,
        cutoff_verify_lens=cutoff_verify_lens,
        block_verification=block_verification,
        uniform_samples=uniform_samples,
        uniform_samples_final=uniform_samples_final,
        target_probs=target_probs,
    )


def _accept_sampling_local(
    *, gather_bonus, sampling_info: SamplingBatchInfo | _RequestSlice, **kwargs
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    correct_len, cap_trim_lens, accept_index, predicts = _accept_sampling_core(
        sampling_info=sampling_info, **kwargs
    )
    bonus_tokens = gather_bonus(
        accept_index=accept_index, predicts=predicts, correct_len=correct_len
    )
    return correct_len, bonus_tokens, cap_trim_lens


def _gather_two_level_bonus_torch(
    *,
    accept_index: torch.Tensor,
    predicts: torch.Tensor,
    correct_len: torch.Tensor,
) -> torch.Tensor:
    row_ids = torch.arange(correct_len.shape[0], device=correct_len.device)
    accept_pos = accept_index[row_ids, correct_len.to(torch.long)].to(torch.long)
    return predicts[accept_pos].to(torch.int64)


def _split_eligible(
    *,
    group,
    sampling_info: SamplingBatchInfo,
    num_logits: int,
    has_predrawn_coins: bool = False,
) -> bool:
    """Return whether to split dense top-p accept sampling across DP-TP ranks."""
    # Pre-drawn coins indicate the caller already sliced requests (e.g. rows layout);
    # never split a second time.
    if (
        group is None
        or group.world_size <= 1
        or has_predrawn_coins
        or _is_npu
        or num_logits <= 0
    ):
        return False
    # NOTE(kpham-sgl): Deterministic inference seeds every request. Skip the
    # split because changing the row count can change softmax rounding.
    if sampling_info.facts.seeded:
        return False
    # The sparse top-k path's tie-breaking and compiled top-p rescale can round
    # differently with the batch shape.
    if sampling_info.facts.need_top_k or not sampling_info.facts.need_top_p:
        return False
    # Mixed watermark batches need the original row indices to bypass a second
    # top-p filter. _RequestSlice does not carry that batch-level mapping.
    if sampling_info.request_filtered_rows is not None:
        return False
    # The split costs a near-fixed time whatever the group size, while the unsplit
    # accept scales with bs * verify tokens * vocab; that product decides.
    return num_logits >= envs.SGLANG_OPT_DSPARK_SPLIT_ACCEPT_MIN_LOGITS.get()


class _RequestSlice(msgspec.Struct, frozen=True):
    # The sampling fields _accept_sampling_core reads, for a request slice.

    temperatures: torch.Tensor
    top_ps: torch.Tensor
    top_ks: Optional[torch.Tensor]
    min_ps: Optional[torch.Tensor]
    sampling_seeds: Optional[torch.Tensor]
    facts: SamplingFacts


def _accept_sampling_rows(
    *,
    start: int,
    end: int,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    draft_probs: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    draft_input: DFlashDraftInputV2,
    gamma: int,
    verify_num_draft_tokens: int,
    cutoff_verify_lens: Optional[torch.Tensor],
    block_verification: bool,
    uniform_samples: torch.Tensor,
    uniform_samples_final: torch.Tensor,
    gather_bonus=_gather_two_level_bonus_torch,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    assert sampling_info.temperatures is not None and sampling_info.top_ps is not None
    seed = sampling_info.sampling_seeds
    min_ps = sampling_info.min_ps
    top_ks = sampling_info.top_ks
    return _accept_sampling_local(
        gather_bonus=gather_bonus,
        candidates=candidates[start:end].contiguous(),
        target_logits=target_logits[
            start * verify_num_draft_tokens : end * verify_num_draft_tokens
        ],
        draft_probs=draft_probs[start:end],
        sampling_info=_RequestSlice(
            temperatures=sampling_info.temperatures[start:end],
            top_ps=sampling_info.top_ps[start:end],
            top_ks=None if top_ks is None else top_ks[start:end],
            min_ps=None if min_ps is None else min_ps[start:end],
            sampling_seeds=None if seed is None else seed[start:end],
            facts=sampling_info.facts,
        ),
        draft_input=draft_input,
        gamma=gamma,
        verify_num_draft_tokens=verify_num_draft_tokens,
        cutoff_verify_lens=(
            None if cutoff_verify_lens is None else cutoff_verify_lens[start:end]
        ),
        block_verification=block_verification,
        uniform_samples=uniform_samples[start:end].contiguous(),
        uniform_samples_final=uniform_samples_final[start:end].contiguous(),
    )


def _accept_sampling_split(
    *,
    group,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    draft_probs: torch.Tensor,
    sampling_info: SamplingBatchInfo,
    draft_input: DFlashDraftInputV2,
    gamma: int,
    verify_num_draft_tokens: int,
    cutoff_verify_lens: Optional[torch.Tensor],
    block_verification: bool,
    gather_bonus=_gather_two_level_bonus_torch,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bs = candidates.shape[0]
    device = candidates.device
    # Advance each rank's RNG exactly as in the unsplit path, but use rank 0's
    # coins for every request even if another rank's stream has drifted.
    coins = torch.empty(bs * (gamma + 1), dtype=torch.float32, device=device)
    uniform_samples = coins[: bs * gamma].view(bs, gamma)
    uniform_samples_final = coins[bs * gamma :]
    uniform_samples.uniform_()
    uniform_samples_final.uniform_()
    group.broadcast(coins, src=0)
    chunk = (bs + group.world_size - 1) // group.world_size
    start = min(group.rank_in_group * chunk, bs)
    end = min(start + chunk, bs)
    # Columns: correct_len, bonus, cap_trim_lens; ranks past the batch send padding.
    local = torch.zeros((chunk, 3), dtype=torch.int64, device=device)
    if end > start:
        correct_len, bonus, cap_trim_lens = _accept_sampling_rows(
            start=start,
            end=end,
            candidates=candidates,
            target_logits=target_logits,
            draft_probs=draft_probs,
            sampling_info=sampling_info,
            draft_input=draft_input,
            gamma=gamma,
            verify_num_draft_tokens=verify_num_draft_tokens,
            cutoff_verify_lens=cutoff_verify_lens,
            block_verification=block_verification,
            uniform_samples=uniform_samples,
            uniform_samples_final=uniform_samples_final,
            gather_bonus=gather_bonus,
        )
        local[: end - start, 0] = correct_len.to(torch.int64)
        local[: end - start, 1] = bonus
        local[: end - start, 2] = cap_trim_lens.to(torch.int64)
    # Pre-allocated plain buffer + all_gather_into_tensor avoids symmetric-memory
    # pool allocations on attn_tp_group, which can diverge across DP replicas.
    gathered = torch.empty(
        (chunk * group.world_size, 3), dtype=torch.int64, device=device
    )
    group.all_gather_into_tensor(gathered, local)
    gathered = gathered[:bs]
    # One fresh contiguous allocation per field, as the unsplit path returns:
    # callers broadcast them (NCCL rejects strided views), some overwriting in place.
    return (
        gathered[:, 0].to(torch.int32, memory_format=torch.contiguous_format),
        gathered[:, 1].clone(memory_format=torch.contiguous_format),
        gathered[:, 2].to(torch.int32, memory_format=torch.contiguous_format),
    )


@triton.jit
def _gather_two_level_bonus_kernel(
    accept_index_ptr,
    predicts_ptr,
    correct_len_ptr,
    out_ptr,
    cols,
    n,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    cl = tl.load(correct_len_ptr + offs, mask=mask, other=0).to(tl.int64)
    accept_pos = tl.load(accept_index_ptr + offs * cols + cl, mask=mask, other=0).to(
        tl.int64
    )
    bonus = tl.load(predicts_ptr + accept_pos, mask=mask, other=0)
    tl.store(out_ptr + offs, bonus.to(tl.int64), mask=mask)


def gather_two_level_bonus_triton(
    *,
    accept_index: torch.Tensor,
    predicts: torch.Tensor,
    correct_len: torch.Tensor,
) -> torch.Tensor:
    bs, cols = accept_index.shape
    accept_index = accept_index.contiguous()
    predicts = predicts.contiguous()
    correct_len = correct_len.contiguous()
    out = torch.empty(bs, dtype=torch.int64, device=accept_index.device)
    BLOCK = 256
    grid = (triton.cdiv(bs, BLOCK),)
    _gather_two_level_bonus_kernel[grid](
        accept_index, predicts, correct_len, out, cols, bs, BLOCK=BLOCK
    )
    return out


try:
    from flashinfer.sampling import softmax as _flashinfer_softmax
except ImportError:
    _flashinfer_softmax = None


# Not sampling.softmax: the FlashInfer and Triton paths are not bitwise torch.softmax(x / t).
class SoftmaxTemp:
    @classmethod
    def execute(
        cls,
        *,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        rows_per_request: int,
    ) -> torch.Tensor:
        if not inputs_on_cuda(logits=logits, temperatures=temperatures):
            return cls.torch(
                logits=logits,
                temperatures=temperatures,
                rows_per_request=rows_per_request,
            )
        # FlashInfer takes float32 only.
        if _flashinfer_softmax is not None and logits.dtype == torch.float32:
            return cls.flashinfer(
                logits=logits,
                temperatures=temperatures,
                rows_per_request=rows_per_request,
            )
        return cls.triton(
            logits=logits,
            temperatures=temperatures,
            rows_per_request=rows_per_request,
        )

    @classmethod
    def torch(
        cls,
        *,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        rows_per_request: int,
    ) -> torch.Tensor:
        return softmax_temp(
            logits=logits,
            temperatures=temperatures,
            rows_per_request=rows_per_request,
        )

    @classmethod
    def triton(
        cls,
        *,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        rows_per_request: int,
    ) -> torch.Tensor:
        return softmax_temp_triton(
            logits=logits,
            temperatures=temperatures,
            rows_per_request=rows_per_request,
        )

    @classmethod
    def flashinfer(
        cls,
        *,
        logits: torch.Tensor,
        temperatures: torch.Tensor,
        rows_per_request: int,
    ) -> torch.Tensor:
        return softmax_temp_flashinfer(
            logits=logits,
            temperatures=temperatures,
            rows_per_request=rows_per_request,
        )


def softmax_temp(
    *,
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    rows_per_request: int,
) -> torch.Tensor:
    num_rows = logits.shape[0]
    bs = num_rows // rows_per_request
    assert bs * rows_per_request == num_rows, (
        f"num_rows {num_rows} not divisible by rows_per_request {rows_per_request}"
    )
    temp_per_row = torch.repeat_interleave(
        temperatures.reshape(bs).to(torch.float32), rows_per_request, dim=0
    )
    scaled = logits.to(torch.float32) / temp_per_row[:, None]
    return torch.softmax(scaled, dim=-1)


@triton.jit
def _softmax_temp_kernel(
    logits_ptr,
    temp_ptr,
    out_ptr,
    vocab,
    rows_per_request,
    logits_row_stride,
    BLOCK_V: tl.constexpr,
):
    row = tl.program_id(0)
    temp = tl.load(temp_ptr + row // rows_per_request).to(tl.float32)
    base = logits_ptr + row.to(tl.int64) * logits_row_stride
    out_base = out_ptr + row.to(tl.int64) * vocab

    row_max = -float("inf")
    for v0 in range(0, vocab, BLOCK_V):
        offs = v0 + tl.arange(0, BLOCK_V)
        vmask = offs < vocab
        x = tl.load(base + offs, mask=vmask, other=-float("inf")).to(tl.float32)
        x = x / temp
        row_max = tl.maximum(row_max, tl.max(x, axis=0))

    sum_exp = 0.0
    for v0 in range(0, vocab, BLOCK_V):
        offs = v0 + tl.arange(0, BLOCK_V)
        vmask = offs < vocab
        x = tl.load(base + offs, mask=vmask, other=-float("inf")).to(tl.float32)
        x = x / temp
        e = tl.exp(x - row_max)
        e = tl.where(vmask, e, 0.0)
        sum_exp += tl.sum(e, axis=0)

    for v0 in range(0, vocab, BLOCK_V):
        offs = v0 + tl.arange(0, BLOCK_V)
        vmask = offs < vocab
        x = tl.load(base + offs, mask=vmask, other=-float("inf")).to(tl.float32)
        x = x / temp
        e = tl.exp(x - row_max)
        tl.store(out_base + offs, e / sum_exp, mask=vmask)


@triton.jit
def _softmax_temp_stats_kernel(
    logits_ptr,
    temp_ptr,
    stats_ptr,
    vocab,
    chunk,
    rows_per_request,
    logits_row_stride,
    num_splits,
    BLOCK_V: tl.constexpr,
):
    # Online max / sum-exp over one vocab chunk of a row; lanes that saw only -inf keep a zero sum.
    row = tl.program_id(0)
    split = tl.program_id(1)
    temp = tl.load(temp_ptr + row // rows_per_request).to(tl.float32)
    base = logits_ptr + row.to(tl.int64) * logits_row_stride
    start = split * chunk
    end = tl.minimum(start + chunk, vocab)
    m = tl.full([BLOCK_V], -float("inf"), tl.float32)
    acc = tl.zeros([BLOCK_V], tl.float32)
    for v0 in range(start, end, BLOCK_V):
        offs = v0 + tl.arange(0, BLOCK_V)
        x = tl.load(base + offs, mask=offs < end, other=-float("inf")).to(tl.float32)
        x = x / temp
        m_new = tl.maximum(m, x)
        live = m_new > -float("inf")
        acc = tl.where(live, acc * tl.exp(m - m_new) + tl.exp(x - m_new), 0.0)
        m = m_new
    row_max = tl.max(m, axis=0)
    sum_exp = tl.sum(
        tl.where(m > -float("inf"), acc * tl.exp(m - row_max), 0.0), axis=0
    )
    out = stats_ptr + (row * num_splits + split) * 2
    tl.store(out, row_max)
    tl.store(out + 1, sum_exp)


@triton.jit
def _softmax_temp_write_kernel(
    logits_ptr,
    temp_ptr,
    stats_ptr,
    out_ptr,
    vocab,
    chunk,
    rows_per_request,
    logits_row_stride,
    num_splits,
    BLOCK_V: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    row = tl.program_id(0)
    split = tl.program_id(1)
    temp = tl.load(temp_ptr + row // rows_per_request).to(tl.float32)
    s = tl.arange(0, BLOCK_S)
    smask = s < num_splits
    stats = stats_ptr + (row * num_splits + s) * 2
    part_max = tl.load(stats, mask=smask, other=-float("inf"))
    part_sum = tl.load(stats + 1, mask=smask, other=0.0)
    row_max = tl.max(part_max, axis=0)
    sum_exp = tl.sum(
        tl.where(part_max > -float("inf"), part_sum * tl.exp(part_max - row_max), 0.0),
        axis=0,
    )
    base = logits_ptr + row.to(tl.int64) * logits_row_stride
    out_base = out_ptr + row.to(tl.int64) * vocab
    start = split * chunk
    end = tl.minimum(start + chunk, vocab)
    for v0 in range(start, end, BLOCK_V):
        offs = v0 + tl.arange(0, BLOCK_V)
        vmask = offs < end
        x = tl.load(base + offs, mask=vmask, other=-float("inf")).to(tl.float32)
        x = x / temp
        tl.store(out_base + offs, tl.exp(x - row_max) / sum_exp, mask=vmask)


def softmax_temp_triton(
    *,
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    rows_per_request: int,
) -> torch.Tensor:
    num_rows, vocab = logits.shape[0], logits.shape[-1]
    bs = num_rows // rows_per_request
    assert bs * rows_per_request == num_rows, (
        f"num_rows {num_rows} not divisible by rows_per_request {rows_per_request}"
    )
    if logits.stride(-1) != 1:
        logits = logits.contiguous()
    temperatures = temperatures.reshape(bs).to(torch.float32).contiguous()
    out = torch.empty((num_rows, vocab), dtype=torch.float32, device=logits.device)
    if num_rows == 0:
        return out
    if not is_hip():
        _softmax_temp_kernel[(num_rows,)](
            logits,
            temperatures,
            out,
            vocab,
            rows_per_request,
            logits.stride(0),
            BLOCK_V=4096,
        )
        return out
    # A verify has only bs x block rows: split each row over enough programs to fill the GPU. One pass writes
    # per-chunk max / sum-exp, the second combines them and writes its normalized chunk.
    BLOCK_V = 2048
    num_splits = max(1, min(64, triton.cdiv(1024, num_rows)))
    chunk = triton.cdiv(triton.cdiv(vocab, num_splits), BLOCK_V) * BLOCK_V
    num_splits = triton.cdiv(vocab, chunk)
    stats = torch.empty(
        (num_rows, num_splits, 2), dtype=torch.float32, device=logits.device
    )
    grid = (num_rows, num_splits)
    _softmax_temp_stats_kernel[grid](
        logits,
        temperatures,
        stats,
        vocab,
        chunk,
        rows_per_request,
        logits.stride(0),
        num_splits,
        BLOCK_V=BLOCK_V,
    )
    _softmax_temp_write_kernel[grid](
        logits,
        temperatures,
        stats,
        out,
        vocab,
        chunk,
        rows_per_request,
        logits.stride(0),
        num_splits,
        BLOCK_V=BLOCK_V,
        BLOCK_S=triton.next_power_of_2(num_splits),
    )
    return out


def softmax_temp_flashinfer(
    *,
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    rows_per_request: int,
) -> torch.Tensor:
    if _flashinfer_softmax is None:
        raise RuntimeError(
            "softmax_temp_flashinfer requires flashinfer.sampling.softmax, "
            "which is unavailable in this environment"
        )
    num_rows = logits.shape[0]
    bs = num_rows // rows_per_request
    assert bs * rows_per_request == num_rows, (
        f"num_rows {num_rows} not divisible by rows_per_request {rows_per_request}"
    )
    temp_per_row = torch.repeat_interleave(
        temperatures.reshape(bs).to(torch.float32), rows_per_request, dim=0
    ).contiguous()
    logits_2d = logits.to(torch.float32).contiguous()
    return _flashinfer_softmax(logits=logits_2d, temperature=temp_per_row)


class MixedAcceptSelectResult(msgspec.Struct):
    correct_len: torch.Tensor
    bonus: torch.Tensor
    cap_trim_lens: torch.Tensor


class SelectMixedAccept:
    @classmethod
    def execute(cls, *args, **kwargs) -> MixedAcceptSelectResult:
        if inputs_on_cuda(*args, **kwargs):
            return cls.triton(*args, **kwargs)
        return cls.torch(*args, **kwargs)

    @classmethod
    def torch(
        cls,
        *,
        greedy_mask: torch.Tensor,
        greedy_len: torch.Tensor,
        greedy_bonus: torch.Tensor,
        greedy_trim: torch.Tensor,
        sampling_len: torch.Tensor,
        sampling_bonus: torch.Tensor,
        sampling_trim: torch.Tensor,
    ) -> MixedAcceptSelectResult:
        return select_mixed_accept(
            greedy_mask=greedy_mask,
            greedy_len=greedy_len,
            greedy_bonus=greedy_bonus,
            greedy_trim=greedy_trim,
            sampling_len=sampling_len,
            sampling_bonus=sampling_bonus,
            sampling_trim=sampling_trim,
        )

    @classmethod
    def triton(
        cls,
        *,
        greedy_mask: torch.Tensor,
        greedy_len: torch.Tensor,
        greedy_bonus: torch.Tensor,
        greedy_trim: torch.Tensor,
        sampling_len: torch.Tensor,
        sampling_bonus: torch.Tensor,
        sampling_trim: torch.Tensor,
    ) -> MixedAcceptSelectResult:
        return select_mixed_accept_triton(
            greedy_mask=greedy_mask,
            greedy_len=greedy_len,
            greedy_bonus=greedy_bonus,
            greedy_trim=greedy_trim,
            sampling_len=sampling_len,
            sampling_bonus=sampling_bonus,
            sampling_trim=sampling_trim,
        )


def select_mixed_accept(
    *,
    greedy_mask: torch.Tensor,
    greedy_len: torch.Tensor,
    greedy_bonus: torch.Tensor,
    greedy_trim: torch.Tensor,
    sampling_len: torch.Tensor,
    sampling_bonus: torch.Tensor,
    sampling_trim: torch.Tensor,
) -> MixedAcceptSelectResult:
    correct_len = torch.where(
        greedy_mask, greedy_len.to(sampling_len.dtype), sampling_len
    )
    bonus = torch.where(greedy_mask, greedy_bonus, sampling_bonus)
    cap_trim_lens = torch.where(
        greedy_mask, greedy_trim.to(sampling_trim.dtype), sampling_trim
    )
    return MixedAcceptSelectResult(
        correct_len=correct_len, bonus=bonus, cap_trim_lens=cap_trim_lens
    )


@triton.jit
def _mixed_accept_select_kernel(
    greedy_mask_ptr,
    greedy_len_ptr,
    greedy_bonus_ptr,
    greedy_trim_ptr,
    sampling_len_ptr,
    sampling_bonus_ptr,
    sampling_trim_ptr,
    correct_len_ptr,
    bonus_ptr,
    cap_trim_ptr,
    bs,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < bs
    is_greedy = tl.load(greedy_mask_ptr + offs, mask=mask, other=0) != 0

    g_len = tl.load(greedy_len_ptr + offs, mask=mask, other=0)
    s_len = tl.load(sampling_len_ptr + offs, mask=mask, other=0)
    tl.store(correct_len_ptr + offs, tl.where(is_greedy, g_len, s_len), mask=mask)

    g_bonus = tl.load(greedy_bonus_ptr + offs, mask=mask, other=0)
    s_bonus = tl.load(sampling_bonus_ptr + offs, mask=mask, other=0)
    tl.store(bonus_ptr + offs, tl.where(is_greedy, g_bonus, s_bonus), mask=mask)

    g_trim = tl.load(greedy_trim_ptr + offs, mask=mask, other=0)
    s_trim = tl.load(sampling_trim_ptr + offs, mask=mask, other=0)
    tl.store(cap_trim_ptr + offs, tl.where(is_greedy, g_trim, s_trim), mask=mask)


def select_mixed_accept_triton(
    *,
    greedy_mask: torch.Tensor,
    greedy_len: torch.Tensor,
    greedy_bonus: torch.Tensor,
    greedy_trim: torch.Tensor,
    sampling_len: torch.Tensor,
    sampling_bonus: torch.Tensor,
    sampling_trim: torch.Tensor,
) -> MixedAcceptSelectResult:
    bs = greedy_mask.shape[0]
    device = greedy_mask.device

    correct_len = torch.empty(bs, dtype=sampling_len.dtype, device=device)
    bonus = torch.empty(bs, dtype=sampling_bonus.dtype, device=device)
    cap_trim_lens = torch.empty(bs, dtype=sampling_trim.dtype, device=device)
    BLOCK = 256
    _mixed_accept_select_kernel[(triton.cdiv(bs, BLOCK),)](
        greedy_mask,
        greedy_len,
        greedy_bonus,
        greedy_trim,
        sampling_len,
        sampling_bonus,
        sampling_trim,
        correct_len,
        bonus,
        cap_trim_lens,
        bs,
        BLOCK=BLOCK,
    )
    return MixedAcceptSelectResult(
        correct_len=correct_len, bonus=bonus, cap_trim_lens=cap_trim_lens
    )


class AcceptGreedy:
    @classmethod
    def execute(
        cls, *args, **kwargs
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if inputs_on_cuda(*args, **kwargs):
            return cls.triton(*args, **kwargs)
        return cls.torch(*args, **kwargs)

    @classmethod
    def torch(
        cls,
        *,
        candidates: torch.Tensor,
        target_logits: torch.Tensor,
        verify_num_draft_tokens: int,
        cutoff_verify_lens: Optional[torch.Tensor] = None,
        target_predict: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return accept_greedy(
            candidates=candidates,
            target_logits=target_logits,
            verify_num_draft_tokens=verify_num_draft_tokens,
            cutoff_verify_lens=cutoff_verify_lens,
            target_predict=target_predict,
        )

    @classmethod
    def triton(
        cls,
        *,
        candidates: torch.Tensor,
        target_logits: torch.Tensor,
        verify_num_draft_tokens: int,
        cutoff_verify_lens: Optional[torch.Tensor] = None,
        target_predict: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return accept_greedy_triton(
            candidates=candidates,
            target_logits=target_logits,
            verify_num_draft_tokens=verify_num_draft_tokens,
            cutoff_verify_lens=cutoff_verify_lens,
            target_predict=target_predict,
        )


def accept_greedy(
    *,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    verify_num_draft_tokens: int,
    cutoff_verify_lens: Optional[torch.Tensor] = None,
    target_predict: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bs = candidates.shape[0]
    # target_predict: the per-row argmax already resolved (e.g. across vocab shards).
    if target_predict is None:
        target_predict = sampling_argmax(target_logits)
    target_predict = target_predict.view(bs, verify_num_draft_tokens)
    correct_len, bonus = compute_dflash_correct_drafts_and_bonus(
        candidates=candidates,
        target_predict=target_predict,
    )
    cap_trim_lens = torch.zeros_like(correct_len)
    if cutoff_verify_lens is not None:
        correct_len, cap_trim_lens = CapCorrectLen.execute(
            correct_len=correct_len, verify_lens=cutoff_verify_lens
        )
        row_ids = torch.arange(bs, device=target_predict.device)
        bonus = target_predict[row_ids, correct_len.to(torch.long)].to(torch.int64)
    return correct_len, bonus, cap_trim_lens


@triton.jit
def _gather_row_bonus_kernel(
    table_ptr,
    idx_ptr,
    out_ptr,
    cols,
    n,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    idx = tl.load(idx_ptr + offs, mask=mask, other=0).to(tl.int64)
    val = tl.load(table_ptr + offs * cols + idx, mask=mask, other=0)
    tl.store(out_ptr + offs, val.to(tl.int64), mask=mask)


def gather_row_bonus_triton(*, table: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    bs, cols = table.shape
    table = table.contiguous()
    idx = idx.contiguous()
    out = torch.empty(bs, dtype=torch.int64, device=table.device)
    BLOCK = 256
    grid = (triton.cdiv(bs, BLOCK),)
    _gather_row_bonus_kernel[grid](table, idx, out, cols, bs, BLOCK=BLOCK)
    return out


def accept_greedy_triton(
    *,
    candidates: torch.Tensor,
    target_logits: torch.Tensor,
    verify_num_draft_tokens: int,
    cutoff_verify_lens: Optional[torch.Tensor] = None,
    target_predict: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bs = candidates.shape[0]
    if target_predict is None:
        target_predict = sampling_argmax(target_logits)
    target_predict = target_predict.view(bs, verify_num_draft_tokens)
    correct_len, bonus = compute_dflash_correct_drafts_and_bonus(
        candidates=candidates,
        target_predict=target_predict,
    )
    cap_trim_lens = torch.zeros_like(correct_len)
    if cutoff_verify_lens is not None:
        correct_len, cap_trim_lens = CapCorrectLen.execute(
            correct_len=correct_len, verify_lens=cutoff_verify_lens
        )
        bonus = gather_row_bonus_triton(table=target_predict, idx=correct_len)
    return correct_len, bonus, cap_trim_lens


class FinalizeAcceptLensResult(msgspec.Struct):
    commit_lens: torch.Tensor
    new_seq_lens: torch.Tensor
    cap_trim_lens: torch.Tensor


class FinalizeAcceptLens:
    @classmethod
    def execute(cls, *args, **kwargs) -> FinalizeAcceptLensResult:
        if inputs_on_cuda(*args, **kwargs):
            return cls.triton(*args, **kwargs)
        return cls.torch(*args, **kwargs)

    @classmethod
    def torch(
        cls,
        *,
        correct_len: torch.Tensor,
        cap_trim_lens: torch.Tensor,
        prefix_lens: torch.Tensor,
    ) -> FinalizeAcceptLensResult:
        return finalize_accept_lens(
            correct_len=correct_len,
            cap_trim_lens=cap_trim_lens,
            prefix_lens=prefix_lens,
        )

    @classmethod
    def triton(
        cls,
        *,
        correct_len: torch.Tensor,
        cap_trim_lens: torch.Tensor,
        prefix_lens: torch.Tensor,
    ) -> FinalizeAcceptLensResult:
        return finalize_accept_lens_triton(
            correct_len=correct_len,
            cap_trim_lens=cap_trim_lens,
            prefix_lens=prefix_lens,
        )


def finalize_accept_lens(
    *,
    correct_len: torch.Tensor,
    cap_trim_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
) -> FinalizeAcceptLensResult:
    commit_lens = correct_len.to(torch.int32) + 1
    new_seq_lens = prefix_lens + commit_lens.to(prefix_lens.dtype)
    return FinalizeAcceptLensResult(
        commit_lens=commit_lens,
        new_seq_lens=new_seq_lens,
        cap_trim_lens=cap_trim_lens.to(torch.int32),
    )


@triton.jit
def _finalize_accept_lens_kernel(
    correct_len_ptr,
    cap_trim_ptr,
    prefix_lens_ptr,
    commit_lens_ptr,
    new_seq_lens_ptr,
    cap_trim_out_ptr,
    bs,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < bs
    commit = tl.load(correct_len_ptr + offs, mask=mask, other=0).to(tl.int32) + 1
    prefix = tl.load(prefix_lens_ptr + offs, mask=mask, other=0)
    trim = tl.load(cap_trim_ptr + offs, mask=mask, other=0).to(tl.int32)
    tl.store(commit_lens_ptr + offs, commit, mask=mask)
    tl.store(new_seq_lens_ptr + offs, prefix + commit, mask=mask)
    tl.store(cap_trim_out_ptr + offs, trim, mask=mask)


def finalize_accept_lens_triton(
    *,
    correct_len: torch.Tensor,
    cap_trim_lens: torch.Tensor,
    prefix_lens: torch.Tensor,
) -> FinalizeAcceptLensResult:
    bs = correct_len.shape[0]
    device = correct_len.device

    commit_lens = torch.empty(bs, dtype=torch.int32, device=device)
    new_seq_lens = torch.empty(bs, dtype=prefix_lens.dtype, device=device)
    cap_trim_out = torch.empty(bs, dtype=torch.int32, device=device)
    BLOCK = 256
    _finalize_accept_lens_kernel[(triton.cdiv(bs, BLOCK),)](
        correct_len,
        cap_trim_lens,
        prefix_lens,
        commit_lens,
        new_seq_lens,
        cap_trim_out,
        bs,
        BLOCK=BLOCK,
    )
    return FinalizeAcceptLensResult(
        commit_lens=commit_lens,
        new_seq_lens=new_seq_lens,
        cap_trim_lens=cap_trim_out,
    )


class CapCorrectLen:
    @classmethod
    def execute(cls, *args, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        if inputs_on_cuda(*args, **kwargs):
            return cls.triton(*args, **kwargs)
        return cls.torch(*args, **kwargs)

    @classmethod
    def torch(
        cls,
        *,
        correct_len: torch.Tensor,
        verify_lens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return cap_correct_len(
            correct_len=correct_len,
            verify_lens=verify_lens,
        )

    @classmethod
    def triton(
        cls,
        *,
        correct_len: torch.Tensor,
        verify_lens: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return cap_correct_len_triton(
            correct_len=correct_len,
            verify_lens=verify_lens,
        )


def cap_correct_len(
    *,
    correct_len: torch.Tensor,
    verify_lens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    ell_r = (verify_lens.to(device=correct_len.device) - 1).to(correct_len.dtype)
    # verify_lens==0 (padded) rows would yield -1, an out-of-bounds index downstream.
    capped = torch.clamp(torch.minimum(correct_len, ell_r), min=0)
    cap_trim_lens = correct_len - capped
    return capped, cap_trim_lens


@triton.jit
def _cap_correct_len_kernel(
    correct_len_ptr,
    verify_lens_ptr,
    capped_ptr,
    trim_ptr,
    n,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    cl = tl.load(correct_len_ptr + offs, mask=mask, other=0).to(tl.int64)
    vl = tl.load(verify_lens_ptr + offs, mask=mask, other=0).to(tl.int64)
    ell = vl - 1
    # verify_lens==0 (padded) rows would yield -1, an out-of-bounds index downstream.
    capped = tl.maximum(tl.minimum(cl, ell), 0)
    trim = cl - capped
    tl.store(capped_ptr + offs, capped, mask=mask)
    tl.store(trim_ptr + offs, trim, mask=mask)


def cap_correct_len_triton(
    *,
    correct_len: torch.Tensor,
    verify_lens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    device = correct_len.device
    correct_len = correct_len.contiguous()
    verify_lens = verify_lens.to(device=device).contiguous()
    n = correct_len.shape[0]
    capped = torch.empty_like(correct_len)
    trim = torch.empty_like(correct_len)
    BLOCK = 1024
    grid = (triton.cdiv(n, BLOCK),)
    _cap_correct_len_kernel[grid](
        correct_len, verify_lens, capped, trim, n, BLOCK=BLOCK
    )
    return capped, trim
