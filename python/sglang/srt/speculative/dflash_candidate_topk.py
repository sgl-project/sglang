"""Global top-k candidates from the target lm_head for DFLASH drafts.

``candidate_topk`` runs three named steps, each a hook point: ``candidate_logits``
(the head's logits on this rank's vocabulary), ``candidate_shard_topk`` (the shard's
top-k) and ``merge_shard_candidates`` (the global top-k of every rank's candidates).
"""

from __future__ import annotations

import logging
from functools import cache
from typing import NamedTuple, Optional, Tuple

import torch
from torch import nn

from sglang.kernels.ops.communication import sp_collective
from sglang.kernels.ops.sampling.topk import radix_topk
from sglang.kernels.ops.speculative.lilicorr import lilicorr_topk_lse
from sglang.srt.environ import envs
from sglang.srt.layers.communication import k3_ar_fusion
from sglang.srt.layers.logits_processor import should_apply_lm_head_quant_method
from sglang.srt.layers.quantization.unquant import (
    bf16_gemm_dispatch,
    get_bf16_gemm_backend,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.dflash_utils import is_dense_head_weight
from sglang.srt.utils import is_gfx95_supported, is_hip

_is_gfx95 = is_hip() and is_gfx95_supported()


def _gfx1250_try_gfx95():
    import os as _os

    if _os.environ.get("SGLANG_ROCM_MUSE_GFX1250_TRY_GFX95", "1") != "1":
        return False
    try:
        import torch as _t

        return "gfx1250" in _t.cuda.get_device_properties(0).gcnArchName
    except Exception:
        return False


muse_gfx95_like = _is_gfx95 or (is_hip() and _gfx1250_try_gfx95())
if muse_gfx95_like:
    from sglang.kernels.ops.speculative.dflash_candidates import (
        merge_candidates,
        topk_packed,
    )

logger = logging.getLogger(__name__)


def _project_candidate_logits(
    hidden: torch.Tensor, lm_head: nn.Module, *, num_org: int, use_quant_head: bool
) -> torch.Tensor:
    """Project draft hiddens through the target head, restricted to the org vocab."""
    if not use_quant_head:
        weight = lm_head.weight
        h = hidden.to(weight.dtype)
        if muse_gfx95_like and not _is_gfx95 and h.dim() == 2:
            # gfx1250: hipBLASLt is slow at these widths; the split-K head GEMM
            # (BF16 out) is bandwidth-bound.
            from sglang.kernels.ops.gemm.lmhead_splitk_fp32 import (
                applies,
                lmhead_fp32,
            )

            w = weight[:num_org]
            if applies(h.contiguous(), w):
                return lmhead_fp32(h.contiguous(), w, out_dtype=weight.dtype)
        # Tuned bf16 dispatch (kernel chosen by GEMM shape); bf16 CUDA only.
        backend = get_bf16_gemm_backend()
        use_bf16_dispatch = (
            (backend.is_cutedsl() or backend.is_gemv())
            and h.is_cuda
            and weight.dtype == torch.bfloat16
        )
        # ParallelLMHead pads odd vocabs to a 64-row multiple; slicing weight[:num_org]
        # drops alignment and triggers cuBLAS align-1 fallback (~5x slower on SM100).
        if weight.shape[0] > num_org and weight.shape[0] % 16 == 0:
            logits = (
                bf16_gemm_dispatch(h, weight, None)
                if use_bf16_dispatch
                else torch.matmul(h, weight.T)
            )
            logits[:, num_org:] = float("-inf")
            return logits
        if num_org % 16 != 0 and num_org > 16:
            aligned = (num_org // 16) * 16
            head_w, tail_w = weight[:aligned], weight[aligned:num_org]
            if use_bf16_dispatch:
                return torch.cat(
                    (
                        bf16_gemm_dispatch(h, head_w, None),
                        bf16_gemm_dispatch(h, tail_w, None),
                    ),
                    dim=-1,
                )
            return torch.cat(
                (torch.matmul(h, head_w.T), torch.matmul(h, tail_w.T)), dim=-1
            )
        if use_bf16_dispatch:
            return bf16_gemm_dispatch(h, weight[:num_org], None)
        return torch.matmul(h, weight[:num_org].T)
    # A packed weight cannot be row-sliced to the org vocab, and the radix top-k
    # would copy a crop view, so mask the padded tail out instead.
    logits = lm_head.quant_method.apply(lm_head, hidden, None).contiguous()
    if logits.shape[-1] > num_org:
        logits[:, num_org:] = float("-inf")
    return logits


def _candidate_ag_ready(group) -> bool:
    # The kernel barriers on k3_ar_fusion's communicator, so only the TP group works.
    return (
        envs.SGLANG_OPT_DFLASH_FUSED_CANDIDATE_AG.get()
        and k3_ar_fusion.enabled()
        and group is get_parallel().tp_group
        and _candidate_ag_registered()
    )


@cache
def _candidate_ag_registered() -> bool:
    if not k3_ar_fusion.register_sp_collective_comm():
        logger.warning(
            "DFLASH fused candidate all-gather: another communicator owns "
            "TP%d; using NCCL.",
            get_parallel().tp_size,
        )
        return False
    logger.info(
        "DFLASH fused candidate all-gather enabled (TP%d, one direct multicast "
        "all-gather of the top-k values and ids)",
        get_parallel().tp_size,
    )
    return True


def _fused_candidate_all_gather(
    group, vals: torch.Tensor, global_ids: torch.Tensor
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """[N, K] vals/ids -> [N, tp*K] fp32 vals, int32 ids, rank-major; None for NCCL."""
    if not _candidate_ag_ready(group):
        return None

    rows, k = vals.shape
    tp = group.world_size
    # Each rank's [N, 2K] int32 shard must be whole 16 B vectors.
    if (rows * k) % 2:
        return None
    # The kernel copies raw 16 B vectors; bf16 is only its host-side dtype check.
    # One buffer per k: a buffer name fixes its width.
    buffer = k3_ar_fusion.request_buffer(
        f"dflash_candidate_ag_k{k}", tp * 4 * k, fallback=True
    )
    if not buffer.fits(rows):
        return None
    out = buffer.rows(rows)
    payload = torch.empty((rows, 2 * k), dtype=torch.int32, device=vals.device)
    payload[:, :k].view(torch.float32).copy_(vals)
    payload[:, k:].copy_(global_ids)
    sp_collective.all_gather_direct(
        tp,
        payload.view(torch.bfloat16),
        out,
        output_mc_ptr=k3_ar_fusion.get_mc_ptr(out),
        # One CTA covers the few hundred bytes each rank sends.
        tuning=sp_collective.Tuning(num_blocks=1, block_size=128),
    )
    # [tp, N, 2K] rank-major -> [N, tp, 2K]; reshape copies each half contiguous.
    gathered = out.view(torch.int32).view(tp, rows, 2 * k).transpose(0, 1)
    gathered_vals = gathered[..., :k].view(torch.float32).reshape(rows, tp * k)
    gathered_ids = gathered[..., k:].reshape(rows, tp * k)
    return gathered_vals, gathered_ids


def unsharded_head_vocab_size(lm_head: nn.Module) -> Optional[int]:
    """Vocabulary rows of a head every rank holds whole, else None (vocab-sharded)."""
    # A head tied to a plain nn.Embedding (Gemma-4) holds the whole vocabulary on
    # every rank, so it has no tp_size, org_vocab_size or shard_indices.
    if isinstance(lm_head, nn.Embedding):
        return int(lm_head.weight.shape[0])
    if lm_head.tp_size == 1:
        return int(lm_head.org_vocab_size)
    return None


class CandidateShard(NamedTuple):
    """One TP rank's top-k candidates, [N, K] each."""

    vals: torch.Tensor  # logits, the head's dtype
    ids: torch.Tensor  # vocabulary ids within the rank's shard
    lse: Optional[torch.Tensor]  # [N] fp32 shard log-sum-exp (with_partition only)


def candidate_logits(hidden: torch.Tensor, lm_head: nn.Module) -> torch.Tensor:
    """hidden [N, H] -> the target head's logits over this rank's org vocabulary."""
    # The worker screens the head before capture, but the eager fallbacks attach
    # whatever the target has.
    weight = getattr(lm_head, "weight", None)
    quant_method = getattr(lm_head, "quant_method", None)
    use_quant_head = should_apply_lm_head_quant_method(lm_head, quant_method)
    if not use_quant_head and not is_dense_head_weight(weight):
        raise RuntimeError(
            "DFlash candidate top-k requires a dense FP16/BF16/FP32 target lm_head "
            "or a supported lm_head.quant_method."
        )
    whole_vocab = unsharded_head_vocab_size(lm_head)
    if whole_vocab is not None:
        num_org = whole_vocab
    else:
        if lm_head.tp_size != get_parallel().tp_size:
            raise RuntimeError(
                "DFlash candidate top-k: the target lm_head is vocab-sharded over a "
                "group other than the draft's; with dp attention, pass "
                "--enable-dp-lm-head."
            )
        num_org = int(lm_head.shard_indices.num_org_elements)
    return _project_candidate_logits(
        hidden, lm_head, num_org=num_org, use_quant_head=use_quant_head
    )


def candidate_shard_topk(
    logits: torch.Tensor, k: int, *, with_partition: bool = False
) -> CandidateShard:
    """The top-k of one rank's candidate logits [N, V_shard]; with_partition also
    returns the shard's log-sum-exp."""
    if with_partition:
        vals, ids, lse = lilicorr_topk_lse(logits, k)
        return CandidateShard(vals, ids, lse)
    # The selector's largest single cost: it reads the whole logits tensor.
    vals, ids = radix_topk(logits, k)
    return CandidateShard(vals, ids, None)


def merge_shard_candidates(
    shard: CandidateShard, lm_head: nn.Module, k: int
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Global ids / vals [N, K] (and the full-vocabulary lse) from every TP rank's
    shard candidates: an all-gather of K logits/ids per rank, not the vocabulary."""
    if unsharded_head_vocab_size(lm_head) is not None:
        return shard.ids.long(), shard.vals, shard.lse
    global_ids = shard.ids.long() + int(lm_head.shard_indices.org_vocab_start_index)
    gathered = _fused_candidate_all_gather(lm_head.tp_group, shard.vals, global_ids)
    if gathered is not None:
        gathered_vals, gathered_ids = gathered
    else:
        gathered_vals = lm_head.tp_group.all_gather(shard.vals.float(), dim=-1)
        gathered_ids = lm_head.tp_group.all_gather(global_ids, dim=-1)
    top_vals, sel = torch.topk(gathered_vals, k, dim=-1)
    lse = shard.lse
    if lse is not None:
        lse = torch.logsumexp(
            lm_head.tp_group.all_gather(lse.unsqueeze(-1), dim=-1), dim=-1
        )
    return torch.gather(gathered_ids, -1, sel).long(), top_vals, lse


def candidate_topk(
    hidden: torch.Tensor,
    lm_head: nn.Module,
    k: int,
    *,
    with_partition: bool = False,
    merged_unary_transform: Optional[Tuple[float, Optional[float]]] = None,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Global top-k candidates from the target head: hidden [N, H] -> ids, vals [N, K],
    plus the full-vocabulary lse [N] fp32 under with_partition.

    merged_unary_transform ``(multiplier, softcap)`` applies only under TP > 1 without the
    partition (power-of-two TP, gfx950 kernels): vals become
    ``tanh(v * multiplier / softcap) * softcap``.
    """
    logits = candidate_logits(hidden, lm_head)
    if (
        merged_unary_transform is not None
        and unsharded_head_vocab_size(lm_head) is None
        and not with_partition
    ):
        multiplier, softcap = merged_unary_transform
        start = int(lm_head.shard_indices.org_vocab_start_index)
        gathered = lm_head.tp_group.all_gather(topk_packed(logits, k, start), dim=-1)
        ids, vals = merge_candidates(
            gathered, k, multiplier=multiplier, softcap=softcap
        )
        return ids, vals, None
    shard = candidate_shard_topk(logits, k, with_partition=with_partition)
    return merge_shard_candidates(shard, lm_head, k)
