"""DFLASH sampled verify on each row's top-k support (SGLANG_OPT_DFLASH_SPARSE_VERIFY).

With TP > 1, verify can leave each rank holding its vocab shard of the logits.
For a softcapped target and a sampled batch whose top-k the support reproduces,
each rank packs its shard's shortlist, the shortlists are all-gathered and
merged into the top-k of the full softcapped rows, and the chain sampler runs
on that support instead of on the all-gathered full-vocab logits.
"""

import itertools
import logging
from typing import Optional, Tuple

import torch

from sglang.kernels.ops.speculative.dflash_sparse_verify import (
    keep_nucleus,
    merge_shard_topk,
    pack_shard_topk,
    shard_softcap_logsumexp,
    shard_topk_width,
    sparse_chain_speculative_sampling,
)
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.runtime_context import get_parallel
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_pipeline import VerifyStep
from sglang.srt.utils import is_cuda

logger = logging.getLogger(__name__)

# Measured at top_k 64. A larger cap widens each row's merge sort to
# tp_size * next_power_of_2(top_k + 16) keys.
_SPARSE_VERIFY_MAX_TOP_K = 64

SparseSupport = Tuple[torch.Tensor, torch.Tensor]


def _valid_width(rank: int, shard_width: int, vocab_size: int) -> int:
    """Columns of a rank's vocab shard that are tokens; the rest is head padding."""
    return max(0, min(shard_width, vocab_size - rank * shard_width))


class DFlashSparseVerify:
    """Built once per worker by ``create``; None where the sparse path cannot run."""

    def __init__(self, *, softcap: float, vocab_size: int, tp_size: int) -> None:
        self._softcap = softcap
        self._vocab_size = vocab_size
        self._tp_size = tp_size
        # Verify steps accepted on the support; reported in /server_info.
        self.verify_ct = 0

    @classmethod
    def create(
        cls,
        *,
        logits_processor: Optional[LogitsProcessor],
        tp_size: int,
        has_selector: bool,
        block_verification: bool,
        lm_head: torch.nn.Module,
    ) -> Optional["DFlashSparseVerify"]:
        if not (
            envs.SGLANG_OPT_DFLASH_SPARSE_VERIFY.get()
            and is_cuda()
            and has_selector
            and not block_verification
            and tp_size > 1
            # merge_shard_topk always softcaps; a plain deferred shard keeps the
            # dense gather.
            and logits_processor is not None
            and bool(logits_processor.final_logit_softcapping)
            # Verify gets this head's vocab shard (its logical width, whatever the
            # weight layout); the last one may carry columns past the vocabulary.
            and isinstance(lm_head, VocabParallelEmbedding)
            and _valid_width(
                tp_size - 1,
                lm_head.num_embeddings_per_partition,
                logits_processor.vocab_size,
            )
            > 0
            and tp_size * lm_head.num_embeddings_per_partition
            >= logits_processor.vocab_size
            and logits_processor.valid_vocab_limit == logits_processor.vocab_size
        ):
            return None
        if get_parallel().tp_rank == 0:
            logger.info(
                "DFLASH sparse verify enabled for sampled batches with top_k <= %d.",
                _SPARSE_VERIFY_MAX_TOP_K,
            )
        return cls(
            softcap=logits_processor.final_logit_softcapping,
            vocab_size=logits_processor.vocab_size,
            tp_size=tp_size,
        )

    def eligible(
        self,
        *,
        verify: VerifyStep,
        max_top_k: int,
        shard_width: int,
    ) -> bool:
        """Whether the top-k support reproduces this sampled batch's dense verify."""
        # The facts' edits_logits covers grammar, penalties, logit bias, custom
        # logit processors, the watermark and the NaN sanitize.
        sampling_info = verify.batch.sampling_info
        facts = sampling_info.facts
        if verify.batch.return_logprob or facts.edits_logits:
            return False
        # max_top_k <= 64 implies every row samples with a top-k (top_k -1 is TOP_K_ALL).
        return (
            max_top_k <= _SPARSE_VERIFY_MAX_TOP_K
            # Rows of requests filtered elsewhere skip the top-p, and seeded ones
            # keep the dense path's rounding.
            and not (
                facts.need_top_p
                and (
                    sampling_info.request_filtered_rows is not None
                    or sampling_info.sampling_seeds is not None
                )
            )
            and not facts.need_min_p
            # Same answer on every rank: the last shard has the fewest valid columns.
            and shard_topk_width(max_top_k)
            <= _valid_width(self._tp_size - 1, shard_width, self._vocab_size)
            and self._tp_size * shard_width >= self._vocab_size
            # A sampling mask is captured from the full target distribution.
            and sampling_info.sampling_mask_batch_indices is None
        )

    def support(
        self,
        *,
        tp_group,
        logits_shard: torch.Tensor,
        max_top_k: int,
        sampling_info: SamplingBatchInfo,
    ) -> SparseSupport:
        """The top-k of the full softcapped rows, from this rank's vocab shard, with
        the values outside a row's top-p nucleus at -inf."""
        local = self._shortlist(
            rank=tp_group.rank_in_group,
            logits_shard=logits_shard,
            max_top_k=max_top_k,
            sampling_info=sampling_info,
        )
        gathered = torch.empty(
            (tp_group.world_size * local.shape[0], local.shape[1]),
            dtype=local.dtype,
            device=local.device,
        )
        tp_group.all_gather_into_tensor(gathered, local)
        return self._merge(
            gathered=gathered, max_top_k=max_top_k, sampling_info=sampling_info
        )

    def _shortlist(
        self,
        *,
        rank: int,
        logits_shard: torch.Tensor,
        max_top_k: int,
        sampling_info: SamplingBatchInfo,
    ) -> torch.Tensor:
        """What a rank sends: its shard's shortlist and, for a top-p, a last column
        with the log-sum-exp of the shard."""
        shard_width = logits_shard.shape[1]
        valid = _valid_width(rank, shard_width, self._vocab_size)
        # Without the head's padding columns, which are no tokens.
        logits_shard = logits_shard[:, :valid].float().contiguous()
        need_top_p = sampling_info.facts.need_top_p
        local = pack_shard_topk(
            logits_shard,
            max_top_k=max_top_k,
            col_offset=rank * shard_width,
            extra=int(need_top_p),
        )
        if need_top_p:
            shard_softcap_logsumexp(
                logits_shard,
                softcap=self._softcap,
                temperatures=sampling_info.temperatures,
                out=local[:, -1].view(torch.float32),
            )
        return local

    def _merge(
        self,
        *,
        gathered: torch.Tensor,
        max_top_k: int,
        sampling_info: SamplingBatchInfo,
    ) -> SparseSupport:
        support = merge_shard_topk(
            gathered,
            world=self._tp_size,
            softcap=self._softcap,
            max_top_k=max_top_k,
        )
        if sampling_info.facts.need_top_p:
            # From gathered numbers only, so every rank keeps the same tokens.
            shard_lse = gathered.view(self._tp_size, -1, gathered.shape[1])[:, :, -1]
            keep_nucleus(
                support[0],
                shard_lse=shard_lse.view(torch.float32),
                temperatures=sampling_info.temperatures,
                top_ks=sampling_info.top_ks,
                top_ps=sampling_info.top_ps,
                max_top_k=max_top_k,
            )
        return support

    def prewarm(
        self,
        *,
        device: torch.device,
        block_size: int,
        selector_top_k: int,
        shard_width: int,
        tp_group,
    ) -> None:
        """Compile the kernels at the top_k cap, for one and two requests (both
        row-count specializations), with and without a top-p, and without a
        collective. ``shard_width``: columns of the head's vocab shard."""
        top_k = _SPARSE_VERIFY_MAX_TOP_K
        last_valid = _valid_width(self._tp_size - 1, shard_width, self._vocab_size)
        if shard_topk_width(top_k) > last_valid:
            return
        fp32 = torch.float32
        q_shape = (block_size - 1, selector_top_k)
        for bs, need_top_p in itertools.product((1, 2), (False, True)):
            sampling_info = SamplingBatchInfo(
                temperatures=torch.ones((bs, 1), dtype=fp32, device=device),
                top_ps=torch.full((bs,), 0.95, dtype=fp32, device=device),
                top_ks=torch.full((bs,), top_k, dtype=torch.int32, device=device),
                min_ps=torch.zeros((bs,), dtype=fp32, device=device),
                facts=SamplingFacts.from_top_ks(
                    top_k, top_k, need_top_p=need_top_p, need_min_p=False
                ),
                vocab_size=self._vocab_size,
            )
            local = self._shortlist(
                rank=tp_group.rank_in_group,
                logits_shard=torch.zeros(
                    (bs * block_size, shard_width), dtype=fp32, device=device
                ),
                max_top_k=top_k,
                sampling_info=sampling_info,
            )
            sup_vals, sup_ids = self._merge(
                gathered=local.repeat(self._tp_size, 1),
                max_top_k=top_k,
                sampling_info=sampling_info,
            )
            sparse_chain_speculative_sampling(
                sup_vals=sup_vals,
                sup_ids=sup_ids,
                candidates=torch.zeros(
                    (bs, block_size), dtype=torch.int64, device=device
                ),
                q_ids=torch.zeros((bs, *q_shape), dtype=torch.int64, device=device),
                q_vals=torch.zeros((bs, *q_shape), dtype=fp32, device=device),
                temperatures=sampling_info.temperatures,
                top_ks=sampling_info.top_ks,
                max_top_k=top_k,
                vocab_size=self._vocab_size,
                uniform_samples=torch.zeros(
                    (bs, block_size - 1), dtype=fp32, device=device
                ),
                uniform_samples_final=torch.zeros((bs,), dtype=fp32, device=device),
            )

    def accept(
        self,
        *,
        candidates: torch.Tensor,
        support: SparseSupport,
        candidate_ids: torch.Tensor,
        q_rows: torch.Tensor,
        sampling_info: SamplingBatchInfo,
        max_top_k: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """The dense selector accept's (accept_len, bonus) on the merged support."""
        bs, block = candidates.shape
        sup_vals, sup_ids = support
        # The dense path's two draws, same shapes and order, so the RNG stream
        # continues as it would there.
        uniform_samples = torch.rand(
            (bs, block - 1), dtype=torch.float32, device=candidates.device
        )
        uniform_samples_final = torch.rand(
            (bs,), dtype=torch.float32, device=candidates.device
        )
        self.verify_ct += 1
        return sparse_chain_speculative_sampling(
            sup_vals=sup_vals,
            sup_ids=sup_ids,
            candidates=candidates,
            q_ids=candidate_ids,
            q_vals=q_rows.float(),
            temperatures=sampling_info.temperatures,
            top_ks=sampling_info.top_ks,
            max_top_k=max_top_k,
            vocab_size=self._vocab_size,
            uniform_samples=uniform_samples,
            uniform_samples_final=uniform_samples_final,
        )
