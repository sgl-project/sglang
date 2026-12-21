"""DFLASH sampled verify on each row's top-k support (SGLANG_OPT_DFLASH_SPARSE_VERIFY).

With TP > 1, verify can leave each rank holding its vocab shard of the logits.
For a softcapped target and a sampled batch whose top-k the support reproduces,
each rank packs its shard's shortlist, the shortlists are all-gathered and
merged into the top-k of the full softcapped rows, and the chain sampler runs
on that support instead of on the all-gathered full-vocab logits.

``DFlashShardTopK`` takes only the dense verify's radix top-k from the shards and
leaves its accept as it is: each rank softcaps its shard and shortlists it under
one total order, and the merged top-k holds the ids the dense verify selects on
the gathered rows, with the same float values. A start-up check on the serving
torch build and device confirms that before the path opens.
"""

import logging
from typing import Optional, Tuple

import torch

from sglang.kernels.ops.activation.softcap import gathered_softcap_logits
from sglang.kernels.ops.sampling.topk import radix_topk
from sglang.kernels.ops.speculative.dflash_candidates import MAX_PACKED_ID
from sglang.kernels.ops.speculative.dflash_sparse_verify import (
    SHARD_TOPK_WIDTH,
    merge_shard_topk,
    pack_shard_topk,
    pack_softcapped_shard_topk,
    shard_topk_width,
    sparse_chain_speculative_sampling,
)
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.runtime_context import get_parallel
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.sampling_pipeline import VerifyStep
from sglang.srt.speculative.dflash_utils import (
    TargetTopK,
    is_dflash_sampling_verify_available,
)
from sglang.srt.utils import is_cuda, is_flashinfer_available, is_gfx95_supported

logger = logging.getLogger(__name__)

# Measured at top_k 64. A larger cap widens each row's merge sort to
# tp_size * next_power_of_2(top_k + 16) keys.
_SPARSE_VERIFY_MAX_TOP_K = 64

SparseSupport = Tuple[torch.Tensor, torch.Tensor]

# Narrower rows can take a torch.topk path where tied ids race for the last slots:
# aten's single-block gather below 20000 columns (TensorTopK.cu, v2.11),
# torch._native's gfx950 radix kernel up to 32768 (v2.15).
# Drop the floor once both keep the lowest ids; the start-up check guards the rest.
_SHARD_TOPK_MIN_VOCAB = 32769
# The start-up check's top-k sizes: the widest, and one in torch.topk's small sort.
_PROBE_TOP_KS = (SHARD_TOPK_WIDTH, 20)
# Distinct logit levels of a probe row; few, so every row is full of tied values.
_PROBE_LEVELS = 4096
# Arbitrary: each of the five kinds of probe row under eight id patterns.
_PROBE_ROW_PERIOD = 40
# Arbitrary; bounds the check's row counts and its two [rows, vocab] buffers.
# Larger batches keep the dense gather.
_PROBE_MAX_BATCH = 64


def _tie_probe(
    *, world: int, num_rows: int, shard_width: int, device: torch.device
) -> torch.Tensor:
    """Rank-major ``[world, rows, shard]`` logits whose rows are full of tied values:
    a few levels, one value, a saturated softcap, signed zeros or many NaNs, by row."""
    vocab = world * shard_width
    period = min(num_rows, _PROBE_ROW_PERIOD)
    ids = torch.arange(vocab, device=device).view(world, 1, shard_width)
    rows = torch.arange(period, device=device).view(1, period, 1)
    # Knuth's multiplicative hash: a level per (row, id), unrelated to chunk and shard.
    level = (((ids + 7919 * rows) * 2654435761) >> 20) % _PROBE_LEVELS
    kind = rows % 5
    x = level.float() / 256.0
    x = torch.where(kind == 1, 1.0, x)
    # Far past the softcap, so most of the row collapses onto its limit.
    x = torch.where(kind == 2, level.float(), x)
    x = torch.where(kind == 3, (level % 3 - 1).float() * 0.0, x)
    nan_levels = -(-2 * SHARD_TOPK_WIDTH * _PROBE_LEVELS // vocab)
    x = torch.where((kind == 4) & (level < nan_levels), float("nan"), x)
    return x[:, torch.arange(num_rows, device=device) % period]


def _float_equal(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return ((a == b) | (a.isnan() & b.isnan())).all()


def _same_topk(*, dense, logits: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Whether both top-k give the dense accept the same probabilities:
    equal floats place by place (NaN equal to NaN), the same value at the same id."""
    dense_logits, dense_ids = dense
    by_id, dense_by_id = ids.argsort(dim=-1), dense_ids.argsort(dim=-1)
    return (
        _float_equal(dense_logits, logits)
        & (dense_ids.gather(1, dense_by_id) == ids.gather(1, by_id)).all()
        & _float_equal(dense_logits.gather(1, dense_by_id), logits.gather(1, by_id))
    )


def _group_min(*, value: int, cpu_group) -> int:
    """``value`` reduced to the group's minimum, so every rank acts on one answer."""
    reduced = torch.tensor([value], dtype=torch.int64)
    torch.distributed.all_reduce(
        reduced, op=torch.distributed.ReduceOp.MIN, group=cpu_group
    )
    return int(reduced.item())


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
            # merge_shard_topk softcaps this packing;
            # a plain deferred shard keeps the dense gather.
            and logits_processor is not None
            and bool(logits_processor.final_logit_softcapping)
            # Verify gets this head's vocab shard (its logical width, whatever the
            # weight layout); a padded one carries columns past the vocabulary.
            and isinstance(lm_head, VocabParallelEmbedding)
            and tp_size * lm_head.num_embeddings_per_partition
            == logits_processor.vocab_size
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
            and not facts.need_top_p
            and not facts.need_min_p
            and shard_topk_width(max_top_k) <= shard_width
            and self._tp_size * shard_width == self._vocab_size
            # A sampling mask is captured from the full target distribution.
            and sampling_info.sampling_mask_batch_indices is None
        )

    def support(
        self, *, tp_group, logits_shard: torch.Tensor, max_top_k: int
    ) -> SparseSupport:
        """The top-k of the full softcapped rows, from this rank's vocab shard."""
        num_rows, shard_width = logits_shard.shape
        local = pack_shard_topk(
            logits_shard,
            max_top_k=max_top_k,
            col_offset=tp_group.rank_in_group * shard_width,
        )
        gathered = torch.empty(
            (tp_group.world_size * num_rows, local.shape[1]),
            dtype=local.dtype,
            device=local.device,
        )
        tp_group.all_gather_into_tensor(gathered, local)
        return merge_shard_topk(
            gathered,
            world=tp_group.world_size,
            softcap=self._softcap,
            max_top_k=max_top_k,
        )

    def prewarm(
        self,
        *,
        device: torch.device,
        block_size: int,
        selector_top_k: int,
        tp_group,
    ) -> None:
        """Compile the kernels at the top_k cap, for one and two requests (both
        row-count specializations), without a collective."""
        shard_width = self._vocab_size // self._tp_size
        top_k = _SPARSE_VERIFY_MAX_TOP_K
        if shard_topk_width(top_k) > shard_width:
            return
        fp32 = torch.float32
        q_shape = (block_size - 1, selector_top_k)
        for bs in (1, 2):
            local = pack_shard_topk(
                torch.zeros((bs * block_size, shard_width), dtype=fp32, device=device),
                max_top_k=top_k,
                col_offset=tp_group.rank_in_group * shard_width,
            )
            sup_vals, sup_ids = merge_shard_topk(
                local.repeat(self._tp_size, 1),
                world=self._tp_size,
                softcap=self._softcap,
                max_top_k=top_k,
            )
            sparse_chain_speculative_sampling(
                sup_vals=sup_vals,
                sup_ids=sup_ids,
                candidates=torch.zeros(
                    (bs, block_size), dtype=torch.int64, device=device
                ),
                q_ids=torch.zeros((bs, *q_shape), dtype=torch.int64, device=device),
                q_vals=torch.zeros((bs, *q_shape), dtype=fp32, device=device),
                temperatures=torch.ones((bs, 1), dtype=fp32, device=device),
                top_ks=torch.full((bs,), top_k, dtype=torch.int32, device=device),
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


class DFlashShardTopK:
    """The dense selector verify's radix top-k, taken from the target's vocab shards;
    ``prewarm`` opens it for the row counts at which it matches ``radix_topk``."""

    def __init__(self, *, softcap: float, vocab_size: int, tp_size: int) -> None:
        self._softcap = softcap
        self._vocab_size = vocab_size
        self._tp_size = tp_size
        # Verify row counts the start-up check went through; none keeps the gather.
        self._checked_rows: frozenset = frozenset()
        # Verify steps whose top-k came from the shards; reported in /server_info.
        self.verify_ct = 0

    @classmethod
    def create(
        cls,
        *,
        logits_processor: Optional[LogitsProcessor],
        tp_size: int,
        has_selector: bool,
        lm_head: torch.nn.Module,
    ) -> Optional["DFlashShardTopK"]:
        if not (
            # HIP prewarms the sampler, and so runs the start-up check, on gfx95 only;
            # there radix_topk is torch.topk, not FlashInfer's select as on CUDA.
            is_gfx95_supported()
            and is_dflash_sampling_verify_available()
            and not is_flashinfer_available()
            and has_selector
            and tp_size > 1
            and logits_processor is not None
            # The shortlist is of softcapped values.
            and bool(logits_processor.final_logit_softcapping)
            # Every rank holds an unpadded vocab shard at least a shortlist wide.
            and isinstance(lm_head, VocabParallelEmbedding)
            and tp_size * lm_head.num_embeddings_per_partition
            == logits_processor.vocab_size
            and logits_processor.valid_vocab_limit == logits_processor.vocab_size
            and SHARD_TOPK_WIDTH <= lm_head.num_embeddings_per_partition
            # The shortlist carries each token id in an fp32.
            and logits_processor.vocab_size < MAX_PACKED_ID
            and logits_processor.vocab_size >= _SHARD_TOPK_MIN_VOCAB
            # The logits probes read the gathered rows of every verify.
            and not envs.SGLANG_ENABLE_NAN_LOGITS_CHECK.get()
            and not envs.SGLANG_ENABLE_ASYNC_ASSERT.get()
        ):
            return None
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
        uniform_top_k_value: Optional[int],
        num_rows: int,
        shard_width: int,
    ) -> bool:
        """Whether this sampled batch's dense verify reads its logits only through
        one radix top-k of at most ``SHARD_TOPK_WIDTH`` per row."""
        sampling_info = verify.batch.sampling_info
        facts = sampling_info.facts
        # The facts' edits_logits covers grammar, penalties, logit bias, custom
        # logit processors, the watermark and the NaN sanitize.
        if verify.batch.return_logprob or facts.edits_logits:
            return False
        return (
            # Implied by the next two lines; it routes the accept to its top-k branch,
            # the only one that does without the logits.
            facts.need_top_k
            # A per-row top_k masks by rank, also inside a run of tied values,
            # whose order is not radix_topk's; one top_k reads the selection only.
            and uniform_top_k_value == max_top_k
            and max_top_k <= SHARD_TOPK_WIDTH
            # Top-p weighs the kept mass against the full rows.
            and not facts.need_top_p
            # Only at the row counts prewarm compared with the dense top-k.
            and num_rows in self._checked_rows
            and self._tp_size * shard_width == self._vocab_size
            # A sampling mask is captured from the full target distribution.
            and sampling_info.sampling_mask_batch_indices is None
        )

    def topk(self, *, tp_group, logits_shard: torch.Tensor) -> TargetTopK:
        """The ``SHARD_TOPK_WIDTH`` largest of the full softcapped rows, from this
        rank's vocab shard: the ids and values the dense verify's top-k selects."""
        num_rows, shard_width = logits_shard.shape
        local = pack_softcapped_shard_topk(
            logits_shard,
            softcap=self._softcap,
            col_offset=tp_group.rank_in_group * shard_width,
        )
        gathered = torch.empty(
            (tp_group.world_size * num_rows, local.shape[1]),
            dtype=local.dtype,
            device=local.device,
        )
        tp_group.all_gather_into_tensor(gathered, local)
        logits, ids = merge_shard_topk(
            gathered,
            world=tp_group.world_size,
            softcap=None,
            max_top_k=SHARD_TOPK_WIDTH,
            ids_dtype=torch.int64,
        )
        self.verify_ct += 1
        return TargetTopK(logits=logits, ids=ids, vocab_size=self._vocab_size)

    def prewarm(
        self, *, device: torch.device, block_size: int, max_batch_size: int, tp_group
    ) -> None:
        """Compile the kernels, then open the path for the verify row counts at which,
        on this torch build and device, ``_matches_dense`` holds."""
        shard_width = self._vocab_size // self._tp_size
        max_rows = block_size * min(max_batch_size, _PROBE_MAX_BATCH)
        # torch.topk sorts a lone row whole, with ties in another order.
        row_counts = [r for r in range(block_size, max_rows + 1, block_size) if r > 1]
        same = bool(row_counts) and self._matches_dense(
            device=device, row_counts=row_counts
        )
        # A step's own launch on this rank's shard, so that none compiles in traffic.
        pack_softcapped_shard_topk(
            torch.zeros((block_size, shard_width), dtype=torch.float32, device=device),
            softcap=self._softcap,
            col_offset=tp_group.rank_in_group * shard_width,
        )
        # One answer for the group: with one rank on the shards and one on the gather,
        # their collectives would cross.
        agreed_rows = _group_min(
            value=max_rows if same else 0, cpu_group=tp_group.cpu_group
        )
        self._checked_rows = frozenset(r for r in row_counts if r <= agreed_rows)
        if tp_group.rank_in_group != 0 or not row_counts:
            return
        if self._checked_rows:
            logger.info(
                "DFLASH verify takes its top-k from the vocab shards for sampled "
                "batches with one top_k <= %d, up to %d rows.",
                SHARD_TOPK_WIDTH,
                agreed_rows,
            )
        else:
            logger.warning(
                "DFLASH verify keeps the dense gather: on rows of tied logits the "
                "vocab shards' top-k is not this torch build's."
            )

    def _matches_dense(self, *, device: torch.device, row_counts: list) -> bool:
        """Whether rows full of tied logits come out of the shards as they come out
        of the dense verify's softcap and top-k, at each of ``row_counts``."""
        world, shard_width = self._tp_size, self._vocab_size // self._tp_size
        max_rows = row_counts[-1]
        probe = _tie_probe(
            world=world, num_rows=max_rows, shard_width=shard_width, device=device
        )
        full = gathered_softcap_logits(
            probe,
            self._softcap,
            torch.empty(
                (max_rows, self._vocab_size), dtype=torch.float32, device=device
            ),
        )
        packed = torch.stack(
            [
                pack_softcapped_shard_topk(
                    probe[rank], softcap=self._softcap, col_offset=rank * shard_width
                )
                for rank in range(world)
            ]
        )
        same = torch.ones((), dtype=torch.bool, device=device)
        for rows in row_counts:
            logits, ids = merge_shard_topk(
                packed[:, :rows].reshape(world * rows, -1),
                world=world,
                softcap=None,
                max_top_k=SHARD_TOPK_WIDTH,
                ids_dtype=torch.int64,
            )
            for k in _PROBE_TOP_KS:
                same &= _same_topk(
                    dense=radix_topk(full[:rows], k),
                    logits=logits[:, :k],
                    ids=ids[:, :k],
                )
        return bool(same)
