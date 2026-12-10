# SPDX-License-Identifier: Apache-2.0
"""Row-sharded target-verify exchange and DFLASH/DSpark collaborator.

Layered on ``LogitsLayout("rows")`` + ``VerifyLogitsExchange`` (#56903) and
``dspark_accept``'s pre-drawn coin hook (#51604 / #56010):

- ``VerifyRowShardExchange`` installs itself on ``LogitsProcessor`` via
  ``set_verify_exchange`` and replaces the attention-TP vocab all-gather with
  a row all-to-all (reusing ``vocab_exchange.row_all_to_all`` when present)
  returning ``(local_fp32_logits, LogitsLayout(kind="rows", ...))``.
- ``DFlashRowShardVerify`` mirrors ``DFlashSparseVerify``: owns eligibility
  checks (rank-uniform, excluding heterogeneous top-k when ``max_top_k`` is
  None) and runs greedy argmax or stock ``AcceptSampling.execute`` with
  pre-drawn sliced coins on each rank's requests, gathering the small
  per-request results through ``layout.gather_results``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Optional

import msgspec
import torch

from sglang.kernels.ops.sampling import argmax as sampling_argmax
from sglang.kernels.ops.speculative.dspark.dspark_accept import AcceptSampling
from sglang.srt.environ import envs
from sglang.srt.layers.logits_layout import (
    LogitsLayout,
    RowSlice,
    VocabSlice,
)
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.dflash_utils import (
    apply_dflash_simulated_acceptance,
    block_accept_tokens,
    is_dflash_sampling_verify_available,
)
from sglang.srt.speculative.spec_utils import (
    SIMULATE_ACC_LEN,
    SIMULATE_ACC_METHOD,
    SIMULATE_ACC_TOKEN_MODE,
    sample_simulated_acc_len,
)
from sglang.srt.utils import is_cpu, is_cuda, is_hip, is_npu

if TYPE_CHECKING:
    from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
    from sglang.srt.sampling.sampling_pipeline import VerifyStep
    from sglang.srt.sampling.verify_accept import BlockAccept

logger = logging.getLogger(__name__)


def row_shard_enabled() -> bool:
    return envs.SGLANG_OPT_DFLASH_VERIFY_ROW_SHARD.get()


def _row_all_to_all(
    group,
    local_logits: torch.Tensor,
    *,
    local_rows: int,
    vocab_size: int,
    softcap: Optional[float],
    out: Optional[torch.Tensor],
) -> torch.Tensor:
    """Transpose ``[world * local_rows, V / world]`` -> this rank's FP32 ``[local_rows, V]``."""
    try:
        from sglang.srt.distributed.device_communicators.vocab_exchange import (
            row_all_to_all,
        )

        return row_all_to_all(
            group,
            local_logits,
            local_rows=local_rows,
            vocab_size=vocab_size,
            softcap=softcap,
            out=out,
        )
    except ImportError:
        pass

    world = group.world_size
    send = local_logits.contiguous()
    recv = torch.empty_like(send)
    group.all_to_all_single(recv.view(-1), send.view(-1))
    stacked = recv.view(world, local_rows, send.shape[1])
    if out is None:
        out = torch.empty(
            (local_rows, vocab_size), dtype=torch.float32, device=send.device
        )
    if local_rows == 0:
        return out
    if stacked.is_cuda:
        from sglang.kernels.ops.activation.softcap import gathered_softcap_logits

        return gathered_softcap_logits(stacked, softcap, out)
    full = stacked.permute(1, 0, 2).reshape(local_rows, -1)[:, :vocab_size].float()
    if softcap:
        full = softcap * torch.tanh(full / softcap)
    return out.copy_(full)


class _RequestSlice(msgspec.Struct, frozen=True):
    """Per-rank view of the sampling fields read by ``AcceptSampling``."""

    temperatures: torch.Tensor
    top_ps: Optional[torch.Tensor]
    top_ks: Optional[torch.Tensor]
    min_ps: Optional[torch.Tensor]
    sampling_seeds: Optional[torch.Tensor]
    facts: Any


def _slice_sampling_info(sampling_info, lo: int, hi: int) -> _RequestSlice:
    def _rows(t):
        return None if t is None else t[lo:hi]

    return _RequestSlice(
        temperatures=sampling_info.temperatures[lo:hi],
        top_ps=_rows(sampling_info.top_ps),
        top_ks=_rows(sampling_info.top_ks),
        min_ps=_rows(sampling_info.min_ps),
        sampling_seeds=_rows(sampling_info.sampling_seeds),
        facts=sampling_info.facts,
    )


class VerifyRowShardExchange:
    """``VerifyLogitsExchange`` replacing attention-TP vocab all-gather with a row all-to-all."""

    def __init__(
        self,
        *,
        group,
        block_size: int,
        shard_width: int,
        vocab_size: int,
        valid_vocab_size: Optional[int] = None,
    ) -> None:
        self.group = group
        self.block_size = block_size
        self.shard_width = shard_width
        self.vocab_size = vocab_size
        self.valid_vocab_size = valid_vocab_size

    @classmethod
    def try_create(
        cls,
        target_lp: LogitsProcessor,
        lm_head,
        *,
        block_size: int,
    ) -> Optional[VerifyRowShardExchange]:
        """Validate all static prerequisites once and install on ``target_lp``."""
        if (
            block_size <= 0
            or not is_cuda()
            or is_hip()
            or is_npu()
            or is_cpu()
            or not target_lp.use_attn_tp_group
            or not target_lp.do_tensor_parallel_all_gather
            or target_lp.do_tensor_parallel_all_gather_dp_attn
            or target_lp.return_full_logits
            or type(target_lp)._get_logits is not LogitsProcessor._get_logits
            or not isinstance(lm_head, VocabParallelEmbedding)
        ):
            return None

        attn_tp_group = get_parallel().attn_tp_group
        world = attn_tp_group.world_size
        shard_width = int(lm_head.num_embeddings_per_partition)
        if (
            world <= 1
            or lm_head.tp_group is not attn_tp_group
            or lm_head.shard_indices.num_added_elements_padded != 0
            or shard_width * world != target_lp.vocab_size
        ):
            return None

        if (
            hasattr(attn_tp_group, "get_available_pynccl_comm")
            and attn_tp_group.get_available_pynccl_comm() is None
        ):
            return None

        exchange = cls(
            group=attn_tp_group,
            block_size=block_size,
            shard_width=shard_width,
            vocab_size=target_lp.vocab_size,
            valid_vocab_size=target_lp.valid_vocab_size,
        )
        target_lp.set_verify_exchange(exchange)
        return exchange

    def maybe_exchange(
        self,
        local_logits: torch.Tensor,
        lm_head,
        logits_metadata,
        *,
        softcap: Optional[float],
        out: Optional[torch.Tensor],
    ) -> Optional[tuple[torch.Tensor, LogitsLayout]]:
        if not logits_metadata.forward_mode.is_target_verify():
            return None
        if (
            local_logits.dim() != 2
            or local_logits.shape[1] != self.shard_width
            or local_logits.shape[0] == 0
            or local_logits.shape[0] % self.block_size != 0
        ):
            return None

        world = self.group.world_size
        num_requests = local_logits.shape[0] // self.block_size
        # Skip tiny graph buckets where row all-to-all saves no communication.
        if num_requests < world:
            return None

        per_rank = -(-num_requests // world)
        local_rows = per_rank * self.block_size
        padded_rows = local_rows * world
        send = local_logits
        if local_logits.shape[0] != padded_rows:
            send = local_logits.new_zeros((padded_rows, self.shard_width))
            send[: local_logits.shape[0]].copy_(local_logits)

        dst = None
        if (
            out is not None
            and out.dtype == torch.float32
            and out.dim() == 2
            and out.shape[0] >= local_rows
            and out.shape[1] == self.vocab_size
        ):
            dst = out[:local_rows]

        exchanged = _row_all_to_all(
            self.group,
            send,
            local_rows=local_rows,
            vocab_size=self.vocab_size,
            softcap=softcap or None,
            out=dst,
        )
        if (
            self.valid_vocab_size is not None
            and self.valid_vocab_size < self.vocab_size
        ):
            exchanged[:, self.valid_vocab_size :] = float("-inf")

        rank = self.group.rank_in_group
        layout = LogitsLayout(
            kind="rows",
            group="attn_tp",
            vocab=VocabSlice(
                start=0,
                valid=self.valid_vocab_size or self.vocab_size,
                vocab_size=self.vocab_size,
            ),
            rows=RowSlice(
                first_request=rank * per_rank,
                requests=per_rank,
                rows_per_request=self.block_size,
            ),
            valid_vocab_size=self.valid_vocab_size,
        )
        return exchanged, layout


class DFlashRowShardVerify:
    """Collaborator owning DFLASH row-sharded target-verify exchange and accept."""

    def __init__(
        self,
        *,
        exchange: VerifyRowShardExchange,
        block_size: int,
        block_verification: bool,
        simulated_acc_len_rng: Optional[torch.Generator] = None,
    ) -> None:
        self.exchange = exchange
        self.block_size = block_size
        self.block_verification = block_verification
        self._simulated_acc_len_rng = simulated_acc_len_rng
        self._logged_kinds: set[str] = set()

    @classmethod
    def try_create(
        cls,
        *,
        target_lp: Optional[LogitsProcessor],
        lm_head,
        block_size: int,
        block_verification: bool,
        simulated_acc_len_rng: Optional[torch.Generator] = None,
    ) -> Optional[DFlashRowShardVerify]:
        if target_lp is None or not row_shard_enabled():
            return None
        exchange = VerifyRowShardExchange.try_create(
            target_lp, lm_head, block_size=block_size
        )
        if exchange is None:
            return None
        return cls(
            exchange=exchange,
            block_size=block_size,
            block_verification=block_verification,
            simulated_acc_len_rng=simulated_acc_len_rng,
        )

    def eligible(
        self,
        verify: VerifyStep,
        cutoff_layout,
        *,
        has_selector_sample: bool,
        draft_input,
    ) -> bool:
        """Rank-uniform check of whether this batch can run accept on row-sharded logits."""
        batch = verify.batch
        if cutoff_layout is not None or batch.has_grammar or batch.return_logprob:
            return False
        sampling_info = batch.sampling_info
        if (
            sampling_info.facts.edits_logits
            or sampling_info.sampling_mask_batch_indices is not None
        ):
            return False
        if has_selector_sample:
            # Heterogeneous top-k without a batch-wide max_top_k can pick a narrower
            # radix_topk width per slice; keep bitwise parity with #56010's rule.
            if sampling_info.facts.need_top_k and draft_input.max_top_k is None:
                return False
            return True
        return (
            sampling_info.facts.all_greedy or not is_dflash_sampling_verify_available()
        )

    def greedy_predict(
        self,
        local_logits: torch.Tensor,
        layout: LogitsLayout,
        bs: int,
    ) -> torch.Tensor:
        """Full-batch ``[bs, block]`` target argmax gathered from row-sharded logits."""
        assert layout.rows is not None
        block = layout.rows.rows_per_request
        n = layout.rows.local_requests(bs)
        local = (
            torch.argmax(local_logits[: n * block], dim=-1).view(n, block)
            if n > 0
            else torch.empty((0, block), dtype=torch.int64, device=local_logits.device)
        )
        return layout.gather_results(local, bs, group=self.exchange.group)

    def accept_selector_sample(
        self,
        *,
        local_logits: torch.Tensor,
        layout: LogitsLayout,
        candidates: torch.Tensor,
        candidate_ids: torch.Tensor,
        q_rows: torch.Tensor,
        sampling_info: SamplingBatchInfo,
        draft_input,
        draft_probs_buf: Optional[torch.Tensor],
        prefix_lens: torch.Tensor,
        bs: int,
    ) -> tuple[BlockAccept, Optional[torch.Tensor]]:
        """Run stock ``AcceptSampling`` on this rank's request slice with pre-drawn
        full-batch coins and gather the per-request results in one collective."""
        from sglang.srt.sampling.verify_accept import BlockAccept

        assert layout.rows is not None
        block = self.block_size
        gamma = block - 1
        device = candidates.device
        req_slice = layout.rows.request_slice(bs)
        lo, hi = req_slice.start, req_slice.stop
        n = hi - lo

        # Draw full-batch coins unconditionally on every rank so RNG stays aligned
        # across peers even when trailing ranks hold 0 requests.
        uniform_samples = torch.rand((bs, gamma), dtype=torch.float32, device=device)
        uniform_final = torch.rand((bs,), dtype=torch.float32, device=device)

        sim_real = (
            SIMULATE_ACC_LEN > 0 and SIMULATE_ACC_TOKEN_MODE == "real-draft-token"
        )
        forced_num_accept_tokens = None
        if SIMULATE_ACC_LEN > 0:
            forced_num_accept_tokens = sample_simulated_acc_len(
                SIMULATE_ACC_LEN,
                SIMULATE_ACC_METHOD,
                block,
                generator=self._simulated_acc_len_rng,
            )

        ncols = 3 if sim_real else 2
        packed_local = torch.zeros((n, ncols), dtype=torch.int64, device=device)
        buffer = draft_probs_buf
        if n > 0:
            rows = local_logits[: n * block]
            vocab = int(rows.shape[-1])
            if (
                buffer is None
                or buffer.shape[0] < n
                or buffer.shape[1:] != (gamma, vocab)
            ):
                cap = n if buffer is None else max(n, buffer.shape[0] * 2)
                buffer = torch.zeros(
                    (cap, gamma, vocab), dtype=torch.float32, device=device
                )
            draft_probs = buffer[:n]
            ids = candidate_ids[lo:hi]
            try:
                draft_probs.scatter_(-1, ids, q_rows[lo:hi].float())
                correct_local, bonus_local, _ = AcceptSampling.execute(
                    candidates=candidates[lo:hi].contiguous(),
                    target_logits=rows,
                    draft_probs=draft_probs,
                    sampling_info=_slice_sampling_info(sampling_info, lo, hi),
                    draft_input=draft_input,
                    gamma=gamma,
                    verify_num_draft_tokens=block,
                    block_verification=self.block_verification,
                    uniform_samples=uniform_samples[lo:hi].contiguous(),
                    uniform_samples_final=uniform_final[lo:hi].contiguous(),
                )
            finally:
                draft_probs.scatter_(-1, ids, 0.0)
            packed_local[:, 0] = correct_local.to(torch.int64)
            packed_local[:, 1] = bonus_local.to(torch.int64)
            if sim_real:
                forced_rows = rows.view(n, block, vocab)[
                    :, forced_num_accept_tokens - 1
                ]
                packed_local[:, 2] = sampling_argmax(forced_rows).to(torch.int64)

        # One collective all-gather gives identical results on every rank (no redundant tp_sync).
        gathered = layout.gather_results(packed_local, bs, group=self.exchange.group)
        num_correct_drafts = gathered[:, 0].to(torch.int32).contiguous()
        bonus_tokens = gathered[:, 1].clone(memory_format=torch.contiguous_format)
        cap_trim_lens = torch.zeros_like(num_correct_drafts)
        accept_tokens, accept_lens = block_accept_tokens(
            candidates, num_correct_drafts, bonus_tokens
        )
        new_seq_lens = None
        if SIMULATE_ACC_LEN > 0:
            new_seq_lens = apply_dflash_simulated_acceptance(
                candidates=candidates,
                target_predict=None,
                num_correct_drafts=num_correct_drafts,
                accept_lens=accept_lens,
                bonus_tokens=bonus_tokens,
                accept_tokens=accept_tokens,
                simulate_acc_len=SIMULATE_ACC_LEN,
                simulate_acc_method=SIMULATE_ACC_METHOD,
                simulate_acc_token_mode=SIMULATE_ACC_TOKEN_MODE,
                next_token_logits=None,
                generator=self._simulated_acc_len_rng,
                prefix_lens=prefix_lens,
                new_seq_lens=None,
                forced_num_accept_tokens=forced_num_accept_tokens,
                target_bonus_tokens=(
                    gathered[:, 2].clone(memory_format=torch.contiguous_format)
                    if sim_real
                    else None
                ),
            )
            cap_trim_lens = None
        if new_seq_lens is None:
            new_seq_lens = prefix_lens + accept_lens.to(prefix_lens.dtype)
        return (
            BlockAccept(
                num_correct_drafts=num_correct_drafts,
                bonus_tokens=bonus_tokens,
                accept_lens=accept_lens,
                tokens=accept_tokens,
                cap_trim_lens=cap_trim_lens,
                new_seq_lens=new_seq_lens,
            ),
            buffer,
        )
