from __future__ import annotations

from typing import List, Optional

import torch

from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind, WindowRead
from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.speculative.spec_info import SpecInput, SpecInputType


class NgramVerifyInput(SpecInput):
    def __init__(
        self,
        draft_token: torch.Tensor = None,
        custom_mask: torch.Tensor = None,
        positions: torch.Tensor = None,
        retrieve_index: torch.Tensor = None,
        retrieve_next_token: torch.Tensor = None,
        retrieve_next_sibling: torch.Tensor = None,
        draft_token_num: int = None,
        is_compact_mask: bool = False,
        paged_kernel_lens_capacity: Optional[int] = None,
        grammar: BaseGrammarObject = None,
        future_indices: Optional[torch.Tensor] = None,
        new_seq_lens: Optional[torch.Tensor] = None,
        accept_tokens: Optional[torch.Tensor] = None,
        accept_lens: Optional[torch.Tensor] = None,
        accept_index: Optional[torch.Tensor] = None,
    ):
        super().__init__(SpecInputType.NGRAM_VERIFY)
        self.draft_token = draft_token
        self.custom_mask = custom_mask
        self.positions = positions
        self.retrieve_index = retrieve_index
        self.retrieve_next_token = retrieve_next_token
        self.retrieve_next_sibling = retrieve_next_sibling
        self.draft_token_num = draft_token_num
        self.num_tokens_per_req = draft_token_num
        self.num_tokens_for_logprob_per_req = draft_token_num
        self.is_compact_mask = is_compact_mask
        self.paged_kernel_lens_capacity = paged_kernel_lens_capacity
        self.grammar = grammar

        # Inputs for V2 overlap worker
        self.future_indices = future_indices
        self.new_seq_lens = new_seq_lens
        self.accept_tokens = accept_tokens
        self.accept_lens = accept_lens
        self.accept_index = accept_index

        self.device = (
            custom_mask.device if custom_mask is not None else new_seq_lens.device
        )

    @property
    def max_tree_depth(self) -> int:
        # NGRAM trees are node-budgeted with no depth cap: the corpus BFS only
        # stops on the node budget, so a single long match can chain all
        # draft_token_num nodes (spec_steps is meaningless for this tree).
        return self.draft_token_num

    @property
    def tree_topk(self) -> int:
        # Irregular tree: per-level branching follows the corpus matches.
        return -1

    def generate_attn_arg_prefill(
        self,
        *,
        req_pool_indices: torch.Tensor,
        paged_kernel_lens: torch.Tensor,
        paged_kernel_lens_sum: int,
        runner_ids: RunnerIds,
        plan: IterationIds,
        kind: IdSpaceKind = IdSpaceKind.FULL,
        window: Optional[WindowRead] = None,
    ):
        """CSR verify args. ``paged_kernel_lens`` excludes the verify tokens and
        is widened here; the `RunnerIds` packs the read ids straight into
        ``kv_indices``. Under a ``window`` read, the mask carries the window."""
        bs = req_pool_indices.numel()

        cum_kv_seq_len = torch.zeros((bs + 1,), dtype=torch.int32, device=self.device)

        paged_kernel_lens = paged_kernel_lens + self.draft_token_num
        cum_kv_seq_len[1:] = torch.cumsum(paged_kernel_lens, dim=0)

        self.qo_indptr = (
            torch.arange(0, bs + 1, dtype=torch.int32, device=self.device)
            * self.draft_token_num
        )

        if paged_kernel_lens_sum is not None:
            kv_indices_capacity = paged_kernel_lens_sum + self.draft_token_num * bs
        else:
            kv_indices_capacity = self.paged_kernel_lens_capacity
            if kv_indices_capacity is None:
                raise RuntimeError(
                    "GPU-only NGRAM attention requires a KV-indices capacity."
                )
            raw_bs = self.custom_mask.numel() // (self.draft_token_num**2)
            # FlashInfer CUDA graphs pad seq_lens with 1. The host allocation
            # watermark covers real requests only, so account for graph rows.
            kv_indices_capacity += (bs - raw_bs) * (self.draft_token_num + 1)

        torch._assert_async(cum_kv_seq_len[-1] <= kv_indices_capacity)

        kv_indices = torch.empty(
            kv_indices_capacity, dtype=torch.int32, device=self.device
        )

        runner_ids.pack_read_stream(
            plan,
            req_pool_indices=req_pool_indices,
            seq_lens=paged_kernel_lens,
            indptr=cum_kv_seq_len,
            out=kv_indices,
            kind=kind,
            kv_start_idx=None if window is None else window.start,
        )

        mask_numel = kv_indices_capacity * self.draft_token_num
        if self.is_compact_mask:
            from sglang.srt.speculative.spec_utils import pack_ngram_full_mask

            custom_mask = torch.empty(mask_numel, dtype=torch.bool, device=self.device)
            pack_ngram_full_mask(
                self.custom_mask,
                cum_kv_seq_len,
                custom_mask,
                self.draft_token_num,
            )
        else:
            # Pad when CUDA graph adds synthetic requests to the captured batch.
            custom_mask = self.custom_mask
            if custom_mask.numel() < mask_numel:
                custom_mask = torch.cat(
                    [
                        custom_mask,
                        torch.full(
                            (mask_numel - custom_mask.numel(),),
                            True,
                            dtype=torch.bool,
                            device=self.device,
                        ),
                    ],
                    dim=0,
                )

        return kv_indices, cum_kv_seq_len, self.qo_indptr, custom_mask

    def filter_batch(
        self,
        new_indices: torch.Tensor,
        new_indices_cpu: Optional[List[int]] = None,
    ):
        if self.future_indices is not None:
            self.future_indices = self.future_indices[new_indices]
            return

        if self.new_seq_lens is not None:
            self.new_seq_lens = self.new_seq_lens[new_indices]
        self.accept_tokens = self.accept_tokens.reshape(-1, self.draft_token_num)[
            new_indices, :
        ]
        self.accept_tokens = self.accept_tokens.flatten()
        self.accept_lens = self.accept_lens[new_indices]
        if self.accept_index is not None:
            d = self.draft_token_num
            accept_2d = self.accept_index.reshape(-1, d)[new_indices]  # (new_bs, d)
            # Remap global indices: old row i had offset old_i*d, new row j needs offset j*d
            old_indices = new_indices
            new_i = torch.arange(len(old_indices), device=accept_2d.device)
            shift = (
                ((new_i - old_indices) * d).to(accept_2d.dtype).unsqueeze(1)
            )  # (new_bs, 1)
            self.accept_index = torch.where(
                accept_2d != -1, accept_2d + shift, accept_2d
            )

    def merge_batch(self, spec_info: NgramVerifyInput):
        self_bs = self.accept_lens.shape[0]
        d = self.draft_token_num
        if self.future_indices is not None:
            assert spec_info.future_indices is not None
            self.future_indices = torch.cat(
                (self.future_indices, spec_info.future_indices), dim=0
            )
            return

        if self.new_seq_lens is not None:
            assert spec_info.new_seq_lens is not None
            self.new_seq_lens = torch.cat(
                (self.new_seq_lens, spec_info.new_seq_lens), dim=0
            )
        self.accept_tokens = torch.cat(
            (self.accept_tokens, spec_info.accept_tokens), dim=0
        )
        self.accept_lens = torch.cat((self.accept_lens, spec_info.accept_lens), dim=0)
        if self.accept_index is not None and spec_info.accept_index is not None:
            # Shift incoming accept_index by self_bs * d for non-(-1) values
            other_index = torch.where(
                spec_info.accept_index != -1,
                spec_info.accept_index + self_bs * d,
                spec_info.accept_index,
            )
            self.accept_index = torch.cat((self.accept_index, other_index), dim=0)
