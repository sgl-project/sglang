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
        future_indices: Optional[torch.Tensor] = None,
        new_seq_lens: Optional[torch.Tensor] = None,
        accept_tokens: Optional[torch.Tensor] = None,
        accept_lens: Optional[torch.Tensor] = None,
        accept_tokens_stride: Optional[int] = None,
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

        # Inputs for V2 overlap worker
        self.future_indices = future_indices
        self.new_seq_lens = new_seq_lens
        self.accept_tokens = accept_tokens
        self.accept_lens = accept_lens
        self.accept_tokens_stride = (
            accept_tokens_stride
            if accept_tokens_stride is not None
            else draft_token_num
        )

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

        total_tokens = paged_kernel_lens_sum + self.draft_token_num * bs
        kv_indices = torch.empty(total_tokens, dtype=torch.int32, device=self.device)

        runner_ids.pack_read_stream(
            plan,
            req_pool_indices=req_pool_indices,
            seq_lens=paged_kernel_lens,
            indptr=cum_kv_seq_len,
            out=kv_indices,
            kind=kind,
            kv_start_idx=None if window is None else window.start,
        )

        # Pad custom_mask when CUDA graph pads batch size beyond the actual number of requests.
        mask_numel = (
            paged_kernel_lens_sum * self.draft_token_num
            + (self.draft_token_num**2) * bs
        )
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
        if window is not None:
            custom_mask = window.tree_mask(
                custom_mask,
                width=self.draft_token_num,
                read_lens_sum=paged_kernel_lens_sum,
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
        stride = self.accept_tokens_stride or self.draft_token_num
        self.accept_tokens = self.accept_tokens.reshape(-1, stride)[new_indices, :]
        self.accept_tokens = self.accept_tokens.flatten()
        self.accept_lens = self.accept_lens[new_indices]

    def merge_batch(self, spec_info: NgramVerifyInput):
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
        self_stride = self.accept_tokens_stride or self.draft_token_num
        other_stride = spec_info.accept_tokens_stride or spec_info.draft_token_num
        if self_stride == other_stride:
            self.accept_tokens = torch.cat(
                (self.accept_tokens, spec_info.accept_tokens), dim=0
            )
            self.accept_tokens_stride = self_stride
        else:
            target_stride = max(self_stride, other_stride)
            self_rows = self.accept_tokens.reshape(-1, self_stride)
            other_rows = spec_info.accept_tokens.reshape(-1, other_stride)
            if self_stride < target_stride:
                padded = self_rows.new_zeros((self_rows.shape[0], target_stride))
                padded[:, :self_stride] = self_rows
                self_rows = padded
            if other_stride < target_stride:
                padded = other_rows.new_zeros((other_rows.shape[0], target_stride))
                padded[:, :other_stride] = other_rows
                other_rows = padded
            self.accept_tokens = torch.cat((self_rows, other_rows), dim=0).flatten()
            self.accept_tokens_stride = target_stride
        self.accept_lens = torch.cat((self.accept_lens, spec_info.accept_lens), dim=0)
