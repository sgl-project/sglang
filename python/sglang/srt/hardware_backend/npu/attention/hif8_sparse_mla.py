# SPDX-License-Identifier: Apache-2.0
"""Per-forward HiF8 sparse MLA state for the Ascend KPool backend."""

import torch


class HiF8SparseMLA:
    """Own graph-stable buffers for one batch bucket, local to one backend.

    KPool selects a fixed number of valid positions for each causal row (full
    pools up to top-k, plus its tail). Layers may select different positions,
    but their counts agree. Never share a plan between draft steps or forwards.
    """

    # The fused preparation kernel expects 2048 pooled keys and up to 3 tail tokens.
    FUSED_TOPK_WIDTH = 2048 + 3

    def __init__(self, ops, device, batch_size, num_heads, capacity):
        self.ops = ops
        self.plan = torch.empty(
            ops.get_quant_sparse_flash_mla_metadata_size(device),
            dtype=torch.int32,
            device=device,
        )
        self.cu_q = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
        self.used_q = torch.empty(batch_size, dtype=torch.int32, device=device)
        self.lengths = torch.empty((capacity, 1), dtype=torch.int32, device=device)
        # GLM has no attention sink. A finite logit such as 0 or 1 would add
        # softmax mass, even when only a single token is visible.
        self.sinks = torch.full(
            (num_heads,),
            torch.finfo(torch.float32).min,
            dtype=torch.float32,
            device=device,
        )
        self.empty_rows = torch.empty((capacity, 1, 1), dtype=torch.bool, device=device)
        self.pending_draft = None
        self.signature = None
        self.last_layer = -1

    def _common(self, kv_lens, lengths):
        return dict(
            cu_seqlens_q=self.cu_q,
            seqused_q=self.used_q,
            seqused_ori_kv=kv_lens,
            ori_topk_length=lengths,
            cmp_ratio=1,
            ori_mask_mode=0,
            cmp_mask_mode=0,
            ori_win_left=-1,
            ori_win_right=-1,
            layout_q="TND",
            layout_kv="PA_BBND",
        )

    def _make_plan(self, heads, dim, max_q, max_kv, topk, common):
        generated = self.ops.quant_sparse_flash_mla_metadata(
            num_heads_q=heads,
            num_heads_kv=1,
            head_dim=dim,
            batch_size=self.used_q.numel(),
            max_seqlen_q=max_q,
            max_seqlen_ori_kv=max_kv,
            max_seqlen_cmp_kv=0,
            ori_topk=topk,
            cmp_topk=0,
            has_ori_kv=True,
            has_cmp_kv=False,
            **common,
        )
        if generated.shape != self.plan.shape:
            raise RuntimeError(
                f"Unexpected HiF8 metadata shape {generated.shape}, expected {self.plan.shape}"
            )
        self.plan.copy_(generated)

    def prepare_draft(self, stream, seed, query_ends, kv_lens, max_kv, dim):
        """Record one plan per draft step after the graph inputs become ready."""
        from sgl_kernel_npu.operators.attention.prepare_hif8_qsmla import (
            prepare_hif8_qsmla,
        )

        rows, topk = seed.shape
        heads = self.sinks.numel()
        lengths = self.lengths[:rows]
        stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(stream):
            prepare_hif8_qsmla(
                seed.view(rows, 1, topk),
                query_ends,
                self.cu_q,
                self.used_q,
                lengths,
                self.empty_rows[:rows],
            )
            self._make_plan(heads, dim, 1, max_kv, topk, self._common(kv_lens, lengths))
        geometry = (rows, heads, dim, topk, 1, True)
        self.pending_draft = stream, seed.data_ptr(), geometry, max_kv

    def forward(
        self,
        layer,
        q,
        cache,
        indices,
        block_table,
        query_ends,
        kv_lens,
        max_q,
        *,
        fixed_width=False,
    ):
        rows, heads, dim = q.shape
        if rows == 0:
            return q
        if heads != self.sinks.numel() or rows > self.lengths.shape[0]:
            raise ValueError("HiF8 Q exceeds the captured batch geometry")
        indices = indices.reshape(rows, 1, -1).int()
        if fixed_width and indices.shape[-1] == self.FUSED_TOPK_WIDTH:
            # KPool returns a compact history, the visible tail, then -1.
            # Consume that order without mutating the MTP carry.
            ordered = indices.contiguous()
        else:
            sentinel = torch.iinfo(torch.int32).max
            ordered = indices.masked_fill(indices < 0, sentinel).sort(dim=-1).values
            ordered.masked_fill_(ordered == sentinel, -1)
        topk = ordered.shape[-1]
        lengths = self.lengths[:rows]
        empty_rows = self.empty_rows[:rows]
        common = self._common(kv_lens, lengths)
        signature = (rows, heads, dim, topk, max_q, fixed_width)
        if self.pending_draft is not None:
            stream, source, geometry, max_kv = self.pending_draft
            self.pending_draft = None
            torch.npu.current_stream().wait_stream(stream)
            if (
                geometry == signature
                and source == ordered.data_ptr()
                and max_kv == block_table.shape[1] * cache.shape[1]
            ):
                self.signature = signature
                self.last_layer = layer.layer_id - 1
            else:
                self.signature = None
        # Capture may follow warmup on the same metadata object. Record the
        # producer again at the first layer so every replay recomputes the plan.
        if self.signature != signature or layer.layer_id <= self.last_layer:
            if (
                fixed_width
                and rows == max_q * kv_lens.numel()
                and topk == self.FUSED_TOPK_WIDTH
                and query_ends.is_contiguous()
            ):
                from sgl_kernel_npu.operators.attention.prepare_hif8_qsmla import (
                    prepare_hif8_qsmla,
                )

                prepare_hif8_qsmla(
                    ordered, query_ends, self.cu_q, self.used_q, lengths, empty_rows
                )
            else:
                self.cu_q[1:].copy_(query_ends)
                self.used_q.copy_(self.cu_q[1:] - self.cu_q[:-1])
                # TND offsets span physical Q, including graph padding. seqused_q
                # carries the live query lengths (zero for inactive requests).
                if fixed_width:
                    self.cu_q[1:].copy_(
                        torch.arange(
                            1, kv_lens.numel() + 1, device=q.device, dtype=torch.int32
                        )
                        * max_q
                    )
                else:
                    self.cu_q[-1:].fill_(rows)
                lengths.copy_((ordered >= 0).sum(dim=-1, dtype=torch.int32))
                valid = (
                    torch.arange(rows, device=q.device, dtype=torch.int32)
                    < query_ends[-1]
                )
                lengths.masked_fill_(~valid[:, None], 0)
                torch.eq(lengths.unsqueeze(-1), 0, out=empty_rows)
            self._make_plan(
                heads, dim, max_q, block_table.shape[1] * cache.shape[1], topk, common
            )
            self.signature = signature
        self.last_layer = layer.layer_id
        query, descale = layer.scheme.quantize_query(q)
        output, _ = self.ops.quant_sparse_flash_mla(
            query,
            q_descale=descale,
            ori_kv=cache,
            ori_kv_descale=layer.scheme.k_scale,
            ori_sparse_indices=ordered,
            ori_block_table=block_table,
            metadata=self.plan,
            sinks=self.sinks,
            softmax_scale=layer.scaling,
            topk_value_mode=1,
            return_softmax_lse=False,
            **common,
        )
        # Empty rows include graph padding and unused DP slots.
        return output.masked_fill_(empty_rows, 0)
