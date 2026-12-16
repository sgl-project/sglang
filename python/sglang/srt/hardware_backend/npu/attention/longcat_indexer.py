"""Native BF16 history retrieval for uniform LongCat verification batches."""

import torch


class LongCatVerifyIndexer:
    """Share the V2 schedule across layers of one four-token verify forward."""

    def __init__(self):
        self._inputs = None

    def __call__(self, query, key, weights, q_ends, kv_lengths, block_table):
        batch = q_ends.numel()
        if (
            not batch
            or q_ends.shape != (batch,)
            or kv_lengths.shape != (batch,)
            or query.shape != (batch * 4, 32, 128)
            or key.shape[1:] != (128, 1, 128)
            or not key.numel()
            or weights.shape != query.shape[:-1]
            or query.dtype != torch.bfloat16
            or key.dtype != torch.bfloat16
            or not query.is_contiguous()
            or not key.is_contiguous()
            or block_table.ndim != 2
            or block_table.size(0) != batch
            or not block_table.numel()
            or block_table.dtype != torch.int32
            or block_table.device != query.device
            or not block_table.is_contiguous()
        ):
            return None

        from sgl_kernel_npu.operators.indexer import (
            lightning_indexer_v2,
            lightning_indexer_v2_metadata,
            longcat_restore_windows,
        )

        # Capture only tensor operations on lengths. Never read device lengths
        # on the host or reuse a previous replay's schedule.
        if (
            self._inputs is None
            or self._inputs[0] is not q_ends
            or self._inputs[1] is not kv_lengths
            or self._inputs[2] is not block_table
        ):
            ends = q_ends.to(device=query.device, dtype=torch.int32)
            lengths = kv_lengths.to(device=query.device, dtype=torch.int32)
            self._cu_q = torch.cat((ends.new_zeros(1), ends))
            # Mask mode 3 subtracts the remaining query rows. Short sequences
            # need four legal key rows and ignore the history result entirely.
            self._history = (lengths - 1024).clamp_min(4)
            offsets = torch.arange(1, 5, dtype=torch.int32, device=query.device)
            self._visible = (lengths[:, None] - 4 + offsets).reshape(-1)
            self._metadata = lightning_indexer_v2_metadata(
                32,
                1,
                128,
                1024,
                cu_seqlens_q=self._cu_q,
                seqused_k=self._history,
                batch_size=batch,
                max_seqlen_q=4,
                max_seqlen_k=block_table.size(1) * key.size(1),
                layout_q="TND",
                layout_k="PA_BBND",
                mask_mode=3,
                cmp_ratio=1,
            )
            self._inputs = q_ends, kv_lengths, block_table

        indices, scores = lightning_indexer_v2(
            query,
            key,
            weights.float().contiguous(),
            1024,
            cu_seqlens_q=self._cu_q,
            seqused_k=self._history,
            block_table=block_table,
            metadata=self._metadata,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=3,
            cmp_ratio=1,
            return_value=1,
        )
        return longcat_restore_windows(indices, scores, self._visible)
