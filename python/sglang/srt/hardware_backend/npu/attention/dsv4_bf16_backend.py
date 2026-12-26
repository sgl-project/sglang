"""DeepSeek-V4 rollouts on Ascend 950 with no packed KV or index K."""

import torch

from sglang.srt.hardware_backend.npu.attention.ascend_dsv4_backend import (
    DeepseekV4AscendAttnBackend,
)
from sglang.srt.hardware_backend.npu.attention.dsv4_bf16 import bf16_sparse_attention
from sglang.srt.hardware_backend.npu.attention.dsv4_bf16_indexer import (
    bf16_c4_topk,
    lightning_metadata,
)
from sglang.srt.hardware_backend.npu.dsv4.bf16_pool import BF16TokenToKVPool
from sglang.srt.state_capturer.indexer_topk import maybe_capture_indexer_topk


class BF16AscendAttnBackend(DeepseekV4AscendAttnBackend):
    """Reuse NPU RoPE, compression, capture of logical Top-K and page tables.

    This subclass replaces the quantizing epilogue, LightningIndexer and
    mixed-quant attention with the BF16 public NPU operators. The normal
    backend does not branch on a BF16 flag per layer or token.
    """

    _uses_v4_kernel_metadata = False

    def __init__(self, model_runner, speculative_step_id=0):
        super().__init__(model_runner, speculative_step_id=speculative_step_id)
        if not isinstance(self.token_to_kv_pool, BF16TokenToKVPool):
            raise TypeError("DeepSeek-V4 BF16 requires unquantized KV pools")
        self._bf16_zero_rope_cache = {}

    def _zero_rope_for_cache(self, cache):
        expected = (*cache.shape[:-1], 64)
        key = (tuple(expected), cache.device, cache.dtype)
        rope = self._bf16_zero_rope_cache.get(key)
        if rope is None:
            rope = cache.new_zeros(expected)
            self._bf16_zero_rope_cache[key] = rope
        return rope

    def _kernel_metadata_from_parts(self, **kwargs):
        # The BF16 C4 indexer is the only A5 operator in this backend that
        # consumes a dispatch schedule. Keep it in the same graph metadata
        # lifecycle as the packed backend, while attention reads live tensors.
        if not self._dsv4_has_c4:
            return {}
        return {
            "bf16_li_metadata": lightning_metadata(
                self._dsv4_index_n_heads,
                self._dsv4_index_head_dim,
                kwargs["actual_seq_lengths_q_pa"],
                kwargs["actual_seq_lengths_kv"],
                self._dsv4_index_topk,
            )
        }

    def _refresh_graph_seq_metadata(self, ctx):
        # No speculation in this backend. Unlike the packed kernel, BF16
        # attention accepts zero lengths. Never turn an idle rank or padding
        # into a one-token request, including in the compressor's row plan.
        lengths = ctx.fm.actual_seq_lengths_kv
        lengths.copy_(ctx.live_seq_lens)
        live = 0 if ctx.is_idle_replay else ctx.raw_bs
        lengths[live:].zero_()
        ctx.live_seq_lens = lengths

    def _refresh_graph_kernel_metadata(self, ctx):
        # Last decode refresh, after the shared SWA slot translation. Slot
        # zero is live on A5. The BF16 writer uses -1 for skipped writes.
        ctx.fm.swa_loc.masked_fill_(ctx.fm.seqused == 0, -1)
        if self._dsv4_has_c4 and "bf16_li_metadata" in ctx.fm.kernel_metadata:
            fresh = self._kernel_metadata_from_parts(
                bs=ctx.bs,
                actual_seq_lengths_q_pa=ctx.fm.actual_seq_lengths_q_pa,
                actual_seq_lengths_kv=ctx.fm.actual_seq_lengths_kv,
            )["bf16_li_metadata"]
            ctx.fm.kernel_metadata["bf16_li_metadata"].copy_(fresh)

    def init_forward_metadata_for_breakable_cuda_graph_capture(self, forward_batch):
        fm = super().init_forward_metadata_for_breakable_cuda_graph_capture(
            forward_batch
        )
        # Capture/warmup has no allocator-owned output slots. In particular,
        # an all-zero C4 map must not be interpreted as completed writes to 0.
        state = fm.dsv4_prefill_graph_state
        for loc in state.locs.values():
            loc.fill_(-1)
        fm.swa_loc = torch.full(
            (state.num_tokens,),
            -1,
            device=self.device,
            dtype=torch.int64,
        )
        return fm

    def prepare_forward_metadata_for_breakable_cuda_graph_replay(
        self, capture_metadata, forward_batch, *, static_forward_batch=None
    ):
        super().prepare_forward_metadata_for_breakable_cuda_graph_replay(
            capture_metadata, forward_batch, static_forward_batch=static_forward_batch
        )
        # Bind once per bucket. Refresh only the live prefix, even if the
        # runner pads out_cache_loc with a valid physical page.
        loc = capture_metadata.swa_loc
        loc.fill_(-1)
        if forward_batch.forward_mode.is_idle():
            return
        n = forward_batch.global_num_token_non_padded_cpu
        if n == 0:
            return
        src = forward_batch.out_cache_loc[:n]
        loc[: src.numel()].copy_(
            self.token_to_kv_pool.translate_loc_from_full_to_swa(src)
        )

    def _ensure_npu_c4_indexer(self, c4_indexer, device):
        self._ensure_compressor_hadamard(c4_indexer, device)
        c4_indexer.compressor.li_kv_dtype = "bf16"

    def _compressor_epilog_npu(self, compressor, kv, forward_batch, override_loc=None):
        if not kv.shape[0]:
            return
        fm = self.forward_metadata
        loc = override_loc
        if loc is None:
            ratio = compressor.ratio
            loc = getattr(fm, f"c{ratio}_loc")
            if loc is None:
                raise ValueError(f"Missing C{ratio} slot mapping")
            # The fused compressor emits complete groups densely in batch
            # order. C4 can pad the tail with zero, a live slot on arch35.
            completed = (fm.start_pos + fm.seqused) // ratio - fm.start_pos // ratio
            rows = torch.arange(loc.numel(), device=loc.device)
            loc = loc.masked_fill(rows >= completed.sum(), -1)
        self.token_to_kv_pool.set_compress_buffer(
            compressor.layer_id, loc, kv, None, compressor.is_in_indexer
        )

    def _forward_indexer(self, c4_indexer, x, q, weights, forward_batch):
        fm = self.forward_metadata
        topk = bf16_c4_topk(
            q,
            self.token_to_kv_pool.get_compress_buffer(c4_indexer.layer_id, True),
            weights,
            fm.actual_seq_lengths_q_pa,
            fm.actual_seq_lengths_kv,
            fm.c4_page_table,
            self._dsv4_index_topk,
            metadata=(
                fm.kernel_metadata.get("bf16_li_metadata")
                if getattr(fm, "kernel_metadata", None) is not None
                else None
            ),
        )
        if getattr(fm, "dsv4_prefill_graph_state", None) is not None:
            # The parent stages the per-layer tensor instead of publishing it
            # on this path. Record the copy inside the captured segment too.
            layer = self.token_to_kv_pool.layer_mapping[c4_indexer.layer_id]
            maybe_capture_indexer_topk(layer.compress_layer_id, topk)
        return topk

    def _forward_swa(self, q, layer, forward_batch, attn_sink):
        return self._attention(q, layer, attn_sink, 0)

    def _forward_compressed(self, q, layer, forward_batch, attn_sink, compress_ratio):
        return self._attention(q, layer, attn_sink, compress_ratio)

    def _attention(self, q, layer, attn_sink, ratio):
        fm = self.forward_metadata
        pool = self.token_to_kv_pool
        swa = pool.get_swa_buffer(layer.layer_id)
        compressed = table = topk = None
        if ratio == 4:
            state = getattr(fm, "dsv4_prefill_graph_state", None)
            topk = (
                state.topk_by_layer[layer.layer_id]
                if state is not None
                else fm.c4_topk_indices
            )
        if ratio:
            compressed = pool.get_compress_buffer(layer.layer_id, False)
            table = getattr(fm, f"c{ratio}_page_table")
            if ratio == 128:
                # The sidecar may reserve more columns than the live batch.
                capacity = fm.swa_page_table.shape[1] * swa.shape[1]
                span = ratio * compressed.shape[1]
                table = table[:, : (capacity + span - 1) // span]
        # Shared MQALayer pads TP ranks for FlashMLA, then slices the output
        # back to the local head count. Ignore uninitialized padding here.
        heads = self._dsv4_q_head_num
        out = bf16_sparse_attention(
            q[:, :heads],
            swa,
            fm.swa_page_table,
            fm.actual_seq_lengths_q_pa,
            fm.actual_seq_lengths_kv,
            scale=layer.scaling,
            window=self._dsv4_sliding_window_size,
            sinks=attn_sink[:heads] if attn_sink is not None else None,
            ratio=ratio,
            compressed=compressed,
            compressed_table=table,
            topk=topk,
            swa_key_rope=self._zero_rope_for_cache(swa),
            compressed_key_rope=(
                self._zero_rope_for_cache(compressed)
                if compressed is not None
                else None
            ),
        )
        # The breakable prefill op copies into a buffer shaped like its
        # padded query. Restore that width only after evaluating local heads.
        if (
            q.shape[1] > heads
            and getattr(fm, "dsv4_prefill_graph_state", None) is not None
        ):
            return torch.nn.functional.pad(out, (0, 0, 0, q.shape[1] - heads))
        return out
