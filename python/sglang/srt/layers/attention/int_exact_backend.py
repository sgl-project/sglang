"""Integer-exact attention backend (--attention-backend int_exact).

Keys and values are quantized when written into an int8 cache with fp32 scales per token
and KV head; the attention itself is sglang.kernels.ops.attention.int_exact_attention.
A query's output depends only on its own prefix: not on the batch, the chunking of its
prefill or the device. TritonAttnBackend provides the metadata.
"""

from typing import Dict, Optional, Tuple

import torch

from sglang.kernels.ops.attention.int_exact_attention import (
    decode_workspace_sizes,
    int_exact_paged_attention,
)
from sglang.kernels.ops.kvcache.int_exact_store import int_exact_store_kv
from sglang.srt.layers.attention.triton_backend import TritonAttnBackend

# (pool key buffer address, layer id) -> (k8, k_scale, v8, v_scale). Keyed by the pool,
# not the backend: every backend over the same pool shares the codes and scales.
_INT8_CACHES: Dict[Tuple[int, int], Tuple[torch.Tensor, ...]] = {}

class IntExactAttnBackend(TritonAttnBackend):
    """Integer-exact attention: TritonAttnBackend's metadata, the int8 cache and the exact
    kernel. Causal decoder attention (GQA / MHA) with sliding windows and sinks."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # [last layer id, (q_start, q_lens, int32 seq_lens)] of the current decode forward
        self._decode_meta_memo = None
        # The decode sums and counts (int32, zero between calls), allocated once and never
        # replaced: captured CUDA graphs keep their addresses.
        self._decode_ws: Optional[Tuple[torch.Tensor, ...]] = None

    def _decode_workspace(
        self, batch: int, num_heads: int, head_dim: int, num_kv_heads: int
    ) -> Optional[Tuple[torch.Tensor, ...]]:
        """The zeroed decode workspace, sized once for the request pool's largest batch on
        first use outside capture; None (the kernel zero-fills its own sums) otherwise."""
        if self._decode_ws is None:
            if torch.cuda.is_current_stream_capturing():
                return None
            reqs = self.req_to_token.shape[0]
            sizes = decode_workspace_sizes(reqs * num_heads, head_dim, reqs * num_kv_heads)
            self._decode_ws = tuple(
                torch.zeros(n, dtype=torch.int32, device=self.req_to_token.device)
                for n in sizes
            )
        needed = decode_workspace_sizes(batch * num_heads, head_dim, batch * num_kv_heads)
        if any(w.numel() < n for w, n in zip(self._decode_ws, needed)):
            return None
        return self._decode_ws

    def _decode_meta(self, forward_batch, layer_id: int):
        """Decode's query starts, query lengths and int32 key counts, made once per forward
        by its first attention layer: a layer id not above the last one starts a forward."""
        memo = self._decode_meta_memo
        if memo is None or layer_id <= memo[0]:
            seq_lens = forward_batch.seq_lens
            B = seq_lens.shape[0]
            memo = self._decode_meta_memo = [
                layer_id,
                (
                    torch.arange(B, dtype=torch.int32, device=seq_lens.device),
                    torch.ones(B, dtype=torch.int32, device=seq_lens.device),
                    seq_lens.to(torch.int32),
                ),
            ]
        memo[0] = layer_id
        return memo[1]

    def _int8_cache(self, layer) -> Tuple[torch.Tensor, ...]:
        """The layer's int8 keys and values with fp32 scales. With a one-byte pool (the
        int_exact quantization's default) the codes live in the pool's own storage."""
        kb, vb = self.kv_layers.read(layer.layer_id).kv()
        key = (kb.data_ptr(), layer.layer_id)
        if key not in _INT8_CACHES:
            if layer.qk_head_dim != layer.v_head_dim:
                raise NotImplementedError("int_exact attention: MLA")
            rows, KV, D = kb.shape
            dev = kb.device
            if kb.element_size() == 1:
                k8, v8 = kb.view(torch.int8), vb.view(torch.int8)
            else:
                k8, v8 = (
                    torch.zeros(rows, KV, D, dtype=torch.int8, device=dev)
                    for _ in range(2)
                )
            _INT8_CACHES[key] = (
                k8,
                torch.ones(rows, KV, dtype=torch.float32, device=dev),
                v8,
                torch.ones(rows, KV, dtype=torch.float32, device=dev),
            )
        return _INT8_CACHES[key]

    def _save(self, k, v, layer, forward_batch, save_kv_cache: bool) -> None:
        if k is None:
            # A fused kernel wrote the pool instead of passing k and v.
            raise RuntimeError("int_exact attention: k and v were not passed")
        loc = forward_batch.out_cache_loc
        if not save_kv_cache or not loc.numel():
            return
        k8, ks, v8, vs = self._int8_cache(layer)
        KV, D = layer.tp_k_head_num, layer.qk_head_dim
        kb, _ = self.kv_layers.read(layer.layer_id).kv()
        # Rows rounded to a two-byte pool's dtype; a one-byte pool's dtype is only its label.
        dtype = kb.dtype if kb.element_size() > 1 else k.dtype
        int_exact_store_kv(
            k.reshape(-1, KV * D).to(dtype),
            v.reshape(-1, KV * D).to(dtype),
            loc,
            k8,
            ks,
            v8,
            vs,
            num_kv_heads=KV,
            head_dim=D,
        )

    def _attend(
        self,
        q,
        layer,
        forward_batch,
        *,
        q_start,
        q_lens,
        max_qlen,
        seq_lens,
        sinks,
        decode_workspace=None,
    ):
        H, KV, D = layer.tp_q_head_num, layer.tp_k_head_num, layer.v_head_dim
        q = q.reshape(-1, H * D)
        o = torch.empty(q.shape[0], H * D, dtype=q.dtype, device=q.device)
        k8, ks, v8, vs = self._int8_cache(layer)
        # SGLang's sliding_window_size is the window minus one.
        window = layer.sliding_window_size + 1 if layer.sliding_window_size >= 0 else 0
        return int_exact_paged_attention(
            q,
            k8,
            v8,
            ks,
            vs,
            o,
            self.req_to_token,
            forward_batch.req_pool_indices,
            seq_lens,
            q_start,
            q_lens,
            max_qlen,
            num_heads=H,
            num_kv_heads=KV,
            head_dim=D,
            scale=layer.scaling,
            sinks=sinks,
            window=window,
            decode_workspace=decode_workspace,
        )

    def forward_extend(
        self, q, k, v, layer, forward_batch, save_kv_cache=True, sinks=None, **kwargs
    ):
        if forward_batch.forward_mode.is_target_verify():
            raise NotImplementedError("int_exact attention: speculative verify")
        self._save(k, v, layer, forward_batch, save_kv_cache)
        q_lens = forward_batch.extend_seq_lens.to(torch.int32)
        max_qlen = (
            max(forward_batch.extend_seq_lens_cpu)
            if forward_batch.extend_seq_lens_cpu
            else int(q_lens.max())
        )
        return self._attend(
            q,
            layer,
            forward_batch,
            q_start=forward_batch.extend_start_loc.to(torch.int32),
            q_lens=q_lens,
            max_qlen=max_qlen,
            seq_lens=forward_batch.seq_lens.to(torch.int32),
            sinks=sinks,
        )

    def forward_decode(
        self, q, k, v, layer, forward_batch, save_kv_cache=True, sinks=None, **kwargs
    ):
        self._save(k, v, layer, forward_batch, save_kv_cache)
        q_start, q_lens, seq_lens = self._decode_meta(forward_batch, layer.layer_id)
        return self._attend(
            q,
            layer,
            forward_batch,
            q_start=q_start,
            q_lens=q_lens,
            max_qlen=1,
            seq_lens=seq_lens,
            sinks=sinks,
            decode_workspace=self._decode_workspace(
                forward_batch.seq_lens.shape[0],
                layer.tp_q_head_num,
                layer.v_head_dim,
                layer.tp_k_head_num,
            ),
        )
