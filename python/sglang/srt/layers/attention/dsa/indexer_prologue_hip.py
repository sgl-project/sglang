"""Kimi-K3.1 NoPE indexer prologue for gfx950 decode and target verify."""

from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace
from typing import Optional, Tuple

import torch

from sglang.kernels.ops.attention.dsa.dsa_fused_front_mxfp4 import (
    Mxfp4DsMlaRows,
    dsa_fused_front_mxfp4,
)
from sglang.kernels.ops.attention.dsa.fp4_index_hip import indexer_q_fp4_head_gate
from sglang.kernels.ops.attention.dsa.head_gate import indexer_q_quant_head_gate
from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype
from sglang.srt.layers.attention.dsa import dsa_indexer_hip
from sglang.srt.layers.attention.dsa.utils import aiter_can_use_preshuffle_paged_mqa
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.model_executor.forward_context import get_token_to_kv_pool
from sglang.srt.runtime_context import get_exec


def make_rocm_nope_prologue(indexer) -> Optional[RocmNoPEPrologue]:
    # indexer_q_quant_head_gate quantizes one 128-wide block per head
    if (
        indexer.skip_rope
        and indexer.bf16_head_gate
        and indexer.head_dim == indexer.block_size == 128
    ):
        return RocmNoPEPrologue(
            mono_k_norm=aiter_can_use_preshuffle_paged_mqa()
            and get_exec().kernel.enable_amd_monokernel
        )
    return None


class FusedFrontToken:
    __slots__ = ("k_nope", "k_pe", "layer_id", "stream", "consumed")

    def __init__(self, k_nope, k_pe, layer_id):
        self.k_nope = k_nope
        self.k_pe = k_pe
        self.layer_id = layer_id
        self.stream = (
            torch.cuda.current_stream(k_nope.device) if k_nope.is_cuda else None
        )
        self.consumed = False


@contextmanager
def arm_mxfp4_fused_front(indexer, k_nope, k_pe, layer_id):
    """Allow this indexer call to write the MLA rows on the arming stream."""
    prologue = indexer.rocm_nope_prologue
    previous = prologue._armed_mxfp4_front
    front = FusedFrontToken(k_nope, k_pe, layer_id)
    prologue._armed_mxfp4_front = front
    try:
        yield front
    finally:
        prologue._armed_mxfp4_front = previous


class RocmNoPEPrologue:
    def __init__(self, mono_k_norm: bool = False) -> None:
        # [wk | weights_proj] after merge_k_gate; the two weights become its views
        self.k_gate_weight: Optional[torch.Tensor] = None
        # the monokernel's index-K store may apply k_norm itself (fuse_index_k_norm)
        self.mono_k_norm = mono_k_norm
        self._armed_mxfp4_front: Optional[FusedFrontToken] = None

    def merge_k_gate(self, indexer) -> None:
        if not (
            indexer.wk.weight.dtype == torch.bfloat16
            and indexer.weights_proj.weight.dtype == torch.bfloat16
        ):
            return
        merged = torch.cat([indexer.wk.weight.data, indexer.weights_proj.weight.data])
        indexer.wk.weight.data = merged[: indexer.head_dim]
        indexer.weights_proj.weight.data = merged[indexer.head_dim :]
        self.k_gate_weight = merged

    @staticmethod
    def applies(x, forward_batch, in_graph_split_op: bool, weights_proj_lora) -> bool:
        mode = forward_batch.forward_mode
        return (
            (mode.is_decode_or_idle() or mode.is_target_verify())
            and not in_graph_split_op
            and not weights_proj_lora
            and (isinstance(x, torch.Tensor) or len(x) == 3)
            and not is_cp_active(forward_batch)
        )

    def _try_mxfp4_fused_front(
        self, indexer, key, gate, query, forward_batch, layer_id
    ):
        front = self._armed_mxfp4_front
        if front is None or front.consumed or front.layer_id != layer_id:
            return None
        if indexer.fp4_index_k:
            return None
        if query.is_cuda and front.stream != torch.cuda.current_stream(query.device):
            return None
        if not (
            aiter_can_use_preshuffle_paged_mqa()
            and dsa_indexer_hip.fuse_index_k_norm(indexer, forward_batch)
        ):
            return None
        pool = get_token_to_kv_pool()
        if not getattr(pool, "dsa_kv_cache_store_mxfp4", False) or getattr(
            pool, "requires_physical_write_loc", False
        ):
            return None
        is_layer_owned = getattr(pool, "_is_layer_owned", None)
        if is_layer_owned is not None and not is_layer_owned(layer_id):
            return None
        kv_cache = pool.get_key_buffer(layer_id)
        if not (
            kv_cache.dtype == torch.uint8
            and kv_cache.shape[1:] == (1, 400)
            and kv_cache.is_contiguous()
        ):
            return None
        loc = forward_batch.out_cache_loc
        tokens = key.shape[0]
        if not (
            loc.shape == (tokens,)
            and loc.dtype in (torch.int32, torch.int64)
            and front.k_nope.shape == (tokens, 1, 512)
            and front.k_pe.shape == (tokens, 1, 64)
            and front.k_nope.dtype == front.k_pe.dtype == torch.bfloat16
        ):
            return None
        index_cache = pool.get_index_k_with_scale_buffer(layer_id=layer_id)
        if not (
            fp8_dtype == torch.float8_e4m3fn
            and index_cache.dtype == torch.uint8
            and index_cache.ndim == 2
            and index_cache.shape[1] == 64 * 132
            and index_cache.is_contiguous()
        ):
            return None
        if hasattr(pool, "invalidate_index_buffer_for_layer"):
            pool.invalidate_index_buffer_for_layer(layer_id)
        kn = indexer.k_norm
        result = dsa_fused_front_mxfp4(
            query,
            gate,
            key,
            kn.weight,
            kn.bias,
            kn.variance_epsilon,
            index_cache.view(fp8_dtype).view(-1, 64, 132),
            Mxfp4DsMlaRows(front.k_nope, front.k_pe, kv_cache, loc),
            indexer.softmax_scale,
            indexer.scale_fmt,
        )
        front.consumed = True
        return result

    def forward(
        self,
        indexer,
        x,
        q_lora,
        forward_batch,
        layer_id: int,
        act_quant,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        fuse_k_norm = self.mono_k_norm and dsa_indexer_hip.fuse_index_k_norm(
            indexer, forward_batch
        )
        # a monokernel plugin that already ran wk, weights_proj and wq_b hands
        # their outputs in (_mono_pre)
        pre = indexer.__dict__.get("_mono_pre")
        if pre is not None:
            key, gate, query = pre["k"], pre["w"], pre["q"]
        else:
            # AITER's fused RMSNorm hands (fp8, scale, bf16); wk and the gate read the bf16
            if isinstance(x, tuple):
                x = x[2]
            if self.k_gate_weight is None:
                key, gate = indexer.wk(x)[0], indexer.weights_proj(x)[0]
            else:
                # wk's unquantized route; the K3.1 bf16 GEMM table tunes N = 160
                layer = SimpleNamespace(weight=self.k_gate_weight)
                key, gate = indexer.wk.quant_method.apply(layer, x).split(
                    [indexer.head_dim, indexer.n_heads], dim=-1
                )
            query = indexer.wq_b(q_lora)[0]
        query = query.view(-1, indexer.n_heads, indexer.head_dim)
        fused = self._try_mxfp4_fused_front(
            indexer, key, gate, query, forward_batch, layer_id
        )
        if fused is not None:
            return fused
        if fuse_k_norm:
            # key is k_norm's input; the fused store applies k_norm
            dsa_indexer_hip.store_index_k_prenorm(indexer, forward_batch, layer_id, key)
        else:
            indexer._store_index_k_cache(
                forward_batch, layer_id, indexer.k_norm(key), act_quant=act_quant
            )
        if indexer.fp4_index_k:
            return indexer_q_fp4_head_gate(
                query,
                gate,
                indexer.softmax_scale,
            )
        return indexer_q_quant_head_gate(
            query,
            gate,
            indexer.softmax_scale,
            indexer.scale_fmt,
        )
