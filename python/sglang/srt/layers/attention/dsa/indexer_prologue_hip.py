"""Kimi-K3.1 NoPE indexer prologue for gfx950 decode, target verify and DCP1-FP4 draft extend v2."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Optional, Tuple

import torch

from sglang.kernels.ops.attention.dsa.fp4_index_hip import indexer_q_fp4_head_gate
from sglang.kernels.ops.attention.dsa.head_gate import indexer_q_quant_head_gate
from sglang.kernels.ops.kvcache.mla_buffer import Fp8DsMlaRows
from sglang.srt.layers.attention.dsa import dsa_indexer_hip
from sglang.srt.layers.attention.dsa.utils import aiter_can_use_preshuffle_paged_mqa
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.lora.layers import BaseLayerWithLoRA
from sglang.srt.runtime_context import (
    get_exec,
    get_lora,
    get_parallel,
    get_spec,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


def make_rocm_nope_prologue(indexer) -> Optional[RocmNoPEPrologue]:
    # indexer_q_quant_head_gate quantizes one 128-wide block per head
    if (
        indexer.skip_rope
        and indexer.bf16_head_gate
        and indexer.head_dim == indexer.block_size == 128
    ):
        return RocmNoPEPrologue(
            mono_k_norm=aiter_can_use_preshuffle_paged_mqa()
            and get_exec().kernel.enable_amd_monokernel,
            fp4_index_k=bool(indexer.fp4_index_k),
            allow_draft_extend_v2=bool(
                indexer.fp4_index_k and get_parallel().attn_dcp_size == 1
            ),
            lora_enabled=bool(
                get_lora().enable_lora
                or SpeculativeAlgorithm.from_string(
                    get_spec().speculative_algorithm
                ).is_uno()
            ),
        )
    return None


class RocmNoPEPrologue:
    def __init__(
        self,
        mono_k_norm: bool = False,
        fp4_index_k: bool = False,
        allow_draft_extend_v2: bool = False,
        lora_enabled: bool = False,
    ) -> None:
        # [wk | weights_proj] after merge_k_gate; the two weights become its views
        self.k_gate_weight: Optional[torch.Tensor] = None
        # the monokernel's index-K store may apply k_norm itself (fuse_index_k_norm)
        self.mono_k_norm = mono_k_norm
        self._fp4_front_static_ok: Optional[bool] = None
        self.fp4_index_k = fp4_index_k
        self.allow_draft_extend_v2 = allow_draft_extend_v2
        self.lora_enabled = lora_enabled
        # wq_b's output from the merged [q_b | wq_b] GEMM; the next forward takes it
        self.front_query: Optional[torch.Tensor] = None

    def merge_k_gate(self, indexer) -> None:
        self.k_gate_weight = None
        if (
            self.lora_enabled
            or isinstance(indexer.wk, BaseLayerWithLoRA)
            or isinstance(indexer.weights_proj, BaseLayerWithLoRA)
        ):
            return
        if not (
            indexer.wk.weight.dtype == torch.bfloat16
            and indexer.weights_proj.weight.dtype == torch.bfloat16
        ):
            return
        merged = torch.cat([indexer.wk.weight.data, indexer.weights_proj.weight.data])
        indexer.wk.weight.data = merged[: indexer.head_dim]
        indexer.weights_proj.weight.data = merged[indexer.head_dim :]
        self.k_gate_weight = merged

    def applies(
        self, x, forward_batch, in_graph_split_op: bool, weights_proj_lora
    ) -> bool:
        mode = forward_batch.forward_mode
        return (
            (
                mode.is_decode_or_idle()
                or mode.is_target_verify()
                or (self.allow_draft_extend_v2 and mode.is_draft_extend_v2())
            )
            and not in_graph_split_op
            and (not weights_proj_lora or self.fp4_index_k)
            and (isinstance(x, torch.Tensor) or len(x) == 3)
            and not is_cp_active(forward_batch)
        )

    def forward(
        self,
        indexer,
        x,
        q_lora,
        forward_batch,
        layer_id: int,
        act_quant,
        mla_rows: Optional[Fp8DsMlaRows] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        front_query, self.front_query = self.front_query, None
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
            query = front_query if front_query is not None else indexer.wq_b(q_lora)[0]
        if self._fp4_front_static_ok is None:
            self._fp4_front_static_ok = dsa_indexer_hip.fp4_index_front_static_ok(
                indexer
            )
        if dsa_indexer_hip.fuse_fp4_index_front(
            indexer,
            forward_batch,
            num_rows=key.shape[0],
            device=key.device,
            static_ok=self._fp4_front_static_ok,
        ):
            fused = dsa_indexer_hip.fp4_index_front_prenorm(
                indexer=indexer,
                forward_batch=forward_batch,
                layer_id=layer_id,
                key=key,
                query=query,
                gate=gate,
                mla_rows=mla_rows,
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
                query.view(-1, indexer.n_heads, indexer.head_dim),
                gate,
                indexer.softmax_scale,
            )
        return indexer_q_quant_head_gate(
            query.view(-1, indexer.n_heads, indexer.head_dim),
            gate,
            indexer.softmax_scale,
            indexer.scale_fmt,
        )
