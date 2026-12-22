"""Kimi-K3.1 NoPE indexer prologue for gfx950 decode, target verify and DCP1-FP4 draft extend v2."""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.attention.dsa.fp4_index_hip import (
    HEAD_DIM as _FP4_HEAD_DIM,
    Fp4IndexQuery,
    _Q_HEADS_PER_PROGRAM,
    _page_keys_from_buffers,
    indexer_q_fp4_head_gate,
)
from sglang.kernels.ops.attention.dsa.head_gate import indexer_q_quant_head_gate
from sglang.kernels.ops.quantization.dsa_quant_k_cache import (
    _quantize_k_cache_store_body,
    quantize_k_cache_store_plan,
)
from sglang.kernels.ops.quantization.fp4_indexer_quant import (
    _fp4_e2m1_code_rne,
    quantize_fp4_indexer_row,
)
from sglang.srt.layers.attention.dsa import dsa_indexer_hip
from sglang.srt.layers.attention.dsa.utils import aiter_can_use_preshuffle_paged_mqa
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.layers.layernorm import LayerNorm
from sglang.srt.lora.layers import BaseLayerWithLoRA
from sglang.srt.runtime_context import (
    get_exec,
    get_lora,
    get_parallel,
    get_spec,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


@triton.jit(
    do_not_specialize=[
        "K_TOKENS",
        "NQ_PROGS",
        "q_stride",
        "gate_stride",
        "k_stride",
        "kv_nope_stride",
        "kv_rope_stride",
    ]
)
def _indexer_front_fp4_kernel(
    Q,
    G,
    QP,
    QS,
    W,
    q_stride,
    gate_stride,
    NQ_PROGS,
    K,
    KW,
    KB,
    K_LOC,
    K_PAYLOAD,
    K_SCALE,
    k_stride,
    eps,
    K_TOKENS,
    KV_Q,
    KV_U8,
    KV_NOPE,
    KV_ROPE,
    KV_LOC,
    kv_reserved,
    kv_nope_stride,
    kv_rope_stride,
    HEADS: tl.constexpr,
    GATE_SCALE: tl.constexpr,
    SOFTMAX_SCALE: tl.constexpr,
    HB: tl.constexpr,
    Q_GROUPS: tl.constexpr,
    PAGE_KEYS: tl.constexpr,
    K_DCP_RANK: tl.constexpr = 0,
    K_DCP_WORLD: tl.constexpr = 1,
    HAS_KV: tl.constexpr = False,
    KV_BLOCKS: tl.constexpr = 1,
    KV_ROW_STRIDE: tl.constexpr = 0,
    KV_PAGE_SIZE: tl.constexpr = 1,
    KV_PAGE_STRIDE: tl.constexpr = 0,
    KV_NOPE_BLOCKS: tl.constexpr = 4,
    KV_DIM_NOPE: tl.constexpr = 512,
    KV_DIM_ROPE: tl.constexpr = 0,
    KV_NOPE_PART_BYTES: tl.constexpr = 528,
    KV_UE8M0: tl.constexpr = False,
    KV_DCP_RANK: tl.constexpr = 0,
    KV_DCP_WORLD: tl.constexpr = 1,
):
    """Fused FP4 indexer prologue:
      [0, NQ_PROGS): MXFP4 Q quant + scale tile (zeroing unused [HEADS, 64)) + BF16 head gate
      [NQ_PROGS, NQ_PROGS + K_TOKENS): FP32 LayerNorm k_norm + MXFP4 index-K paged store
      [NQ_PROGS + K_TOKENS, ...): deferred FP8 MLA KV cache quant + store (if HAS_KV)
    Bit-exact with k_norm + store_fp4_index_k + indexer_q_fp4_head_gate + quantize_k_cache_store.
    """
    pid = tl.program_id(0)
    if pid < NQ_PROGS:
        t = pid // Q_GROUPS
        g = pid % Q_GROUPS
        h = g * HB + tl.arange(0, HB)
        values = tl.load(
            Q + t * q_stride + h[:, None] * 128 + tl.arange(0, 128)[None, :],
        ).to(tl.float32)
        groups = tl.reshape(values, (HB, 4, 32))
        amax = tl.max(tl.abs(groups), axis=2)
        bits = tl.maximum(amax / 6.0, 1.0e-4).to(tl.int32, bitcast=True)
        exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0)
        exp = tl.minimum(tl.maximum(exp, 1), 254)
        scaled = groups / (exp << 23).to(tl.float32, bitcast=True)[:, :, None]
        lo, hi = tl.split(tl.reshape(scaled, (HB, 4, 16, 2)))
        packed = (_fp4_e2m1_code_rne(lo) & 0x0F) | (
            (_fp4_e2m1_code_rne(hi) & 0x0F) << 4
        )
        tl.store(
            QP + (t * HEADS + h)[:, None] * 64 + tl.arange(0, 64)[None, :],
            tl.reshape(packed, (HB, 64)),
        )
        chunks = tl.arange(0, 4)
        qs_base = QS + t * 256 + chunks[None, :] * 64
        tl.store(
            qs_base + ((h % 16) * 4 + h // 16)[:, None],
            exp.to(tl.uint8),
        )
        # Zero unused slots in the 64-head scale tile that AITER reads
        for rep in tl.static_range(1, 64 // HEADS):
            hp = h + rep * HEADS
            tl.store(
                qs_base + ((hp % 16) * 4 + hp // 16)[:, None],
                tl.zeros((HB, 4), dtype=tl.uint8),
            )
        gate = tl.load(G + t * gate_stride + h).to(tl.float32)
        gate = (gate * GATE_SCALE).to(tl.bfloat16).to(tl.float32)
        tl.store(
            W + t * HEADS + h,
            (gate * SOFTMAX_SCALE).to(W.dtype.element_ty),
        )
    elif pid >= NQ_PROGS + K_TOKENS:
        if HAS_KV:
            j = pid - NQ_PROGS - K_TOKENS
            _quantize_k_cache_store_body(
                KV_Q,
                KV_U8,
                KV_NOPE,
                KV_ROPE,
                KV_LOC,
                kv_reserved,
                kv_nope_stride,
                kv_rope_stride,
                (j // KV_BLOCKS).to(tl.int64),
                j % KV_BLOCKS,
                KV_ROW_STRIDE,
                KV_PAGE_SIZE,
                KV_PAGE_STRIDE,
                KV_NOPE_BLOCKS,
                128,
                KV_DIM_NOPE,
                KV_DIM_ROPE,
                KV_NOPE_PART_BYTES,
                -448.0,
                448.0,
                KV_UE8M0,
                KV_DCP_RANK,
                KV_DCP_WORLD,
            )
    else:
        t = pid - NQ_PROGS
        raw_loc = tl.load(K_LOC + t).to(tl.int64)
        if K_DCP_WORLD == 1:
            owned = raw_loc >= 0
            loc = raw_loc
        else:
            owned = (raw_loc >= 0) & (raw_loc % K_DCP_WORLD == K_DCP_RANK)
            loc = raw_loc // K_DCP_WORLD
        if owned:
            cols = tl.arange(0, 128)
            x = tl.load(K + t * k_stride + cols).to(tl.float32)[None, :]
            mean = tl.sum(x, axis=1) / 128.0
            xbar = x - mean[:, None]
            var = tl.sum(xbar * xbar, axis=1) / 128.0
            rstd = tl.rsqrt(var + eps)
            w = tl.load(KW + cols).to(tl.float32)
            b = tl.load(KB + cols).to(tl.float32)
            y = (x - mean[:, None]) * rstd[:, None] * w[None, :] + b[None, :]
            y_row = tl.reshape(y.to(tl.bfloat16).to(tl.float32), (128,))
            v0, v1 = tl.split(tl.reshape(y_row, (64, 2)))
            packed, packed_sf = quantize_fp4_indexer_row(
                y_row, v0, v1, BLOCK_N=128, GROUP_N=32, RNE=True
            )
            page, slot = loc // PAGE_KEYS, loc % PAGE_KEYS
            byte = tl.arange(0, 64)
            chunks = tl.arange(0, 4)
            if PAGE_KEYS >= 64:
                tl.store(
                    K_PAYLOAD
                    + page * (PAGE_KEYS * 64)
                    + (byte // 16) * (PAGE_KEYS * 16)
                    + slot * 16
                    + (byte % 16),
                    packed,
                )
                tl.store(
                    K_SCALE
                    + page * (PAGE_KEYS * 4)
                    + chunks * PAGE_KEYS
                    + (slot % 16) * 4
                    + (slot // 16),
                    ((packed_sf >> (8 * chunks)) & 0xFF).to(tl.uint8),
                )
            else:
                tl.store(
                    K_PAYLOAD
                    + page * (PAGE_KEYS * 64)
                    + (slot % 4) * (PAGE_KEYS * 16)
                    + (byte // 16) * (PAGE_KEYS * 4)
                    + (slot // 4) * 16
                    + (byte % 16),
                    packed,
                )
                tl.store(
                    K_SCALE + page * (PAGE_KEYS * 4) + chunks * PAGE_KEYS + slot,
                    ((packed_sf >> (8 * chunks)) & 0xFF).to(tl.uint8),
                )


@cache_once
def _fp4_indexer_front_hip_module():
    return load_jit(
        "fp4_indexer_front_gfx950",
        cuda_files=["dsa/fp4_indexer_front_gfx950.cuh"],
        cuda_wrappers=[("fp4_indexer_front", "Fp4IndexerFrontGfx950Kernel::run")],
        extra_cuda_cflags=["-O3", "-ffp-contract=off"],
    )


def _use_fp4_indexer_front_hip() -> bool:
    if os.environ.get("SGLANG_ROCM_FP4_INDEXER_FRONT_HIP", "1") == "0":
        return False
    from sglang.srt.utils import is_gfx95_supported

    return is_gfx95_supported()


def indexer_front_fp4(
    query: torch.Tensor,
    gate: torch.Tensor,
    softmax_scale: float,
    key: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_bias: torch.Tensor,
    eps: float,
    k_payload: torch.Tensor,
    k_scale: torch.Tensor,
    out_loc: torch.Tensor,
    *,
    dcp_size: int = 1,
    dcp_rank: int = 0,
    store_k: bool = True,
    mla_kv_store: Optional[dict] = None,
) -> Tuple[Fp4IndexQuery, torch.Tensor]:
    """Single-launch FP4 indexer prologue fusing k_norm, MXFP4 index-K paged store,
    MXFP4 Q + head-gate quant, and (when deferred) the FP8 MLA KV cache store."""
    assert query.is_cuda and query.dtype == torch.bfloat16
    assert (
        query.ndim == 3
        and query.shape[-1] == _FP4_HEAD_DIM
        and query.stride(1) == _FP4_HEAD_DIM
        and query.stride(2) == 1
    )
    tokens, heads, _ = query.shape
    assert heads in (16, 32, 64), f"unsupported heads={heads} for fused FP4 front"
    assert gate.shape == (tokens, heads) and gate.stride(-1) == 1
    assert gate.dtype == torch.bfloat16
    assert (
        key.ndim == 2
        and key.shape[1] == _FP4_HEAD_DIM
        and key.dtype == torch.bfloat16
        and key.stride(1) == 1
    )
    assert norm_weight.dtype == torch.float32 and norm_bias.dtype == torch.float32
    page_keys = _page_keys_from_buffers(k_payload, k_scale)
    assert k_payload.is_contiguous() and k_scale.is_contiguous()

    q_payload = torch.empty(
        (tokens, heads, _FP4_HEAD_DIM // 2), dtype=torch.uint8, device=query.device
    )
    q_scale = torch.empty(
        (tokens, 1, 4, 16, 4), dtype=torch.uint8, device=query.device
    )
    weights = torch.empty(
        (tokens, heads, 1), dtype=torch.float32, device=query.device
    )

    k_loc = out_loc if out_loc.is_contiguous() else out_loc.contiguous()
    k_tokens = min(key.shape[0], k_loc.shape[0]) if store_k else 0

    kv_args, kv_kw, kv_progs = [query] * 5 + [0, 0, 0], {}, 0
    if mla_kv_store is not None:
        kv_args, kv_kw, kv_progs = quantize_k_cache_store_plan(**mla_kv_store)

    if (
        _use_fp4_indexer_front_hip()
        and query.data_ptr() % 16 == 0
        and query.stride(0) % 8 == 0
        and (k_tokens == 0 or (key.data_ptr() % 16 == 0 and key.stride(0) % 8 == 0))
        and norm_weight.is_contiguous()
        and norm_bias.is_contiguous()
        and (
            kv_progs == 0
            or (
                kv_args[2].data_ptr() % 4 == 0
                and kv_args[2].stride(0) % 2 == 0
                and (kv_kw["KV_DIM_ROPE"] == 0 or (kv_args[3].data_ptr() % 4 == 0 and kv_args[3].stride(0) % 2 == 0))
                and kv_args[4].is_contiguous()
            )
        )
    ):
        has_kv = 1 if kv_progs > 0 else 0
        kv_tokens = kv_progs // kv_kw["KV_BLOCKS"] if has_kv else 0
        _fp4_indexer_front_hip_module().fp4_indexer_front(
            query,
            gate,
            q_payload,
            q_scale,
            weights,
            float(heads**-0.5),
            float(softmax_scale),
            key,
            norm_weight,
            norm_bias,
            k_loc,
            k_payload,
            k_scale,
            float(eps),
            int(k_tokens),
            int(page_keys),
            int(dcp_rank),
            int(dcp_size),
            int(has_kv),
            kv_args[1] if has_kv else k_payload,
            kv_args[2] if has_kv else key,
            kv_args[3] if has_kv else key,
            kv_args[4] if has_kv else k_loc,
            int(kv_tokens),
            int(kv_args[5]) if has_kv else 0,
            int(kv_kw["KV_ROW_STRIDE"]) if has_kv else 0,
            int(kv_kw["KV_PAGE_SIZE"]) if has_kv else 1,
            int(kv_kw["KV_PAGE_STRIDE"]) if has_kv else 0,
            int(kv_kw["KV_DIM_NOPE"]) if has_kv else 0,
            int(kv_kw["KV_DIM_ROPE"]) if has_kv else 0,
            int(kv_kw["KV_NOPE_PART_BYTES"]) if has_kv else 0,
            int(bool(kv_kw["KV_UE8M0"])) if has_kv else 0,
            int(kv_kw["KV_DCP_RANK"]) if has_kv else 0,
            int(kv_kw["KV_DCP_WORLD"]) if has_kv else 1,
        )
        return Fp4IndexQuery(q_payload, q_scale), weights

    hb = _Q_HEADS_PER_PROGRAM
    q_groups = heads // hb
    nq_progs = tokens * q_groups
    total_progs = nq_progs + k_tokens + kv_progs
    if total_progs > 0:
        _indexer_front_fp4_kernel[(total_progs,)](
            query,
            gate,
            q_payload,
            q_scale,
            weights,
            query.stride(0),
            gate.stride(0),
            nq_progs,
            key,
            norm_weight,
            norm_bias,
            k_loc,
            k_payload,
            k_scale,
            key.stride(0),
            eps,
            k_tokens,
            *kv_args,
            HEADS=heads,
            GATE_SCALE=heads**-0.5,
            SOFTMAX_SCALE=softmax_scale,
            HB=hb,
            Q_GROUPS=q_groups,
            PAGE_KEYS=page_keys,
            K_DCP_RANK=dcp_rank,
            K_DCP_WORLD=dcp_size,
            HAS_KV=kv_progs > 0,
            **kv_kw,
        )
    return Fp4IndexQuery(q_payload, q_scale), weights


def _fp4_front_eligible(indexer, forward_batch, key, query, gate) -> bool:
    """Whether the FP4 indexer prologue can run as one fused launch."""
    from sglang.srt.mem_cache.dsa_cache_layer_split import LayerSplitDSATokenToKVPool
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

    kn = indexer.k_norm
    mode = forward_batch.forward_mode
    if not (
        indexer.fp4_index_k
        and indexer.skip_rope
        and indexer.bf16_head_gate
        and not indexer.use_dsa_indexer_fusion
        and not indexer.use_aiter_fused_fp8_writer
        and indexer.head_dim == _FP4_HEAD_DIM
        and indexer.block_size == _FP4_HEAD_DIM
        and indexer.n_heads in (16, 32, 64)
        and isinstance(kn, LayerNorm)
        and kn.use_bias
        and kn.elementwise_affine
        and kn.weight.dtype == torch.float32
        and kn.bias.dtype == torch.float32
        and (mode.is_decode_or_idle() or mode.is_target_verify())
        and not is_cp_active(forward_batch)
        and key.is_cuda
        and key.dtype == torch.bfloat16
        and key.ndim == 2
        and key.shape[1] == _FP4_HEAD_DIM
        and key.stride(1) == 1
        and gate.is_cuda
        and gate.dtype == torch.bfloat16
        and gate.stride(-1) == 1
        and query.is_cuda
        and query.dtype == torch.bfloat16
    ):
        return False
    pool = get_token_to_kv_pool()
    return (
        not isinstance(pool, LayerSplitDSATokenToKVPool)
        and hasattr(pool, "get_index_k_fp4_buffers")
    )


def _store_fp4_index_k_prenorm_and_q_gate(
    indexer, forward_batch, layer_id: int, key, query, gate
) -> Tuple[Fp4IndexQuery, torch.Tensor]:
    from sglang.srt.layers.attention.dsa.dsa_indexer import _index_k_dcp
    from sglang.srt.mem_cache.memory_pool import take_deferred_dsa_kv_store
    from sglang.srt.model_executor.forward_context import get_token_to_kv_pool

    pool = get_token_to_kv_pool()
    if hasattr(pool, "invalidate_index_buffer_for_layer"):
        pool.invalidate_index_buffer_for_layer(layer_id)
    store_k = not (
        hasattr(pool, "_is_layer_owned") and not pool._is_layer_owned(layer_id)
    )
    k_payload, k_scale = pool.get_index_k_fp4_buffers(layer_id)
    dcp_size, dcp_rank = _index_k_dcp()
    kn = indexer.k_norm
    return indexer_front_fp4(
        query.view(-1, indexer.n_heads, indexer.head_dim),
        gate,
        indexer.softmax_scale,
        key,
        kn.weight,
        kn.bias,
        kn.variance_epsilon,
        k_payload,
        k_scale,
        forward_batch.out_cache_loc,
        dcp_size=dcp_size,
        dcp_rank=dcp_rank,
        store_k=store_k,
        mla_kv_store=take_deferred_dsa_kv_store(),
    )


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
        self.fp4_index_k = fp4_index_k
        self.allow_draft_extend_v2 = allow_draft_extend_v2
        self.lora_enabled = lora_enabled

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
            merged_kw = indexer.__dict__.pop("_merged_stage1_kw", None)
            if merged_kw is not None:
                key, gate = merged_kw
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
            merged_q = indexer.__dict__.pop("_merged_stage2_q", None)
            if merged_q is not None:
                query = merged_q
            else:
                query = indexer.wq_b(q_lora)[0]
        if fuse_k_norm and not indexer.fp4_index_k:
            # the index-K store and the q quantization / head gate, one launch
            return dsa_indexer_hip.store_index_k_prenorm_and_q_gate(
                indexer, forward_batch, layer_id, key, query, gate
            )
        if _fp4_front_eligible(indexer, forward_batch, key, query, gate):
            return _store_fp4_index_k_prenorm_and_q_gate(
                indexer, forward_batch, layer_id, key, query, gate
            )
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
