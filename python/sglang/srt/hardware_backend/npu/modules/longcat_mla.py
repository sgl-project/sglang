"""LongCat 2.0 Block FP8 MLA decode on Ascend 950."""

import torch
from sgl_kernel_npu.operators.matmul import batch_matmul_transpose
from sgl_kernel_npu.operators.mem_cache import reshape_and_cache
from sgl_kernel_npu.operators.norm import fused_split_qk_norm
from sgl_kernel_npu.operators.rope import interleave_rope

from sglang.kernels.ops.gemm import npu_w8a8_block_fp8_linear
from sglang.srt.layers.rotary_embedding.rope_variant import (
    DeepseekScalingRotaryEmbedding,
)
from sglang.srt.runtime_context import get_stream


def _supports_joined_projection(proj, rows):
    return (
        getattr(getattr(proj, "quant_method", None), "use_npu_block_fp8", False)
        and proj.bias is None
        and proj.weight.shape == (rows, 8192)
        and proj.weight.dtype == torch.float8_e4m3fn
        and proj.weight_scale_inv.shape == ((rows + 127) // 128, 64)
        and proj.weight_scale_inv.dtype == torch.float32
    )


def _has_mla_kernels():
    # The paired store and support for a row-strided split ship together.
    try:
        from sgl_kernel_npu.operators.utils.registry import list_impls
    except ImportError:
        return False
    return "triton" in list_impls(reshape_and_cache)


def prepare_longcat_weights(m):
    """Pack after loading, including updates that only change the indexer."""
    if (
        not getattr(m, "use_dsa", False)
        or m.is_nextn
        or m.alt_stream is None
        or (m.q_lora_rank, m.kv_lora_rank, m.qk_rope_head_dim) != (1536, 512, 64)
        or not isinstance(m.rotary_emb, DeepseekScalingRotaryEmbedding)
        or m.rotary_emb.is_neox_style
        or m.rotary_emb.rotary_dim != 64
        or getattr(m, "_disable_npu_fused_split_qk_norm", False)
        or not _supports_joined_projection(m.fused_qkv_a_proj_with_mqa, 2112)
        or not _has_mla_kernels()
    ):
        return
    if not m.skip_topk and (
        getattr(m.indexer, "rotary_emb", None) is None
        or not _supports_joined_projection(getattr(m.indexer, "wk", None), 128)
    ):
        return
    if getattr(m, "longcat_mla", None) is None:
        m.longcat_mla = LongcatMLADecode()
    if not m.skip_topk:
        m.longcat_mla.pack(m.indexer.wk, m.fused_qkv_a_proj_with_mqa)


class LongcatMLADecode:
    def __init__(self):
        self.cache_stream = get_stream("longcat_mla_cache")
        self.weight = None
        self.scale = None

    @torch.no_grad()
    def pack(self, wk, qkv):
        # WK occupies one complete 128-row block. Keep QKV's partial block last.
        # Preserve graph addresses on reload and the original parameters for prefill.
        if self.weight is None:
            self.weight = qkv.weight.new_empty((2240, 8192))
            self.scale = qkv.weight_scale_inv.new_empty((18, 64))
        for dst, src in ((self.weight[:128], wk), (self.weight[128:], qkv)):
            dst.view(torch.uint8).copy_(src.weight.view(torch.uint8))
        self.scale[:1].copy_(wk.weight_scale_inv)
        self.scale[1:].copy_(qkv.weight_scale_inv)

    def prepare(self, m, x, positions, batch, previous, pool):
        # Restrict early stores to the native split BF16 layout. Let the regular
        # backend handle offload, quantized caches and alternate slot mappings.
        from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMLATokenToKVPool

        loc = batch.out_cache_loc
        if (
            not isinstance(pool, NPUMLATokenToKVPool)
            or pool.is_draft_worker
            or pool.kpool_use_compress
            or getattr(pool, "layer_shard_enabled", False)
            or pool.use_combined_kv_buffer
            or pool.use_fia_nz
            or pool.dsa_kv_cache_store_c8
            or pool.enable_sparsity_driven_kv_offload
            or pool.layer_transfer_counter is not None
            or pool.k_buffer is None
            or pool.v_buffer is None
            or getattr(m.attn_mqa, "scheme", None) is not None
            or x.ndim != 2
            or x.dtype != torch.bfloat16
            or not 0 < x.size(0) < 65535
            or loc is None
            or loc.shape != (x.size(0),)
            or loc.device != x.device
            or loc.dtype not in (torch.int32, torch.int64)
        ):
            return None
        latent, rope = pool.get_kv_buffer(m.attn_mqa.layer_id)
        if (
            latent.dtype != x.dtype
            or rope.dtype != x.dtype
            or latent.ndim != 4
            or latent.shape[2:] != (1, 512)
            or rope.shape != (*latent.shape[:2], 1, 64)
            or not latent.is_contiguous()
            or not rope.is_contiguous()
        ):
            return None

        if m.skip_topk:
            qkv = m.fused_qkv_a_proj_with_mqa(x)[0]
        else:
            joined = npu_w8a8_block_fp8_linear(x, self.weight, self.scale)
            indexer_k, qkv = joined.split((128, 2112), dim=-1)
        q_lora, kv, k_pe = fused_split_qk_norm(
            qkv,
            m.q_a_layernorm,
            m.kv_a_layernorm,
            1536,
            512,
            64,
            eps=m.q_a_layernorm.variance_epsilon,
        )
        main = torch.npu.current_stream()
        cos, sin = m.rotary_emb.get_cos_sin_cache(positions, x.dtype)
        self.cache_stream.wait_stream(main)
        with torch.npu.stream(self.cache_stream):
            rotated_k = interleave_rope(k_pe.unsqueeze(2), cos, sin).squeeze(2)
            reshape_and_cache(kv, rotated_k, latent, rope, loc, impl="triton")

        # The indexer only needs the normalized low-rank Q. Keep its score
        # weights and K normalization on the same stream as its Q projection.
        topk = previous
        if not m.skip_topk:
            m.alt_stream.wait_stream(main)
            with torch.npu.stream(m.alt_stream):
                topk = m.indexer(
                    x, q_lora, positions, batch, m.layer_id, indexer_k=indexer_k
                )

        q = m.q_b_proj(q_lora)[0].view(-1, m.num_local_heads, m.qk_head_dim)
        q_nope, q_pe = q.split((m.qk_nope_head_dim, 64), dim=-1)
        q_nope = batch_matmul_transpose(q_nope, m.w_kc, impl="torch_npu")
        q_pe = interleave_rope(q_pe.unsqueeze(2), cos, sin).squeeze(2)
        main.wait_stream(self.cache_stream)
        rotated_k.record_stream(main)
        if not m.skip_topk:
            main.wait_stream(m.alt_stream)
            topk.record_stream(main)
        return q_pe, rotated_k, q_nope, kv, topk
