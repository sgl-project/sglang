"""
Attention backend for the flashinfer cute-dsl MLA decode kernels with decode
context parallelism (DCP).

Subclasses :class:`TRTLLMMLABackend` (``backend="cute-dsl"``) to reuse its MLA
data preparation, workspace, and prefill plumbing. The flashinfer cute-dsl
monolithic MLA decode kernel natively accepts cyclic DCP metadata
(``enable_dcp`` / ``cp_world`` / ``cp_rank`` / ``causal_seqlens_kv_global``) and
returns the rank-local ``(out, lse)`` needed by the cross-rank merge in
``deepseek_common/attention_forward_methods/forward_mla.py``.

Non-DCP (``dcp_size == 1``) decode falls through to the base cute-dsl path
unchanged. The DCP metadata helpers live on :class:`TRTLLMMLABackend`; this
module only supplies the cute-dsl kernel call and its decode forward.
"""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.jit.utils import is_arch_support_pdl
from sglang.kernels.ops.attention.fixup_zero_kv import fixup_zero_kv_rows
from sglang.kernels.ops.attention.mla_kv_pack_quantize_fp8 import (
    mla_kv_pack_quantize_fp8,
)
from sglang.kernels.ops.attention.utils import (
    concat_mla_absorb_q_general,
    mla_quantize_and_rope_for_fp8,
    mla_quantize_without_rope_for_fp8,
)
from sglang.kernels.ops.quantization.fp8_quantize import fp8_quantize
from sglang.srt.environ import envs
from sglang.srt.layers.attention.trtllm_mla_backend import (
    TRTLLMMLABackend,
    TRTLLMMLAMultiStepDraftBackend,
)
from sglang.srt.layers.logits_processor import get_in_autotune_dummy_run
from sglang.srt.mem_cache.layout.paged_view import paged_row_view
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_flashinfer_available

if is_flashinfer_available():
    import flashinfer
    import flashinfer.rope as _flashinfer_rope

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA

logger = logging.getLogger(__name__)


class CuteDslMLABackend(TRTLLMMLABackend):
    """flashinfer cute-dsl MLA decode backend with decode context parallelism."""

    # Its decode kernel takes the global causal bound and returns the
    # rank-local LSE, so it verifies under DCP (`_run_decode_kernel`).
    supports_dcp_target_verify = True

    def __init__(
        self,
        model_runner: ModelRunner,
        skip_prefill: bool = False,
        kv_indptr_buf: Optional[torch.Tensor] = None,
        q_indptr_decode_buf: Optional[torch.Tensor] = None,
        speculative_step_id: Optional[int] = None,
    ):
        super().__init__(
            model_runner,
            skip_prefill,
            kv_indptr_buf,
            q_indptr_decode_buf,
            backend="cute-dsl",
            speculative_step_id=speculative_step_id,
        )
        self._native_dcp = None if skip_prefill else self._prepare_native_dcp()

    def _prepare_native_dcp(self):
        min_bs = envs.SGLANG_CUTEDSL_MLA_NATIVE_DCP_MIN_BS.get()
        parallel = get_parallel()
        q_len = self.num_draft_tokens or 1
        if (
            min_bs <= 0
            or not parallel.dcp_enabled
            or self.data_type != torch.float8_e4m3fn
            or torch.cuda.get_device_capability() != (10, 7)
            or self.num_decode_q_heads not in (96, 128)
            or q_len not in (2, 4, 8)
            or self.page_size not in (64, 128)
            or self.kv_lora_rank != 512
            or self.qk_rope_head_dim != 64
            or envs.SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR.get() is not None
        ):
            return None
        from flashinfer.cute_dsl.attention.rubin_mtp.native import (
            prepare_native_mla_decode,
        )
        from flashinfer.cute_dsl.utils import get_max_active_clusters

        run = prepare_native_mla_decode(
            heads=self.num_decode_q_heads,
            q_len=q_len,
            page_size=self.page_size,
            splits=1,
            clusters=max(get_max_active_clusters(4), get_max_active_clusters(2) // 2),
            correction=8.0,
            cp_world=parallel.dcp_size,
            cp_rank=parallel.dcp_rank,
            out_dtype="bf16",
        )
        logger.info(
            "cutedsl_mla: native-row Rubin MTP DCP verify for bs >= %d (q_len %d)",
            min_bs,
            q_len,
        )
        return min_bs, q_len, run

    def _run_native_dcp(
        self, run, query, kv_cache, block_tables, seq_lens, causal_seqs, layer
    ):
        import tvm_ffi
        from cutlass import Float32, Int32

        b, q_len, heads, _ = query.shape
        d = self.kv_lora_rank
        out = torch.empty(
            (b, q_len, heads, d), dtype=torch.bfloat16, device=query.device
        )
        lse = torch.empty((b, q_len, heads), dtype=torch.float32, device=query.device)
        kv = kv_cache[:, 0]
        with tvm_ffi.use_torch_stream():
            run(
                query[..., :d],
                query[..., d:],
                kv[..., :d],
                kv[..., d:],
                block_tables[:b],
                out,
                lse,
                None,
                Int32(1),
                seq_lens,
                Float32(self._compute_decode_bmm1_scale(layer)),
                Float32(1.0),
                Float32(math.log(2)),
                causal_seqs,
            )
        return out, lse

    # ------------------------------------------------------------------
    # Kernel + decode forward.
    # ------------------------------------------------------------------
    def _run_decode_kernel(
        self,
        query: torch.Tensor,
        kv_cache: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        max_seq_len: int,
        layer: RadixAttention,
        *,
        causal_seqs: Optional[torch.Tensor] = None,
        cp_world: int = 1,
        cp_rank: int = 0,
        return_lse: bool = False,
    ):
        """Call the flashinfer cute-dsl MLA decode kernel.

        Without DCP (``cp_world <= 1``) this defers to the base cute-dsl path.
        With DCP, ``seq_lens`` are this rank's cyclic-local KV lengths and
        ``causal_seqs`` the global per-request KV lengths; the kernel returns a
        rank-local ``(out, lse)``, the LSE in natural log.
        """
        if cp_world <= 1:
            return super()._run_decode_kernel(
                query,
                kv_cache,
                block_tables,
                seq_lens,
                max_seq_len,
                layer,
                causal_seqs=causal_seqs,
                cp_world=cp_world,
                cp_rank=cp_rank,
                return_lse=return_lse,
            )
        if causal_seqs is None:
            raise ValueError(
                "causal_seqs (global per-request KV lengths) is required for DCP "
                "MLA decode."
            )
        native = self._native_dcp
        if (
            native is not None
            and query.dim() == 4
            and query.shape[1] == native[1]
            and query.shape[0] >= native[0]
        ):
            return self._run_native_dcp(
                native[2],
                query,
                kv_cache,
                block_tables,
                seq_lens.to(torch.int32),
                causal_seqs.to(torch.int32),
                layer,
            )
        bmm1_scale = self._compute_decode_bmm1_scale(layer)
        raw_out, lse = flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla(
            query=query,
            kv_cache=kv_cache,
            workspace_buffer=self.workspace_buffer,
            qk_nope_head_dim=self.qk_nope_head_dim,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            block_tables=block_tables,
            seq_lens=(
                seq_lens if seq_lens.dtype == torch.int32 else seq_lens.to(torch.int32)
            ),
            max_seq_len=max_seq_len,
            bmm1_scale=bmm1_scale,
            skip_softmax_threshold_scale_factor=envs.SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR.get(),
            backend="cute-dsl",
            enable_dcp=True,
            cp_world=cp_world,
            cp_rank=cp_rank,
            causal_seqlens_kv_global=(
                causal_seqs
                if causal_seqs.dtype == torch.int32
                else causal_seqs.to(torch.int32)
            ),
            return_lse=True,  # DCP requires the rank-local LSE for the merge
        )
        return raw_out, lse

    def forward_decode(
        self,
        q: torch.Tensor,  # q_nope
        k: torch.Tensor,  # k_nope
        v: torch.Tensor,  # not used in this backend
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        q_rope: Optional[torch.Tensor] = None,
        k_rope: Optional[torch.Tensor] = None,
        cos_sin_cache: Optional[torch.Tensor] = None,
        is_neox: Optional[bool] = False,
        llama_4_scaling: Optional[torch.Tensor] = None,
    ):
        parallel = get_parallel()
        if parallel.dcp_enabled and get_in_autotune_dummy_run():
            return self._dummy_dcp_decode_for_autotune(q, layer)
        if not parallel.dcp_enabled:
            return super().forward_decode(
                q,
                k,
                v,
                layer,
                forward_batch,
                save_kv_cache,
                q_rope,
                k_rope,
                cos_sin_cache,
                is_neox,
                llama_4_scaling,
            )

        # Query / KV preparation mirrors the base cute-dsl decode (both FP16 and
        # FP8 KV), then swaps to the DCP kernel call + rank-local return.
        merge_query = q_rope is not None
        query = None
        if self.data_type == torch.float8_e4m3fn:
            assert q_rope is not None and k_rope is not None
            if cos_sin_cache is None:
                if save_kv_cache and self._fused_set_kv_concat_q_fp8:
                    loc = forward_batch.out_cache_loc
                    if loc is not None:
                        query = self._set_kv_and_concat_q_fp8_fused(
                            layer=layer,
                            loc=loc,
                            q=q,
                            q_rope=q_rope,
                            k=k,
                            k_rope=k_rope,
                        )
                if query is None:
                    q, k, k_rope = mla_quantize_without_rope_for_fp8(
                        q, q_rope, k.squeeze(1), k_rope.squeeze(1)
                    )
            else:
                q, k, k_rope = mla_quantize_and_rope_for_fp8(
                    q,
                    q_rope,
                    k.squeeze(1),
                    k_rope.squeeze(1),
                    forward_batch.positions,
                    cos_sin_cache,
                    is_neox,
                    self.kv_lora_rank,
                    self.qk_rope_head_dim,
                )
            merge_query = False

        if query is None and save_kv_cache:
            assert k is not None and k_rope is not None
            self.kv_layers.layer(layer.layer_id).store_mla(
                layer,
                KVWriteLoc.for_batch(forward_batch),
                k,
                k_rope,
            )

        if query is not None:
            pass  # fused fp8 path already built the query and wrote KV
        elif merge_query:
            q_nope = q.view(-1, layer.tp_q_head_num, layer.v_head_dim)
            q_rope_reshaped = q_rope.view(
                -1, layer.tp_q_head_num, layer.head_dim - layer.v_head_dim
            )
            query = concat_mla_absorb_q_general(q_nope, q_rope_reshaped)
        else:
            query = q.view(-1, layer.tp_q_head_num, layer.head_dim)

        if llama_4_scaling is not None:
            query = (query.to(self.q_data_type) * llama_4_scaling).to(self.data_type)
        if query.dim() == 3:
            query = query.unsqueeze(1)

        k_cache = self.kv_layers.read(layer.layer_id).key()
        kv_cache = paged_row_view(k_cache, self.page_size).unsqueeze(1)

        metadata = self._decode_metadata(forward_batch)
        metadata_batch_size = getattr(metadata, "batch_size", None)
        if (
            metadata_batch_size is not None
            and metadata_batch_size < forward_batch.batch_size
        ):
            self.init_forward_metadata(forward_batch)
            metadata = forward_batch.decode_trtllm_mla_metadata

        if metadata.seq_lens_k is not None and metadata.global_seq_lens_k is not None:
            # Hoisted path: int32 rank-local + global lens maintained once per
            # step by metadata init / graph replay-prep.
            local_seq_lens = metadata.seq_lens_k[: forward_batch.batch_size]
            global_seq_lens = metadata.global_seq_lens_k[: forward_batch.batch_size]
        else:
            global_seq_lens = forward_batch.seq_lens[: forward_batch.batch_size]
            local_seq_lens = self._get_dcp_local_seq_lens(global_seq_lens)
        raw_out, lse = self._run_decode_kernel(
            query=query,
            kv_cache=kv_cache,
            block_tables=metadata.block_kv_indices,
            seq_lens=local_seq_lens,
            max_seq_len=metadata.max_seq_len_k,
            layer=layer,
            causal_seqs=global_seq_lens,
            cp_world=parallel.dcp_size,
            cp_rank=parallel.dcp_rank,
            return_lse=True,
        )

        output = raw_out.view(-1, layer.tp_q_head_num, layer.v_head_dim)
        lse = lse.view(-1, layer.tp_q_head_num)
        # Zero-KV rows (a request this rank owns no cyclic slice for) get a
        # neutral (out=0, lse=-inf) state so the cross-rank merge ignores them.
        fixup_zero_kv_rows(
            output,
            lse,
            local_seq_lens,
            self.q_indptr_decode[: forward_batch.batch_size + 1],
            1,
        )
        return output.flatten(1), lse


class CuteDslMLAMultiStepDraftBackend(TRTLLMMLAMultiStepDraftBackend):
    """Multi-step draft backend for cutedsl_mla used by EAGLE / DSPARK."""

    def __init__(
        self, model_runner: ModelRunner, topk: int, speculative_num_steps: int
    ):
        super().__init__(model_runner, topk, speculative_num_steps)
        # Parent populates self.attn_backends with TRT-LLM instances; replace
        # them with cute-dsl instances sharing the parent's index buffers.
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends[i] = CuteDslMLABackend(
                model_runner,
                skip_prefill=True,
                kv_indptr_buf=self.kv_indptr[i],
                q_indptr_decode_buf=self.q_indptr_decode,
                speculative_step_id=i,
            )


class CuteDslMLAPrefillBackend(TRTLLMMLABackend):
    """trtllm_mla prefill for cutedsl_mla deployments with FP8 KV.

    The model-side MHA hooks below build FP8 Q/K/V with fused RoPE + quantize
    and write the FP8 KV cache directly, so the ragged prefill kernel consumes
    them without the per-tensor casts of the BF16 path.
    """

    @staticmethod
    def _fused_rope_fp8_quantize(
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        k_nope: torch.Tensor,
        k_pe: torch.Tensor,
        cos_sin_cache: Optional[torch.Tensor],
        positions: torch.Tensor,
        is_neox: bool,
        qk_nope_head_dim: int,
        qk_rope_head_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Fused RoPE + FP8 quantize that also packs nope+pe along the last
        dim, so FMHA consumes contig FP8 Q/K without an extra concat or cast.

        ``cos_sin_cache`` is None for NoPE layers (``skip_rope``); they keep the
        FP8 quantize and the packed layout, only the rotation is dropped.
        """
        num_heads = q_nope.shape[1]
        seq_len = q_nope.shape[0]
        q_fp8 = torch.empty(
            (seq_len, num_heads, qk_nope_head_dim + qk_rope_head_dim),
            dtype=torch.float8_e4m3fn,
            device=q_nope.device,
        )
        k_fp8 = torch.empty(
            (seq_len, num_heads, qk_nope_head_dim + qk_rope_head_dim),
            dtype=torch.float8_e4m3fn,
            device=k_nope.device,
        )
        if seq_len == 0:
            return q_fp8, k_fp8

        # Broadcast the shared latent k_pe across heads — RoPE is position-only
        # so per-head outputs are identical, and the cache write below reuses
        # head 0.
        if k_pe.dim() == 3 and k_pe.shape[1] == 1:
            k_pe_expanded = k_pe.expand(-1, num_heads, -1)
        else:
            k_pe_expanded = k_pe

        if cos_sin_cache is None:
            # NoPE layer: quantize straight into the packed buffers.
            q_fp8[..., :qk_nope_head_dim].copy_(q_nope)
            q_fp8[..., qk_nope_head_dim:].copy_(q_pe)
            k_fp8[..., :qk_nope_head_dim].copy_(k_nope)
            k_fp8[..., qk_nope_head_dim:].copy_(k_pe_expanded)
            return q_fp8, k_fp8

        _flashinfer_rope.mla_rope_quantize_fp8(
            q_rope=q_pe,
            k_rope=k_pe_expanded,
            q_nope=q_nope,
            k_nope=k_nope,
            cos_sin_cache=cos_sin_cache,
            pos_ids=positions,
            is_neox=is_neox,
            quantize_dtype=torch.float8_e4m3fn,
            q_rope_out=q_fp8[..., qk_nope_head_dim:],
            k_rope_out=k_fp8[..., qk_nope_head_dim:],
            q_nope_out=q_fp8[..., :qk_nope_head_dim],
            k_nope_out=k_fp8[..., :qk_nope_head_dim],
            quant_scale_q=1.0,
            quant_scale_kv=1.0,
            enable_pdl=is_arch_support_pdl(),
        )
        return q_fp8, k_fp8

    def prepare_prefill_qkv(
        self,
        *,
        q: torch.Tensor,
        q_pe: torch.Tensor,
        kv_a: torch.Tensor,
        k_pe: torch.Tensor,
        positions: torch.Tensor,
        layer: DeepseekV2AttentionMLA,
        forward_batch: ForwardBatch,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build FP8 (Q, K, V) for the FMHA kernel and write FP8 KV cache."""
        kv = layer.kv_b_proj(kv_a)[0]
        kv = kv.view(
            -1, layer.num_local_heads, layer.qk_nope_head_dim + layer.v_head_dim
        )
        k_nope = kv[..., : layer.qk_nope_head_dim]
        v_bf16 = kv[..., layer.qk_nope_head_dim :]
        q_nope = q[..., : layer.qk_nope_head_dim]

        rotary_emb = layer.rotary_emb
        q_fp8, k_fp8 = self._fused_rope_fp8_quantize(
            q_nope=q_nope,
            q_pe=q_pe,
            k_nope=k_nope,
            k_pe=k_pe,
            cos_sin_cache=None if rotary_emb is None else rotary_emb.cos_sin_cache,
            positions=positions,
            is_neox=True if rotary_emb is None else rotary_emb.is_neox_style,
            qk_nope_head_dim=layer.qk_nope_head_dim,
            qk_rope_head_dim=layer.qk_rope_head_dim,
        )
        v_fp8 = fp8_quantize(v_bf16, enable_pdl=is_arch_support_pdl())

        # k_pe is shared across heads (RoPE is position-only), so head 0
        # reproduces the original [tokens, 1, qk_rope] latent layout.
        kv_a_fp8 = fp8_quantize(kv_a, enable_pdl=is_arch_support_pdl())
        k_pe_fp8 = k_fp8[:, 0:1, layer.qk_nope_head_dim :]
        self.kv_layers.layer(layer.attn_mha.layer_id).store_mla(
            layer.attn_mha,
            KVWriteLoc.for_batch(forward_batch),
            kv_a_fp8.unsqueeze(1),
            k_pe_fp8,
        )
        return q_fp8, k_fp8, v_fp8

    def pack_prefix_chunk_kv(
        self,
        k_nope: torch.Tensor,
        k_pe: torch.Tensor,
        v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pack strided ``k_nope``+``k_pe`` into contig FP8 K and quantize
        strided ``v`` into contig FP8 V in a single kernel.
        """
        return mla_kv_pack_quantize_fp8(
            k_nope, k_pe, v, enable_pdl=is_arch_support_pdl()
        )
