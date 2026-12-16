"""DeepSeek V4.1 ratio-1/2 compressors and indexers.

Only kv_source layers own compressed latents; later layers of the same ratio
share that storage.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple, Union

import torch
from torch import nn

from sglang.kernels.ops.attention.dsv4.index_score_reduce import (
    fused_head_scores,
    reduce_head_scores,
)
from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
from sglang.kernels.ops.gemm.router_gemv_hip import rocm_gemv_split_k_max_tokens
from sglang.kernels.ops.gemm.tiny_gemm import tiny_gemm_bf16
from sglang.kernels.ops.layernorm.rmsnorm_fp32 import rmsnorm_fp32
from sglang.kernels.ops.quantization.fp4_fake_quant import (
    fake_quant_compressed_kv,
    fake_quant_fp4,
)
from sglang.srt.environ import envs
from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.runtime_context import get_platform
from sglang.srt.speculative.ragged_verify import ragged_verify_token_rows
from sglang.srt.utils import is_gfx95_supported


def _fused_dsv41_kernels(x: torch.Tensor) -> bool:
    # validated on CUDA and gfx950; other ROCm GPUs keep the torch forms
    return x.is_cuda and (torch.version.cuda is not None or is_gfx95_supported())


def _rope_fq4(x, freqs, rope_dim, *, compressed_kv=False, positions=None):
    """RoPE plus fake FP4 quantization, fused for bf16 inputs on CUDA and ROCm. With
    positions, freqs is the whole table and the fused kernel gathers freqs[positions]."""
    if _fused_dsv41_kernels(x) and x.dtype == torch.bfloat16:
        from sglang.kernels.ops.attention.dsv4.fp4_rope_fake_quant import (
            rope_tail_fake_quant_fp4,
        )

        return rope_tail_fake_quant_fp4(
            x, freqs, rope_dim, compressed_kv=compressed_kv, positions=positions
        )
    if positions is not None:
        freqs = freqs[positions]
    quant = fake_quant_compressed_kv if compressed_kv else fake_quant_fp4
    return quant(rope_tail(x, freqs, rope_dim))


class RMSNorm(nn.Module):
    """fp32 statistics and fp32 weight multiply, cast back at the very end."""

    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # the Triton kernel is bitwise this fallback for bf16 rows on CUDA and ROCm (gfx950)
        if (
            _fused_dsv41_kernels(x)
            and x.dtype in (torch.bfloat16, torch.float32)
            and self.weight.dtype in (torch.bfloat16, torch.float32)
            and x.shape[-1] in (128, 512)
            and x.is_contiguous()
            and self.weight.is_contiguous()
        ):
            return rmsnorm_fp32(x, self.weight, self.eps)
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
        return (self.weight * x).to(dtype)


def token_req_indices(forward_batch, *, num_tokens=None) -> torch.Tensor:
    req = forward_batch.req_pool_indices.to(torch.int64)
    if forward_batch.forward_mode.is_decode():
        return req
    if forward_batch.forward_mode.is_target_verify():
        layout = forward_batch.ragged_verify_layout
        if layout is not None:
            # Tokens past qo_indptr[-1] take pool slot 0, like the padded rows of
            # a dense verify graph.
            rows = ragged_verify_token_rows(
                layout,
                forward_batch.positions.shape[0] if num_tokens is None else num_tokens,
            )
            return torch.cat([req, req.new_zeros(1)])[rows]
        return torch.repeat_interleave(
            req, int(forward_batch.spec_info.draft_token_num), output_size=num_tokens
        )
    assert forward_batch.forward_mode.is_extend(), (
        "the V4.1 torch attention path serves extend, target-verify and decode"
    )
    return torch.repeat_interleave(
        req, forward_batch.extend_seq_lens.to(torch.int64), output_size=num_tokens
    )


def rope_tail(
    x: torch.Tensor, freqs: torch.Tensor, rope_dim: int, inverse: bool = False
) -> torch.Tensor:
    """Rotate the last rope_dim features of x with complex freqs [T, rope_dim // 2]."""
    head, tail = x[..., :-rope_dim], x[..., -rope_dim:]
    tc = torch.view_as_complex(tail.float().unflatten(-1, (-1, 2)).contiguous())
    f = freqs.conj() if inverse else freqs
    f = f.view(x.shape[0], *([1] * (x.ndim - 2)), rope_dim // 2)
    rotated = torch.view_as_real(tc * f).flatten(-2).to(x.dtype)
    return torch.cat([head, rotated], dim=-1)


def fused_low_ratio_compress_supported() -> bool:
    """The fused c1 / c2 / index-K decode kernels need sm90+ on CUDA or gfx950 on
    ROCm; the answer also fixes the ratio-2 weight layout (`wkv_gate`, or `wkv`
    plus `wgate`)."""
    if not torch.cuda.is_available():
        return False
    if torch.version.hip is not None:
        return is_gfx95_supported()
    return torch.cuda.get_device_capability()[0] >= 9


class DeepseekV41Compressor(nn.Module):
    """Pool consecutive tokens into one pre-RoPE KV latent; bf16 weights, fp32
    projection and softmax pooling, rounded back to bf16 in `finish`."""

    def __init__(
        self,
        hidden_size: int,
        head_dim: int,
        compress_ratio: int,
        eps: float,
        *,
        fused_compress: Optional[bool] = None,
    ):
        super().__init__()
        self.compress_ratio = compress_ratio
        self.cp_c2_local_min_rows: Optional[int] = None
        self.norm = RMSNorm(head_dim, eps)
        # The loader concatenates ratio-2 wkv/wgate when it finds wkv_gate.weight;
        # ratio 1 must retain wkv.weight because there is no gate half to load.
        self.use_fused_compress = (
            fused_low_ratio_compress_supported()
            if fused_compress is None
            else bool(fused_compress)
        )
        self.use_fused_gate = compress_ratio > 1 and self.use_fused_compress
        if self.use_fused_gate:
            self.wkv_gate = nn.Linear(
                hidden_size, 2 * head_dim, bias=False, dtype=torch.bfloat16
            )
        else:
            self.wkv = nn.Linear(
                hidden_size, head_dim, bias=False, dtype=torch.bfloat16
            )
            if compress_ratio > 1:
                self.wgate = nn.Linear(
                    hidden_size, head_dim, bias=False, dtype=torch.bfloat16
                )

    def project(self, x: torch.Tensor) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.compress_ratio == 1:
            return self.wkv(x), None
        if self.use_fused_gate:
            fused = self.project_fused(x)
            head_dim = fused.shape[-1] // 2
            return fused[..., :head_dim], fused[..., head_dim:]
        # Two GEMMs, not one fused [2D, K] projection: c2_decode_pool reads kv and
        # score as contiguous [n, D] rows; column slices of a fused output are not.
        kv = linear_bf16_fp32(x, self.wkv.weight)
        score = linear_bf16_fp32(x, self.wgate.weight)
        return kv, score

    def project_fused(self, x: torch.Tensor) -> torch.Tensor:
        """`[n, 2D]` fp32, `| kv | score |`."""
        return linear_bf16_fp32(x, self.wkv_gate.weight)

    def finish(self, kv: torch.Tensor) -> torch.Tensor:
        return self.norm(kv.to(torch.bfloat16))

    @staticmethod
    def pool_pairs(kv2: torch.Tensor, score2: torch.Tensor) -> torch.Tensor:
        """kv2, score2 [n, 2, D] fp32 -> [n, D]"""
        return (kv2 * score2.softmax(dim=1)).sum(dim=1)


# Decode batches up to 32 rows take the tiny GEMM for the two shapes it was measured
# on: weights_proj (32 heads x 5120) and wk (128 x 512); on SM90 H20 tiny_gemm_bf16
# beats cuBLAS up to M=256 on (32, 5120) and M=64 on (128, 512).
_TINY_GEMM_SHAPES = ((32, 5120), (128, 512))
_TINY_GEMM_SM90_MAX_M = {
    (32, 5120): 256,
    (128, 512): 64,
}


def _tiny_gemm_max_m(n: int, k: int) -> int:
    # -1 means the device or checkpoint shape requires the linear fallback.
    if (
        (n, k) not in _TINY_GEMM_SHAPES
        or not torch.cuda.is_available()
        or torch.version.hip is not None
    ):
        return -1
    major, minor = torch.cuda.get_device_capability()
    if major < 9:
        return -1
    if (
        (major, minor) == (9, 0)
        and os.environ.get(
            "SGLANG_OPT_DSV41_TINY_GEMM_MAX_M",
            "1" if dsv41_sm90_on("indexer") else "0",
        )
        == "1"
        and os.environ.get("SGLANG_OPT_DSV41_QUANT_AND_INDEXER_CLEANUP", "1") != "0"
    ):
        return _TINY_GEMM_SM90_MAX_M[(n, k)]
    return 32


class DeepseekV41Indexer(nn.Module):
    """Scores compressed positions with a small fp4 side attention; only a
    kv_source layer owns index keys. Projections are replicated across TP: every
    rank scores with all heads, so the top-k needs no cross-rank reduction."""

    def __init__(
        self,
        config,
        layer_id: int,
        head_dim: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
    ):
        super().__init__()
        self.n_heads = config.index_n_heads
        self.n_local_heads = self.n_heads
        self.index_head_dim = config.index_head_dim
        self.rope_head_dim = config.qk_rope_head_dim
        self.index_topk = config.index_topk
        self.owns_k = layer_id in config.kv_source_layer_ids
        self.is_candidate_source = layer_id == config.candidate_source_layer_id
        self.uses_candidates = 0 <= config.candidate_source_layer_id < layer_id
        self.candidate_topk_blocks = config.candidate_topk_blocks
        self.candidate_block_size = config.candidate_block_size
        self.softmax_scale = self.index_head_dim**-0.5
        self.wq_b = ReplicatedLinear(
            config.q_lora_rank,
            self.n_heads * self.index_head_dim,
            bias=False,
            quant_config=quant_config,
            params_dtype=torch.bfloat16,
            prefix=add_prefix("wq_b", prefix),
        )
        self.weights_proj = ReplicatedLinear(
            config.hidden_size,
            self.n_heads,
            bias=False,
            params_dtype=torch.bfloat16,
            quant_config=None,
            prefix=add_prefix("weights_proj", prefix),
        )
        # -1 off gfx950 or for shapes the split-K GEMV lacks
        self.weights_proj_hip_max_tokens = rocm_gemv_split_k_max_tokens(
            n=self.n_heads, k=config.hidden_size, weight_dtype=torch.bfloat16
        )
        # The decode GEMM matches tiny_gemm's reduction order, not cuBLAS's.
        self.weights_proj_small_max_m = _tiny_gemm_max_m(
            self.n_heads, config.hidden_size
        )
        if self.owns_k:
            self.wk = nn.Linear(
                head_dim, self.index_head_dim, bias=False, dtype=torch.bfloat16
            )
            self.k_norm = RMSNorm(self.index_head_dim, config.rms_norm_eps)
            self.wk_small_max_m = _tiny_gemm_max_m(self.index_head_dim, head_dim)

    def forward_wk(self, latent: torch.Tensor) -> torch.Tensor:
        if 0 < latent.shape[0] <= self.wk_small_max_m:
            return tiny_gemm_bf16(latent, self.wk.weight)
        return self.wk(latent)

    def index_keys(
        self,
        latent: torch.Tensor,
        freqs: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Pre-RoPE latents [n, D] -> fp4-rounded index keys [n, index_head_dim]."""
        k = self.k_norm(self.forward_wk(latent))
        return _rope_fq4(k, freqs, self.rope_head_dim, positions=positions)

    def has_projected_queries(self, q_lora) -> bool:
        idx_proj_dim = self.n_local_heads * self.index_head_dim
        return (
            isinstance(q_lora, torch.Tensor)
            and q_lora.ndim == 2
            and q_lora.shape[1] == idx_proj_dim
            and idx_proj_dim != self.wq_b.input_size
        )

    def queries(
        self,
        q_lora: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        freqs: torch.Tensor,
        positions: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """freqs per token, or the whole table with positions (gathered inside the
        fused RoPE launch). Accepts pre-projected ``[tokens, n_local_heads * index_head_dim]``
        bf16 slices produced by the merged ``[wq_b; indexer.wq_b]`` GEMM."""
        if self.has_projected_queries(q_lora):
            q = q_lora
        else:
            q, _ = self.wq_b(q_lora)
        q = q.view(q.shape[0], self.n_local_heads, self.index_head_dim)
        return _rope_fq4(q, freqs, self.rope_head_dim, positions=positions)

    def head_weights_raw(self, x: torch.Tensor) -> torch.Tensor:
        """`weights_proj(x)` before the scale, [tokens, n_heads] bf16."""
        if 0 < x.shape[0] <= self.weights_proj_small_max_m and x.is_cuda:
            return tiny_gemm_bf16(x, self.weights_proj.weight)
        w, _ = self.weights_proj(x)
        return w

    @property
    def head_weight_scale(self) -> float:
        return self.softmax_scale * self.n_heads**-0.5

    def head_weights(self, x: torch.Tensor) -> torch.Tensor:
        w = self.head_weights_raw(x)
        if (
            envs.SGLANG_OPT_DSV41_INDEXER_PRESCORE_HOIST.get()
            and not w.requires_grad
        ):
            return w.mul_(self.head_weight_scale)
        return w * self.head_weight_scale

    def scores(
        self, q: torch.Tensor, k: torch.Tensor, weights: torch.Tensor
    ) -> torch.Tensor:
        """q [t, H, d], k [n, d], weights [t, H] -> [t, n], summed over all heads."""
        if get_platform().device_sm == 80:
            # Same bits, without the [t, H, n] BF16 scores (SM80 prefill has no
            # DeepGEMM path, so every chunk comes here).
            return fused_head_scores(q, k, weights)
        s = torch.einsum("bhd,nd->bhn", q, k)
        return reduce_head_scores(s, weights)
