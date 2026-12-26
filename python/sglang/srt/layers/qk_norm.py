# Copyright 2023-2025 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Optional, Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.ops.layernorm.norm import (
    can_use_fused_inplace_qknorm,
    fused_inplace_qknorm,
)
from sglang.srt.environ import envs
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.runtime_context import get_exec
from sglang.srt.utils import get_current_device_stream_fast, is_cpu, is_cuda, is_hip
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from sglang.srt.layers.layernorm import RMSNorm

_is_cuda = is_cuda()
_is_hip = is_hip()
_is_cpu = is_cpu()


def _reshape_for_qk_norm(x: torch.Tensor, head_dim: int) -> torch.Tensor:
    """Inductor fuses a strided view with the RMSNorm; elsewhere reshape copies,
    since ROCm RMSNorm kernels fault on strided input."""

    if (
        _is_cuda
        and get_exec().graph.cuda_graph_config.prefill.tc_compiler == "inductor"
    ):
        return x.view(*x.shape[:-1], -1, head_dim)
    return x.reshape(-1, head_dim)


@lru_cache(maxsize=1)
def _has_cpu_fused_qk_norm() -> bool:
    return hasattr(torch.ops.sgl_kernel, "fused_qk_norm_cpu")


def can_use_fused_qk_norm_cpu(
    q: torch.Tensor, k: torch.Tensor, head_dim: int, q_eps: float, k_eps: float
) -> bool:
    return (
        _is_cpu
        and q_eps == k_eps
        and q.dim() == 2
        and k.dim() == 2
        and q.dtype in (torch.bfloat16, torch.float16)
        and k.dtype == q.dtype
        # q/k are usually strided views into qkv; only the head rows must be dense
        and q.stride(-1) == 1
        and k.stride(-1) == 1
        and q.size(-1) % head_dim == 0
        and k.size(-1) % head_dim == 0
        and _has_cpu_fused_qk_norm()
    )


def apply_qk_norm(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm: RMSNorm,
    k_norm: RMSNorm,
    head_dim: int,
    alt_stream: Optional[torch.cuda.Stream] = None,
    allow_inplace: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """QK RMSNorm; uses the fused in-place kernel when eligible."""

    batch_size = q.size(0)
    if batch_size == 0:
        return q, k
    q_eps = q_norm.variance_epsilon
    k_eps = k_norm.variance_epsilon

    if allow_inplace and can_use_fused_qk_norm_cpu(q, k, head_dim, q_eps, k_eps):
        torch.ops.sgl_kernel.fused_qk_norm_cpu(
            q, k, q_norm.weight, k_norm.weight, q_eps
        )
        return q, k

    if (
        (
            _is_cuda
            # The kernel takes norm weights only in the activation dtype.
            or (_is_hip and q_norm.weight.dtype == k_norm.weight.dtype == q.dtype)
        )  # TODO(dark): have not tested on other backends
        and allow_inplace  # TODO(dark): this can be relaxed if needed
        and (q_eps == k_eps)  # TODO(dark): this can also be relaxed
        and not envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
        and get_exec().graph.cuda_graph_config.prefill.tc_compiler
        != "inductor"  # let inductor fuse QK norm
        and can_use_fused_inplace_qknorm(head_dim, q.dtype)
    ):
        fused_inplace_qknorm(
            q=q.view(batch_size, -1, head_dim),
            k=k.view(batch_size, -1, head_dim),
            q_weight=q_norm.weight,
            k_weight=k_norm.weight,
            head_dim=head_dim,
            eps=q_eps,
        )
        return q, k

    if alt_stream is not None and get_is_capture_mode():
        current_stream = get_current_device_stream_fast()
        alt_stream.wait_stream(current_stream)
        q_by_head = _reshape_for_qk_norm(q, head_dim)
        q_by_head = q_norm(q_by_head)
        with torch.cuda.stream(alt_stream):
            k_by_head = _reshape_for_qk_norm(k, head_dim)
            k_by_head = k_norm(k_by_head)
        current_stream.wait_stream(alt_stream)
    else:
        q_by_head = _reshape_for_qk_norm(q, head_dim)
        q_by_head = q_norm(q_by_head)
        k_by_head = _reshape_for_qk_norm(k, head_dim)
        k_by_head = k_norm(k_by_head)
    q = q_by_head.view(q.shape)
    k = k_by_head.view(k.shape)
    return q, k


def can_use_jit_qk_norm_rope(
    q_norm: RMSNorm,
    k_norm: RMSNorm,
    rotary_emb: torch.nn.Module,
    head_dim: int,
    dtype: torch.dtype,
) -> bool:
    """Whether ``apply_qk_norm_rope`` may use the fused JIT kernel (ROCm only).
    Call at init: it builds the kernel, which must not happen in graph capture."""
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.layers.rotary_embedding import RotaryEmbedding

    if not (
        _is_hip
        # None (unset) keeps it on; only --no-enable-fused-qk-norm-rope opts out.
        and get_exec().kernel.enable_fused_qk_norm_rope is not False
        and not envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
        and get_exec().deterministic.rl_on_policy_target is None
        and get_exec().graph.cuda_graph_config.prefill.tc_compiler != "inductor"
        and dtype in (torch.bfloat16, torch.float16)
        # Scaled-RoPE subclasses (YaRN, Llama3, MRoPE, ...) stay on the unfused path.
        and type(rotary_emb) is RotaryEmbedding
        and not rotary_emb._force_native
        and rotary_emb.head_size == head_dim
        and rotary_emb.cos_sin_cache.dtype == torch.float32
        and type(q_norm) is RMSNorm
        and type(k_norm) is RMSNorm
        and q_norm.variance_epsilon == k_norm.variance_epsilon
    ):
        return False
    for norm in (q_norm, k_norm):
        if (
            not norm.has_weight
            or norm.cast_x_before_out_mul
            or norm.variance_size_override is not None
            or norm.weight.dtype != dtype
        ):
            return False

    from sglang.kernels.ops.diffusion.rope.qknorm_rope_jit import (
        can_use_fused_inplace_qknorm_rope,
    )

    return can_use_fused_inplace_qknorm_rope(
        head_dim,
        rotary_emb.rotary_dim,
        rotary_emb.is_neox_style,
        dtype,
        torch.float32,
        round_norm_before_rope=True,
    )


def apply_qk_norm_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    q_norm: RMSNorm,
    k_norm: RMSNorm,
    rotary_emb: torch.nn.Module,
    positions: torch.Tensor,
    head_dim: int,
    alt_stream: Optional[torch.cuda.Stream] = None,
    use_jit: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """``use_jit`` comes from ``can_use_jit_qk_norm_rope``."""
    num_tokens = q.size(0)
    if (
        use_jit
        and positions.dim() == 1
        # A dtype other than the one checked at init would build a new kernel here.
        and q.dtype == q_norm.weight.dtype
    ):
        if num_tokens == 0:
            # HIP rejects a zero-size grid.
            return q, k
        from sglang.kernels.ops.diffusion.rope.qknorm_rope_jit import (
            fused_inplace_qknorm_rope,
        )

        rotary_emb._match_cos_sin_cache_dtype(q)
        fused_inplace_qknorm_rope(
            q.view(num_tokens, -1, head_dim),
            k.view(num_tokens, -1, head_dim),
            q_norm.weight,
            k_norm.weight,
            rotary_emb.cos_sin_cache,
            positions,
            is_neox=rotary_emb.is_neox_style,
            eps=q_norm.variance_epsilon,
            head_dim=head_dim,
            rope_dim=rotary_emb.rotary_dim,
            round_norm_before_rope=True,
        )
        return q, k

    q, k = apply_qk_norm(
        q=q,
        k=k,
        q_norm=q_norm,
        k_norm=k_norm,
        head_dim=head_dim,
        alt_stream=alt_stream,
    )
    return rotary_emb(positions, q, k)


@triton.jit
def _fused_qk_gemma_rmsnorm_kernel(
    Q_ptr,
    K_ptr,
    Q_out_ptr,
    K_out_ptr,
    QW_ptr,
    KW_ptr,
    q_stride,
    k_stride,
    q_rows,
    k_rows,
    q_blocks,
    HEAD_DIM: tl.constexpr,
    BLOCK_HD: tl.constexpr,
    BLOCK_R: tl.constexpr,
    EPS: tl.constexpr,
    FP16: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_HD)
    col_mask = cols < HEAD_DIM
    out_dtype = tl.float16 if FP16 else tl.bfloat16

    if pid < q_blocks:
        rows = pid.to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
        row_mask = rows < q_rows
        mask = row_mask[:, None] & col_mask[None, :]
        w_q = tl.load(QW_ptr + cols, mask=col_mask, other=0.0).to(tl.float32) + 1.0
        q = tl.load(
            Q_ptr + rows[:, None] * q_stride + cols[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        q_var = tl.sum(q * q, axis=1) / HEAD_DIM
        q_normed = (q * tl.rsqrt(q_var + EPS)[:, None] * w_q[None, :]).to(out_dtype)
        tl.store(
            Q_out_ptr + rows[:, None] * HEAD_DIM + cols[None, :],
            q_normed,
            mask=mask,
        )
    else:
        k_pid = (pid - q_blocks).to(tl.int64)
        rows = k_pid * BLOCK_R + tl.arange(0, BLOCK_R)
        row_mask = rows < k_rows
        mask = row_mask[:, None] & col_mask[None, :]
        w_k = tl.load(KW_ptr + cols, mask=col_mask, other=0.0).to(tl.float32) + 1.0
        k = tl.load(
            K_ptr + rows[:, None] * k_stride + cols[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        k_var = tl.sum(k * k, axis=1) / HEAD_DIM
        k_normed = (k * tl.rsqrt(k_var + EPS)[:, None] * w_k[None, :]).to(out_dtype)
        tl.store(
            K_out_ptr + rows[:, None] * HEAD_DIM + cols[None, :],
            k_normed,
            mask=mask,
        )


def fused_qk_gemma_rmsnorm(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    head_dim: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Gemma RMSNorm of q and k in one launch; strided inputs are read in place."""
    q_flat = q.reshape(-1, head_dim)
    k_flat = k.reshape(-1, head_dim)

    q_rows = q_flat.shape[0]
    k_rows = k_flat.shape[0]

    q_out = torch.empty(q_rows, head_dim, dtype=q.dtype, device=q.device)
    k_out = torch.empty(k_rows, head_dim, dtype=k.dtype, device=k.device)

    if q_rows == 0 and k_rows == 0:
        return q_out, k_out

    BLOCK_HD = triton.next_power_of_2(head_dim)
    BLOCK_R = 8 if BLOCK_HD <= 256 else max(1, 2048 // BLOCK_HD)
    q_blocks = triton.cdiv(q_rows, BLOCK_R)
    k_blocks = triton.cdiv(k_rows, BLOCK_R)

    _fused_qk_gemma_rmsnorm_kernel[(q_blocks + k_blocks,)](
        q_flat,
        k_flat,
        q_out,
        k_out,
        q_weight,
        k_weight,
        q_flat.stride(0),
        k_flat.stride(0),
        q_rows,
        k_rows,
        q_blocks,
        HEAD_DIM=head_dim,
        BLOCK_HD=BLOCK_HD,
        BLOCK_R=BLOCK_R,
        EPS=eps,
        FP16=(q.dtype == torch.float16),
        num_warps=4,
    )

    return q_out, k_out


@triton.jit
def _fused_qk_gemma_rmsnorm_gate_kernel(
    QG_ptr,
    K_ptr,
    Q_out_ptr,
    K_out_ptr,
    Gate_out_ptr,
    QW_ptr,
    KW_ptr,
    qg_token_stride,
    qg_head_stride,
    k_token_stride,
    k_head_stride,
    num_heads,
    num_kv_heads,
    q_rows,
    k_rows,
    q_blocks,
    HEAD_DIM: tl.constexpr,
    BLOCK_HD: tl.constexpr,
    BLOCK_R: tl.constexpr,
    EPS: tl.constexpr,
    FP16: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, BLOCK_HD)
    col_mask = cols < HEAD_DIM
    out_dtype = tl.float16 if FP16 else tl.bfloat16

    if pid < q_blocks:
        rows = pid.to(tl.int64) * BLOCK_R + tl.arange(0, BLOCK_R)
        row_mask = rows < q_rows
        mask = row_mask[:, None] & col_mask[None, :]

        token_idx = rows // num_heads
        head_idx = rows % num_heads
        base = token_idx * qg_token_stride + head_idx * qg_head_stride

        w_q = tl.load(QW_ptr + cols, mask=col_mask, other=0.0).to(tl.float32) + 1.0
        q = tl.load(
            QG_ptr + base[:, None] + cols[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        q_var = tl.sum(q * q, axis=1) / HEAD_DIM
        q_normed = (q * tl.rsqrt(q_var + EPS)[:, None] * w_q[None, :]).to(out_dtype)
        out_off = rows[:, None] * HEAD_DIM + cols[None, :]
        tl.store(Q_out_ptr + out_off, q_normed, mask=mask)

        gate = tl.load(
            QG_ptr + base[:, None] + HEAD_DIM + cols[None, :],
            mask=mask,
            other=0.0,
        )
        tl.store(Gate_out_ptr + out_off, gate, mask=mask)
    else:
        k_pid = (pid - q_blocks).to(tl.int64)
        rows = k_pid * BLOCK_R + tl.arange(0, BLOCK_R)
        row_mask = rows < k_rows
        mask = row_mask[:, None] & col_mask[None, :]

        token_idx_k = rows // num_kv_heads
        head_idx_k = rows % num_kv_heads
        k_base = token_idx_k * k_token_stride + head_idx_k * k_head_stride

        w_k = tl.load(KW_ptr + cols, mask=col_mask, other=0.0).to(tl.float32) + 1.0
        k = tl.load(
            K_ptr + k_base[:, None] + cols[None, :],
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        k_var = tl.sum(k * k, axis=1) / HEAD_DIM
        k_normed = (k * tl.rsqrt(k_var + EPS)[:, None] * w_k[None, :]).to(out_dtype)
        tl.store(
            K_out_ptr + rows[:, None] * HEAD_DIM + cols[None, :],
            k_normed,
            mask=mask,
        )


def fused_qk_gemma_rmsnorm_with_gate(
    q_gate: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    head_dim: int,
    num_heads: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``q_gate`` is (seq, 2*q_size), interleaved per head as [q_h0, gate_h0, q_h1, ...].
    Returns contiguous (q_out, k_out, gate_out), each (seq*heads, head_dim)."""
    seq_len = q_gate.shape[0]
    qg_3d = q_gate.view(seq_len, num_heads, 2 * head_dim)
    num_kv_heads = k.shape[-1] // head_dim
    k_3d = k.view(seq_len, num_kv_heads, head_dim)

    q_rows = seq_len * num_heads
    k_rows = seq_len * num_kv_heads

    q_out = torch.empty(q_rows, head_dim, dtype=q_gate.dtype, device=q_gate.device)
    k_out = torch.empty(k_rows, head_dim, dtype=k.dtype, device=k.device)
    gate_out = torch.empty(q_rows, head_dim, dtype=q_gate.dtype, device=q_gate.device)

    if q_rows == 0 and k_rows == 0:
        return q_out, k_out, gate_out

    BLOCK_HD = triton.next_power_of_2(head_dim)
    BLOCK_R = 8 if BLOCK_HD <= 256 else max(1, 2048 // BLOCK_HD)
    q_blocks = triton.cdiv(q_rows, BLOCK_R)
    k_blocks = triton.cdiv(k_rows, BLOCK_R)

    _fused_qk_gemma_rmsnorm_gate_kernel[(q_blocks + k_blocks,)](
        qg_3d,
        k_3d,
        q_out,
        k_out,
        gate_out,
        q_weight,
        k_weight,
        qg_3d.stride(0),
        qg_3d.stride(1),
        k_3d.stride(0),
        k_3d.stride(1),
        num_heads,
        num_kv_heads,
        q_rows,
        k_rows,
        q_blocks,
        HEAD_DIM=head_dim,
        BLOCK_HD=BLOCK_HD,
        BLOCK_R=BLOCK_R,
        EPS=eps,
        FP16=(q_gate.dtype == torch.float16),
        num_warps=4,
    )

    return q_out, k_out, gate_out


fused_inplace_qknorm = register_custom_op(fused_inplace_qknorm, mutates_args=["q", "k"])
