"""``fused_qk_gemma_rmsnorm_with_gate`` for many rows per CTA (Gluon, gfx1250).

The Triton kernel in ``qk_norm`` runs one head row per CTA; at prefill sizes
its CTAs are too short for the launch and the 4-byte accesses of its layout.
"""

import triton
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

# Rows (heads of a token) per CTA.
_ROWS = 8


@gluon.jit
def _fused_qk_gemma_rmsnorm_gate_rows_kernel(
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
    q_rows,
    num_heads,
    num_kv_heads,
    k_rows,
    HEAD_DIM: gl.constexpr,
    ROWS: gl.constexpr,
    EPS: gl.constexpr,
):
    """_fused_qk_gemma_rmsnorm_gate_kernel for ROWS rows per CTA (wave32, 4
    warps, HEAD_DIM 256, bf16). Loads, stores and the elementwise math use a
    warp per row with 16-byte accesses; only the tile being summed moves
    through LDS to that kernel's row layout (2 elements per thread, 4 warps
    along the row), so the sums run in its order and every output is
    bit-identical."""
    wide: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [4, 1], [1, 0])
    served: gl.constexpr = gl.BlockedLayout([1, 2], [1, 32], [1, 4], [1, 0])
    pid = gl.program_id(0)
    rows = pid * ROWS + gl.arange(0, ROWS, layout=gl.SliceLayout(1, wide))
    cols = gl.arange(0, HEAD_DIM, layout=gl.SliceLayout(0, wide))
    mask = (rows < q_rows)[:, None] & (cols < HEAD_DIM)[None, :]
    token = rows // num_heads
    head = rows % num_heads
    base = token.to(gl.int64) * qg_token_stride + head * qg_head_stride
    q = gl.load(QG_ptr + base[:, None] + cols[None, :], mask=mask, other=0.0)
    gate = gl.load(
        QG_ptr + base[:, None] + HEAD_DIM + cols[None, :], mask=mask, other=0.0
    )
    q_sum = gl.convert_layout(q, served).to(gl.float32)
    q_var = gl.sum(q_sum * q_sum, axis=1) / HEAD_DIM
    q_scale = gl.convert_layout(gl.rsqrt(q_var + EPS), gl.SliceLayout(1, wide))
    w_q = gl.load(QW_ptr + cols).to(gl.float32)
    q_normed = q.to(gl.float32) * q_scale[:, None] * (w_q[None, :] + 1.0)
    out_off = rows.to(gl.int64)[:, None] * HEAD_DIM + cols[None, :]
    gl.store(Q_out_ptr + out_off, q_normed.to(gl.bfloat16), mask=mask)
    gl.store(Gate_out_ptr + out_off, gate, mask=mask)

    # Uniform over the CTA: the conversions below synchronize it.
    if pid * ROWS < k_rows:
        k_mask = (rows < k_rows)[:, None] & (cols < HEAD_DIM)[None, :]
        token_k = rows // num_kv_heads
        head_k = rows % num_kv_heads
        k_off = (
            token_k.to(gl.int64)[:, None] * k_token_stride
            + (head_k * k_head_stride)[:, None]
            + cols[None, :]
        )
        k = gl.load(K_ptr + k_off, mask=k_mask, other=0.0)
        k_sum = gl.convert_layout(k, served).to(gl.float32)
        k_var = gl.sum(k_sum * k_sum, axis=1) / HEAD_DIM
        k_scale = gl.convert_layout(gl.rsqrt(k_var + EPS), gl.SliceLayout(1, wide))
        w_k = gl.load(KW_ptr + cols).to(gl.float32)
        k_normed = k.to(gl.float32) * k_scale[:, None] * (w_k[None, :] + 1.0)
        gl.store(K_out_ptr + out_off, k_normed.to(gl.bfloat16), mask=k_mask)


def fused_qk_gemma_rmsnorm_gate_rows(
    qg_3d, k_3d, q_out, k_out, gate_out, q_weight, k_weight, eps
) -> None:
    """``qg_3d`` [tokens, heads, 2 * 256] and ``k_3d`` [tokens, kv_heads, 256]
    bf16 with unit inner strides, kv_heads <= heads; contiguous [rows, 256]
    outputs."""
    num_heads, num_kv_heads, head_dim = qg_3d.shape[1], k_3d.shape[1], k_3d.shape[2]
    q_rows = q_out.shape[0]
    _fused_qk_gemma_rmsnorm_gate_rows_kernel[(triton.cdiv(q_rows, _ROWS),)](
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
        q_rows,
        num_heads,
        num_kv_heads,
        k_out.shape[0],
        HEAD_DIM=head_dim,
        ROWS=_ROWS,
        EPS=eps,
        num_warps=4,
    )
