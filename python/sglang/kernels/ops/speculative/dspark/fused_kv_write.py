from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_kv_norm_rope_write_kernel(
    kv_ptr,
    meta_ptr,
    knw_ptr,
    cos_sin_ptr,
    pos_ptr,
    loc_ptr,
    commit_lens_ptr,
    locs_row_width,
    KV: tl.constexpr,
    D: tl.constexpr,
    ROT: tl.constexpr,
    NH: tl.constexpr,
    L: tl.constexpr,
    EPS: tl.constexpr,
    HAS_COMMIT_LENS: tl.constexpr,
    IS_NEOX: tl.constexpr,
    ROPE_BF16_OPS: tl.constexpr = False,
):
    t = tl.program_id(0).to(tl.int64)
    l = tl.program_id(1).to(tl.int64)
    if HAS_COMMIT_LENS:
        row_b = t // locs_row_width
        col = t - row_b * locs_row_width
        num_commit = tl.load(commit_lens_ptr + row_b).to(tl.int64)
        if col >= num_commit:
            return
    loc = tl.load(loc_ptr + t).to(tl.int64)
    if loc < 0:
        return
    pos = tl.load(pos_ptr + t).to(tl.int64)

    # RoPE rotates the first ROT dims; the cos/sin cache rows are [cos | sin] of
    # ROT // 2 each, and dims ROT..D pass through after the norm.
    HALF: tl.constexpr = ROT // 2
    half_ar = tl.arange(0, HALF)
    d_ar = tl.arange(0, D)
    # Rotation pairing: neox pairs dims (i, i + ROT/2), interleaved (GPT-J style)
    # pairs (2i, 2i + 1). The cos/sin cache layout is the same for both.
    if IS_NEOX:
        off1 = half_ar
        off2 = HALF + half_ar
    else:
        off1 = 2 * half_ar
        off2 = 2 * half_ar + 1
    cos = tl.load(cos_sin_ptr + pos * ROT + half_ar).to(tl.float32)
    sin = tl.load(cos_sin_ptr + pos * ROT + HALF + half_ar).to(tl.float32)
    if ROPE_BF16_OPS:
        # The bf16 rotary_embedding kernel (vLLM/AITER pos_encoding) reads the cache
        # in bf16 and rounds each product and the sum to bf16.
        cos = cos.to(tl.bfloat16).to(tl.float32)
        sin = sin.to(tl.bfloat16).to(tl.float32)
    knw1 = tl.load(knw_ptr + l * D + off1).to(tl.float32)
    knw2 = tl.load(knw_ptr + l * D + off2).to(tl.float32)
    if ROT < D:
        pass_ar = ROT + tl.arange(0, D - ROT)
        knw_pass = tl.load(knw_ptr + l * D + pass_ar).to(tl.float32)

    k_buf = tl.load(meta_ptr + l * 4 + 0).to(tl.pointer_type(tl.bfloat16))
    v_buf = tl.load(meta_ptr + l * 4 + 1).to(tl.pointer_type(tl.bfloat16))
    ks0 = tl.load(meta_ptr + l * 4 + 2)
    vs0 = tl.load(meta_ptr + l * 4 + 3)

    row = kv_ptr + t * (L * 2 * KV) + l * (2 * KV)
    for h in tl.static_range(NH):
        k = tl.load(row + h * D + d_ar).to(tl.float32)
        ms = tl.sum(k * k, 0) / D
        inv = 1.0 / tl.sqrt(ms + EPS)
        k1 = tl.load(row + h * D + off1).to(tl.float32) * inv * knw1
        k2 = tl.load(row + h * D + off2).to(tl.float32) * inv * knw2
        k1 = k1.to(tl.bfloat16).to(tl.float32)
        k2 = k2.to(tl.bfloat16).to(tl.float32)
        if ROPE_BF16_OPS:
            o1 = (k1 * cos).to(tl.bfloat16).to(tl.float32) - (k2 * sin).to(
                tl.bfloat16
            ).to(tl.float32)
            o2 = (k2 * cos).to(tl.bfloat16).to(tl.float32) + (k1 * sin).to(
                tl.bfloat16
            ).to(tl.float32)
        else:
            o1 = k1 * cos - k2 * sin
            o2 = k2 * cos + k1 * sin
        tl.store(k_buf + loc * ks0 + h * D + off1, o1.to(tl.bfloat16))
        tl.store(k_buf + loc * ks0 + h * D + off2, o2.to(tl.bfloat16))
        if ROT < D:
            kp = tl.load(row + h * D + pass_ar).to(tl.float32) * inv * knw_pass
            tl.store(k_buf + loc * ks0 + h * D + pass_ar, kp.to(tl.bfloat16))

        v = tl.load(row + KV + h * D + d_ar)
        tl.store(v_buf + loc * vs0 + h * D + d_ar, v)


# (is_neox_style, rotary_dim, head_dim) layouts whose rope_bf16_ops rounding is tested against the bf16
# rotary_embedding kernel.
ROPE_BF16_OPS_LAYOUTS = frozenset({(True, 64, 128)})


def fused_kv_norm_rope_write(
    kv: torch.Tensor,
    meta: torch.Tensor,
    k_norm_weights: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    locs: torch.Tensor,
    num_layers: int,
    kv_size: int,
    head_dim: int,
    eps: float,
    commit_lens: Optional[torch.Tensor] = None,
    locs_row_width: Optional[int] = None,
    is_neox_style: bool = True,
    rotary_dim: Optional[int] = None,
    rope_bf16_ops: bool = False,
) -> None:
    """Write per-layer normed+roped K and raw V rows into the KV pools.

    Rows with loc < 0 are skipped. When commit_lens is given, locs is the
    flattened [bs, locs_row_width] verify window and only the first
    commit_lens[b] columns of each row are written — the in-kernel
    replacement for masking the tail columns to -1 on the host.

    is_neox_style selects the RoPE rotation pairing (neox or interleaved).
    rotary_dim (default head_dim) rotates only the leading dims; the rest are
    normed and stored unrotated. k_norm_weights are the multipliers the norm
    applies, so a Gemma (1 + w) norm passes 1 + w. rope_bf16_ops rotates as the
    bf16 rotary_embedding kernel does (bf16 cos/sin, each product and sum rounded
    to bf16) instead of in fp32. It mimics that kernel's order of operations and is
    checked only with is_neox_style=True, rotary_dim=64 and head_dim=128 on gfx950;
    other pairings and dims raise ValueError (ROPE_BF16_OPS_LAYOUTS lists the tested ones).
    """
    if (
        rope_bf16_ops
        and (
            is_neox_style,
            rotary_dim or head_dim,
            head_dim,
        )
        not in ROPE_BF16_OPS_LAYOUTS
    ):
        raise ValueError(
            "rope_bf16_ops is tested only for (is_neox_style, rotary_dim, head_dim) in "
            f"{sorted(ROPE_BF16_OPS_LAYOUTS)}, got {(is_neox_style, rotary_dim, head_dim)}"
        )
    T = kv.shape[0]
    if T == 0:
        return
    has_commit_lens = commit_lens is not None
    if has_commit_lens != (locs_row_width is not None):
        raise ValueError(
            "commit_lens and locs_row_width must be passed together, got "
            f"commit_lens={'set' if has_commit_lens else None}, "
            f"locs_row_width={locs_row_width}."
        )
    if has_commit_lens:
        if commit_lens.numel() * locs_row_width != locs.numel():
            raise ValueError(
                f"locs must be a flattened [{commit_lens.numel()}, "
                f"{locs_row_width}] window, got numel={locs.numel()}."
            )
        commit_lens_arg = commit_lens.contiguous()
    else:
        locs_row_width = 1
        commit_lens_arg = locs
    grid = (T, num_layers)
    _fused_kv_norm_rope_write_kernel[grid](
        kv,
        meta,
        k_norm_weights,
        cos_sin_cache,
        positions.to(torch.int64).contiguous(),
        locs.to(torch.int64).contiguous(),
        commit_lens_arg,
        locs_row_width,
        KV=kv_size,
        D=head_dim,
        ROT=head_dim if rotary_dim is None else rotary_dim,
        NH=kv_size // head_dim,
        L=num_layers,
        EPS=eps,
        HAS_COMMIT_LENS=has_commit_lens,
        IS_NEOX=is_neox_style,
        ROPE_BF16_OPS=rope_bf16_ops,
    )
