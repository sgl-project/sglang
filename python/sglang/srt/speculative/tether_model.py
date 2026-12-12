# SPDX-License-Identifier: Apache-2.0
"""Tether v4 proposals from accepted Qwen4 attention and recurrent state."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _zc_rmsnorm_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    eps,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_D)
    m = cols < D
    x = tl.load(x_ptr + row * D + cols, mask=m, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=m, other=0.0).to(tl.float32)
    rrms = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    y = (x * rrms) * (1.0 + w)
    tl.store(y_ptr + row * D + cols, y.to(x_ptr.dtype.element_ty), mask=m)


@triton.jit
def _per_stream_zc_rmsnorm_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    eps,
    HC: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    hc_idx = pid % HC
    cols = tl.arange(0, BLOCK_D)
    m = cols < D
    x = tl.load(x_ptr + pid * D + cols, mask=m, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + hc_idx * D + cols, mask=m, other=0.0).to(tl.float32)
    rrms = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    y = (x * rrms) * (1.0 + w)
    tl.store(y_ptr + pid * D + cols, y.to(x_ptr.dtype.element_ty), mask=m)


@triton.jit
def _dyn_conv_k2_kernel(
    x_ptr,
    dyn_ptr,
    base_ptr,
    y_ptr,
    K_LEN,
    H: tl.constexpr,
    G: tl.constexpr,
    GS: tl.constexpr,
    SET_IDX: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    t = pid % K_LEN
    g_offs = tl.arange(0, G)[:, None]
    s_offs = tl.arange(0, GS)[None, :]
    c_offs = g_offs * GS + s_offs

    x0 = tl.load(x_ptr + pid * H + c_offs).to(tl.float32)
    b0 = tl.load(base_ptr + (SET_IDX * 2 + 0) * H + c_offs).to(tl.float32)
    d0 = tl.load(dyn_ptr + ((pid * 2 + SET_IDX) * 2 + 0) * G + g_offs).to(tl.float32)
    acc = (b0 + d0) * x0

    if t > 0:
        x1 = tl.load(x_ptr + (pid - 1) * H + c_offs).to(tl.float32)
        b1 = tl.load(base_ptr + (SET_IDX * 2 + 1) * H + c_offs).to(tl.float32)
        d1 = tl.load(dyn_ptr + ((pid * 2 + SET_IDX) * 2 + 1) * G + g_offs).to(
            tl.float32
        )
        acc += (b1 + d1) * x1

    tl.store(y_ptr + pid * H + c_offs, acc.to(x_ptr.dtype.element_ty))


@triton.jit
def _trilinear_select_greedy_kernel(
    top_vals_ptr,
    top_ids_ptr,
    proj_ptr,
    bonus_ptr,
    pcb_ptr,
    scb_ptr,
    out_ptr,
    rec_k_out_ptr,
    conf_out_ptr,
    FIXED_COST: tl.constexpr,
    MIN_K: tl.constexpr,
    PROB_SQ: tl.constexpr,
    CONF_SCALE: tl.constexpr,
    K_BLK: tl.constexpr,
    C: tl.constexpr,
    R: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    pred = tl.load(bonus_ptr + b).to(tl.int64)
    tl.arange(0, C)[:, None]
    r_offs = tl.arange(0, R)[None, :]
    c_1d = tl.arange(0, C)
    survival = 1.0
    expected = 1.0
    best_rate = -1.0
    prefix = 1

    for s in tl.static_range(K_BLK):
        row = b * K_BLK + s
        cand_ids = tl.load(top_ids_ptr + row * C + c_1d).to(tl.int64)
        unary = tl.load(top_vals_ptr + row * C + c_1d).to(tl.float32)
        pj = tl.load(proj_ptr + row * R + r_offs).to(tl.float32)
        pc = tl.load(pcb_ptr + pred * R + r_offs).to(tl.float32)
        sc = tl.load(scb_ptr + cand_ids[:, None] * R + r_offs).to(tl.float32)
        scores = unary + tl.sum((pc * pj) * sc, axis=1)
        pick = tl.argmax(scores, axis=0)
        pred = tl.sum(tl.where(c_1d == pick, cand_ids, 0), axis=0)
        tl.store(out_ptr + row, pred)
        if rec_k_out_ptr is not None or conf_out_ptr is not None:
            # C equals the exact shortlist length, so no lanes are padded.
            shifted = scores - tl.max(scores, axis=0)
            if conf_out_ptr is not None:
                tl.store(conf_out_ptr + row, 1.0 / tl.sum(tl.exp(shifted), axis=0))
            if rec_k_out_ptr is not None:
                prob = 1.0 / tl.sum(tl.exp(shifted * CONF_SCALE), axis=0)
                survival *= prob * prob if PROB_SQ else prob
                expected += survival
                rate = expected / (FIXED_COST + s + 1)
                prefix = tl.where(rate > best_rate, s + 1, prefix)
                best_rate = tl.maximum(best_rate, rate)
    if rec_k_out_ptr is not None:
        tl.store(rec_k_out_ptr + b, tl.maximum(prefix, MIN_K))


@triton.jit
def _indexed_gdn_readout_kernel(
    q_ptr,
    ssm_pool_ptr,
    slot_ids_ptr,
    y_ptr,
    ssm_stride_slot,
    ssm_stride_hv,
    ssm_stride_dv,
    num_slots,
    SCALE: tl.constexpr,
    K_LEN: tl.constexpr,
    HK: tl.constexpr,
    HV: tl.constexpr,
    DV: tl.constexpr,
    DK: tl.constexpr,
    BLOCK_V: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    hv = tl.program_id(1).to(tl.int64)
    v_blk = tl.program_id(2).to(tl.int64)
    v_offs = v_blk * BLOCK_V + tl.arange(0, BLOCK_V)
    v_mask = v_offs < DV

    slot_id = tl.load(slot_ids_ptr + b).to(tl.int64)
    valid = (slot_id > 0) & (slot_id < num_slots)
    if not valid:
        z = tl.zeros([BLOCK_V], dtype=tl.bfloat16)
        for k_i in tl.static_range(K_LEN):
            y_off = ((b * K_LEN + k_i) * HV + hv) * DV + v_offs
            tl.store(y_ptr + y_off, z, mask=v_mask)
        return

    kh = hv // (HV // HK)
    dk_offs = tl.arange(0, DK)
    s_ptrs = (
        ssm_pool_ptr
        + slot_id * ssm_stride_slot
        + hv * ssm_stride_hv
        + v_offs[:, None].to(tl.int64) * ssm_stride_dv
        + dk_offs[None, :].to(tl.int64)
    )
    s_tile = tl.load(s_ptrs, mask=v_mask[:, None], other=0.0).to(tl.float32)

    for k_i in tl.static_range(K_LEN):
        q_off = ((b * K_LEN + k_i) * HK + kh) * DK + dk_offs
        qk = tl.load(q_ptr + q_off).to(tl.float32)
        q_scale = tl.rsqrt(tl.sum(qk * qk, axis=0) + 1e-6) * SCALE
        q_norm = qk * q_scale
        yk = tl.sum(s_tile * q_norm[None, :], axis=1)
        y_off = ((b * K_LEN + k_i) * HV + hv) * DV + v_offs
        tl.store(y_ptr + y_off, yk.to(tl.bfloat16), mask=v_mask)


@triton.jit
def _paged_kv_cross_attn_kernel(
    q_ptr,
    kvc_ptr,
    bt_ptr,
    anchor_pos_ptr,
    out_ptr,
    kv_stride_blk,
    kv_stride_h,
    kv_stride_tok,
    bt_stride_b,
    bt_cols,
    num_kv_blocks,
    k_scale,
    v_scale,
    QK_SCALE: tl.constexpr,
    HKV: tl.constexpr,
    M_Q: tl.constexpr,
    M_PAD: tl.constexpr,
    D_HALF: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    WIN: tl.constexpr,
    SINK: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    b = tl.program_id(0).to(tl.int64)
    kv_h = tl.program_id(1).to(tl.int64)

    m_offs = tl.arange(0, M_PAD)
    m_mask = m_offs < M_Q
    d_lo = tl.arange(0, D_HALF)
    d_hi = D_HALF + tl.arange(0, D_HALF)
    D_FULL: tl.constexpr = 2 * D_HALF

    q_base = q_ptr + (b * HKV + kv_h) * (M_Q * D_FULL)
    q_lo = tl.load(
        q_base + m_offs[:, None] * D_FULL + d_lo[None, :],
        mask=m_mask[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    q_hi = tl.load(
        q_base + m_offs[:, None] * D_FULL + d_hi[None, :],
        mask=m_mask[:, None],
        other=0.0,
    ).to(tl.bfloat16)

    anchor = tl.maximum(tl.load(anchor_pos_ptr + b).to(tl.int64), 0)
    actual_len = tl.minimum(tl.cast(WIN, tl.int64), anchor + 1)

    m_i = tl.full([M_PAD], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([M_PAD], dtype=tl.float32)
    acc_lo = tl.zeros([M_PAD, D_HALF], dtype=tl.float32)
    acc_hi = tl.zeros([M_PAD, D_HALF], dtype=tl.float32)
    eff_qk_scale = QK_SCALE * k_scale

    for start_n in range(0, actual_len, BLOCK_N):
        offs_n = (start_n + tl.arange(0, BLOCK_N)).to(tl.int64)
        in_win = offs_n < actual_len
        if SINK > 0:
            seq_pos = tl.where(
                (anchor >= WIN) & (offs_n >= SINK),
                anchor - (WIN - 1) + offs_n,
                offs_n,
            )
        else:
            seq_pos = tl.where(
                anchor >= WIN,
                anchor - (WIN - 1) + offs_n,
                offs_n,
            )
        safe_pos = tl.maximum(seq_pos, 0)
        blk_num = tl.minimum(safe_pos // PAGE_SIZE, bt_cols - 1)
        blk_off = safe_pos % PAGE_SIZE

        phys_blk = tl.load(
            bt_ptr + b * bt_stride_b + blk_num,
            mask=in_win,
            other=0,
        ).to(tl.int64)
        load_kv = in_win & (phys_blk > 0) & (phys_blk < num_kv_blocks)
        valid_kv = load_kv | (offs_n == 0)
        phys_safe = tl.where(load_kv, phys_blk, 0)

        row_ptrs = (
            kvc_ptr
            + phys_safe[:, None] * kv_stride_blk
            + kv_h * kv_stride_h
            + blk_off[:, None] * kv_stride_tok
        )
        k_lo = tl.load(row_ptrs + d_lo[None, :], mask=load_kv[:, None], other=0.0).to(
            tl.bfloat16
        )
        k_hi = tl.load(row_ptrs + d_hi[None, :], mask=load_kv[:, None], other=0.0).to(
            tl.bfloat16
        )

        qk = (
            tl.dot(q_lo, tl.trans(k_lo)) + tl.dot(q_hi, tl.trans(k_hi))
        ) * eff_qk_scale
        qk = tl.where(valid_kv[None, :], qk, float("-inf"))

        m_ij = tl.max(qk, axis=1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(qk - m_new[:, None])
        p = tl.where(valid_kv[None, :], p, 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)

        v_lo = tl.load(
            row_ptrs + (D_FULL + d_lo)[None, :], mask=load_kv[:, None], other=0.0
        ).to(tl.bfloat16)
        v_hi = tl.load(
            row_ptrs + (D_FULL + d_hi)[None, :], mask=load_kv[:, None], other=0.0
        ).to(tl.bfloat16)
        p_bf16 = p.to(tl.bfloat16)
        acc_lo = acc_lo * alpha[:, None] + tl.dot(p_bf16, v_lo)
        acc_hi = acc_hi * alpha[:, None] + tl.dot(p_bf16, v_hi)
        m_i = m_new

    inv_l = (1.0 / tl.maximum(l_i, 1e-12)) * v_scale
    out_lo = (acc_lo * inv_l[:, None]).to(tl.bfloat16)
    out_hi = (acc_hi * inv_l[:, None]).to(tl.bfloat16)

    out_base = out_ptr + (b * HKV + kv_h) * (M_Q * D_FULL)
    tl.store(
        out_base + m_offs[:, None] * D_FULL + d_lo[None, :],
        out_lo,
        mask=m_mask[:, None],
    )
    tl.store(
        out_base + m_offs[:, None] * D_FULL + d_hi[None, :],
        out_hi,
        mask=m_mask[:, None],
    )


@dataclasses.dataclass(frozen=True)
class Qwen4TetherConfig:
    """Geometry of the Qwen4-35B-A3B Tether v4 checkpoint."""

    model_type: str = "qwen4_tether"
    tether_version: int = 4
    target_model_type: str = "qwen4_moe"
    hidden_size: int = 2048
    hc_count: int = 4
    use_anchor_residual: bool = False
    d_draft: int = 2048
    intermediate_size: int = 4096
    num_draft_layers: int = 5
    max_block_size: int = 8
    default_block_size: int = 8
    target_kv_layer_ids: tuple[int, ...] = (11, 19, 27, 35, 39)
    target_num_kv_heads: int = 2
    target_head_dim: int = 256
    cross_num_q_heads: int = 8
    self_num_heads: int = 16
    self_head_dim: int = 128
    rotary_dim: int = 64
    rope_theta: float = 10000000.0
    kv_window_size: int = 1024
    rms_norm_eps: float = 1e-06
    vocab_size: int = 248320
    shortlist_k: int = 16
    feedback_from_slot0: bool = True
    use_gdn_state_readout: bool = True
    target_gdn_layer_ids: tuple[int, ...] = (10, 18, 26, 34, 38)
    target_gdn_num_k_heads: int = 16
    target_gdn_num_v_heads: int = 32
    target_gdn_head_k_dim: int = 128
    target_gdn_head_v_dim: int = 128
    use_dynamic_conv: bool = True
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    use_trilinear_selector: bool = True
    selector_rank: int = 256
    selector_top_k: int = 16
    kv_sink_tokens: int = 16
    use_ple_ngram: bool = True
    ple_in_feedback: bool = False
    ple_embed_dim: int = 2048
    eos_token_id: int = 248044
    split_swiglu_proj: bool = True

    @classmethod
    def from_pretrained(cls, load_dir: str | Path) -> Qwen4TetherConfig:
        path = Path(load_dir)
        data = json.loads((path / "config.json").read_text(encoding="utf-8"))
        if not (path / "model.safetensors").is_file():
            raise ValueError("Tether requires model.safetensors")
        expected = cls()
        for field in dataclasses.fields(cls):
            value = getattr(expected, field.name)
            if isinstance(value, tuple):
                value = list(value)
            if data.get(field.name) != value:
                raise ValueError(
                    f"Unsupported Tether v4 {field.name}, expected {value}"
                )
        return expected


class Qwen4ZeroCenteredRMSNorm(nn.Module):
    """RMS normalization with a learned offset from unit scale."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and not torch.is_grad_enabled() and not x.requires_grad:
            d = x.shape[-1]
            if d <= 4096:
                x_c = x.contiguous()
                y = torch.empty_like(x_c)
                n_rows = x_c.numel() // d
                if n_rows > 0:
                    _zc_rmsnorm_kernel[(n_rows,)](
                        x_c,
                        self.weight,
                        y,
                        self.eps,
                        D=d,
                        BLOCK_D=triton.next_power_of_2(d),
                    )
                return y
        xf = x.float()
        normed = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (normed * (1.0 + self.weight.float())).to(x.dtype)


class PerStreamZeroCenteredRMSNorm(nn.Module):
    """Normalize each hyperconnection stream independently."""

    def __init__(self, hc_count: int, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.hc_count = hc_count
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(hc_count, hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and not torch.is_grad_enabled() and not x.requires_grad:
            d = self.hidden_size
            if d <= 4096:
                x_c = x.contiguous()
                y = torch.empty_like(x_c)
                n_rows = x_c.numel() // d
                if n_rows > 0:
                    _per_stream_zc_rmsnorm_kernel[(n_rows,)](
                        x_c,
                        self.weight,
                        y,
                        self.eps,
                        HC=self.hc_count,
                        D=d,
                        BLOCK_D=triton.next_power_of_2(d),
                    )
                return y
        orig_shape = x.shape
        x4 = x.view(*orig_shape[:-1], self.hc_count, self.hidden_size).float()
        normed = x4 * torch.rsqrt(x4.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        scaled = (normed * (1.0 + self.weight.float())).to(x.dtype)
        return scaled.reshape(orig_shape)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_partial_neox_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    rot_dim = cos.shape[-1]
    x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
    rotated = (x_rot * cos) + (rotate_half(x_rot) * sin)
    return torch.cat((rotated, x_pass), dim=-1)


def compute_qwen4_ple_ngram_ids(
    prev2_ids: torch.Tensor,
    prev1_ids: torch.Tensor,
    curr_ids: torch.Tensor,
    layer_multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    head_offsets: torch.Tensor,
    *,
    eos_token_id: int = 248044,
    heads_per_ngram: int = 8,
) -> torch.Tensor:
    """Hash the pending token with its two predecessors, resetting at EOS."""
    p2 = prev2_ids.long()
    p1 = prev1_ids.long()
    c0 = curr_ids.long()
    eff_p1 = p1
    eff_p2 = torch.where(p1 == eos_token_id, torch.full_like(p2, eos_token_id), p2)

    m0 = layer_multipliers[0].long()
    m1 = layer_multipliers[1].long()
    m2 = layer_multipliers[2].long()
    mix2 = torch.bitwise_xor(c0 * m0, eff_p1 * m1).unsqueeze(-1)
    mix3 = torch.bitwise_xor(mix2, (eff_p2 * m2).unsqueeze(-1))

    s2 = vocab_sizes[:heads_per_ngram].long()
    o2 = head_offsets[:heads_per_ngram].long()
    s3 = vocab_sizes[heads_per_ngram : 2 * heads_per_ngram].long()
    o3 = head_offsets[heads_per_ngram : 2 * heads_per_ngram].long()

    ids2 = torch.remainder(mix2, s2) + o2
    ids3 = torch.remainder(mix3, s3) + o3
    return torch.cat((ids2, ids3), dim=-1)


class Qwen4PartialRotaryEmbedding(nn.Module):
    def __init__(self, rotary_dim: int = 64, rope_theta: float = 10_000_000.0):
        super().__init__()
        self.rotary_dim = rotary_dim
        self.rope_theta = rope_theta
        inv_freq = 1.0 / (
            rope_theta
            ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(
        self, position_ids: torch.Tensor, dtype: torch.dtype
    ) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = position_ids.float().unsqueeze(-1) * self.inv_freq
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(dtype).unsqueeze(1)
        sin = emb.sin().to(dtype).unsqueeze(1)
        return cos, sin


class GroupedDynamicCausalConv(nn.Module):
    """Apply two causal convolutions with input-dependent channel groups."""

    def __init__(self, hidden_size: int, kernel_size: int = 2, group_size: int = 16):
        super().__init__()
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.group_size = group_size
        self.groups = hidden_size // group_size
        self.base_kernel = nn.Parameter(torch.zeros(2, kernel_size, hidden_size))
        self.kernel_projection = nn.Linear(
            hidden_size, 2 * kernel_size * self.groups, bias=False
        )

    def _convolve(
        self, hidden: torch.Tensor, dyn_set: torch.Tensor, base_set: torch.Tensor
    ) -> torch.Tensor:
        n_rows, k_len, _ = hidden.shape
        blocks = hidden.view(n_rows, k_len, self.groups, self.group_size).float()
        dyn_f = dyn_set.float().unsqueeze(-1)  # [N, K, KS, G, 1]
        base_f = base_set.float().view(self.kernel_size, self.groups, self.group_size)
        acc = torch.zeros_like(blocks)
        for offset in range(self.kernel_size):
            if offset == 0:
                vals = blocks
            elif offset < k_len:
                vals = F.pad(blocks[:, :-offset], (0, 0, 0, 0, offset, 0))
            else:
                continue
            k_eff = (
                base_f[offset].view(1, 1, self.groups, self.group_size)
                + dyn_f[:, :, offset]
            )
            acc = acc + k_eff * vals
        return acc.to(hidden.dtype).reshape(hidden.shape)

    def prepare(self, hidden: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        orig_shape = hidden.shape  # [B, M, K, H]
        flat = hidden.reshape(-1, orig_shape[-2], orig_shape[-1])
        dyn = self.kernel_projection(flat).view(
            flat.shape[0], flat.shape[1], 2, self.kernel_size, self.groups
        )
        if (
            flat.is_cuda
            and not torch.is_grad_enabled()
            and not flat.requires_grad
            and self.kernel_size == 2
        ):
            flat_c = flat.contiguous()
            dyn_c = dyn.contiguous()
            out = torch.empty_like(flat_c)
            n_tot = flat_c.shape[0] * flat_c.shape[1]
            if n_tot > 0:
                _dyn_conv_k2_kernel[(n_tot,)](
                    flat_c,
                    dyn_c,
                    self.base_kernel,
                    out,
                    flat_c.shape[1],
                    H=self.hidden_size,
                    G=self.groups,
                    GS=self.group_size,
                    SET_IDX=0,
                )
            return out.view(orig_shape), dyn_c
        prepared = self._convolve(flat, dyn[:, :, 0], self.base_kernel[0]).view(
            orig_shape
        )
        return prepared, dyn[:, :, 1]

    def finish(self, hidden: torch.Tensor, dyn_second: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden.shape
        flat = hidden.reshape(-1, orig_shape[-2], orig_shape[-1])
        if (
            flat.is_cuda
            and not torch.is_grad_enabled()
            and not flat.requires_grad
            and self.kernel_size == 2
            and dyn_second.ndim == 5
        ):
            flat_c = flat.contiguous()
            out = torch.empty_like(flat_c)
            n_tot = flat_c.shape[0] * flat_c.shape[1]
            if n_tot > 0:
                _dyn_conv_k2_kernel[(n_tot,)](
                    flat_c,
                    dyn_second,
                    self.base_kernel,
                    out,
                    flat_c.shape[1],
                    H=self.hidden_size,
                    G=self.groups,
                    GS=self.group_size,
                    SET_IDX=1,
                )
            return out.view(orig_shape)
        return self._convolve(flat, dyn_second, self.base_kernel[1]).view(orig_shape)


class TargetKvCrossAttention(nn.Module):
    """Attend to the initial tokens and a trailing window of target positions."""

    def __init__(self, cfg: Qwen4TetherConfig):
        super().__init__()
        self.num_kv_heads = cfg.target_num_kv_heads
        self.num_q_heads = cfg.cross_num_q_heads
        self.head_dim = cfg.target_head_dim
        self.pre_norm = Qwen4ZeroCenteredRMSNorm(cfg.d_draft, eps=cfg.rms_norm_eps)
        self.q_proj = nn.Linear(
            cfg.d_draft, self.num_q_heads * self.head_dim, bias=False
        )
        self.q_norm = Qwen4ZeroCenteredRMSNorm(self.head_dim, eps=cfg.rms_norm_eps)
        self.o_proj = nn.Linear(
            self.num_q_heads * self.head_dim, cfg.d_draft, bias=False
        )
        self.gate = nn.Parameter(torch.ones(cfg.d_draft))

    def forward_paged_triton(
        self,
        h: torch.Tensor,
        kv_cache: torch.Tensor,
        block_table: torch.Tensor,
        anchor_pos: torch.Tensor,
        q_cos_sin: tuple[torch.Tensor, torch.Tensor],
        *,
        k_scale: float = 1.0,
        v_scale: float = 1.0,
        kv_window_size: int = 512,
        kv_sink_tokens: int = 4,
    ) -> torch.Tensor:
        batch, num_anchors, block_size, _ = h.shape
        q_len = num_anchors * block_size
        q = self.q_proj(self.pre_norm(h)).view(
            batch, q_len, self.num_q_heads, self.head_dim
        )
        q = self.q_norm(q).transpose(1, 2)
        cos, sin = q_cos_sin
        q = apply_partial_neox_rope(q, cos, sin)

        group_size = self.num_q_heads // self.num_kv_heads
        m_q = group_size * q_len
        m_pad = max(16, triton.next_power_of_2(m_q))
        q_g = q.reshape(batch, self.num_kv_heads, m_q, self.head_dim).contiguous()
        out_g = torch.empty_like(q_g)

        kvc_view = (
            kv_cache.view(torch.float8_e4m3fn)
            if kv_cache.dtype == torch.uint8
            else kv_cache
        )
        page_size = int(kvc_view.shape[2])
        _paged_kv_cross_attn_kernel[(batch, self.num_kv_heads)](
            q_g,
            kvc_view,
            block_table,
            anchor_pos,
            out_g,
            int(kvc_view.stride(0)),
            int(kvc_view.stride(1)),
            int(kvc_view.stride(2)),
            int(block_table.stride(0)),
            int(block_table.shape[1]),
            int(kvc_view.shape[0]),
            float(k_scale),
            float(v_scale),
            QK_SCALE=float(self.head_dim**-0.5),
            HKV=self.num_kv_heads,
            M_Q=m_q,
            M_PAD=m_pad,
            D_HALF=self.head_dim // 2,
            PAGE_SIZE=page_size,
            WIN=int(kv_window_size),
            SINK=int(kv_sink_tokens),
            BLOCK_N=32,
            num_warps=4,
            num_stages=2,
        )
        attended = out_g.view(batch, self.num_q_heads, q_len, self.head_dim)
        merged = attended.transpose(1, 2).reshape(
            batch, num_anchors, block_size, self.num_q_heads * self.head_dim
        )
        return self.o_proj(merged) * torch.tanh(self.gate).to(h.dtype)

    def forward(
        self,
        h: torch.Tensor,
        k_ctx: torch.Tensor,
        v_ctx: torch.Tensor,
        q_cos_sin: tuple[torch.Tensor, torch.Tensor],
        *,
        bool_attn_mask: torch.Tensor | None = None,
        flex_block_mask: Any | None = None,
        flex_fn: Callable[..., torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """`h: [B, M, K, d_draft]`, `k_ctx/v_ctx: [B, H_kv=2, L_ctx, D_h=256]`."""
        batch, num_anchors, block_size, _ = h.shape
        q_len = num_anchors * block_size
        q = self.q_proj(self.pre_norm(h)).view(
            batch, q_len, self.num_q_heads, self.head_dim
        )
        q = self.q_norm(q).transpose(1, 2)
        cos, sin = q_cos_sin
        q = apply_partial_neox_rope(q, cos, sin)

        k_in = k_ctx.to(q.dtype)
        v_in = v_ctx.to(q.dtype)
        if flex_block_mask is not None and flex_fn is not None:
            attended = flex_fn(
                q,
                k_in,
                v_in,
                block_mask=flex_block_mask,
                enable_gqa=self.num_q_heads != self.num_kv_heads,
            )
        elif (
            not self.training
            and q_len <= 16
            and self.num_q_heads % self.num_kv_heads == 0
        ):
            group_size = self.num_q_heads // self.num_kv_heads
            q_g = q.reshape(batch, self.num_kv_heads, group_size * q_len, self.head_dim)
            scores = torch.matmul(q_g, k_in.transpose(-1, -2)) * (self.head_dim**-0.5)
            scores_5d = scores.view(batch, self.num_kv_heads, group_size, q_len, -1)
            if bool_attn_mask is not None:
                if bool_attn_mask.shape[1] == 1:
                    mask_5d = bool_attn_mask.unsqueeze(2)
                else:
                    mask_5d = bool_attn_mask.view(
                        batch,
                        self.num_kv_heads,
                        group_size,
                        bool_attn_mask.shape[2],
                        -1,
                    )
                scores_5d = scores_5d.masked_fill(~mask_5d, float("-inf"))
            probs = (
                torch.softmax(scores_5d.float(), dim=-1)
                .to(q.dtype)
                .view(batch, self.num_kv_heads, group_size * q_len, -1)
            )
            attended = torch.matmul(probs, v_in).view(
                batch, self.num_q_heads, q_len, self.head_dim
            )
        else:
            attended = F.scaled_dot_product_attention(
                q,
                k_in,
                v_in,
                attn_mask=bool_attn_mask,
                is_causal=False,
                enable_gqa=self.num_q_heads != self.num_kv_heads,
            )
        merged = attended.transpose(1, 2).reshape(
            batch, num_anchors, block_size, self.num_q_heads * self.head_dim
        )
        return self.o_proj(merged) * torch.tanh(self.gate).to(h.dtype)


class TargetGdnStateReadout(nn.Module):
    """Read the recurrent state of the accepted prefix."""

    def __init__(self, cfg: Qwen4TetherConfig):
        super().__init__()
        self.num_k_heads = cfg.target_gdn_num_k_heads
        self.num_v_heads = cfg.target_gdn_num_v_heads
        self.head_k_dim = cfg.target_gdn_head_k_dim
        self.head_v_dim = cfg.target_gdn_head_v_dim
        self.repeat_factor = self.num_v_heads // self.num_k_heads
        self.scale = self.head_k_dim**-0.5

        self.pre_norm = Qwen4ZeroCenteredRMSNorm(cfg.d_draft, eps=cfg.rms_norm_eps)
        self.q_proj = nn.Linear(
            cfg.d_draft, self.num_k_heads * self.head_k_dim, bias=False
        )
        self.z_proj = nn.Linear(cfg.d_draft, self.num_v_heads, bias=False)
        self.z_bias = nn.Parameter(torch.ones(self.num_v_heads))
        self.head_norm = Qwen4ZeroCenteredRMSNorm(self.head_v_dim, eps=cfg.rms_norm_eps)
        self.o_proj = nn.Linear(
            self.num_v_heads * self.head_v_dim, cfg.d_draft, bias=False
        )
        self.gate = nn.Parameter(torch.ones(cfg.d_draft))

    def forward_indexed_triton(
        self,
        h: torch.Tensor,
        ssm_pool: torch.Tensor,
        slot_ids: torch.Tensor,
    ) -> torch.Tensor:
        batch, num_anchors, block_size, _ = h.shape
        k_len = num_anchors * block_size
        x = self.pre_norm(h)
        q = (
            self.q_proj(x)
            .view(batch, k_len, self.num_k_heads, self.head_k_dim)
            .contiguous()
        )
        y = torch.empty(
            (batch, k_len, self.num_v_heads, self.head_v_dim),
            dtype=torch.bfloat16,
            device=h.device,
        )
        block_v = 32
        _indexed_gdn_readout_kernel[
            (batch, self.num_v_heads, self.head_v_dim // block_v)
        ](
            q,
            ssm_pool,
            slot_ids,
            y,
            int(ssm_pool.stride(0)),
            int(ssm_pool.stride(1)),
            int(ssm_pool.stride(2)),
            int(ssm_pool.shape[0]),
            SCALE=float(self.scale),
            K_LEN=k_len,
            HK=self.num_k_heads,
            HV=self.num_v_heads,
            DV=self.head_v_dim,
            DK=self.head_k_dim,
            BLOCK_V=block_v,
            num_warps=4,
        )
        y = y.view(batch, num_anchors, block_size, self.num_v_heads, self.head_v_dim)
        y_normed = self.head_norm(y)
        z_gate = (
            F.silu(self.z_proj(x).float() + self.z_bias.float())
            .to(h.dtype)
            .unsqueeze(-1)
        )
        merged = (y_normed * z_gate).reshape(
            batch, num_anchors, block_size, self.num_v_heads * self.head_v_dim
        )
        return self.o_proj(merged) * torch.tanh(self.gate).to(h.dtype)

    def forward(self, h: torch.Tensor, s_anchor: torch.Tensor) -> torch.Tensor:
        batch, num_anchors, block_size, _ = h.shape
        if s_anchor.ndim == 4:
            s_anchor = s_anchor.unsqueeze(1)
            if num_anchors > 1:
                s_anchor = s_anchor.expand(batch, num_anchors, -1, -1, -1)

        x = self.pre_norm(h)
        q = self.q_proj(x).view(
            batch, num_anchors, block_size, self.num_k_heads, self.head_k_dim
        )
        qf = q.float()
        qf = (qf * torch.rsqrt(qf.pow(2).sum(dim=-1, keepdim=True) + 1e-6)) * self.scale
        if self.repeat_factor > 1:
            qf = qf.repeat_interleave(self.repeat_factor, dim=-2)  # [B, M, K, Hv, Dk]

        n_bm = batch * num_anchors
        q_bhd = (
            qf.to(h.dtype)
            .permute(0, 1, 3, 4, 2)
            .reshape(n_bm, self.num_v_heads, self.head_k_dim, block_size)
        )
        s_c = s_anchor.to(h.dtype).reshape(
            n_bm, self.num_v_heads, self.head_v_dim, self.head_k_dim
        )
        y = (
            torch.matmul(s_c, q_bhd)
            .permute(0, 3, 1, 2)
            .reshape(batch, num_anchors, block_size, self.num_v_heads, self.head_v_dim)
        )
        y_normed = self.head_norm(y)
        z_gate = (
            F.silu(self.z_proj(x).float() + self.z_bias.float())
            .to(h.dtype)
            .unsqueeze(-1)
        )
        merged = (y_normed * z_gate).reshape(
            batch, num_anchors, block_size, self.num_v_heads * self.head_v_dim
        )
        return self.o_proj(merged) * torch.tanh(self.gate).to(h.dtype)


class BlockSelfAttention(nn.Module):
    """Causal attention between positions of one draft block."""

    def __init__(self, cfg: Qwen4TetherConfig):
        super().__init__()
        self.num_heads = cfg.self_num_heads
        self.head_dim = cfg.self_head_dim
        self.d_draft = cfg.d_draft
        self.pre_norm = Qwen4ZeroCenteredRMSNorm(cfg.d_draft, eps=cfg.rms_norm_eps)
        self.qkv_proj = nn.Linear(cfg.d_draft, 3 * cfg.d_draft, bias=False)
        self.o_proj = nn.Linear(cfg.d_draft, cfg.d_draft, bias=False)
        self.adj_proj = nn.Linear(cfg.d_draft, cfg.d_draft, bias=False)
        self.adj_gate = nn.Parameter(torch.ones(cfg.d_draft))

    def forward_prenormed(self, normed: torch.Tensor) -> torch.Tensor:
        batch, num_anchors, block_size, d_draft = normed.shape
        flat = normed.reshape(batch * num_anchors, block_size, d_draft)
        q, k, v = self.qkv_proj(flat).chunk(3, dim=-1)
        q = q.view(
            batch * num_anchors, block_size, self.num_heads, self.head_dim
        ).transpose(1, 2)
        k = k.view(
            batch * num_anchors, block_size, self.num_heads, self.head_dim
        ).transpose(1, 2)
        v = v.view(
            batch * num_anchors, block_size, self.num_heads, self.head_dim
        ).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = self.o_proj(
            attn.transpose(1, 2).reshape(batch, num_anchors, block_size, d_draft)
        )
        if block_size > 1:
            prev_slot = F.pad(normed[:, :, :-1, :], (0, 0, 1, 0))
            out = out + self.adj_proj(prev_slot) * torch.tanh(self.adj_gate).to(
                normed.dtype
            )
        return out

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.forward_prenormed(self.pre_norm(h))


class SwiGluMlp(nn.Module):
    def __init__(self, cfg: Qwen4TetherConfig):
        super().__init__()
        self.split_proj = cfg.split_swiglu_proj
        self.pre_norm = Qwen4ZeroCenteredRMSNorm(cfg.d_draft, eps=cfg.rms_norm_eps)
        if self.split_proj:
            self.gate_proj = nn.Linear(cfg.d_draft, cfg.intermediate_size, bias=False)
            self.up_proj = nn.Linear(cfg.d_draft, cfg.intermediate_size, bias=False)
        else:
            self.gate_up_proj = nn.Linear(
                cfg.d_draft, 2 * cfg.intermediate_size, bias=False
            )
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.d_draft, bias=False)

    def forward_prenormed(self, normed: torch.Tensor) -> torch.Tensor:
        if self.split_proj:
            return self.down_proj(F.silu(self.gate_proj(normed)) * self.up_proj(normed))
        gate, up = self.gate_up_proj(normed).chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.forward_prenormed(self.pre_norm(h))


class TrilinearCandidateSelector(nn.Module):
    """Score candidate transitions from predecessor and successor embeddings."""

    def __init__(self, cfg: Qwen4TetherConfig):
        super().__init__()
        self.top_k = cfg.selector_top_k
        self.conf_fixed_cost = 4.5
        self.conf_min_k = 2
        self.conf_scale = 1.0
        self.conf_prob_sq = False
        self.rank = cfg.selector_rank
        self.hidden_size = cfg.hidden_size
        self.rms_norm_eps = cfg.rms_norm_eps
        self.predecessor_codebook = nn.Embedding(cfg.vocab_size, cfg.selector_rank)
        self.successor_codebook = nn.Embedding(cfg.vocab_size, cfg.selector_rank)
        self.hidden_projection = nn.Linear(cfg.d_draft, cfg.selector_rank, bias=False)

    def select_greedy(
        self,
        u_final: torch.Tensor,
        base_logits: torch.Tensor,
        bonus_token_ids: torch.Tensor,
        *,
        topk_fn: Callable[[torch.Tensor, int], tuple[torch.Tensor, torch.Tensor]]
        | None = None,
        need_confidences: bool = False,
        rec_k_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        _, k_blk, vocab = base_logits.shape
        k_cand = min(self.top_k, vocab)
        top_vals, top_ids = (topk_fn or torch.topk)(base_logits, k_cand)
        if rec_k_out is not None and (
            rec_k_out.shape != (base_logits.shape[0],)
            or rec_k_out.dtype != torch.int32
            or rec_k_out.device != base_logits.device
            or not rec_k_out.is_contiguous()
        ):
            raise ValueError(
                "rec_k_out must be a contiguous device int32 vector of length B"
            )
        if (
            u_final.is_cuda
            and not torch.is_grad_enabled()
            and triton.next_power_of_2(k_cand) == k_cand
            and triton.next_power_of_2(self.rank) == self.rank
        ):
            proj_c = self.hidden_projection(
                u_final.to(self.hidden_projection.weight.dtype)
            ).contiguous()
            bsz = base_logits.shape[0]
            out_ids = torch.empty(
                (bsz, k_blk), dtype=torch.int64, device=base_logits.device
            )
            conf = (
                torch.empty_like(out_ids, dtype=torch.float32)
                if need_confidences
                else None
            )
            if bsz > 0:
                _trilinear_select_greedy_kernel[(bsz,)](
                    top_vals.contiguous(),
                    top_ids.contiguous(),
                    proj_c,
                    bonus_token_ids.contiguous(),
                    self.predecessor_codebook.weight,
                    self.successor_codebook.weight,
                    out_ids,
                    rec_k_out,
                    conf,
                    FIXED_COST=self.conf_fixed_cost,
                    MIN_K=min(k_blk, self.conf_min_k),
                    PROB_SQ=self.conf_prob_sq,
                    CONF_SCALE=self.conf_scale,
                    K_BLK=k_blk,
                    C=k_cand,
                    R=self.rank,
                )
            return out_ids, conf
        # Reference path for CPU, target-basis training and unaligned shortlists.
        if rec_k_out is not None:
            survival = expected = 1.0
            rates = []
        unary = top_vals.float()
        proj = self.hidden_projection(
            u_final.to(self.hidden_projection.weight.dtype)
        ).float()  # [B, K, R]
        sc_all = self.successor_codebook(top_ids).float()  # [B, K, C, R]

        pred = bonus_token_ids.long()
        chosen: list[torch.Tensor] = []
        confs: list[torch.Tensor] = []
        for slot_idx in range(k_blk):
            pc = self.predecessor_codebook(pred).float()  # [B, R]
            edges = (
                (pc * proj[:, slot_idx, :]).unsqueeze(1) * sc_all[:, slot_idx, :, :]
            ).sum(dim=-1)
            scores = unary[:, slot_idx, :] + edges  # [B, C]
            if rec_k_out is not None:
                prob = (scores * self.conf_scale).softmax(-1).amax(-1)
                survival = survival * (prob.square() if self.conf_prob_sq else prob)
                expected = expected + survival
                rates.append(expected / (self.conf_fixed_cost + slot_idx + 1))
            if need_confidences:
                probs = torch.softmax(scores, dim=-1)
                best_conf, best_idx = probs.max(dim=-1, keepdim=True)
                confs.append(best_conf.squeeze(1))
            else:
                best_idx = scores.argmax(dim=-1, keepdim=True)
            pred = top_ids[:, slot_idx, :].gather(1, best_idx).squeeze(1)
            chosen.append(pred)
        if rec_k_out is not None:
            best = torch.stack(rates, -1).argmax(-1) + 1
            rec_k_out.copy_(best.clamp_min(min(k_blk, self.conf_min_k)))
        conf_out = torch.stack(confs, dim=1) if need_confidences else None
        return torch.stack(chosen, dim=1), conf_out


class Qwen4TetherLayer(nn.Module):
    def __init__(self, cfg: Qwen4TetherConfig):
        super().__init__()
        self.ctx_attn = TargetKvCrossAttention(cfg)
        self.gdn_attn = (
            TargetGdnStateReadout(cfg) if cfg.use_gdn_state_readout else None
        )
        self.attention_conv = (
            GroupedDynamicCausalConv(
                cfg.d_draft, cfg.conv_kernel_size, cfg.conv_group_size
            )
            if cfg.use_dynamic_conv
            else None
        )
        self.blk_attn = BlockSelfAttention(cfg)
        self.mlp_conv = (
            GroupedDynamicCausalConv(
                cfg.d_draft, cfg.conv_kernel_size, cfg.conv_group_size
            )
            if cfg.use_dynamic_conv
            else None
        )
        self.mlp = SwiGluMlp(cfg)

    def forward(
        self,
        h: torch.Tensor,
        kv_pair: tuple[torch.Tensor, torch.Tensor] | None,
        q_cos_sin: tuple[torch.Tensor, torch.Tensor],
        *,
        gdn_state: torch.Tensor | None = None,
        gdn_pool: torch.Tensor | None = None,
        gdn_slot_ids: torch.Tensor | None = None,
        paged_kv_cache: torch.Tensor | None = None,
        paged_block_table: torch.Tensor | None = None,
        paged_anchor_pos: torch.Tensor | None = None,
        paged_k_scale: float = 1.0,
        paged_v_scale: float = 1.0,
        kv_window_size: int = 512,
        kv_sink_tokens: int = 4,
        bool_attn_mask: torch.Tensor | None = None,
        flex_block_mask: Any | None = None,
        flex_fn: Callable[..., torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if (
            not self.training
            and paged_kv_cache is not None
            and paged_block_table is not None
            and paged_anchor_pos is not None
            and h.is_cuda
        ):
            h = h + self.ctx_attn.forward_paged_triton(
                h,
                paged_kv_cache,
                paged_block_table,
                paged_anchor_pos,
                q_cos_sin,
                k_scale=paged_k_scale,
                v_scale=paged_v_scale,
                kv_window_size=kv_window_size,
                kv_sink_tokens=kv_sink_tokens,
            )
        else:
            assert kv_pair is not None
            h = h + self.ctx_attn(
                h,
                kv_pair[0],
                kv_pair[1],
                q_cos_sin,
                bool_attn_mask=bool_attn_mask,
                flex_block_mask=flex_block_mask,
                flex_fn=flex_fn,
            )
        if self.gdn_attn is not None:
            if (
                not self.training
                and gdn_pool is not None
                and gdn_slot_ids is not None
                and h.is_cuda
            ):
                h = h + self.gdn_attn.forward_indexed_triton(h, gdn_pool, gdn_slot_ids)
            elif gdn_state is not None:
                h = h + self.gdn_attn(h, gdn_state)

        if self.attention_conv is not None:
            normed_a = self.blk_attn.pre_norm(h)
            x_a, dyn_a = self.attention_conv.prepare(normed_a)
            h = h + self.attention_conv.finish(
                self.blk_attn.forward_prenormed(x_a), dyn_a
            )
        else:
            h = h + self.blk_attn(h)

        if self.mlp_conv is not None:
            normed_m = self.mlp.pre_norm(h)
            x_m, dyn_m = self.mlp_conv.prepare(normed_m)
            h = h + self.mlp_conv.finish(self.mlp.forward_prenormed(x_m), dyn_m)
        else:
            h = h + self.mlp(h)
        return h


class Qwen4TetherModel(nn.Module):
    """Qwen4-35B-A3B Tether v4 draft head."""

    def __init__(self, config: Qwen4TetherConfig):
        super().__init__()
        self.config = config
        self.enorm = Qwen4ZeroCenteredRMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        hc_dim = config.hc_count * config.hidden_size
        self.hc_norm = PerStreamZeroCenteredRMSNorm(
            config.hc_count, config.hidden_size, eps=config.rms_norm_eps
        )
        self.hc_proj = nn.Linear(hc_dim, 2 * config.d_draft, bias=False)
        self.tok_in_proj = nn.Linear(config.hidden_size, config.d_draft, bias=False)
        self.slot_hc_gate = nn.Parameter(
            torch.ones(config.max_block_size, config.d_draft)
        )
        self.slot_ctx_bias = nn.Parameter(
            torch.zeros(config.max_block_size, config.d_draft)
        )
        self.slot_ctx_scale = nn.Parameter(
            torch.full((config.max_block_size, config.d_draft), 0.5)
        )
        self.slot_bonus_gate = nn.Parameter(
            torch.ones(config.max_block_size, config.d_draft)
        )
        if config.use_ple_ngram:
            self.ple_in_norm = Qwen4ZeroCenteredRMSNorm(
                config.ple_embed_dim, eps=config.rms_norm_eps
            )
            self.ple_in_proj = nn.Linear(
                config.ple_embed_dim, config.d_draft, bias=False
            )
            self.slot_ple_gate = nn.Parameter(
                torch.ones(config.max_block_size, config.d_draft)
            )
        self.slot_embeddings = nn.Parameter(
            torch.empty(config.max_block_size, config.d_draft)
        )
        self.rotary_emb = Qwen4PartialRotaryEmbedding(
            config.rotary_dim, config.rope_theta
        )
        self.layers = nn.ModuleList(
            [Qwen4TetherLayer(config) for _ in range(config.num_draft_layers)]
        )
        self.final_norm = Qwen4ZeroCenteredRMSNorm(
            config.d_draft, eps=config.rms_norm_eps
        )
        self.out_proj = nn.Linear(config.d_draft, config.hidden_size, bias=False)
        if not config.use_anchor_residual:
            self.pre_head_norm = Qwen4ZeroCenteredRMSNorm(
                config.hidden_size, eps=config.rms_norm_eps
            )

        self.candidate_selector = TrilinearCandidateSelector(config)

    def slot_query_positions(
        self, anchor_positions: torch.Tensor, block_size: int
    ) -> torch.Tensor:
        offsets = torch.arange(
            block_size, device=anchor_positions.device, dtype=anchor_positions.dtype
        )
        pos = anchor_positions.unsqueeze(-1) + offsets.view(1, 1, block_size)
        return pos.reshape(anchor_positions.shape[0], -1)

    def _encode_inputs(
        self,
        bonus_embedding: torch.Tensor,
        anchor_hidden: torch.Tensor,
        k_blk: int,
        *,
        bonus_ple_emb: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch, num_anchors, _ = bonus_embedding.shape
        hc_normed = self.hc_norm(anchor_hidden)
        hc_val, hc_ctx = self.hc_proj(hc_normed).chunk(2, dim=-1)
        b_feat = self.tok_in_proj(self.enorm(bonus_embedding))

        dt = hc_val.dtype
        d_d = self.config.d_draft
        g_hc = self.slot_hc_gate[:k_blk].to(dt).view(1, 1, k_blk, d_d)
        b_ctx = self.slot_ctx_bias[:k_blk].to(dt).view(1, 1, k_blk, d_d)
        s_ctx = self.slot_ctx_scale[:k_blk].to(dt).view(1, 1, k_blk, d_d)
        g_bon = self.slot_bonus_gate[:k_blk].to(dt).view(1, 1, k_blk, d_d)
        s_emb = self.slot_embeddings[:k_blk].to(dt).view(1, 1, k_blk, d_d)

        h = (
            hc_val.unsqueeze(2) * g_hc
            + F.silu(hc_ctx.unsqueeze(2) + b_ctx) * s_ctx
            + b_feat.unsqueeze(2) * g_bon
            + s_emb
        )
        if self.config.use_ple_ngram and bonus_ple_emb is not None:
            p_feat = self.ple_in_proj(self.ple_in_norm(bonus_ple_emb.to(dt)))
            g_ple = self.slot_ple_gate[:k_blk].to(dt).view(1, 1, k_blk, d_d)
            h = h + p_feat.unsqueeze(2) * g_ple
        return h, None

    def forward_features(
        self,
        bonus_embedding: torch.Tensor,
        anchor_hidden: torch.Tensor,
        kv_pairs: list[tuple[torch.Tensor, torch.Tensor]] | None,
        anchor_positions: torch.Tensor,
        *,
        bonus_ple_emb: torch.Tensor | None = None,
        gdn_states: list[torch.Tensor] | None = None,
        gdn_pools: list[torch.Tensor] | None = None,
        gdn_slot_ids: torch.Tensor | None = None,
        paged_kv_caches: list[torch.Tensor] | None = None,
        paged_block_table: torch.Tensor | None = None,
        paged_k_scales: list[float] | None = None,
        paged_v_scales: list[float] | None = None,
        block_size: int | None = None,
        bool_attn_mask: torch.Tensor | None = None,
        flex_block_mask: Any | None = None,
        flex_fn: Callable[..., torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return normalized draft features and inputs to the target vocabulary head."""
        k_blk = self.config.default_block_size if block_size is None else block_size
        h, _ = self._encode_inputs(
            bonus_embedding, anchor_hidden, k_blk, bonus_ple_emb=bonus_ple_emb
        )

        q_pos = self.slot_query_positions(anchor_positions, k_blk)
        q_cos_sin = self.rotary_emb(q_pos, h.dtype)
        paged_anchor = (
            anchor_positions.reshape(-1) if paged_kv_caches is not None else None
        )
        win_sz = int(self.config.kv_window_size)
        sink_sz = min(int(self.config.kv_sink_tokens), max(0, win_sz - 1))

        for idx, layer in enumerate(self.layers):
            kv_p = (
                kv_pairs[idx]
                if (kv_pairs is not None and idx < len(kv_pairs))
                else None
            )
            g_st = (
                gdn_states[idx]
                if (gdn_states is not None and idx < len(gdn_states))
                else None
            )
            g_pool = (
                gdn_pools[idx]
                if (gdn_pools is not None and idx < len(gdn_pools))
                else None
            )
            p_kvc = (
                paged_kv_caches[idx]
                if (paged_kv_caches is not None and idx < len(paged_kv_caches))
                else None
            )
            p_ks = (
                paged_k_scales[idx]
                if (paged_k_scales is not None and idx < len(paged_k_scales))
                else 1.0
            )
            p_vs = (
                paged_v_scales[idx]
                if (paged_v_scales is not None and idx < len(paged_v_scales))
                else 1.0
            )
            h = layer(
                h,
                kv_p,
                q_cos_sin,
                gdn_state=g_st,
                gdn_pool=g_pool,
                gdn_slot_ids=gdn_slot_ids,
                paged_kv_cache=p_kvc,
                paged_block_table=paged_block_table,
                paged_anchor_pos=paged_anchor,
                paged_k_scale=p_ks,
                paged_v_scale=p_vs,
                kv_window_size=win_sz,
                kv_sink_tokens=sink_sz,
                bool_attn_mask=bool_attn_mask,
                flex_block_mask=flex_block_mask,
                flex_fn=flex_fn,
            )
        u_normed = self.final_norm(h)
        projected = self.out_proj(u_normed)
        return u_normed, self.pre_head_norm(projected)

    @torch.no_grad()
    def draft_greedy(
        self,
        bonus_token_ids: torch.Tensor,
        anchor_hidden: torch.Tensor,
        kv_pairs: list[tuple[torch.Tensor, torch.Tensor]] | None,
        anchor_positions: torch.Tensor,
        *,
        embed_fn: Callable[[torch.Tensor], torch.Tensor],
        lm_head_fn: Callable[[torch.Tensor], torch.Tensor],
        topk_fn: Callable[[torch.Tensor, int], tuple[torch.Tensor, torch.Tensor]]
        | None = None,
        prev2_token_ids: torch.Tensor | None = None,
        prev1_token_ids: torch.Tensor | None = None,
        ple_lookup_fn: Callable[
            [torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor | None
        ]
        | None = None,
        gdn_states: list[torch.Tensor] | None = None,
        gdn_pools: list[torch.Tensor] | None = None,
        gdn_slot_ids: torch.Tensor | None = None,
        paged_kv_caches: list[torch.Tensor] | None = None,
        paged_block_table: torch.Tensor | None = None,
        paged_k_scales: list[float] | None = None,
        paged_v_scales: list[float] | None = None,
        block_size: int | None = None,
        bool_attn_mask: torch.Tensor | None = None,
        need_confidences: bool = False,
        rec_k_out: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Project the draft block once and select a chain from the shortlists."""
        k_blk = self.config.default_block_size if block_size is None else block_size
        bonus_emb = embed_fn(bonus_token_ids)
        bonus_ple: torch.Tensor | None = None
        if (
            self.config.use_ple_ngram
            and ple_lookup_fn is not None
            and prev2_token_ids is not None
            and prev1_token_ids is not None
        ):
            bonus_ple = ple_lookup_fn(prev2_token_ids, prev1_token_ids, bonus_token_ids)

        u_slots, base_hidden = self.forward_features(
            bonus_emb.unsqueeze(1),
            anchor_hidden.unsqueeze(1),
            kv_pairs,
            anchor_positions.unsqueeze(1),
            bonus_ple_emb=(bonus_ple.unsqueeze(1) if bonus_ple is not None else None),
            gdn_states=gdn_states,
            gdn_pools=gdn_pools,
            gdn_slot_ids=gdn_slot_ids,
            paged_kv_caches=paged_kv_caches,
            paged_block_table=paged_block_table,
            paged_k_scales=paged_k_scales,
            paged_v_scales=paged_v_scales,
            block_size=k_blk,
            bool_attn_mask=bool_attn_mask,
        )
        u_slots = u_slots.squeeze(1)  # [B, K, d_draft]
        base_hidden = base_hidden.squeeze(1)  # [B, K, D]
        base_logits = lm_head_fn(base_hidden)  # [B, K, V] bf16

        return self.candidate_selector.select_greedy(
            u_slots,
            base_logits,
            bonus_token_ids,
            need_confidences=need_confidences,
            topk_fn=topk_fn,
            rec_k_out=rec_k_out,
        )
