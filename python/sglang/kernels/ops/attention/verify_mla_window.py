"""Split-KV verify of the MiniMax-M3.1 DSpark draft's windowed, non-causal block.

``verify_mla``'s stage 1 masks the prefix by the window; every draft key sits inside
it, so this combine merges the prefix splits and the draft keys in one pass, several
draft rows per program.
"""

import triton
import triton.language as tl

from sglang.kernels.ops.attention.verify_mla import (
    VerifyMLA,
    _active_tile_splits,
)

_BLOCK_CONFIG = {
    # Kimi-K3.1 DSpark draft, 6 q heads per KV head, head_dim 64, window 2048
    64: (2, 64, 4),
    # M3.1 DSpark draft, 16 q heads per KV head; measured on gfx950 at bs 8 / 32
    128: (8, 32, 4),
}


# draft rows per program of the combine, measured on gfx950 for the M3.1 draft
# (16 heads, 7 rows, window 4095) at 1-64 requests
def _combine_rows(bs: int) -> int:
    return 2 if bs <= 16 else 8


@triton.jit
def _verify_window_combine_stage2(
    Att_Out,
    Att_Lse,
    Q,
    K_Extend,
    V_Extend,
    O_Out,
    sm_scale,
    qo_indptr,
    kv_indptr,
    num_splits,
    stride_ob,
    stride_oh,
    stride_os,
    stride_ol,
    stride_lb,
    stride_lh,
    stride_ls,
    stride_qbs,
    stride_qh,
    stride_kebs,
    stride_vebs,
    stride_keh,
    stride_veh,
    stride_oobs,
    stride_ooh,
    L_EXT: tl.constexpr,
    ROWS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    V_HEAD_DIM: tl.constexpr,
    BLOCK_DMODEL: tl.constexpr,
    BLOCK_DV: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_SPLITS: tl.constexpr,
    KV_GROUP_NUM: tl.constexpr,
    HAS_KV_HEADS: tl.constexpr,
    IS_CAUSAL: tl.constexpr = False,
):
    """_verify_mla_combine_stage2 for a windowed draft block, ROWS rows per program.

    The splits merge in one pass instead of a loop over them.
    """
    cur_batch = tl.program_id(0)
    cur_head = tl.program_id(1)
    offs_r = tl.program_id(2) * ROWS + tl.arange(0, ROWS)
    cur_q_start = tl.load(qo_indptr + cur_batch)
    l_ext = tl.load(qo_indptr + cur_batch + 1) - cur_q_start
    if tl.program_id(2) * ROWS < l_ext:
        if HAS_KV_HEADS:
            kv_head_off_ke = (cur_head // KV_GROUP_NUM) * stride_keh
            kv_head_off_ve = (cur_head // KV_GROUP_NUM) * stride_veh
        else:
            kv_head_off_ke = 0
            kv_head_off_ve = 0
        offs_d = tl.arange(0, BLOCK_DMODEL)
        offs_dv = tl.arange(0, BLOCK_DV)
        offs_l = tl.arange(0, L_EXT)
        mask_r = offs_r < l_ext
        mask_l = offs_l < l_ext
        mask_dv = offs_dv < V_HEAD_DIM

        # ---- (a) the prefix splits (a windowed split can be empty, lse -inf) ----
        seqlen = tl.load(kv_indptr + cur_batch + 1) - tl.load(kv_indptr + cur_batch)
        offs_s = tl.arange(0, BLOCK_SPLITS)
        mask_s = offs_s < _active_tile_splits(seqlen, num_splits, BLOCK_N)
        lse = tl.load(
            Att_Lse
            + cur_batch * stride_lb
            + cur_head * stride_lh
            + offs_s[:, None] * stride_ls
            + offs_r[None, :],
            mask=mask_s[:, None] & mask_r[None, :],
            other=float("-inf"),
        )
        has_nan = tl.sum((lse != lse).to(tl.int32), axis=0) > 0
        m = tl.where(has_nan, float("nan"), tl.max(lse, axis=0))
        w = tl.exp(lse - tl.where(m == float("-inf"), 0.0, m)[None, :])
        o_s = tl.load(
            Att_Out
            + cur_batch * stride_ob
            + cur_head * stride_oh
            + offs_s[:, None, None] * stride_os
            + offs_r[None, :, None] * stride_ol
            + offs_dv[None, None, :],
            mask=mask_s[:, None, None] & mask_r[None, :, None] & mask_dv[None, None, :],
            other=0.0,
        ).to(tl.float32)
        l_acc = tl.sum(w, axis=0)
        has_prefix = l_acc != 0.0
        safe_l = tl.where(has_prefix, l_acc, 1.0)
        o_prefix = tl.where(
            has_prefix[:, None],
            tl.sum(o_s * w[:, :, None], axis=0) / safe_l[:, None],
            0.0,
        )
        lse_prefix = tl.where(has_prefix, m + tl.log(safe_l), float("-inf"))

        # ---- (b) these rows against the draft keys ----------------------------
        q = tl.load(
            Q
            + (cur_q_start + offs_r)[:, None] * stride_qbs
            + cur_head * stride_qh
            + offs_d[None, :],
            mask=mask_r[:, None] & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        ke = tl.load(
            K_Extend
            + (cur_q_start + offs_l)[:, None] * stride_kebs
            + kv_head_off_ke
            + offs_d[None, :],
            mask=mask_l[:, None] & (offs_d[None, :] < HEAD_DIM),
            other=0.0,
        ).to(tl.float32)
        ve = tl.load(
            V_Extend
            + (cur_q_start + offs_l)[:, None] * stride_vebs
            + kv_head_off_ve
            + offs_dv[None, :],
            mask=mask_l[:, None] & mask_dv[None, :],
            other=0.0,
        ).to(tl.float32)
        qk = tl.sum(q[:, None, :] * ke[None, :, :], 2) * sm_scale
        if IS_CAUSAL:
            vis = (
                mask_l[None, :] & mask_r[:, None] & (offs_l[None, :] <= offs_r[:, None])
            )
        else:
            vis = mask_l[None, :] & mask_r[:, None]
        qk = tl.where(vis, qk, float("-inf"))
        has_nan_d = tl.sum((qk != qk).to(tl.int32), 1) > 0
        m_d = tl.where(has_nan_d, float("nan"), tl.max(qk, 1))
        m_d_safe = tl.where(m_d == float("-inf"), 0.0, m_d)
        pd = tl.exp(qk - m_d_safe[:, None])
        denom_d = tl.sum(pd, 1)
        has_draft = denom_d != 0.0
        safe_denom_d = tl.where(has_draft, denom_d, 1.0)
        o_draft = tl.where(
            has_draft[:, None],
            tl.sum(pd[:, :, None] * ve[None, :, :], 1) / safe_denom_d[:, None],
            0.0,
        )
        lse_draft = tl.where(has_draft, m_d + tl.log(safe_denom_d), float("-inf"))

        # ---- (c) prefix vs draft ----------------------------------------------
        mm = tl.where(
            (lse_prefix != lse_prefix) | (lse_draft != lse_draft),
            float("nan"),
            tl.maximum(lse_prefix, lse_draft),
        )
        mm_safe = tl.where(mm == float("-inf"), 0.0, mm)
        wp = tl.exp(lse_prefix - mm_safe)
        wd = tl.exp(lse_draft - mm_safe)
        w_sum = wp + wd
        has_any = w_sum != 0.0
        safe_w_sum = tl.where(has_any, w_sum, 1.0)
        o = tl.where(
            has_any[:, None],
            (o_prefix * wp[:, None] + o_draft * wd[:, None]) / safe_w_sum[:, None],
            0.0,
        )
        tl.store(
            O_Out
            + (cur_q_start + offs_r)[:, None] * stride_oobs
            + cur_head * stride_ooh
            + offs_dv[None, :],
            o.to(O_Out.dtype.element_ty),
            mask=mask_r[:, None] & mask_dv[None, :],
        )


class WindowedVerifyMLA(VerifyMLA):
    """``VerifyMLA`` with the one-pass windowed combine (causal or non-causal
    draft blocks without a custom mask)."""

    # measured on gfx950 for the M3.1 draft window
    prefix_num_stages = 2
    tile_aligned_splits = True
    supports_padded_head_groups = True

    @staticmethod
    def block_config(head_dim):
        return _BLOCK_CONFIG.get(head_dim) or VerifyMLA.block_config(head_dim)

    @classmethod
    def select_block_config(cls, head_dim, bs=1, kv_group_num=None):
        # For bs >= 2 on a 6-head GQA group (Kimi-K3.1 DSpark, head_dim 64),
        # one padded 8-head tile per KV group avoids visiting each KV head 3x
        # (measured on MI355X: -9.5 us at bs=32, -16.5 us at bs=64).
        if head_dim == 64 and kv_group_num == 6 and bs >= 2:
            return (8, 64, 4)
        return cls.block_config(head_dim)

    @classmethod
    def buffer_max_bs(cls, max_bs, head_dim, bs, kv_group_num):
        # The bs==1 2-head tile variant never runs at bs >= 2; cap its scratch
        # workspace at 1 request so serving does not retain a second full buffer.
        if head_dim == 64 and kv_group_num == 6 and bs == 1:
            return 1
        return max_bs

    def _num_splits(self, bs):
        splits = super()._num_splits(bs)
        if self.head_dim == 64:
            return max(4, splits)
        return splits

    def _run_combine_kernel(
        self,
        bs,
        num_splits,
        q_extend,
        k_extend,
        v_extend,
        o_out,
        qo_indptr,
        kv_indptr,
        sm_scale,
        is_causal=True,
    ):
        rows = _combine_rows(bs)
        _verify_window_combine_stage2[(bs, self.h_q, triton.cdiv(self.l_pad, rows))](
            self.att_out,
            self.att_lse,
            q_extend,
            k_extend,
            v_extend,
            o_out,
            sm_scale,
            qo_indptr,
            kv_indptr,
            num_splits,
            self.att_out.stride(0),
            self.att_out.stride(1),
            self.att_out.stride(2),
            self.att_out.stride(3),
            self.att_lse.stride(0),
            self.att_lse.stride(1),
            self.att_lse.stride(2),
            q_extend.stride(0),
            q_extend.stride(1),
            k_extend.stride(0),
            v_extend.stride(0),
            k_extend.stride(1),
            v_extend.stride(1),
            o_out.stride(0),
            o_out.stride(1),
            L_EXT=self.l_pad,
            ROWS=rows,
            HEAD_DIM=self.head_dim,
            V_HEAD_DIM=self.v_head_dim,
            BLOCK_DMODEL=triton.next_power_of_2(self.head_dim),
            BLOCK_DV=triton.next_power_of_2(self.v_head_dim),
            BLOCK_N=self.block_n,
            BLOCK_SPLITS=max(1, triton.next_power_of_2(num_splits)),
            KV_GROUP_NUM=self.kv_group_num,
            HAS_KV_HEADS=self.has_kv_heads,
            IS_CAUSAL=is_causal,
            num_warps=4,
            num_stages=1,
        )
