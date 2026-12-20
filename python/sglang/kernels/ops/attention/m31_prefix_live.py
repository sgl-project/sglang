# SPDX-License-Identifier: Apache-2.0
"""Production wrapper for FlyDSL draft prefix Stage 1 (BS=1..128, gamma in (3,7)).

Dispatches to ``attention.minimax_m31.fp8.draft_prefix_gqa16_d128`` via the AMD op plugin
contract and cleanly declines to SGLang's fallback when the plugin op is unavailable.
"""

import logging
import os

import torch

from sglang.kernels.plugin_kernels.amd.ops import find_op as _find_amd_op

_ENABLE = os.getenv("M31_V1_DRAFT_PREFIX", "1") != "0"
_SPLIT1 = os.getenv("M31_V17_DRAFT_PREFIX_SPLIT1", "1") != "0"
_STAGE2_FLYDSL = os.getenv("M31_V23_DRAFT_STAGE2", "1") != "0"
_LOGGED = set()
_PLUGIN_OP = None
_PLUGIN_CHECKED = False
logger = logging.getLogger(__name__)


def _get_plugin_op():
    global _PLUGIN_OP, _PLUGIN_CHECKED
    if not _PLUGIN_CHECKED:
        _PLUGIN_CHECKED = True
        op, reason = _find_amd_op("attention.minimax_m31.fp8.draft_prefix_gqa16_d128")
        if op is None:
            logger.debug("M31_V1_DRAFT_PREFIX plugin op unavailable: %s", reason)
        _PLUGIN_OP = op
    return _PLUGIN_OP


def can_run(
    op,
    bs,
    q,
    k,
    v,
    qo_indptr,
    kv_indptr,
    kv_indices,
    k_scale,
    v_scale,
    sliding_window_size,
):
    if not _ENABLE:
        return False
    plugin_op = _get_plugin_op()
    if plugin_op is None:
        return False
    if not (
        op.block_h in (8, 16)
        and op.block_n == 32
        and op.h_q == op.kv_group_num == 16
        and op.head_dim == op.v_head_dim == 128
        and sliding_window_size == 4095
        and not op.has_kv_heads
    ):
        return False
    ok, _ = plugin_op.can_serve(
        q_extend=q,
        k_buffer=k,
        v_buffer=v,
        qo_indptr=qo_indptr,
        kv_indptr=kv_indptr,
        kv_indices=kv_indices,
        bs=bs,
        l_ext=op.l_ext,
        l_pad=op.l_pad,
        sliding_window_size=sliding_window_size,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    return bool(ok)


def choose_splits(bs: int, max_n_splits: int, target_programs: int) -> int:
    plugin_op = _get_plugin_op()
    if _STAGE2_FLYDSL and plugin_op is not None and hasattr(plugin_op, "choose_splits"):
        return min(max_n_splits, int(plugin_op.choose_splits(bs)))
    return max(1, min(max_n_splits, target_programs // max(1, bs)))


def use_flydsl_stage2() -> bool:
    if not (_ENABLE and _STAGE2_FLYDSL):
        return False
    plugin_op = _get_plugin_op()
    return plugin_op is not None and hasattr(plugin_op, "draft_prefix_stage2")


def try_run_prefix(
    op,
    bs,
    num_splits,
    q,
    k,
    v,
    qo_indptr,
    kv_indptr,
    kv_indices,
    sm_scale,
    k_scale,
    v_scale,
    sliding_window_size,
    balanced=False,
):
    if not can_run(
        op,
        bs,
        q,
        k,
        v,
        qo_indptr,
        kv_indptr,
        kv_indices,
        k_scale,
        v_scale,
        sliding_window_size,
    ):
        return False
    plugin_op = _get_plugin_op()
    wpe = plugin_op.VARIANTS["prefix16"]["s1_wpe"]
    plugin_op.draft_prefix_stage1(
        bs=bs,
        num_splits=num_splits,
        q_extend=q,
        k_buffer=k,
        v_buffer=v,
        qo_indptr=qo_indptr,
        kv_indptr=kv_indptr,
        kv_indices=kv_indices,
        att_out=op.att_out,
        att_lse=op.att_lse,
        sm_scale=sm_scale,
        k_scale=k_scale,
        v_scale=v_scale,
        sliding_window_size=sliding_window_size,
        waves_per_eu=wpe,
        balanced=bool(balanced),
    )
    if (bs, op.l_ext, num_splits, bool(balanced)) not in _LOGGED:
        _LOGGED.add((bs, op.l_ext, num_splits, bool(balanced)))
        logger.info(
            "M31_V1_DRAFT_PREFIX active bs=%d l_ext=%d splits=%d balanced=%s",
            bs,
            op.l_ext,
            num_splits,
            bool(balanced),
        )
    return True


def try_run_combine(
    op,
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
    live_fp8=False,
    balanced=False,
):
    if is_causal or not use_flydsl_stage2():
        return False
    if not (
        op.h_q == op.kv_group_num == 16
        and op.head_dim == op.v_head_dim == 128
        and not op.has_kv_heads
        and q_extend.dtype == torch.bfloat16
        and k_extend.dtype == torch.bfloat16
        and v_extend.dtype == torch.bfloat16
        and o_out.dtype == torch.bfloat16
        and qo_indptr.dtype == torch.int64
        and kv_indptr.dtype == torch.int32
    ):
        return False
    plugin_op = _get_plugin_op()
    wpe = plugin_op.VARIANTS["prefix16"].get("s2_wpe", 2)
    plugin_op.draft_prefix_stage2(
        bs=bs,
        num_splits=num_splits,
        att_out=op.att_out,
        att_lse=op.att_lse,
        q_extend=q_extend,
        k_extend=k_extend,
        v_extend=v_extend,
        o_out=o_out,
        qo_indptr=qo_indptr,
        kv_indptr=kv_indptr,
        sm_scale=sm_scale,
        l_pad=op.l_pad,
        live_fp8=bool(live_fp8),
        balanced=bool(balanced),
        waves_per_eu=wpe,
    )
    return True
