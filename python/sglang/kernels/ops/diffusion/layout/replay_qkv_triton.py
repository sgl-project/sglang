# SPDX-License-Identifier: Apache-2.0
"""Pack the three Sim-Auto streams directly into padded FA4 inputs."""

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.diffusion.common.fast_launch import replay_launches


@triton.jit
def _pack_replay_qkv_kernel(
    Q,
    K,
    V,
    HK,
    HV,
    CK,
    CV,
    QOUT,
    KOUT,
    VOUT,
    tokens,
    history,
    captions,
    padded_q,
    q_stride,
):
    # A 32-head Q row uses four programs. An 8-head KV row pair uses one.
    pid = tl.program_id(0)
    cols = tl.arange(0, 1024)
    if pid < padded_q * 4:
        row = pid // 4
        q_base = row * q_stride + pid % 4 * 1024
        q = tl.load(Q + q_base + cols, row < tokens, other=0.0)
        tl.store(QOUT + pid * 1024 + cols, q)
    else:
        row = pid - padded_q * 4
        if row < tokens:
            keys, values, index = K, V, row
        elif row < tokens + history:
            keys, values, index = HK, HV, row - tokens
        else:
            keys, values, index = CK, CV, row - tokens - history
        valid = row < tokens + history + captions
        src = index * 1024 + cols
        dst = row * 1024 + cols
        tl.store(KOUT + dst, tl.load(keys + src, valid, other=0.0))
        tl.store(VOUT + dst, tl.load(values + src, valid, other=0.0))


@replay_launches
def _pack(q, k, v, hk, hv, ck, cv, padded_q, padded_kv):
    query = q.new_empty((1, padded_q, 32, 128))
    key = q.new_empty((1, padded_kv, 8, 128))
    value = torch.empty_like(key)
    _pack_replay_qkv_kernel[(padded_q * 4 + padded_kv,)](
        q,
        k,
        v,
        hk,
        hv,
        ck,
        cv,
        query,
        key,
        value,
        q.size(1),
        hk.size(1),
        ck.size(1),
        padded_q,
        q.stride(1),
        num_warps=4,
    )
    return query, key, value


def try_pack_replay_qkv(q, k, v, history, captions, padded_q, padded_kv):
    """Keep the existing cat/pad path for other shapes, backends and dtypes."""
    if (
        torch.compiler.is_compiling()
        or torch.is_grad_enabled()
        or not q.is_cuda
        or not current_arch().is_sm(10, 3)
        or q.dtype != torch.bfloat16
        or q.is_neg()
        or q.ndim != 4
        or q.size(0) != 1
        or q.shape[2:] != (32, 128)
        or q.stride()[2:] != (128, 1)
        or q.stride(1) not in (4096, 6144)
        or not 0 < q.size(1) <= padded_q < 2**18
    ):
        return None
    # Bound element offsets (including the 6144-stride view) to int32.
    n = 0
    for keys, values in ((k, v), history, captions):
        if (
            keys.shape != values.shape
            or keys.ndim != 4
            or keys.size(0) != 1
            or keys.shape[2:] != (8, 128)
        ):
            return None
        for t in (keys, values):
            if (
                t.device != q.device
                or t.dtype != q.dtype
                or t.is_neg()
                or not t.is_contiguous()
            ):
                return None
        n += keys.size(1)
    if k.size(1) != q.size(1) or not n <= padded_kv < 2**20:
        return None
    with torch.cuda.device(q.device):
        return _pack(q, k, v, *history, *captions, padded_q, padded_kv)
