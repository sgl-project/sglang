# SPDX-License-Identifier: Apache-2.0
"""Tensor contracts shared by the SSA2 routing and attention kernels."""

import torch


def check_qkv(q, k, n_video, v=None):
    if q.ndim != 3 or q.shape[1] not in (8, 16, 32, 64) or not q.is_cuda:
        raise ValueError("expected CUDA NHD with 8, 16, 32 or 64 query heads")
    if type(n_video) is not int or not 1 <= n_video <= min(len(q), 2**31 - 1):
        raise ValueError("n_video must fit the input and a positive int32")
    h = q.shape[1]
    inputs = ((q, h), (k, h // 8))
    if v is not None:
        inputs += ((v, h // 8),)
    for x, heads in inputs:
        if (
            x.shape != (len(q), heads, 128)
            or x.device != q.device
            or x.dtype != torch.bfloat16
            or x.stride()[1:] != (128, 1)
            or x.stride(0) < heads * 128
        ):
            raise ValueError("expected BF16 NHD on the same device, GQA 8 and D=128")
    return h


def check_ids(ids, q, n):
    nb = (n + 127) // 128
    if (
        ids.ndim != 3
        or ids.shape[:2] != (q.shape[1], nb)
        or ids.shape[-1] > nb
        or ids.dtype != torch.int32
        or ids.device != q.device
        or not ids.is_contiguous()
    ):
        raise ValueError(
            "expected contiguous int32 [H,ceil(n_video/128),keep] on Q's device"
        )


def check_selected(q, k, v, ids, n):
    check_qkv(q, k, n, v)
    check_ids(ids, q, n)
    if not all(t.is_contiguous() for t in (q, k, v)):
        raise ValueError("selected attention requires contiguous Q/K/V")
