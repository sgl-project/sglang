# Copyright 2026 SGLang Team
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
"""Sequence-parallel fused AllGather+Matmul and Matmul+ReduceScatter helpers
for Mistral 5 wide-residual prefill using PyTorch Symmetric Memory
(``torch.ops.symm_mem``).

Gated strictly to BF16 ``UnquantizedLinearMethod`` projections whose shapes
empirically beat separate NCCL + cuBLAS on NVLink-5 Blackwell (``GB300``):
- ``sp_fused_all_gather_linear``: ``padded_tokens >= 6144`` and ``N >= 4096``
  (GDP ``in_proj``, DSA ``qkv_proj``, dense FFN ``w1``).
- ``sp_fused_linear_reduce_scatter``: ``padded_tokens >= 12288`` and ``K >= 4096``
  (DSA ``o_proj``, dense FFN ``w2``).
"""

from __future__ import annotations

import functools
from typing import Any, Optional

import torch
import torch.nn.functional as F

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs

# Minimum padded token count, GEMM widths, and total MACs (T * K * N) where
# PyTorch symm_mem pipelined AG+MM / MM+RS beats separate NCCL + cuBLAS on 4x
# GB300 (symm_mem carries a ~525 us fixed floor across 4-way chunked GEMMs).
_FUSED_AG_MM_MIN_TOKENS = 6144
_FUSED_AG_MM_MIN_N = 4096
_FUSED_AG_MM_MIN_MACS = 400_000_000_000
_FUSED_MM_RS_MIN_TOKENS = 12288
_FUSED_MM_RS_MIN_K = 4096
_FUSED_MM_RS_MIN_MACS = 500_000_000_000


@functools.lru_cache(maxsize=1)
def _symm_mem_ops_available() -> bool:
    """Import ``_symmetric_memory`` once to register ``torch.ops.symm_mem``."""
    try:
        import torch.distributed._symmetric_memory  # noqa: F401
    except Exception:
        return False
    return hasattr(torch.ops.symm_mem, "fused_all_gather_matmul") and hasattr(
        torch.ops.symm_mem, "fused_matmul_reduce_scatter"
    )


def _get_unquantized_bf16_weight(linear: Any) -> Optional[torch.Tensor]:
    """Return the raw 2D BF16 weight if ``linear`` is an unquantized, bias-free
    projection safe for direct ``symm_mem`` GEMM fusion, else ``None``."""
    if getattr(linear, "bias", None) is not None:
        return None
    qm = getattr(linear, "quant_method", None)
    if qm is None or type(qm).__name__ != "UnquantizedLinearMethod":
        return None
    weight = getattr(linear, "weight", None)
    if (
        not isinstance(weight, torch.Tensor)
        or weight.ndim != 2
        or weight.dtype != torch.bfloat16
    ):
        return None
    return weight


def _tp_group_supports_symm_mem(tp_group: Any) -> bool:
    """Return True only when intra-node P2P custom all-reduce is active on
    ``tp_group`` (False on multi-node TP, non-P2P PCIe, or
    ``--disable-custom-all-reduce``)."""
    ca_comm = getattr(tp_group, "ca_comm", None)
    return ca_comm is not None and not getattr(ca_comm, "disabled", False)


def _symm_mem_workspace_ready_for_capture(group_name: str, required_bytes: int) -> bool:
    """Return True outside CUDA-graph capture, or during capture only when
    PyTorch's symm_mem workspace for ``group_name`` is already large enough
    for ``required_bytes`` (avoiding capture-time resize RuntimeError while
    preserving BCG replay fusion after eager warmup)."""
    if not torch.cuda.is_current_stream_capturing():
        return True
    try:
        import torch.distributed._symmetric_memory as symm_mem

        tensor = symm_mem._group_name_to_workspace_tensor.get(group_name)
        return (
            tensor is not None
            and tensor.numel() * tensor.element_size() >= required_bytes
        )
    except Exception:
        return False


def _get_group_name(tp_group: Any) -> Optional[str]:
    if tp_group is None or getattr(tp_group, "world_size", 1) <= 1:
        return None
    if not _tp_group_supports_symm_mem(tp_group):
        return None
    dev_group = getattr(tp_group, "device_group", None)
    if dev_group is None:
        return None
    return getattr(dev_group, "group_name", None)


def can_sp_fused_all_gather_linear(
    local_x: torch.Tensor,
    linear: Any,
    tp_group: Any,
) -> bool:
    """Whether ``sp_fused_all_gather_linear`` should fuse AG + ``linear``."""
    if (
        not local_x.is_cuda
        or local_x.dtype != torch.bfloat16
        or local_x.ndim != 2
        or not _symm_mem_ops_available()
        or is_batch_invariant_mode_enabled()
        or envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
    ):
        return False
    group_name = _get_group_name(tp_group)
    if group_name is None:
        return False
    padded_tokens = local_x.shape[0] * tp_group.world_size
    if padded_tokens < _FUSED_AG_MM_MIN_TOKENS:
        return False
    weight = _get_unquantized_bf16_weight(linear)
    if (
        weight is None
        or weight.shape[1] != local_x.shape[1]
        or weight.shape[0] < _FUSED_AG_MM_MIN_N
        or padded_tokens * weight.shape[1] * weight.shape[0] < _FUSED_AG_MM_MIN_MACS
    ):
        return False
    required_bytes = local_x.numel() * local_x.element_size()
    if not _symm_mem_workspace_ready_for_capture(group_name, required_bytes):
        return False
    return True


def sp_fused_all_gather_linear(
    local_x: torch.Tensor,
    linear: Any,
    num_tokens: int,
    tp_group: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``(ag_x[:num_tokens], linear(ag_x[:num_tokens]))`` using
    pipelined ``torch.ops.symm_mem.fused_all_gather_matmul`` when eligible.

    Returns both the all-gathered input (for sibling projections such as GDP
    ``w_decay_beta`` or DSA ``indexer``) and the linear output.
    """
    if can_sp_fused_all_gather_linear(local_x, linear, tp_group):
        group_name = tp_group.device_group.group_name
        ag_full, mm_outs = torch.ops.symm_mem.fused_all_gather_matmul(
            local_x.contiguous(),
            [linear.weight.t()],
            gather_dim=0,
            group_name=group_name,
        )
        mm_full = mm_outs[0]
        if ag_full.shape[0] != num_tokens:
            return ag_full[:num_tokens], mm_full[:num_tokens]
        return ag_full, mm_full

    out = torch.empty(
        (local_x.shape[0] * tp_group.world_size, *local_x.shape[1:]),
        dtype=local_x.dtype,
        device=local_x.device,
    )
    tp_group.all_gather_into_tensor(out, local_x.contiguous())
    ag_x = out[:num_tokens] if out.shape[0] != num_tokens else out
    mm_x, _ = linear(ag_x)
    return ag_x, mm_x


def can_sp_fused_linear_reduce_scatter(
    x: torch.Tensor,
    linear: Any,
    padded_tokens: int,
    tp_group: Any,
) -> bool:
    """Whether ``sp_fused_linear_reduce_scatter`` should fuse ``linear`` + RS."""
    if (
        not x.is_cuda
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or padded_tokens < _FUSED_MM_RS_MIN_TOKENS
        or not _symm_mem_ops_available()
        or is_batch_invariant_mode_enabled()
        or envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.get()
    ):
        return False
    group_name = _get_group_name(tp_group)
    if group_name is None:
        return False
    if padded_tokens % tp_group.world_size != 0:
        return False
    weight = _get_unquantized_bf16_weight(linear)
    if (
        weight is None
        or weight.shape[1] != x.shape[1]
        or weight.shape[1] < _FUSED_MM_RS_MIN_K
        or padded_tokens * weight.shape[1] * weight.shape[0] < _FUSED_MM_RS_MIN_MACS
    ):
        return False
    # _pipelined_produce_and_all2all requests 2 * chunk_bytes.
    required_bytes = (
        (padded_tokens // tp_group.world_size) * weight.shape[0] * x.element_size() * 2
    )
    if not _symm_mem_workspace_ready_for_capture(group_name, required_bytes):
        return False
    return True


def sp_fused_linear_reduce_scatter(
    x: torch.Tensor,
    linear: Any,
    padded_tokens: int,
    tp_group: Any,
) -> torch.Tensor:
    """Compute ``reduce_scatter(linear(x, skip_all_reduce=True))`` using
    pipelined ``torch.ops.symm_mem.fused_matmul_reduce_scatter`` when eligible."""
    if can_sp_fused_linear_reduce_scatter(x, linear, padded_tokens, tp_group):
        if x.shape[0] != padded_tokens:
            x_in = F.pad(x, (0, 0, 0, padded_tokens - x.shape[0]))
        elif not x.is_contiguous():
            x_in = x.contiguous()
        else:
            x_in = x
        return torch.ops.symm_mem.fused_matmul_reduce_scatter(
            x_in,
            linear.weight.t(),
            "sum",
            scatter_dim=0,
            group_name=tp_group.device_group.group_name,
        )

    partial, _ = linear(x, skip_all_reduce=True)
    if partial.shape[0] != padded_tokens:
        partial = F.pad(partial, (0, 0, 0, padded_tokens - partial.shape[0]))
    elif not partial.is_contiguous():
        partial = partial.contiguous()
    out = torch.empty(
        (padded_tokens // tp_group.world_size, *partial.shape[1:]),
        dtype=partial.dtype,
        device=partial.device,
    )
    tp_group.reduce_scatter_tensor(out, partial)
    return out
