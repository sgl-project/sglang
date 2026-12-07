"""Muse Spark row-parallel all-reduces on IPC-registered buffers (ROCm gfx950, aiter custom all-reduce).

For a communicator that stages captured inputs through its copy-in pool, the GEMM of a row-parallel linear writes
into an input buffer registered once with the communicator, and the all-reduce reads it on the registered path into a
registered output buffer: the same all-reduce kernel on the same bytes, without the staging copy.

Results are views of the owner's shared output buffer and stay valid only until that owner's next call.
"""

from __future__ import annotations

import ctypes
import logging

import torch
from torch import nn

from sglang.kernels.jit.utils.hipcc import check_hip, hip_lib
from sglang.srt.distributed import get_tp_group
from sglang.srt.distributed.utils import get_group_rank_size
from sglang.srt.environ import envs
from sglang.srt.layers.linear import RowParallelLinear
from sglang.srt.layers.moe.utils import should_skip_mlp_all_reduce
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.runtime_context import get_forward
from sglang.srt.utils import is_gfx95_supported

logger = logging.getLogger(__name__)

ENABLED = envs.SGLANG_ROCM_MUSE_AR_REGISTERED.get()
# Above the largest verify batch (max-running-requests 80 x 8 draft tokens).
MAX_ROWS = 1024

_live: list = []  # hipMalloc pointers behind the registered views; never freed
_pairs: dict = {}


class _DeviceArray:
    """The CUDA array interface over a raw device pointer (what torch.as_tensor reads to build a zero-copy view)."""

    def __init__(self, ptr: int, rows: int, cols: int):
        self.__cuda_array_interface__ = {
            "shape": (rows, cols),
            # 16-bit lanes, viewed as BF16 by the caller (same bytes)
            "typestr": "<f2",
            "data": (ptr, False),
            "strides": None,
            "version": 3,
        }


def _hipmalloc_bf16(rows: int, cols: int, device: torch.device) -> torch.Tensor:
    """A zeroed BF16 ``[rows, cols]`` tensor over plain hipMalloc memory (IPC-exportable), never freed."""
    hip = hip_lib()
    hip.hipMalloc.restype = ctypes.c_int
    hip.hipMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    ptr = ctypes.c_void_p()
    with torch.cuda.device(device):
        check_hip(hip.hipMalloc(ctypes.byref(ptr), rows * cols * 2), "hipMalloc")
        t = torch.as_tensor(_DeviceArray(ptr.value, rows, cols), device=device).view(
            torch.bfloat16
        )
    _live.append(ptr)
    t.zero_()
    return t


def reduces_on_tp_group(layer: RowParallelLinear) -> bool:
    """Whether ``layer(x)`` is a bias-free unquantized BF16 GEMM whose result ``RowParallelLinear.forward`` sums with
    the plain TP all-reduce (per-forward conditions are checked in ``RegisteredAllReduce.linear``)."""
    _, tp_size = get_group_rank_size(layer.tp_group)
    return (
        isinstance(layer.quant_method, UnquantizedLinearMethod)
        and layer.bias is None
        and layer.weight.dtype == torch.bfloat16
        and layer.input_is_parallel
        and layer.reduce_results
        and tp_size == get_tp_group().world_size > 1
        and not layer.use_decode_attn_tp
        and not layer.use_dp_attention_reduce
    )


def _copies_in_under_capture(ca) -> bool:
    """Whether ``ca`` is aiter's communicator and stages captured inputs through its copy-in pool (the register-for-
    capture mode binds graph buffers directly and has no copy to remove)."""
    from aiter.dist.device_communicators.custom_all_reduce import CustomAllreduce

    return (
        isinstance(ca, CustomAllreduce)
        and not ca.disabled
        and not ca.enable_register_for_capturing
    )


class RegisteredAllReduce:
    """One registered (input, output) pair of ``MAX_ROWS x hidden`` BF16 rows for the TP group's custom all-reduce.
    ``ca`` is None, and nothing is allocated, unless the communicator runs in copy-in mode (every rank decides alike).
    Results are views of the shared output buffer, valid until the next call on this pair."""

    def __init__(self, hidden: int, device: torch.device):
        self.ca = None
        self.inp = self.out = None
        group = get_tp_group()
        if group.world_size <= 1 or not _copies_in_under_capture(group.ca_comm):
            return
        inp = _hipmalloc_bf16(MAX_ROWS, hidden, device)
        out = _hipmalloc_bf16(MAX_ROWS, hidden, device)
        # Collective over the TP ranks: every rank registers in the same order.
        group.ca_comm.register_input_buffer(inp)
        group.ca_comm.register_output_buffer(out)
        self.ca, self.inp, self.out = group.ca_comm, inp, out
        logger.info(
            "Muse all-reduces on registered buffers: %d x %d rows", MAX_ROWS, hidden
        )

    def takes(self, rows: int) -> bool:
        return (
            self.ca is not None
            and 0 < rows <= MAX_ROWS
            and self.ca.should_custom_ar(self.inp[:rows])
        )

    def all_reduce(self, rows: int) -> torch.Tensor:
        """Sum ``inp[:rows]`` (written by the caller) across the ranks into ``out[:rows]``; outside capture too (the
        graph warm-up), since the registered path exchanges nothing on the host."""
        return self.ca.all_reduce(
            self.inp[:rows], out=self.out[:rows], registered_input=True
        )

    def linear(self, layer: RowParallelLinear, x: torch.Tensor) -> torch.Tensor | None:
        """``layer(x)[0]`` for a layer ``reduces_on_tp_group`` accepted, with the GEMM given the registered input as
        ``out``: the registered all-reduce when it wrote there, the TP group's all-reduce of its own result when its
        route does not take caller storage. None (nothing launched) when this forward or this width does not take
        the pair, so the caller runs the layer. The result is valid until the next call on this pair."""
        rows = x.shape[0]
        if (
            x.dim() != 2
            or x.dtype != torch.bfloat16
            or not x.is_contiguous()
            or get_forward().sp_active
            or should_skip_mlp_all_reduce()
            or not self.takes(rows)
        ):
            return None
        inp = self.inp[:rows]
        y = layer.quant_method.apply(layer, x, out=inp)
        if y is not inp:
            return get_tp_group().all_reduce(y)
        return self.all_reduce(rows)


def registered_pair(
    owner: str, hidden: int, device: torch.device
) -> RegisteredAllReduce:
    """The process-wide pair of ``owner`` (built on first call; collective over the TP ranks, outside graph
    capture). Owners get separate pairs: a result stays valid only until the owner's next all-reduce."""
    if owner not in _pairs:
        _pairs[owner] = RegisteredAllReduce(hidden, device)
    return _pairs[owner]


def attach(
    owner: str,
    targets: list[tuple[nn.Module, RowParallelLinear]],
    hidden: int,
    device: torch.device,
) -> None:
    """Set ``module.registered_ar`` to ``owner``'s pair for each ``(module, linear)`` whose linear reduces on the full
    TP group (gfx950, SGLANG_ROCM_MUSE_AR_REGISTERED, copy-in communicator); collective, at load time. The modules of
    one owner must not hold a result across another of their calls."""
    if not ENABLED or not is_gfx95_supported():
        return
    modules = [module for module, linear in targets if reduces_on_tp_group(linear)]
    if not modules:
        return
    ar = registered_pair(owner, hidden, device)
    if ar.ca is None:
        return
    for module in modules:
        module.registered_ar = ar
    logger.info(
        "Muse %s all-reduces on registered buffers: %d row-parallel linears",
        owner,
        len(modules),
    )
