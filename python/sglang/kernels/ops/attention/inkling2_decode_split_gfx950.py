"""The partials of Inkling2's split-KV decode on gfx950, as a HIP kernel.

inkling2_decode_split_gfx950.hip writes what _split_decode_kernel
(inkling2_decode_split_hip) writes: the FP32 partial outputs and base-2 LSEs of each
(split, KV head, request) in the same layout, so _split_combine_kernel merges them
unchanged. The waves of a program take different 32-key blocks of its split and
stream them through a private LDS slot by direct-to-LDS DMA.

supports() is the coverage: gfx950; bf16 q, K, V and relative bias with a contiguous
head dimension of 128; at most 16 query heads per KV head; K and V with one slot
stride and one head stride, fewer than 2^31 slots and 16-byte aligned rows; a bias
with a 4-byte aligned base, even strides and an even extent of at least 2; int32
kv_indptr and int64 kv_indices. Other calls keep the Triton kernel. The results are
not bitwise equal to the Triton kernel's, which rounds P to bf16 against one running
max per program: each wave here rounds P against its own running max, and the waves
merge in FP32. The tests' bounds are the tolerance: at most 2^-7 of max|O| from the
Triton output and rel L2 < 5e-3 from a float64 reference.

The kernels build with hipcc at the first supported call, never inside a CUDA graph
capture, so a call outside one has to come first. A build or load failure disables
them and the Triton kernel runs.
"""

import ctypes
import logging
import os
import subprocess

import torch

from sglang.kernels.arch import current_arch

_SRC = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "inkling2_decode_split_gfx950.hip"
)
_HEAD_DIM = 128
_MAX_GROUP = 16  # query heads per KV head: the MFMA tile's 16 rows
_LOG2E = 1.4426950408889634
# name: (threads, programs per CU), the most waves first. A program holds waves x
# 20,480 B of LDS, of the 163,840 B of a gfx950 CU.
KERNELS = {
    "inkling2_split_partials_w8": (512, 1),
    "inkling2_split_partials_w4": (256, 2),
    "inkling2_split_partials_w2": (128, 4),
}
_kernels: dict = {}
_disabled = False
logger = logging.getLogger(__name__)


class _Args(ctypes.Structure):
    # Field order and types are those of Args in the .hip file.
    _fields_ = [
        ("q", ctypes.c_void_p),
        ("k_base", ctypes.c_void_p),
        ("kv_delta", ctypes.c_longlong),
        ("stride_t", ctypes.c_longlong),
        ("stride_kh", ctypes.c_longlong),
        ("bias", ctypes.c_void_p),
        ("o_part", ctypes.c_void_p),
        ("lse_part", ctypes.c_void_p),
        ("kv_indptr", ctypes.c_void_p),
        ("kv_indices", ctypes.c_void_p),
        ("stride_qt", ctypes.c_longlong),
        ("stride_qh", ctypes.c_longlong),
        ("stride_bt", ctypes.c_longlong),
        ("stride_bh", ctypes.c_longlong),
        ("scale_log2", ctypes.c_float),
        ("num_tokens", ctypes.c_int),
        ("num_splits", ctypes.c_int),
        ("kv_heads", ctypes.c_int),
        ("heads", ctypes.c_int),
        ("group", ctypes.c_int),
        ("extent", ctypes.c_int),
        ("stride_lh", ctypes.c_int),
    ]


assert ctypes.sizeof(_Args) == 144  # sizeof(Args) in the .hip file


def partials_kernel(num_programs: int, num_cus: int) -> str:
    """The entry point for a launch of num_programs programs (num_splits * kv_heads *
    tokens) on num_cus CUs: the one with the most waves per program whose programs
    all fit on the CUs at once, else the one with the fewest."""
    names = list(KERNELS)
    for name in names[:-1]:
        if num_programs <= KERNELS[name][1] * num_cus:
            return name
    return names[-1]


def _load() -> bool:
    """Build and load the kernels once (hipcc, a few seconds)."""
    global _disabled
    if _kernels:
        return True
    if _disabled or torch.cuda.is_current_stream_capturing():
        return False
    from sglang.kernels.jit.utils.hipcc import HipKernel, build_gfx950_module

    try:
        mod = build_gfx950_module(_SRC, "sglang_inkling2_split_partials_")
        for name in KERNELS:
            _kernels[name] = HipKernel(mod, name)
    except (OSError, subprocess.CalledProcessError, RuntimeError) as e:
        logger.warning("inkling2 split decode HIP kernels disabled: %s", e)
        _kernels.clear()
        _disabled = True
        return False
    return True


def _aligned(t, *strides):
    return t.data_ptr() % 16 == 0 and all(
        (s * t.element_size()) % 16 == 0 for s in strides
    )


def supports(q, k_buf, v_buf, kv_indptr, kv_indices, rel_bias) -> bool:
    """Whether partials() serves this call and its kernels are built. q, K, V and
    the bias are contiguous along the head dimension and distance, as
    split_decode_attention asserts."""
    tokens, heads, head_dim = q.shape
    if k_buf.dim() != 3 or v_buf.shape != k_buf.shape:
        return False
    kv_heads = k_buf.shape[1]
    if tokens == 0 or head_dim != _HEAD_DIM or heads // kv_heads > _MAX_GROUP:
        return False
    if any(t.dtype != torch.bfloat16 for t in (q, k_buf, v_buf, rel_bias)):
        return False
    if v_buf.stride() != k_buf.stride() or k_buf.shape[0] >= 2**31:
        return False
    if not (
        _aligned(k_buf, k_buf.stride(0), k_buf.stride(1))
        and _aligned(v_buf)
        and _aligned(q, q.stride(0), q.stride(1))
    ):
        return False
    # the bias arrives as aligned 4-byte words, each inside its row
    if rel_bias.data_ptr() % 4 or rel_bias.stride(0) % 2 or rel_bias.stride(1) % 2:
        return False
    extent = rel_bias.shape[2]
    if extent < 2 or extent % 2:
        return False
    if kv_indptr.dtype != torch.int32 or kv_indices.dtype != torch.int64:
        return False
    if not (kv_indptr.is_contiguous() and kv_indices.is_contiguous()):
        return False
    hip = current_arch().hip
    return hip is not None and hip.gcn_arch == "gfx950" and _load()


def partials(
    q,
    k_buf,
    v_buf,
    kv_indptr,
    kv_indices,
    rel_bias,
    sm_scale,
    num_splits,
    o_part,
    lse_part,
    kernel,
):
    """Write what _split_decode_kernel writes, with the entry point `kernel`, for a
    call supports() accepted: o_part (num_splits * tokens, heads, 128) FP32 and
    lse_part (heads, num_splits * tokens) base-2 LSEs."""
    tokens, heads, _ = q.shape
    kv_heads = k_buf.shape[1]
    args = _Args(
        q=q.data_ptr(),
        k_base=k_buf.data_ptr(),
        kv_delta=v_buf.data_ptr() - k_buf.data_ptr(),
        stride_t=k_buf.stride(0) * k_buf.element_size(),
        stride_kh=k_buf.stride(1) * k_buf.element_size(),
        bias=rel_bias.data_ptr(),
        o_part=o_part.data_ptr(),
        lse_part=lse_part.data_ptr(),
        kv_indptr=kv_indptr.data_ptr(),
        kv_indices=kv_indices.data_ptr(),
        stride_qt=q.stride(0),
        stride_qh=q.stride(1),
        stride_bt=rel_bias.stride(0),
        stride_bh=rel_bias.stride(1),
        scale_log2=sm_scale * _LOG2E,
        num_tokens=tokens,
        num_splits=num_splits,
        kv_heads=kv_heads,
        heads=heads,
        group=heads // kv_heads,
        extent=rel_bias.shape[2],
        stride_lh=lse_part.stride(0),
    )
    stream = torch.cuda.current_stream(q.device).cuda_stream
    programs = num_splits * kv_heads * tokens
    _kernels[kernel].launch(programs, args, stream, block=KERNELS[kernel][0])
