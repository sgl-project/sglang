"""SM120 (RTX 5090 / Blackwell GeForce & Workstation) in-place FP4-pool QSA sparse prefill.

Operates directly on SGLang's compressed ``fp4_e4m3_block16`` KV cache pool without
unpacking K/V to BF16 (bypassing ``pack_qsa_prefill_kv``).

Algorithmic & architectural lineage:
  - Two-limb shared-scale NVFP4 query decomposition (ZenMargin: wrencanfly/ZenMargin)
    using SM120 block-scaled ``mma.sync.m16n8k64.kind::mxf4nvf4`` Tensor Cores for QK^T.
  - Optional FP8-PV mode using SM120 full-rate ``mma.sync.m16n8k32.f16.e4m3.e4m3.f16``
    with rounded-P softmax denominator normalization (ZenAttention: wrencanfly/ZenAttention),
    alongside a lossless Exact-V FP16 PV mode (~0.3% relative L2 error).
  - Self-contained CUDA tile-union 4-token block deduplication (G=8 rows/tile),
    split-K merge for short/multi-turn extends, and in-place FP4 per-row fallback for
    tiny prefills or wide/uncorrelated tiles.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, List, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module

logger = logging.getLogger(__name__)

HQ = 16
HKV = 2
HD = 256
G = 8
BLK = 4
LOG2E = 1.4426950408889634
WIDE_BLOCKS = 1 << 30
MAX_UCAP = 4096  # covers up to 16,384 unique union keys per 8-row tile; wider tiles rescue via row kernel
MAX_SPLIT = 32
DIRECT_MAX_ROWS = 64
DIRECT_MAX_KEYS = 256


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def is_qsa_fp4_prefill_sm120_available(device: Optional[torch.device] = None) -> bool:
    """Return True when running on an SM120/SM121 CUDA GPU supporting native FP4 MMA."""
    if not torch.cuda.is_available():
        return False
    if device is not None and device.type != "cuda":
        return False
    cuda = current_arch().cuda
    if cuda is not None:
        major, minor = cuda.capability
    else:
        major, minor = torch.cuda.get_device_capability(device)
    return major == 12 and minor in (0, 1)


@cache_once
def _jit_qsa_fp4_prefill_sm120_module() -> Module:
    """Compile and cache the SM120 FP4 QSA sparse prefill JIT module."""
    return load_jit(
        "qsa_fp4_prefill_sm120",
        cuda_files=["attention/qsa_sm120_fp4_prefill.cuh"],
        cuda_wrappers=[("run", "sglang::qsa_sm120_fp4::qsa_fp4_prefill_sm120_tvm")],
        extra_cuda_cflags=["-O3", "--use_fast_math", "--maxrregcount=255"],
    )


class QsaFp4PrefillSM120Scratch:
    """Per-device reusable scratch buffers for SM120 FP4 tile-union prefill.

    Buffers grow lazily to the high-water mark so short contexts keep VRAM overhead small
    while steady-state chunks perform zero allocations. ``bitmap`` stays all-zero between
    calls.
    """

    def __init__(self, device: torch.device) -> None:
        self.device = torch.device(device)
        self.num_sms = torch.cuda.get_device_properties(
            self.device
        ).multi_processor_count
        self.bitmap = torch.zeros(0, dtype=torch.int32, device=self.device)
        self.uid = torch.empty(0, dtype=torch.int32, device=self.device)
        self.umask = torch.empty(0, dtype=torch.int32, device=self.device)
        self.ucnt = torch.empty(0, dtype=torch.int32, device=self.device)
        self.tinfo = torch.empty(0, dtype=torch.int32, device=self.device)
        self.counter = torch.zeros(2, dtype=torch.int32, device=self.device)
        self.part_acc = torch.empty(0, dtype=torch.float32, device=self.device)
        self.part_ml = torch.empty(0, dtype=torch.float32, device=self.device)
        self.empty_f32 = torch.empty(0, dtype=torch.float32, device=self.device)

    def ensure(self, n_tiles: int, nb: int, ucap: int, nsplit: int) -> None:
        bm_need = n_tiles * nb
        if bm_need > self.bitmap.numel():
            self.bitmap = torch.zeros(bm_need, dtype=torch.int32, device=self.device)
        u_need = n_tiles * ucap
        if u_need > self.uid.numel():
            self.uid = torch.empty(u_need, dtype=torch.int32, device=self.device)
            self.umask = torch.empty(u_need, dtype=torch.int32, device=self.device)
        if n_tiles > self.ucnt.numel():
            self.ucnt = torch.empty(n_tiles, dtype=torch.int32, device=self.device)
            self.tinfo = torch.empty(2 * n_tiles, dtype=torch.int32, device=self.device)
        if nsplit > 1:
            part_slots = n_tiles * HKV * nsplit
            acc_need = part_slots * (64 * HD)
            ml_need = part_slots * (64 * 2)
            if acc_need > self.part_acc.numel():
                self.part_acc = torch.empty(
                    acc_need, dtype=torch.float32, device=self.device
                )
                self.part_ml = torch.empty(
                    ml_need, dtype=torch.float32, device=self.device
                )


def _choose_nsplit(n_tiles: int, num_sms: int) -> int:
    """Split along the union key walk when tile count underfills 2 CTAs/SM."""
    target = 2 * num_sms
    nsplit = 1
    while n_tiles * HKV * nsplit * 2 <= target and nsplit < MAX_SPLIT:
        nsplit *= 2
    return nsplit


def can_use_qsa_fp4_prefill_sm120(
    q: torch.Tensor,
    k_codes: torch.Tensor,
    k_scales: torch.Tensor,
    v_codes: torch.Tensor,
    v_scales: torch.Tensor,
    topk_indices: torch.Tensor,
    req_to_token: torch.Tensor,
    q_lens: List[int],
    kv_lens_cpu: List[int],
) -> bool:
    """Return True if the tensors and batch shape satisfy the SM120 FP4 prefill contract."""
    if not is_qsa_fp4_prefill_sm120_available(q.device):
        return False
    if torch.cuda.is_current_stream_capturing():
        return False
    T = q.shape[0]
    if T == 0 or not q_lens or sum(q_lens) != T or len(q_lens) != len(kv_lens_cpu):
        return False
    max_k = max(kv_lens_cpu, default=0)
    if max_k <= 0:
        return False
    if any(ql <= 0 or ql > kl for ql, kl in zip(q_lens, kv_lens_cpu)):
        return False
    if (
        q.dtype != torch.bfloat16
        or q.ndim != 3
        or tuple(q.shape[1:]) != (HQ, HD)
        or not q.is_contiguous()
    ):
        return False
    if (
        k_codes.dtype != torch.uint8
        or v_codes.dtype != torch.uint8
        or k_codes.ndim != 3
        or tuple(k_codes.shape[1:]) != (HKV, HD // 2)
        or v_codes.shape != k_codes.shape
        or not k_codes.is_contiguous()
        or not v_codes.is_contiguous()
    ):
        return False
    expected_scale_shape = (k_codes.shape[0], HKV, HD // 16)
    if (
        k_scales.dtype != torch.uint8
        or v_scales.dtype != torch.uint8
        or tuple(k_scales.shape) != expected_scale_shape
        or tuple(v_scales.shape) != expected_scale_shape
        or not k_scales.is_contiguous()
        or not v_scales.is_contiguous()
    ):
        return False
    if (
        topk_indices.dtype != torch.int32
        or topk_indices.ndim != 2
        or topk_indices.shape[0] != T
        or topk_indices.shape[1] <= 0
        or not topk_indices.is_contiguous()
    ):
        return False
    if (
        req_to_token.dtype != torch.int32
        or req_to_token.ndim != 2
        or req_to_token.shape[1] < max_k
        or not req_to_token.is_contiguous()
    ):
        return False
    return all(
        t.data_ptr() % 16 == 0 for t in (q, k_codes, k_scales, v_codes, v_scales)
    )


def qsa_fp4_prefill_sm120(
    q: torch.Tensor,
    k_codes: torch.Tensor,
    k_scales: torch.Tensor,
    v_codes: torch.Tensor,
    v_scales: torch.Tensor,
    topk_indices: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    kv_lens: torch.Tensor,
    req_to_token: torch.Tensor,
    req_indices: torch.Tensor,
    q_lens: List[int],
    kv_lens_cpu: List[int],
    scale: float,
    scratch: Optional[QsaFp4PrefillSM120Scratch] = None,
    use_fp8_pv: bool = False,
    nsplit: Optional[int] = None,
) -> torch.Tensor:
    """Run SM120 in-place FP4-pool QSA sparse prefill attention.

    Parameters
    ----------
    q : bf16 [T, 16, 256] contiguous query tensor.
    k_codes, v_codes : uint8 [slots, 2, 128] packed NVFP4 E2M1 KV pool.
    k_scales, v_scales : uint8 [slots, 2, 16] UE4M3 block-16 scales for KV pool.
    topk_indices : int32 [T, K] request-relative selected key positions (-1 padded).
    cu_seqlens_q : int32 [B + 1] cumulative extend lengths.
    kv_lens : int32 [B] total sequence lengths (prefix + extend) per request.
    req_to_token : int32 [max_reqs, max_ctx] logical-to-physical KV slot table.
    req_indices : int32 [B] request pool row index per batch item.
    q_lens : host list of extend lengths per request.
    kv_lens_cpu : host list of total sequence lengths per request.
    scale : attention softmax scale (typically 1 / sqrt(256)).
    scratch : optional reusable per-device scratch buffers.
    use_fp8_pv : if True, use SM120 FP8-f16acc PV with ZenAttention rounded-P
                 denominator (~3.2-3.9x speedup, ~0.7-1.2% rel L2 error);
                 if False, use Exact-V FP16 PV (~2.5-3.4x speedup, ~0.3% rel L2 error).
    nsplit : optional explicit split-K factor; auto-selected from SM count when None.

    Returns
    -------
    bf16 [T, 16, 256] sparse attention output.
    """
    if scratch is None:
        scratch = QsaFp4PrefillSM120Scratch(q.device)
    T = q.shape[0]
    max_k = max(kv_lens_cpu)
    topk = topk_indices.shape[1]
    direct = T <= DIRECT_MAX_ROWS and min(topk, max_k) <= DIRECT_MAX_KEYS
    n_tiles = sum(_cdiv(ql, G) for ql in q_lens)
    nb = _cdiv(max_k, BLK)
    ucap = ((min(nb, MAX_UCAP) + 3) // 4) * 4
    if nsplit is None:
        nsplit = 1 if direct else _choose_nsplit(n_tiles, scratch.num_sms)

    if not direct:
        scratch.ensure(n_tiles, nb, ucap, nsplit)

    out = torch.empty_like(q)
    cu_q_i32 = cu_seqlens_q.to(torch.int32).contiguous()
    kv_lens_i32 = kv_lens.to(torch.int32).contiguous()
    req_idx_i32 = req_indices.to(torch.int32).contiguous()

    mod = _jit_qsa_fp4_prefill_sm120_module()
    mod.run(
        q,
        k_codes,
        k_scales,
        v_codes,
        v_scales,
        topk_indices,
        cu_q_i32,
        kv_lens_i32,
        req_to_token,
        req_idx_i32,
        out,
        scratch.bitmap,
        scratch.uid,
        scratch.umask,
        scratch.ucnt,
        scratch.tinfo,
        scratch.counter,
        scratch.part_acc if nsplit > 1 else scratch.empty_f32,
        scratch.part_ml if nsplit > 1 else scratch.empty_f32,
        n_tiles,
        nb,
        ucap,
        WIDE_BLOCKS,
        nsplit,
        float(scale * LOG2E),
        direct,
        bool(use_fp8_pv),
    )
    return out
