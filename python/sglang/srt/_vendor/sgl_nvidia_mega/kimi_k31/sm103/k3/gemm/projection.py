# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Split-K projection on the FlashInfer CuTe core vendored in ``splitk.py`` (with an
evict_first weight TMA; policies map padded rows to (M tile, N tile, split K,
stages); attention owns live slot masks)."""

import logging
import os
from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream, make_fake_tensor

from ..common.host import architecture
from ..common.host import stream as current_stream
from ..common.host import tensor_maps, to_cute
from .splitk import SplitKGemm, SplitKTactic


def matrix_view(tensor, *, output=False):
    """Keep packed row pitches and FlashInfer's singleton-safe dynamic major axis."""
    rows, cols = tensor.shape
    shape = (cols, rows, 1) if output else (rows, cols, 1)
    stride = (1, tensor.stride(0), 0) if output else (tensor.stride(0), 1, 0)
    result = to_cute(tensor.as_strided(shape, stride))
    return result.mark_layout_dynamic(leading_dim=0 if output else 1)


# Packed attention input projections (TP8: MLA K3.1 [3776, 7168], K3 [3648, 7168]; KDA
# [6288, 7168]): (M tile, N tile, split K, stages) per batch of rows, from GB300 sweeps.
# The fallback is the tactic of up to 8 rows (one N8 tile); a batch wider than every entry
# rereads the weights once per 8 rows, so it is logged once per (kind, batch) until a sweep adds it.
GB300_TACTICS = {
    "mla": {
        1: (64, 8, 1, 12),
        64: (64, 64, 2, 5),
        32: (64, 32, 2, 8),
        16: (64, 16, 2, 10),
    },
    "kda": {64: (64, 64, 1, 6), 32: (128, 32, 2, 5), 16: (128, 16, 2, 6)},
}
GB300_FALLBACK = {"mla": (64, 8, 4, 8), "kda": (128, 8, 2, 6)}
FALLBACK_MAX_ROWS = 8
_FALLBACK_LOGGED: set = set()


def _gb300_tactic(kind, batch):
    tactic = GB300_TACTICS[kind].get(batch)
    if tactic is not None:
        return tactic
    if batch > FALLBACK_MAX_ROWS and (kind, batch) not in _FALLBACK_LOGGED:
        _FALLBACK_LOGGED.add((kind, batch))
        logger.warning(
            "NVIDIA megakernel: no %s projection tactic for B%d; using the %d-row tactic %s, "
            "which rereads the weights per 8 rows",
            kind,
            batch,
            FALLBACK_MAX_ROWS,
            GB300_FALLBACK[kind],
        )
    return GB300_FALLBACK[kind]


# GB300 (SM103) TP16 overrides keyed by (kind, per-rank rows, batch), from a projection sweep
# on GB300 (cold L2), both bitwise vs the default tactic (same split K: only the M tile and
# stages change) and faster: MLA B8 (64, 8, 4, 8) 188 CTAs -> (128, 8, 4, 6) 96 CTAs; KDA B8
# (128, 8, 2, 6) 52 CTAs -> (64, 8, 2, 12) 102 CTAs.
# MLA rows: 3008 where the in-proj carries
# the index-K rows (kimi_k31 spec / dsa_spec pass ``pitch``); 2880 on the K3.1 verify path (verify_spec leaves
# build_resources' default ``packed_mla_pitch``: [qkv-a | gate], index-K is separate).
# 2880 shares 3008's split K (bitwise by construction); its time is projected from 3008, not measured.
SM103_TP16_TACTICS = {
    ("mla", 3008, 8): (128, 8, 4, 6),
    ("mla", 2880, 8): (128, 8, 4, 6),
    ("kda", 3208, 8): (64, 8, 2, 12),
}
# The K3.1 sparse verify's folded projection ([qkv-a | gate | wk | weights_proj | pad], verify_binding.
# folded_index_layout) takes its unfolded pitch's tactic: same M tile and split K, so the [qkv-a | gate] columns are
# bitwise those of the unfolded projection (split-K reduction order is per output column).
_FOLDED_PITCHES = {3648: 3840, 2880: 3072}
SM103_TP16_TACTICS.update(
    {
        (kind, _FOLDED_PITCHES[rows], batch): tactic
        for (kind, rows, batch), tactic in tuple(SM103_TP16_TACTICS.items())
        if kind == "mla" and rows in _FOLDED_PITCHES
    }
)
# GB300 (SM103) TP8 overrides keyed by (kind, per-rank rows, batch rows) for the Q8 Breq 3/5/6/7 widths, from a TP8
# projection sweep (cold L2, the projection kernel gate): the N8 fallback rereads the weights per 8 rows
# and was 2.2-4.2x slower. Not bitwise vs the fallback (split K differs).
SM103_TP8_TACTICS = {
    ("mla", 3648, 24): (64, 24, 2, 9),
    ("mla", 3648, 40): (64, 40, 2, 8),
    ("mla", 3648, 48): (64, 48, 2, 7),
    ("mla", 3648, 56): (64, 56, 2, 7),
    ("kda", 6288, 24): (64, 24, 1, 10),
    ("kda", 6288, 40): (64, 40, 1, 8),
    ("kda", 6288, 48): (64, 48, 1, 8),
    ("kda", 6288, 56): (64, 64, 1, 7),
}
SM103_TP8_TACTICS.update(
    {
        (kind, _FOLDED_PITCHES[rows], batch): tactic
        for (kind, rows, batch), tactic in tuple(SM103_TP8_TACTICS.items())
        if kind == "mla" and rows in _FOLDED_PITCHES
    }
)
_SM103_TP16_LOGGED: set = set()
logger = logging.getLogger(__name__)


def projection_tactic(kind, batch, device, rows=None):
    """The split-K tactic of the packed ``kind`` ("mla" / "kda") projection at ``batch``
    (``rows``: the per-rank pitch, for the shape-keyed SM103 entries)."""
    capability = torch.cuda.get_device_capability(device)
    sm103 = (SM103_TP8_TACTICS, SM103_TP16_TACTICS) if capability == (10, 3) else ()
    wider = [b for table in sm103 for k, r, b in table if (k, r) == (kind, rows)]
    wider = [b for b in wider + list(GB300_TACTICS[kind]) if b >= batch]
    # A batch wider than the fallback's 8 rows with no entry runs the next wider entry's
    # single N tile (SplitKGemm predicates the tile's extra rows), not 8-row tiles that reread
    # the weights; GB300 TP8 Q5 (rows 10-35) served this way.
    if batch > FALLBACK_MAX_ROWS and wider:
        batch = min(wider)
    if sm103:
        tactic = SM103_TP8_TACTICS.get((kind, rows, batch))
        if tactic is not None:
            return tactic
        tactic = SM103_TP16_TACTICS.get((kind, rows, batch))
        if tactic is not None:
            if (
                kind,
                rows,
                batch,
            ) not in _SM103_TP16_LOGGED:  # once per process, not per layer
                _SM103_TP16_LOGGED.add((kind, rows, batch))
                logger.info(
                    "NVIDIA megakernel: SM103 TP16 %s projection rows=%d B%d tactic %s",
                    kind,
                    rows,
                    batch,
                    tactic,
                )
            return tactic
    return _gb300_tactic(kind, batch)


@cache
def compile_projection(tactic, output_dtype, arch):
    """Code-only cache; weights, descriptors and activation pointers stay private."""

    def fake(leading, dtype=cutlass.BFloat16):
        shape = tuple(cute.sym_int() for _ in range(3))
        stride = (1, cute.sym_int(64), 0) if leading == 0 else (cute.sym_int(64), 1, 0)
        return make_fake_tensor(dtype, shape, stride, assumed_align=16)

    y = fake(0, cutlass.Float32 if output_dtype == torch.float32 else cutlass.BFloat16)
    split = SplitKTactic(*tactic)
    kernel = SplitKGemm(tactic=split)
    args = (fake(1), fake(1), y, y, cutlass.Int64(0), make_fake_stream())
    return cute.experimental.compile(kernel, *args, options=f"--gpu-arch={arch}")


def weight_map(weight, rows):
    """Device TMA map of ``weight`` [N, K] (row pitch kept): box {64, rows}, SW128."""
    types = cuda.CUtensorMapDataType
    dtype = {
        torch.bfloat16: types.CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
        torch.float16: types.CU_TENSOR_MAP_DATA_TYPE_FLOAT16,
    }[weight.dtype]
    swizzle = cuda.CUtensorMapSwizzle.CU_TENSOR_MAP_SWIZZLE_128B
    l2 = cuda.CUtensorMapL2promotion.CU_TENSOR_MAP_L2_PROMOTION_L2_256B
    n, k = weight.shape
    pitch = weight.stride(0) * weight.element_size()
    spec = (weight.data_ptr(), dtype, (k, n), (pitch,), (64, rows), swizzle, l2)
    return tensor_maps([spec], weight.device)


# Opt-in (SGLANG_NVIDIA_MEGAKERNEL_CPASYNC_SPLITK=1): the verify's MLA [qkv-a | gate (| wk | weights_proj)] and KDA
# in_proj projections at <= CPASYNC rows run the cp.async warp split-K GEMM (cpasync_splitk.py: one CTA per SM, up to
# 192 KB of weights per SM staged before the PDL wait, the rest prefetched to L2) instead of SplitKGemm. GB300
# microbench (after AttnRes ends, cold L2): MLA 3840 9.3-10.2 -> 5.8-7.0 us at 1-8 rows; KDA 6288 12.8 -> 9.1-10.3 us at
# 1-5 rows. In serving the MLA projection does end 3.3 us earlier after AttnRes, but the staging slows AttnRes itself
# (+0.9 us before MLA, +1.7 us before KDA layers) and the KDA in_proj stays HBM-bound, so the step does not improve
# (K4 b=1 +0.2 ms, K7 b=1 +0.03 ms vs SplitKGemm): off by default. Not bitwise vs SplitKGemm (another FP32 summation
# order; one BF16 rounding). "2" (co-scheduled): AttnRes prefers a 100 % shared-memory carveout so every GEMM CTA can
# start beside it (microbench: KDA at 8 rows 13.1 -> 10.6 us); KDA then runs it up to 8 rows, no late CTAs.
_CPASYNC_MODE = os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_CPASYNC_SPLITK", "0")
CPASYNC = _CPASYNC_MODE != "0"
CPASYNC_COSCHEDULE = _CPASYNC_MODE == "2"
CPASYNC_ROWS = {"mla": 8, "kda": 8 if CPASYNC_COSCHEDULE else 5}
# Development knobs for the in-engine A/B: KDA row cap (0 = KDA keeps SplitKGemm), weight ring units staged before the
# wait (4-6 x 32 KB per SM) and the L2 prefetch of the rest (in the engine both also load HBM while AttnRes runs).
if "SGLANG_NVIDIA_MEGAKERNEL_CPASYNC_KDA_ROWS" in os.environ:
    CPASYNC_ROWS["kda"] = int(os.environ["SGLANG_NVIDIA_MEGAKERNEL_CPASYNC_KDA_ROWS"])
CPASYNC_RING = int(os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_CPASYNC_RING", "6"))
CPASYNC_L2_PREFETCH = os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_CPASYNC_L2PF", "1") != "0"
# AttnRes runs one 7-CTA cluster per row; without the carveout, the CTAs the scheduler places on its SMs start after it,
# so the last 7 x rows CTAs take half a share of the weight rows.
CPASYNC_LATE_CTAS_PER_ROW = 0 if CPASYNC_COSCHEDULE else 7
CPASYNC_LATE_WEIGHT = 4
_CPASYNC_LOGGED: set = set()


class PreparedProjection:
    """Split-K projection with a per-batch tactic table and caller-owned outputs."""

    def __init__(self, weight, policies, *, output_dtype=torch.bfloat16, cpasync=None):
        if weight.dim() != 2 or weight.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError(
                f"projection weight must be a BF16/FP16 [N, K] matrix, got "
                f"{tuple(weight.shape)} {weight.dtype}"
            )
        pitch = weight.stride(0) * weight.element_size()
        if weight.stride(1) != 1 or pitch % 16 or weight.data_ptr() % 16:
            raise ValueError(
                "projection weight rows need unit stride and a 16 B TMA pitch"
            )
        if output_dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"unsupported projection output dtype {output_dtype}")
        self.weight, self.device = weight, weight.device
        self.output_dtype, self.policies = output_dtype, dict(policies)
        self.weight_view = matrix_view(weight)
        self.kernels, self.extra, self.maps = {}, {}, {}
        # ``cpasync``: "mla" / "kda" (the verify projections that opt in) or None
        self.cpasync, self.cpasync_rows = None, 0
        if (
            cpasync in CPASYNC_ROWS
            and CPASYNC
            and output_dtype == torch.bfloat16
            and weight.dtype == torch.bfloat16
            and weight.shape[1] == 7168
            and torch.cuda.get_device_capability(weight.device) == (10, 3)
        ):
            self.cpasync_kind, self.cpasync_rows = cpasync, CPASYNC_ROWS[cpasync]
            if self.cpasync_rows <= 0:
                self.cpasync_rows = 0

    def prepare(self):
        arch, dtype = architecture(self.device), self.output_dtype
        with torch.accelerator.device_index(self.device.index):
            for batch, tactic in self.policies.items():
                code = compile_projection(tactic, dtype, arch)
                self.kernels[batch] = code
                self.extra[batch] = self.weight_map(tactic[0])
            if self.cpasync_rows and any(b <= self.cpasync_rows for b in self.policies):
                from .cpasync_splitk import CpAsyncSplitK

                self.cpasync = CpAsyncSplitK(
                    self.weight,
                    ring=CPASYNC_RING,
                    l2_prefetch=CPASYNC_L2_PREFETCH,
                    late_weight=CPASYNC_LATE_WEIGHT,
                )
                # JIT load and kernel attributes before any graph capture
                for batch in sorted(b for b in self.policies if b <= self.cpasync_rows):
                    x = torch.zeros((batch, self.weight.shape[1]), dtype=torch.bfloat16, device=self.device)
                    out = torch.empty((batch, self.weight.shape[0]), dtype=torch.bfloat16, device=self.device)
                    self.cpasync.run(x, out, reserve=self._cpasync_reserve(batch))
                key = (self.cpasync_kind, tuple(self.weight.shape))
                if key not in _CPASYNC_LOGGED:
                    _CPASYNC_LOGGED.add(key)
                    logger.info(
                        "NVIDIA megakernel: %s projection [%d, %d] runs the cp.async warp split-K GEMM at <= %d rows "
                        "(ring %d, L2 prefetch %s)",
                        self.cpasync_kind,
                        *self.weight.shape,
                        self.cpasync_rows,
                        CPASYNC_RING,
                        CPASYNC_L2_PREFETCH,
                    )
        return self

    def _cpasync_reserve(self, rows):
        from .cpasync_splitk import _sm_count

        return min(CPASYNC_LATE_CTAS_PER_ROW * rows, _sm_count(self.device.index) - 1)

    def weight_map(self, rows):
        """The kernel's extra argument: A's map for ``rows``-row tiles."""
        if rows not in self.maps:
            self.maps[rows] = weight_map(self.weight, rows)
        return (cutlass.Int64(self.maps[rows].data_ptr()),)

    def run(self, x, out):
        if self.cpasync is not None and x.shape[0] <= self.cpasync_rows:
            return self.cpasync.run(x, out, reserve=self._cpasync_reserve(x.shape[0]))
        y = matrix_view(out, output=True)
        b, stream = x.shape[0], current_stream(self.device)
        if b not in self.kernels or x.shape[1] != self.weight.shape[1]:
            raise ValueError(
                f"projection input {tuple(x.shape)}: prepared batches "
                f"{sorted(self.kernels)}, K {self.weight.shape[1]}"
            )
        code, extra = self.kernels[b], self.extra[b]
        code(self.weight_view, matrix_view(x), y, y, *extra, stream)
        return out
