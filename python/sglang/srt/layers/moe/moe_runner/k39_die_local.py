"""Die-local decode MoE (SGLANG_K39_MOE_DIE_LOCAL=1, default off).

Rubin has two locality domains (LDs, one per die). At load, each 512-expert NVFP4 MoE weight tensor (w13, w2 and
their block scales, trtllm-gen layout, expert dim outermost) is copied into one VMM range whose first half (experts
0-255) is backed by LD 0 memory and second half (256-511) by LD 1, so the full tensor stays one contiguous view
(prefill and every non-split path read it as before). Two green contexts hold each LD's SMs (coscheduled 2).
In decode, q38_fused_routing builds per-half metadata on the whole card and the two halves' FC1+FC2 DA bodies
run on the two green streams, each reading only its own die's experts (fork / join, graph capturable). Every (token,
expert) GEMM2 row is the same kernel on the same bytes, and the finalize is unchanged, so outputs are bitwise equal.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("SGLANG_K39_MOE_DIE_LOCAL", "0") == "1"
# Smallest row count (tokens) that takes the die-local split; below it the stock MoE reads the die-placed weights.
# Default 33 keeps the original 33-512 range; 1 splits at every decode bucket (the cluster routing kernel then
# also builds the split metadata at 1-32 rows).
SPLIT_MIN_ROWS = int(os.environ.get("SGLANG_K39_SPLIT_MIN_ROWS", "33"))
_COSCHED = int(os.environ.get("SGLANG_K39_LD_COSCHED", "2"))
NUM_EXPERTS = 512
HALF = NUM_EXPERTS // 2
_TENSORS = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")

_SRC = r'''
#include <cuda.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <vector>
#include <cstring>
#define DRV_CHECK(x) do { CUresult _r = (x); if (_r != CUDA_SUCCESS) { const char* m = nullptr; cuGetErrorString(_r, &m); TORCH_CHECK(false, #x, " failed: ", m ? m : "?"); } } while (0)
// One VA range of n bytes: [0, c0) on LD 0, [c0, c0 + c1) on LD 1, c0 = n/2 rounded up to the granularity.
std::vector<int64_t> ld_alloc2(int64_t n) {
  CUdevice dev; DRV_CHECK(cuDeviceGet(&dev, at::cuda::current_device()));
  CUmemAllocationProp prop = {};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN;
  prop.location.localized.deviceId = (unsigned char)dev;
  prop.location.localized.localityDomainId = 0;
  size_t gran = 0; DRV_CHECK(cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
  size_t half = ((size_t)n / 2 + gran - 1) / gran * gran;
  size_t tot = ((size_t)n + gran - 1) / gran * gran;
  if (tot < half + gran) tot = half + gran;
  size_t sz[2] = {half, tot - half};
  CUdeviceptr base = 0; DRV_CHECK(cuMemAddressReserve(&base, tot, 0, 0, 0));
  size_t off = 0;
  for (int i = 0; i < 2; ++i) {
    CUmemGenericAllocationHandle hd; prop.location.localized.localityDomainId = (unsigned char)i;
    DRV_CHECK(cuMemCreate(&hd, sz[i], &prop, 0)); DRV_CHECK(cuMemMap(base + off, sz[i], 0, hd, 0));
    DRV_CHECK(cuMemRelease(hd)); off += sz[i];
  }
  CUmemAccessDesc acc = {}; acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE; acc.location.id = (int)dev;
  acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE; DRV_CHECK(cuMemSetAccess(base, tot, &acc, 1));
  int o0 = -9, o1 = -9;
  cuPointerGetAttribute(&o0, CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL, base);
  cuPointerGetAttribute(&o1, CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL, base + half);
  return {(int64_t)base, (int64_t)sz[0], (int64_t)sz[1], o0, o1, (int64_t)gran};
}
torch::Tensor from_ptr(int64_t ptr, int64_t nbytes) {
  auto opt = torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCUDA, at::cuda::current_device());
  return torch::from_blob((void*)ptr, {nbytes}, [](void*) {}, opt);
}
static std::vector<CUgreenCtx> g_ctx;
static std::vector<CUstream> g_st;
// One green context per LD (coscheduled cos SMs); returns {stream0, stream1, nsm0, nsm1}.
std::vector<int64_t> ld_green(int64_t cos) {
  CUdevice dev; DRV_CHECK(cuDeviceGet(&dev, at::cuda::current_device()));
  CUdevResource sms; DRV_CHECK(cuDeviceGetDevResource(dev, &sms, CU_DEV_RESOURCE_TYPE_SM));
  CUdevResource parts[2]; CUdevResource rem;
  CU_DEV_SM_RESOURCE_GROUP_PARAMS prm[2]; memset(prm, 0, sizeof(prm));
  for (int i = 0; i < 2; ++i) { prm[i].smCount = 0; prm[i].coscheduledSmCount = (unsigned)cos;
    prm[i].flags = CU_DEV_SM_RESOURCE_GROUP_LOCALITY_DOMAIN_ID; prm[i].localityDomainId = i; }
  DRV_CHECK(cuDevSmResourceSplit(parts, 2, &sms, &rem, 0, prm));
  std::vector<int64_t> r(4, 0);
  for (int i = 0; i < 2; ++i) {
    CUdevResourceDesc desc; DRV_CHECK(cuDevResourceGenerateDesc(&desc, &parts[i], 1));
    CUgreenCtx g; DRV_CHECK(cuGreenCtxCreate(&g, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM));
    CUstream st; DRV_CHECK(cuGreenCtxStreamCreate(&st, g, CU_STREAM_NON_BLOCKING, 0));
    g_ctx.push_back(g); g_st.push_back(st); r[i] = (int64_t)st; r[2 + i] = parts[i].sm.smCount;
  }
  return r;
}
'''
_CPP = ("std::vector<int64_t> ld_alloc2(int64_t);\ntorch::Tensor from_ptr(int64_t, int64_t);\n"
        "std::vector<int64_t> ld_green(int64_t);")

_ext = None
_streams: Optional[list] = None
_placed: set[int] = set()
_keep: list = []
_bytes = [0, 0]


def _module():
    global _ext
    if _ext is None:
        from torch.utils.cpp_extension import load_inline

        _ext = load_inline("k39_die_local", cpp_sources=_CPP, cuda_sources=_SRC, functions=["ld_alloc2", "from_ptr", "ld_green"],
                           extra_cuda_cflags=["-O3"], extra_ldflags=["-lcuda"], verbose=False)
    return _ext


def streams() -> list:
    """The two per-LD green-context streams (created once, before any graph capture)."""
    global _streams
    if _streams is None:
        r = _module().ld_green(_COSCHED)
        _streams = [torch.cuda.ExternalStream(int(r[0])), torch.cuda.ExternalStream(int(r[1]))]
        logger.info("K39 die-local MoE: green contexts per LD with %d / %d SMs (coscheduled %d)", r[2], r[3], _COSCHED)
    return _streams


def is_placed(w13: torch.Tensor) -> bool:
    return w13.data_ptr() in _placed


def place_moe_layer(layer) -> bool:
    """Move this layer's routed-expert weights into LD-split VMM ranges (expert halves on their dies). In place of the
    parameters' storage; shapes, dtypes and bytes unchanged."""
    if getattr(layer, "num_local_experts", None) != NUM_EXPERTS or getattr(layer, "num_experts", None) != NUM_EXPERTS:
        return False
    params = [getattr(layer, n) for n in _TENSORS]
    if any(p.shape[0] != NUM_EXPERTS or not p.is_contiguous() for p in params):
        logger.warning("K39 die-local MoE: layer %s not placed (layout)", getattr(layer, "layer_id", "?"))
        return False
    mod = _module()
    for p in params:
        t = p.data
        n = t.numel() * t.element_size()
        base, c0, c1, o0, o1, gran = mod.ld_alloc2(n)
        if (o0, o1) != (0, 1):
            raise RuntimeError(f"K39 die-local MoE: LD ordinals {o0}/{o1}")
        dst = mod.from_ptr(base, n)
        dst.copy_(t.view(torch.uint8).reshape(-1))
        _keep.append((base, dst))
        _bytes[0] += c0
        _bytes[1] += c1
        p.data = dst.view(t.dtype).view(t.shape)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    _placed.add(layer.w13_weight.data_ptr())
    streams()
    if len(_placed) == 1:
        logger.info("K39 die-local MoE: expert weights 0-255 on LD 0, 256-511 on LD 1 (VMM, granularity %d)", gran)
    return True


def placed_summary() -> str:
    return f"{len(_placed)} MoE layers, {_bytes[0] / 2**30:.2f} / {_bytes[1] / 2**30:.2f} GiB on LD 0 / 1"


# Prefill (CuTe-DSL MoE, nvfp4_cute_prefill_trtllm): its tiles run in expert order, so with die-placed weights all live
# tiles read one die. Sorting on pi(e) = 2 * (e % 256) + e // 256 alternates the dies tile by tile; the tile -> expert
# map is then mapped back. Rows and their arithmetic are unchanged (outputs bitwise equal); SGLANG_K39_PF_INTERLEAVE.
PF_INTERLEAVE = os.environ.get("SGLANG_K39_PF_INTERLEAVE", "1") == "1"

import triton  # noqa: E402
import triton.language as tl  # noqa: E402


@triton.jit
def _interleave_kernel(src, dst, n, INVERSE: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    e = tl.load(src + offs, mask=mask, other=0)
    if INVERSE:
        r = (e >> 1) | ((e & 1) << 8)
    else:
        r = ((e & 255) << 1) | (e >> 8)
    tl.store(dst + offs, tl.where(e >= 0, r, e), mask=mask)


def interleave_ids(ids: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(ids)
    n = ids.numel()
    _interleave_kernel[(triton.cdiv(n, 1024),)](ids, out, n, INVERSE=False, BLOCK=1024)
    return out


def deinterleave_(tile_to_expert: torch.Tensor) -> torch.Tensor:
    n = tile_to_expert.numel()
    _interleave_kernel[(triton.cdiv(n, 1024),)](tile_to_expert, tile_to_expert, n, INVERSE=True, BLOCK=1024)
    return tile_to_expert
