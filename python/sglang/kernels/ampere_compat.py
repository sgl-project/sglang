"""Ampere (SM80/SM86) compatibility helpers for the Inkling-2 kernels.

Installed as `sglang/kernels/ampere_compat.py`. Inkling-2's kernels were written for SM90+. This
module holds the three things they need on pre-Hopper GPUs:

* IS_SM8X: True on compute capability < 9.0 (resolved once per process).
* PDL (programmatic dependent launch): `griddepcontrol` is rejected by ptxas below sm_90, so the
  Triton builtins `gdc_wait` / `gdc_launch_dependents` are replaced by no-op JIT functions.
  Without PDL the launches simply serialize, which is always correct.
* E4M3: Ampere has no hardware FP32 -> FP8(E4M3) conversion (it needs SM89), so Triton's
  `.to(tl.float8e4nv)` fails to compile. `round_e4m3` rounds an FP32 value onto the E4M3FN grid
  in software (round-to-nearest-even, subnormals, saturation at 448).

Import this module before any Inkling-2 Triton kernel is compiled.
"""

import os

import torch
import triton
import triton.language as tl
import triton.language.extra.cuda as _triton_cuda
from triton.language.extra import libdevice


def _capability() -> tuple:
    if not torch.cuda.is_available():
        return (9, 0)
    return tuple(torch.cuda.get_device_capability())


IS_SM8X = _capability()[0] < 9
# PCIe boards without P2P (nvidia-smi topo -p2p r -> CNS) all-reduce through host memory at
# ~5 GB/s, so communication cost is proportional to bytes. Sending the MoE combine in bf16
# for prefill-sized batches halves it (the SM90 multicast path already does this above 512 tokens).
BF16_COMBINE = IS_SM8X and os.environ.get("OFL_BF16_COMBINE", "1") == "1"
# Batches with at most this many tokens keep the exact fp32 combine (decode steps are below it by default).
BF16_COMBINE_MIN_TOKENS = int(os.environ.get("OFL_BF16_COMBINE_MIN_TOKENS", "512"))
# Gather the (softcapped, |x| < 30) logits as int16 fixed point instead of fp32: half the bytes over the host-memory transport.
LOGITS_INT16 = IS_SM8X and os.environ.get("OFL_LOGITS_INT16", "1") == "1"

# Compile-time switch read by the JIT helpers below (a module-level constexpr). The hardware
# FP32 -> E4M3 conversion exists from SM89 (Ada), not on SM80/SM86.
SOFT_E4M3 = tl.constexpr(_capability() < (8, 9))


@triton.jit
def _gdc_noop():
    pass


if IS_SM8X:
    _triton_cuda.gdc_wait = _gdc_noop
    _triton_cuda.gdc_launch_dependents = _gdc_noop


@triton.jit
def round_e4m3(x):
    """FP32 -> nearest E4M3FN value (as FP32). Bit-identical to cvt.rn.satfinite.e4m3."""
    v = x.to(tl.float32)
    a = tl.abs(v)
    exp = ((a.to(tl.int32, bitcast=True) >> 23) & 0xFF) - 127
    exp = tl.maximum(exp, -6)  # E4M3 subnormals share the 2^-6 binade
    quantum = ((exp - 3 + 127) << 23).to(tl.float32, bitcast=True)  # 3 mantissa bits
    r = libdevice.rint(a / quantum) * quantum
    r = tl.minimum(r, 448.0)
    return tl.where(v < 0, -r, r)


@triton.jit
def e4m3(x):
    """x as an FP8 E4M3 tensor (SM89+), or as E4M3-rounded FP32 where there is no conversion."""
    if SOFT_E4M3:
        return round_e4m3(x)
    else:
        return x.to(tl.float8e4nv)


@triton.jit
def e4m3_f32(x):
    """x rounded to E4M3 and widened back to FP32."""
    if SOFT_E4M3:
        return round_e4m3(x)
    else:
        return x.to(tl.float8e4nv).to(tl.float32)
