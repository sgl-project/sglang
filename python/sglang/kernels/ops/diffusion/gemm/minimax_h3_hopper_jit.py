# SPDX-License-Identifier: Apache-2.0
"""BF16 MiniMax-H3 projections for Hopper, with the original rounding points.

H3 Image uses a 5376-wide input with 56 128-wide heads and a 14336-wide
MLP. Compare against the rounded eager chain on the first use of each
shape. The CUDA kernels require contiguous aligned tensors and full channel
groups. Token tails are supported.
"""

import functools

import torch


@functools.cache
def _module(device):
    from sglang.kernels.jit.utils import load_jit
    from sglang.kernels.ops.activation.activation import (
        silu_and_mul_with_activation_rounding_,
    )

    module = load_jit(
        "minimax_h3_hopper",
        cuda_files=["diffusion/minimax_h3_hopper.cuh"],
        cuda_wrappers=[
            ("swiglu", "sglang::h3::hopper::swiglu"),
            ("qkv", "sglang::h3::hopper::qkv"),
            ("table", "sglang::h3::hopper::table"),
        ],
        extra_dependencies=["cutlass"],
        cuda_arch_policy="specific",
        extra_ldflags=["-lcuda"],
    )
    # A live projection can miss a SiLU rounding boundary. Check every
    # finite BF16 argument with a unit multiplier once on this device.
    gate = torch.arange(65536, device=device, dtype=torch.int32).to(torch.int16)
    gate = gate.view(torch.bfloat16)
    packed = torch.cat((gate, torch.ones_like(gate))).view(1, -1)
    expected = silu_and_mul_with_activation_rounding_(packed).flatten()
    actual = torch.empty_like(gate)
    module.table(actual)
    matches = actual.view(torch.int16) == expected.view(torch.int16)
    if not (matches | ~gate.isfinite()).all().item():
        raise RuntimeError("H3 SwiGLU does not match BF16 SiLU rounding")
    return module, torch.cuda.get_device_properties(device).multi_processor_count


def minimax_h3_hopper_swiglu(x, weight):
    module, sms = _module(x.device)
    out = x.new_empty((x.shape[0], weight.shape[0] // 2))
    module.swiglu(x, weight, out, sms)
    return out


def minimax_h3_hopper_qkv(x, weight, qw, kw, cache, positions, eps):
    module, sms = _module(x.device)
    out = x.new_empty((x.shape[0], weight.shape[0]))
    module.qkv(x, weight, out, sms, qw, kw, cache, positions, eps)
    return out
