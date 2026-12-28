"""Shared-expert gate/add with the eager BF16 rounding boundaries."""

import torch
import triton
import triton.language as tl


# Flat loads suit the three-tensor shared-add path. Keep BF16 product rounding.
@triton.jit(do_not_specialize=["M"])
def _sigmoid_gate_mul_add_bf16_kernel(S, G, Y, M, D: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    mask = i < M * D
    gate = tl.load(G + i // D, mask, 0).to(tl.float32)
    gate = tl.sigmoid(gate).to(tl.bfloat16).to(tl.float32)
    shared = tl.load(S + i, mask, 0).to(tl.float32)
    product = (shared * gate).to(tl.bfloat16).to(tl.float32)
    main = tl.load(Y + i, mask, 0).to(tl.float32)
    tl.store(Y + i, main + product, mask)


def _disjoint(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Contiguous views on one device occupy half-open byte intervals."""
    start, other = a.data_ptr(), b.data_ptr()
    return start + a.nbytes <= other or other + b.nbytes <= start


def sigmoid_gate_mul_add_bf16(
    main: torch.Tensor, shared: torch.Tensor, gate: torch.Tensor
) -> torch.Tensor:
    """Gate shared output and add to main in place, retaining BF16 roundings.

    Covers contiguous BF16 [M, D] main/shared and precomputed [M, 1] gate
    tensors on PPU. Overlapping output/input storage
    and other unsupported inputs use eager torch.
    Unlike elementwise.sigmoid_gate_mul_broadcast, both the sigmoid and
    product round to BF16 before adding. fused_gate_sigmoid_mul_add instead
    computes the gate from hidden states and a weight and retains FP32 through
    its product/add, so it is not interchangeable with this contract.
    """
    supported = (
        not torch.compiler.is_compiling()
        and shared.ndim == 2
        and main.shape == shared.shape
        and gate.shape == (shared.shape[0], 1)
        and main.device == shared.device == gate.device
        and shared.is_cuda
        and main.dtype == shared.dtype == gate.dtype == torch.bfloat16
        and main.is_contiguous()
        and shared.is_contiguous()
        and gate.is_contiguous()
        and _disjoint(main, shared)
        and _disjoint(main, gate)
    )
    if not supported:
        return main.add_(torch.sigmoid(gate) * shared)
    if shared.numel():
        _sigmoid_gate_mul_add_bf16_kernel[(triton.cdiv(shared.numel(), 1024),)](
            shared,
            gate,
            main,
            shared.shape[0],
            shared.shape[1],
            1024,
            num_warps=4,
            enable_fp_fusion=False,
        )
    return main
