"""Per-row int8 quantization of the int_exact recipe (quantization="int_exact").

Coverage: any float dtype, rows up to the Triton block limit; ROCm (CUDA not yet verified).
"""

from typing import Tuple

import torch
import triton
import triton.language as tl

from sglang.kernels.numerics import int8_codes, int8_row_scale


@triton.jit
def _int_exact_quant8_kernel(X, Q, S, K, stride, P: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)  # row * K can pass 2^31 in long prefills
    c = tl.arange(0, P)
    m = c < K
    x = tl.load(X + row * stride + c, mask=m, other=0.0).to(tl.float32)
    s = int8_row_scale(x)
    tl.store(Q + row * K + c, int8_codes(x, s), mask=m)
    tl.store(S + row, s)


def int_exact_quant8(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rows of ``x`` [..., K] -> (int8 codes [R, K], fp32 scales [R]); scale = amax / 127,
    codes rounded half to even. The same bits on any device and for any batch."""
    x2 = x.reshape(-1, x.shape[-1])
    if x2.stride(-1) != 1:
        x2 = x2.contiguous()
    R, K = x2.shape
    q = torch.empty(R, K, dtype=torch.int8, device=x.device)
    s = torch.empty(R, dtype=torch.float32, device=x.device)
    if R:
        _int_exact_quant8_kernel[(R,)](
            x2,
            q,
            s,
            K,
            x2.stride(0),
            P=triton.next_power_of_2(K),
            enable_fp_fusion=False,
        )
    return q, s
