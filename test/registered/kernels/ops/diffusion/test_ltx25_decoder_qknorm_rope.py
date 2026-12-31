"""``fused_ltx25_decoder_qknorm_rope``: Q/K RMSNorm(64) + query scale + 3D RoPE.

The fused kernel reproduces ATen's width-64 vectorized RMSNorm reduction,
rounds the normalized query to bf16 before scaling, and then applies the
LTX-2.5 decoder's fp32-table rotation. It is compared bit for bit against the
eager chain it replaces.
"""

import sys

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.jit.utils import get_ci_test_range
from sglang.kernels.ops.diffusion import (
    can_use_ltx25_decoder_qknorm_rope,
    fused_ltx25_decoder_qknorm_rope,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=40, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="replicates the NVIDIA ATen RMSNorm reduction order",
)

DIM_SPLIT = (16, 24, 24)
HEAD_DIM = 64
EPS = 1e-6
SCALE = HEAD_DIM**-0.5


def make_tables(
    frames: int, height: int, width: int
) -> tuple[tuple[torch.Tensor, torch.Tensor], ...]:
    tables = []
    for length, dim in zip((frames, height, width), DIM_SPLIT, strict=True):
        exponents = torch.arange(0, dim, 2, dtype=torch.float64, device="cuda") / dim
        inv_freqs = (1.0 / 10000.0**exponents).to(torch.float32)
        positions = torch.arange(length, dtype=torch.float32, device="cuda")
        angles = positions[:, None] * inv_freqs[None, :]
        tables.append((angles.cos(), angles.sin()))
    return tuple(tables)


def eager_rope(
    hidden_states: torch.Tensor,
    tables: tuple[tuple[torch.Tensor, torch.Tensor], ...],
) -> torch.Tensor:
    outputs = []
    offset = 0
    for axis, (dim, (cos, sin)) in enumerate(zip(DIM_SPLIT, tables, strict=True), 1):
        chunk = hidden_states[..., offset : offset + dim]
        pairs = chunk.reshape(*chunk.shape[:-1], dim // 2, 2)
        even = pairs[..., 0].float()
        odd = pairs[..., 1].float()
        shape = [1, 1, 1, 1, 1, dim // 2]
        shape[axis] = cos.shape[0]
        cos = cos.reshape(shape)
        sin = sin.reshape(shape)
        rotated = torch.stack([even * cos - odd * sin, even * sin + odd * cos], dim=-1)
        outputs.append(rotated.reshape(chunk.shape).to(hidden_states.dtype))
        offset += dim
    return torch.cat(outputs, dim=-1)


def eager_chain(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    tables: tuple[tuple[torch.Tensor, torch.Tensor], ...],
) -> tuple[torch.Tensor, torch.Tensor]:
    q = F.rms_norm(q, (HEAD_DIM,), q_weight, EPS) * SCALE
    k = F.rms_norm(k, (HEAD_DIM,), k_weight, EPS)
    return eager_rope(q, tables), eager_rope(k, tables)


CASES = get_ci_test_range(
    [
        (1, 3, 7, 7, 1),
        (1, 18, 17, 30, 32),
        (1, 16, 68, 96, 8),
        (1, 31, 136, 192, 4),
    ],
    [(1, 3, 7, 7, 1), (1, 31, 136, 192, 4)],
)


@pytest.mark.parametrize("batch,frames,height,width,heads", CASES)
def test_ltx25_decoder_qknorm_rope_is_bit_exact(
    batch: int, frames: int, height: int, width: int, heads: int
) -> None:
    generator = torch.Generator(device="cuda").manual_seed(42)
    q = torch.randn(
        batch,
        frames,
        height,
        width,
        heads,
        HEAD_DIM,
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    k = torch.randn_like(q)
    q_weight = (1.0 + 0.1 * torch.randn(HEAD_DIM, device="cuda")).to(torch.bfloat16)
    k_weight = (1.0 + 0.1 * torch.randn(HEAD_DIM, device="cuda")).to(torch.bfloat16)
    tables = make_tables(frames, height, width)

    q_out, k_out = fused_ltx25_decoder_qknorm_rope(
        q,
        k,
        q_weight,
        k_weight,
        *tables[0],
        *tables[1],
        *tables[2],
        DIM_SPLIT[0],
        DIM_SPLIT[1],
        EPS,
        SCALE,
    )

    q_ref, k_ref = eager_chain(q, k, q_weight, k_weight, tables)
    assert torch.equal(q_out.view(torch.int16), q_ref.view(torch.int16))
    assert torch.equal(k_out.view(torch.int16), k_ref.view(torch.int16))
    assert q_out.data_ptr() not in (q.data_ptr(), k.data_ptr())
    assert k_out.data_ptr() not in (q.data_ptr(), k.data_ptr())


def test_can_use_ltx25_decoder_qknorm_rope_rejects_unsupported_inputs() -> None:
    generator = torch.Generator(device="cuda").manual_seed(0)
    q = torch.randn(
        1,
        4,
        6,
        8,
        2,
        HEAD_DIM,
        dtype=torch.bfloat16,
        device="cuda",
        generator=generator,
    )
    k = torch.randn_like(q)
    q_weight = torch.ones(HEAD_DIM, dtype=torch.bfloat16, device="cuda")
    k_weight = torch.ones_like(q_weight)
    tables = make_tables(4, 6, 8)
    flat_tables = (*tables[0], *tables[1], *tables[2])
    args = (q, k, q_weight, k_weight, *flat_tables, DIM_SPLIT[0], DIM_SPLIT[1])
    assert can_use_ltx25_decoder_qknorm_rope(*args)

    assert not can_use_ltx25_decoder_qknorm_rope(
        q.float(),
        k.float(),
        q_weight,
        k_weight,
        *flat_tables,
        DIM_SPLIT[0],
        DIM_SPLIT[1],
    )
    assert not can_use_ltx25_decoder_qknorm_rope(
        q.transpose(2, 3),
        k.transpose(2, 3),
        q_weight,
        k_weight,
        *flat_tables,
        DIM_SPLIT[0],
        DIM_SPLIT[1],
    )
    bad_head_dim = torch.randn(1, 4, 6, 8, 2, 32, dtype=torch.bfloat16, device="cuda")
    assert not can_use_ltx25_decoder_qknorm_rope(
        bad_head_dim,
        bad_head_dim,
        q_weight[:32],
        k_weight[:32],
        *flat_tables,
        DIM_SPLIT[0],
        DIM_SPLIT[1],
    )
    bad_weight = torch.ones(32, dtype=torch.bfloat16, device="cuda")
    assert not can_use_ltx25_decoder_qknorm_rope(
        q, k, bad_weight, bad_weight, *flat_tables, DIM_SPLIT[0], DIM_SPLIT[1]
    )
    assert not can_use_ltx25_decoder_qknorm_rope(
        *args[:-2], 16, 48
    )  # W pairs would be negative (16/2 + 48/2 > 32)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
