"""expert_gemm's tiles on a simulated gfx942: the launch it selects for 128-aligned
expert widths, compiled offline for gfx942 (64 KB of LDS), no GPU needed."""

import sys

import pytest
import torch
import triton
import triton.language as tl
from triton.backends import backends
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from sglang.kernels.ops.moe import inkling2_experts_hip as experts_hip
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(
    "amd" not in backends, reason="Triton was built without the AMD backend"
)

# Inkling-2-Small's routing: EP8 holds 48 of 384 experts, 8 routed rows per token.
NUM_EXPERTS, NUM_LOCAL, TOP_K = 384, 48, 8
# The runtime arguments of _grouped_dequant_gemm for MXFP8; the rest are constexpr.
RUNTIME_ARGS = {
    "X": "*bf16",
    "W": "*fp8e4nv",
    "WS": "*u8",
    "Y": "*bf16",
    "Offsets": "*i32",
    "Dst2Src": "*i32",
    "Schedule": "*i32",
    "rows": "i32",
    "N": "i32",
}


class _RecordedLaunch:
    """Stands in for the JIT kernel and keeps the grid, arguments and options."""

    def __getitem__(self, grid):
        self.grid = grid
        return self

    def __call__(self, *args, **options):
        self.args, self.options = args, options


def _meta(*shape, dtype):
    return torch.empty(shape, dtype=dtype, device="meta")


# The re-tiled branch starts above 64 rows per expert, at 3,073 tokens.
@pytest.mark.parametrize(
    "tokens, out_size, width, bn",
    [
        (3072, 4480, 4608, 128),
        (3073, 4480, 4608, 128),  # gate/up of hidden 4608, intermediate 2240
        (8192, 4480, 4608, 128),
        (8192, 4480, 2304, 128),  # w2 of hidden 4480, intermediate 2304
        (3073, 4608, 4608, 256),  # a multiple of 256 keeps the gfx942 tile
    ],
)
def test_prefill_tile_divides_the_expert_width(
    monkeypatch, tokens, out_size, width, bn
):
    kernel, launch = experts_hip._grouped_dequant_gemm, _RecordedLaunch()
    monkeypatch.setattr(experts_hip, "_grouped_dequant_gemm", launch)
    monkeypatch.setattr(experts_hip, "is_gfx942_supported", lambda: True)
    monkeypatch.setattr(experts_hip, "NATIVE_CVT", tl.constexpr(False))
    rows = TOP_K * tokens
    # routing builds the schedule for default_config's block height
    route = experts_hip.Route(
        _meta(rows, dtype=torch.int32),
        _meta(NUM_LOCAL, dtype=torch.int32),
        _meta(NUM_LOCAL + 1, dtype=torch.int32),
        experts_hip.default_config(rows, NUM_EXPERTS).bm,
        _meta(rows, dtype=torch.int32),
    )
    experts_hip.expert_gemm(
        _meta(tokens, width, dtype=torch.bfloat16),
        _meta(NUM_LOCAL, out_size, width, dtype=torch.float8_e4m3fn),
        _meta(NUM_LOCAL, out_size, width // 32, dtype=torch.uint8),
        route,
        out_size,
        TOP_K,
        torch.bfloat16,
        rows,
        num_experts=NUM_EXPERTS,
    )
    launched = dict(zip(kernel.arg_names, launch.args))
    assert launched["BN"] == bn
    assert launch.grid[1] == out_size // bn

    constexprs = {k: v for k, v in launched.items() if k not in RUNTIME_ARGS}
    signature = RUNTIME_ARGS | dict.fromkeys(constexprs, "constexpr")
    attrs = {
        (i,): [["tt.divisibility", 16]]
        for i, ty in enumerate(RUNTIME_ARGS.values())
        if ty.startswith("*")
    }
    shared = triton.compile(
        ASTSource(kernel, signature, constexprs, attrs),
        target=GPUTarget("hip", "gfx942", 64),
        options=launch.options,
    ).metadata.shared
    assert shared <= 64 * 1024


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
