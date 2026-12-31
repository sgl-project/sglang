"""Inkling2's split-K linear kernels fit the LDS of every ROCm target they launch on:
compiled offline for gfx942 (64 KB) and gfx950 (160 KB), no GPU needed."""

import sys
from types import SimpleNamespace

import pytest
import torch
import triton
from triton.backends import backends
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from sglang.kernels.ops.gemm import inkling2_linear as linear
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(
    "amd" not in backends, reason="Triton was built without the AMD backend"
)

LDS_BYTES = {"gfx942": 64 * 1024, "gfx950": 160 * 1024}
K = 4608
BF16 = 2


@pytest.fixture
def arch(monkeypatch, request):
    """A simulated GPU of the parametrized arch, in Triton's default copy mode."""
    props = {"max_shared_mem": LDS_BYTES[request.param], "arch": request.param}
    utils = SimpleNamespace(get_device_properties=lambda device: props)
    monkeypatch.setattr(triton.runtime.driver, "_active", SimpleNamespace(utils=utils))
    monkeypatch.setattr(linear, "_is_hip", True)
    monkeypatch.delenv("TRITON_HIP_USE_ASYNC_COPY", raising=False)
    linear.lds_layout.cache_clear()
    linear._k_group_partials_stages.cache_clear()
    yield request.param
    linear.lds_layout.cache_clear()
    linear._k_group_partials_stages.cache_clear()


DEVICE = torch.device("cuda", 0)


def _compile_partials(arch, block_m, block_n, num_stages, n):
    signature = {"X": "*bf16", "W": "*bf16", "P": "*fp32", "M": "i32"}
    signature |= dict.fromkeys(
        ["N", "K", "SX", "SW", "BLOCK_N", "BLOCK_K", "BLOCK_M", "X2", "W2", "USE_PDL"],
        "constexpr",
    )
    constexprs = {
        "N": n,
        "K": K,
        "SX": K,
        "SW": K,
        "BLOCK_N": block_n,
        "BLOCK_K": 256,
        "BLOCK_M": block_m,
        "X2": None,
        "W2": None,
        "USE_PDL": False,
    }
    # The launcher specializes on 16-byte aligned pointers, which is what lets the
    # pipeliner stage the operand tiles in LDS; without it they stay in registers.
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(3)}
    return triton.compile(
        ASTSource(linear._linear_k_group_partials, signature, constexprs, attrs),
        target=GPUTarget("hip", arch, 64),
        options={"num_warps": 8 if block_n == 128 else 4, "num_stages": num_stages},
    ).metadata.shared


# uses_k_groups caps ROCm at 128 rows; n=4 is a 4-output weight (16x16 tiles).
@pytest.mark.parametrize("arch", list(LDS_BYTES), indirect=True)
@pytest.mark.parametrize(
    "rows, n", [(16, 384), (32, 384), (64, 384), (128, 384), (128, 4)]
)
def test_k_group_partials_fit_lds(arch, rows, n):
    block_m, block_n = linear._k_group_blocks(rows, n)
    num_stages = linear._k_group_partials_stages(block_m, block_n, 256, BF16, DEVICE)
    if arch == "gfx950":
        assert num_stages == 3
    shared = _compile_partials(arch, block_m, block_n, num_stages, n)
    assert shared <= LDS_BYTES[arch], (block_m, block_n, num_stages, shared)


@pytest.mark.parametrize("arch", ["gfx942"], indirect=True)
def test_router_tile_overflows_gfx942_at_three_stages(arch):
    block_m, block_n = linear._k_group_blocks(128, 384)
    assert _compile_partials(arch, block_m, block_n, 3, 384) > LDS_BYTES[arch]
    assert linear._k_group_partials_stages(block_m, block_n, 256, BF16, DEVICE) == 2


@pytest.mark.parametrize("arch", ["gfx942"], indirect=True)
@pytest.mark.parametrize("rows, stages", [(16, 3), (32, 2), (64, 2), (128, 1)])
def test_router_stages_fit_gfx942_lds_with_async_copy(monkeypatch, arch, rows, stages):
    """TRITON_HIP_USE_ASYNC_COPY=1 keeps every stage in LDS; counting one fewer
    overflowed gfx942's 64 KB at 32, 64 and 128 rows."""
    monkeypatch.setenv("TRITON_HIP_USE_ASYNC_COPY", "1")
    block_m, block_n = linear._k_group_blocks(rows, 384)
    num_stages = linear._k_group_partials_stages(block_m, block_n, 256, BF16, DEVICE)
    shared = _compile_partials(arch, block_m, block_n, num_stages, 384)
    assert shared <= LDS_BYTES[arch], (num_stages, shared)
    assert num_stages == stages


def test_fit_num_stages_is_a_noop_off_rocm(monkeypatch):
    monkeypatch.setattr(linear, "_is_hip", False)
    assert linear.fit_num_stages(4, 1 << 30, DEVICE) == 4


@pytest.mark.parametrize("arch", list(LDS_BYTES), indirect=True)
def test_one_stage_that_does_not_fit_raises(arch):
    limit = LDS_BYTES[arch]
    assert linear.fit_num_stages(3, limit, DEVICE) == (2 if arch == "gfx942" else 1)
    with pytest.raises(ValueError, match="does not fit"):
        linear.fit_num_stages(3, limit + 1, DEVICE)


def test_lds_is_read_from_the_tensors_device(monkeypatch):
    linear._k_group_partials_stages.cache_clear()
    monkeypatch.setattr(linear, "_is_hip", True)
    monkeypatch.setattr(linear.torch.cuda, "current_device", lambda: 0)
    asked = []
    monkeypatch.setattr(
        linear, "lds_layout", lambda device: asked.append(device) or (65536, True)
    )
    linear._k_group_partials_stages(64, 32, 256, BF16, torch.device("cuda", 3))
    assert asked == [3]


def test_stage_selection_cached_by_device_tile_dtype_and_request(monkeypatch):
    linear._k_group_partials_stages.cache_clear()
    monkeypatch.setattr(linear, "_is_hip", True)
    calls = []
    monkeypatch.setattr(
        linear, "lds_layout", lambda device: calls.append(device) or (65536, True)
    )
    choose = linear._k_group_partials_stages
    for _ in range(3):
        assert choose(64, 32, 256, 2, DEVICE, 3) == 2
    assert calls == [0]
    choose(32, 32, 256, 2, DEVICE, 3)
    choose(64, 32, 256, 1, DEVICE, 3)
    choose(64, 32, 256, 2, DEVICE, 2)
    choose(64, 32, 256, 2, torch.device("cuda", 3), 3)
    assert calls == [0, 0, 0, 0, 3]


@pytest.mark.parametrize("all_gfx95", [False, True])
@pytest.mark.parametrize("rows, expected", [(1, 3), (16, 3), (64, 3), (512, 2)])
def test_unrestricted_launch_preserves_stages_without_hip_metadata(
    monkeypatch, rows, expected, all_gfx95
):
    # CUDA, or ROCm with only gfx950 GPUs visible.
    monkeypatch.setattr(linear, "_is_hip", all_gfx95)
    monkeypatch.setattr(linear, "_all_gfx95", all_gfx95)
    monkeypatch.setattr(linear, "is_arch_support_pdl", lambda: False)
    monkeypatch.setattr(
        linear,
        "_k_group_partials_stages",
        lambda *args: pytest.fail("stage probe on unrestricted target"),
    )

    class Input:
        shape = (rows, 4608)

        def stride(self, axis):
            return self.shape[1]

        def element_size(self):
            pytest.fail("dtype metadata queried on unrestricted target")

        @property
        def device(self):
            pytest.fail("device metadata queried on unrestricted target")

    class Weight:
        shape = (512, 4608)

        def stride(self, axis):
            return self.shape[1]

    stages = []

    class Kernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                stages.append(kwargs["num_stages"])

            return launch

    monkeypatch.setattr(linear, "_linear_k_group_partials", Kernel())
    linear._launch_k_group_partials(Input(), Weight(), None, 5)
    assert stages == [expected]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
