"""CPU tests of the launchers of the Inkling-2 Quark expert kernels: the config tables,
the operand checks, what each launcher hands to its kernel, and that no launcher copies
what it is given. The Triton kernels are replaced by a recorder, so nothing runs on a
device."""

import sys
import types

import pytest
import torch

from sglang.kernels.ops.moe import inkling2_quark_gemm_hip as G
from sglang.kernels.ops.moe import inkling2_swiglu_bf16_hip as swiglu_hip
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.inkling2_quark_test_utils import Materialization

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

N = 2304
FORMATS = (G.MXFP4, G.UINT4_AWQ)


class _Recorder:
    """Stands in for a Triton kernel: a launch only records (grid, args, options)."""

    def __init__(self):
        self.launches = []

    def __getitem__(self, grid):
        return lambda *args, **options: self.launches.append((grid, args, options))


def _cpu_operands(fmt, experts=4, k=2304):
    """Zero tensors with the shapes and dtypes of one layer's packed experts."""
    if fmt == G.MXFP4:
        weight = torch.zeros(experts, N, k // 2, dtype=torch.uint8)
        return weight, torch.zeros(experts, N, k // 32, dtype=torch.uint8), None
    weight = torch.zeros(experts, k, N // 8, dtype=torch.int32)
    scale = torch.zeros(experts, k // 128, N, dtype=torch.float32)
    return weight, scale, torch.zeros(experts, k // 128, N // 8, dtype=torch.int32)


def _cpu_route(experts, rows, block_m):
    """The fields of inkling2_experts_hip.Route the launcher reads."""
    return types.SimpleNamespace(
        dst2src=torch.zeros(rows, dtype=torch.int32),
        offsets=torch.zeros(experts + 1, dtype=torch.int32),
        counts=torch.zeros(experts, dtype=torch.int32),
        block_m=block_m,
        schedule=torch.zeros(6, dtype=torch.int32),
    )


@pytest.mark.parametrize("fmt", FORMATS)
def test_tables_resolve_to_valid_tiles_for_both_gemms(fmt):
    for _, cfg in G._TABLES[fmt]:
        for k in (2304, 1152):  # w13, w2
            r = G.resolve_config(cfg, fmt, k)
            assert k % r.bk == 0 and (k // r.bk) % r.split_k == 0
            assert N % r.bn == 0 and r.bk % 32 == 0
            assert fmt != G.UINT4_AWQ or 128 % r.bk == 0  # within one scale group


@pytest.mark.parametrize(
    "fmt,k,bk,requested,expected_bk,expected_splits",
    [
        (G.MXFP4, 2304, 256, 3, 256, 3),  # 9 tiles
        (G.MXFP4, 2304, 256, 6, 256, 3),  # a requested 6 is clamped to a divisor of 9
        (G.MXFP4, 2304, 256, 2, 256, 1),
        (G.MXFP4, 1152, 256, 9, 128, 9),  # BK 256 is halved to 128: 9 tiles
        (G.UINT4_AWQ, 2304, 64, 9, 64, 9),  # 36 tiles
        (G.UINT4_AWQ, 1152, 64, 3, 64, 3),
    ],
)
def test_resolve_config_halves_bk_and_clamps_split_k(
    fmt, k, bk, requested, expected_bk, expected_splits
):
    cfg = G.resolve_config(G.QConfig(16, 128, bk, requested, 4, 2), fmt, k)
    assert (cfg.bk, cfg.split_k) == (expected_bk, expected_splits)


def test_launcher_rejects_inconsistent_operands():
    x = torch.zeros(8, 2304, dtype=torch.bfloat16)
    mx_w, mx_s, _ = _cpu_operands(G.MXFP4)
    u4_w, u4_s, u4_z = _cpu_operands(G.UINT4_AWQ)
    route = _cpu_route(4, 64, 16)
    cases = [
        (x.float(), mx_w, mx_s, None, G.MXFP4, "contiguous 2-D BF16"),
        (x, mx_w, mx_s, u4_z, G.MXFP4, "expected shapes"),
        (x, u4_w, u4_s, None, G.UINT4_AWQ, "expected shapes"),
        (x, mx_w.transpose(0, 1), mx_s, None, G.MXFP4, "must be contiguous"),
        (x[:7], mx_w, mx_s, None, G.MXFP4, "route / operand mismatch"),
        # scales are FP32 for UINT4 (the loader upcasts BF16), uint8 for MXFP4
        (x, u4_w, u4_s.bfloat16(), u4_z, G.UINT4_AWQ, "scales are FP32"),
        (x, u4_w, u4_s.to(torch.int8), u4_z, G.UINT4_AWQ, "scales are FP32"),
        (x, mx_w, mx_s.bfloat16(), None, G.MXFP4, "scales are FP32"),
    ]
    for x_, weight, scale, zero_point, fmt, error in cases:
        with pytest.raises(ValueError, match=error):
            G.expert_gemm_quark(
                x_, weight, scale, zero_point, route, N, 8, torch.float32, 64,
                fmt=fmt, num_experts=4,
            )  # fmt: skip


def test_launcher_rejects_a_tile_that_straddles_scale_groups():
    x = torch.zeros(8, 2304, dtype=torch.bfloat16)
    weight, scale, zero_point = _cpu_operands(G.UINT4_AWQ)
    config = G.QConfig(16, 128, 192, 1, 4, 2)  # BK 192 divides K but not the group 128
    with pytest.raises(ValueError, match="BK dividing it"):
        G.expert_gemm_quark(
            x, weight, scale, zero_point, _cpu_route(4, 64, 16), N, 8, torch.float32, 64,
            fmt=G.UINT4_AWQ, num_experts=4, config=config,
        )  # fmt: skip


def test_the_watch_sees_a_dense_copy():
    weight, scale, zero_point = _cpu_operands(G.UINT4_AWQ)
    with Materialization(weight, scale, zero_point) as watch:
        views = (weight[0], weight.view(torch.uint8), weight.flatten())
    assert not watch.copies
    base = weight.untyped_storage().data_ptr()
    assert all(v.untyped_storage().data_ptr() == base for v in views)
    with Materialization(weight, scale, zero_point) as watch:
        weight.to(torch.bfloat16)
    assert [c[0] for c in watch.copies] == ["aten._to_copy.default"]


def _launch(monkeypatch, fmt):
    """Runs the launcher with split-K 3 on a recording kernel: (operands, launch)."""
    kernel = _Recorder()
    monkeypatch.setattr(G, "_grouped_quark_gemm", kernel)
    rows, experts = 64, 4
    weight, scale, zero_point = _cpu_operands(fmt, experts)
    x = torch.zeros(rows // 8, 2304, dtype=torch.bfloat16)
    config = G.QConfig(16, 128, 256 if fmt == G.MXFP4 else 64, 3, 2, 2)
    route = _cpu_route(experts, rows, config.bm)
    result = G.expert_gemm_quark(
        x, weight, scale, zero_point, route, N, 8, torch.float32, rows,
        fmt=fmt, num_experts=experts, config=config,
    )  # fmt: skip
    (launch,) = kernel.launches
    return (x, weight, scale, zero_point, route, result), launch


@pytest.mark.parametrize("fmt", FORMATS)
def test_launcher_hands_the_kernel_its_grid_and_operands(monkeypatch, fmt):
    (x, weight, scale, zero_point, route, result), (grid, args, options) = _launch(
        monkeypatch, fmt
    )
    # 6 schedule entries (fewer than 4 + 4 blocks), 2304 / 128 column tiles, 3 K splits
    assert grid == (6, 18, 3)
    assert result.shape == (3, 64, N) and result.dtype == torch.float32
    operands = args[:8]
    # MXFP4 has no zero point: the kernel gets the scale tensor in its place
    third = scale if fmt == G.MXFP4 else zero_point
    assert [a is b for a, b in zip(operands, (x, weight, scale, third))] == [True] * 4
    assert operands[4] is result and operands[5] is route.offsets
    assert operands[6] is route.dst2src and operands[7] is route.schedule
    # rows, N, K, gather_div, format, BM, BN, BK, the K width of one split
    assert args[8:] == (
        64,
        N,
        2304,
        8,
        fmt,
        16,
        128,
        256 if fmt == G.MXFP4 else 64,
        768,
    )
    assert options == {"num_warps": 2, "num_stages": 2}


@pytest.mark.parametrize("fmt", FORMATS)
def test_launcher_makes_no_weight_copy(monkeypatch, fmt):
    monkeypatch.setattr(G, "_grouped_quark_gemm", _Recorder())
    rows, experts = 64, 4
    weight, scale, zero_point = _cpu_operands(fmt, experts)
    x = torch.zeros(rows // 8, 2304, dtype=torch.bfloat16)
    config = G.default_config_quark(fmt, rows, experts)
    route = _cpu_route(experts, rows, config.bm)
    with Materialization(weight, scale, zero_point) as watch:
        G.expert_gemm_quark(
            x, weight, scale, zero_point, route, N, 8, torch.float32, rows,
            fmt=fmt, num_experts=experts, config=config,
        )  # fmt: skip
    assert not watch.copies, watch.copies


@pytest.mark.parametrize("splits", (1, 3))
def test_the_swiglu_launcher_materializes_only_its_output(monkeypatch, splits):
    kernel = _Recorder()
    monkeypatch.setattr(swiglu_hip, "_swiglu_bf16", kernel)
    rows, width = 64, 1152
    acc = torch.zeros(splits, rows, 2 * width)
    ids = torch.zeros(rows, dtype=torch.int32)
    gammas = torch.zeros(rows)
    with Materialization(acc, ids, gammas) as watch:
        y = swiglu_hip.swiglu_bf16(acc, ids, gammas, 0, 8, (4.0, 25.0))
    assert y.shape == (rows, width) and y.dtype == torch.bfloat16
    assert not watch.copies, watch.copies
    # one program per row and 256-wide column block; the K slabs lie one slab apart
    ((grid, args, options),) = kernel.launches
    assert grid == (rows, 5)
    assert options["SPLITS"] == splits
    assert options["split_stride"] == (rows * 2 * width if splits > 1 else 0)
    assert args[0].data_ptr() == acc.data_ptr()
    assert args[1] is ids and args[2] is gammas and args[3] is y
    assert args[4:7] == (0, 8, width)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
