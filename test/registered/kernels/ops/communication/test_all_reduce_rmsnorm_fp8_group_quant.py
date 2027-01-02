"""Multi-GPU correctness, cross-rank bit-identity, DeepGEMM consumption, and CUDA Graph
tests for Blackwell fused push AllReduce + Residual Add + RMSNorm + 1x128 UE8M0 FP8 quant.

Run with ``python3 <this file> --num-gpu 2,4,8`` (uses SGLang multigpu_pytest_main launcher).
"""

from __future__ import annotations

import atexit
import logging
import os
from unittest import mock

import pytest
import torch
import torch.distributed as dist

import sglang.srt.distributed.parallel_state as ps
from sglang.kernels.jit.utils import cache_once
from sglang.kernels.ops.communication import fused_all_reduce
from sglang.kernels.ops.layernorm.rmsnorm_fp8_group_quant import (
    fused_rmsnorm_fp8_group_quant_ue8m0,
)
from sglang.kernels.ops.quantization.fp8_kernel import (
    create_per_token_group_quant_fp8_output_scale,
)
from sglang.kernels.ops.quantization.per_token_group_quant import per_token_group_quant
from sglang.srt.distributed.comm_cleanup import register_comm_cleanup
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
)
from sglang.srt.layers.communication.ar_fusion import get_cluster_size
from sglang.srt.layers.layer_boundary.residual.add_norm import (
    should_use_fused_ar_fp8_two_shot,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=120, stage="extra-b", runner_config="4-gpu-b200")

EPS = 1e-6


@cache_once
def _init():
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="gloo")
    ps._WORLD = coord = ps.init_world_group(
        ranks=list(range(world_size)), local_rank=local_rank, backend="nccl"
    )
    get_parallel().override_permanently(world_group=coord)
    atexit.register(dist.destroy_process_group)
    logging.disable(logging.INFO)
    comm = CustomAllReduceV2(
        coord.cpu_group,
        torch.device(f"cuda:{local_rank}"),
        max_pull_size=0,
        max_pull_blocks=0,
        max_push_size=4 * 1024 * 1024,
        max_push_blocks=512,
    )
    assert not comm.disabled
    register_comm_cleanup(comm)
    return coord, comm


def _gather(t: torch.Tensor) -> list[torch.Tensor]:
    coord, _ = _init()
    out = [torch.empty_like(t) for _ in range(coord.world_size)]
    dist.all_gather(out, t.contiguous(), group=coord.device_group)
    return out


def _all_reduce_ref(partial: torch.Tensor) -> torch.Tensor:
    parts = _gather(partial)
    acc = parts[0].float()
    for p in parts[1:]:
        acc = acc + p.float()
    return acc.bfloat16()


def _rand(*shape, scale: float = 1.0, same: bool = False):
    coord, _ = _init()
    g = torch.Generator(device="cuda").manual_seed(
        sum(shape) * 13 + (0 if same else coord.rank + 1)
    )
    x = (torch.randn(shape, device="cuda", generator=g) * scale).bfloat16()
    x[torch.rand(shape, device="cuda", generator=g) < 0.15] = 0.0
    return x


def _gamma(hidden: int):
    g = torch.Generator(device="cuda").manual_seed(7)
    return (1.0 + 0.1 * torch.randn(hidden, device="cuda", generator=g)).bfloat16()


def _valid_scale_bytes(s_packed: torch.Tensor, hidden: int) -> torch.Tensor:
    m = s_packed.shape[0]
    num_groups = hidden // 128
    return s_packed.contiguous().view(torch.uint8).reshape(m, -1)[:, :num_groups]


def _dequant_ue8m0(q: torch.Tensor, s_packed: torch.Tensor) -> torch.Tensor:
    m, k = q.shape
    num_groups = k // 128
    raw_bytes = _valid_scale_bytes(s_packed, k)
    scale_f32 = (raw_bytes.to(torch.int32) << 23).view(torch.float32)
    return (q.float().view(m, num_groups, 128) * scale_f32.unsqueeze(-1)).view(m, k)


def _assert_all_ranks_bit_identical(t: torch.Tensor, name: str):
    raw = t.contiguous().view(torch.uint8)
    for r, other in enumerate(_gather(raw)):
        assert torch.equal(other, raw), f"{name} differs on rank {r}"


def _assert_bit_exact_vs_push_ref(
    q_got, s_got, res_got, norm_push, res_push, hidden: int
):
    q_ref, s_ref = per_token_group_quant(
        norm_push, group_size=128, scale_ue8m0=True, column_major_scales=True
    )
    torch.testing.assert_close(res_got, res_push, rtol=0, atol=0)
    assert torch.equal(q_got.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(
        _valid_scale_bytes(s_got, hidden), _valid_scale_bytes(s_ref, hidden)
    )
    if (hidden // 128) % 4 != 0:
        m = s_got.shape[0]
        raw = s_got.contiguous().view(torch.uint8).reshape(m, -1)
        assert torch.all(raw[:, hidden // 128 :] == 0)


@pytest.mark.parametrize("hidden", [1280, 4096, 5120, 8192])
@pytest.mark.parametrize("rows", [1, 16, 44, 128])
def test_all_reduce_rmsnorm_fp8_group_quant_parity(hidden, rows):
    _, comm = _init()
    cluster_size = get_cluster_size(hidden)
    two_shot = should_use_fused_ar_fp8_two_shot(comm.world_size, rows, hidden)
    partial = _rand(rows, hidden)
    residual = _rand(rows, hidden, same=True)
    gamma = _gamma(hidden)

    (q_got, s_got), res_got = (
        fused_all_reduce.push.all_reduce_residual_norm_fp8_group_quant_ue8m0(
            comm.obj,
            partial,
            residual.clone(),
            gamma,
            EPS,
            cluster_size=cluster_size,
            two_shot=two_shot,
        )
    )

    _assert_all_ranks_bit_identical(res_got, "residual")
    _assert_all_ranks_bit_identical(q_got, "output_q")
    _assert_all_ranks_bit_identical(s_got, "output_s")

    norm_push, res_push = fused_all_reduce.push.all_reduce_residual_norm(
        comm.obj,
        partial,
        residual.clone(),
        gamma,
        EPS,
        cluster_size=cluster_size,
        two_shot=two_shot,
    )
    _assert_bit_exact_vs_push_ref(q_got, s_got, res_got, norm_push, res_push, hidden)

    if rows in (1, 128):
        ar_ref = _all_reduce_ref(partial)
        (q_ref, s_ref), res_ref = fused_rmsnorm_fp8_group_quant_ue8m0(
            ar_ref, gamma, EPS, residual=residual.clone()
        )
        torch.testing.assert_close(res_got, res_ref, rtol=0, atol=0)
        dq_got = _dequant_ue8m0(q_got, s_got)
        dq_ref = _dequant_ue8m0(q_ref, s_ref)
        assert torch.isfinite(dq_got).all() and torch.isfinite(dq_ref).all()
        cos = torch.nn.functional.cosine_similarity(
            dq_got.flatten().unsqueeze(0), dq_ref.flatten().unsqueeze(0)
        ).item()
        assert cos >= 0.9999, f"cosine={cos} too low for H={hidden}, M={rows}"


@pytest.mark.parametrize("hidden", [4096, 5120])
@pytest.mark.parametrize("rows", [1, 16, 44])
def test_all_reduce_rmsnorm_fp8_two_shot(hidden, rows):
    _, comm = _init()
    cluster_size = get_cluster_size(hidden)
    partial = _rand(rows, hidden)
    residual = _rand(rows, hidden, same=True)
    gamma = _gamma(hidden)

    modes = [False, True] if comm.world_size > 2 else [False]
    for two_shot in modes:
        (q_got, s_got), res_got = (
            fused_all_reduce.push.all_reduce_residual_norm_fp8_group_quant_ue8m0(
                comm.obj,
                partial,
                residual.clone(),
                gamma,
                EPS,
                cluster_size=cluster_size,
                two_shot=two_shot,
            )
        )
        _assert_all_ranks_bit_identical(res_got, "residual")
        _assert_all_ranks_bit_identical(q_got, "output_q")
        _assert_all_ranks_bit_identical(s_got, "output_s")

        norm_push, res_push = fused_all_reduce.push.all_reduce_residual_norm(
            comm.obj,
            partial,
            residual.clone(),
            gamma,
            EPS,
            cluster_size=cluster_size,
            two_shot=two_shot,
        )
        _assert_bit_exact_vs_push_ref(
            q_got, s_got, res_got, norm_push, res_push, hidden
        )


def test_all_reduce_rmsnorm_fp8_empty_batch():
    _, comm = _init()
    hidden = 5120
    cluster_size = get_cluster_size(hidden)
    gamma = _gamma(hidden)

    z = torch.empty((0, hidden), dtype=torch.bfloat16, device="cuda")
    (q0, s0), r0 = fused_all_reduce.push.all_reduce_residual_norm_fp8_group_quant_ue8m0(
        comm.obj, z, z.clone(), gamma, EPS, cluster_size=cluster_size, two_shot=False
    )
    expected_s0 = create_per_token_group_quant_fp8_output_scale(
        x_shape=(0, hidden),
        device=z.device,
        group_size=128,
        column_major_scales=True,
        scale_tma_aligned=True,
        scale_ue8m0=True,
    )
    assert q0.shape == (0, hidden) and q0.dtype == torch.float8_e4m3fn
    assert s0.shape == expected_s0.shape and s0.stride() == expected_s0.stride()
    assert r0.shape == (0, hidden)


@pytest.mark.parametrize("mode", ["disjoint", "inplace"])
def test_all_reduce_rmsnorm_fp8_cuda_graph_replay(mode):
    _, comm = _init()
    hidden = 5120
    cluster_size = get_cluster_size(hidden)
    gamma = _gamma(hidden)

    cases = [(8, False)]
    if comm.world_size > 2:
        cases.append((16 if comm.world_size == 8 else 64, True))

    for rows, two_shot in cases:
        partial = _rand(rows, hidden)
        residual = _rand(rows, hidden, same=True)
        res_out = torch.empty_like(residual) if mode == "disjoint" else None

        fused_all_reduce.push.all_reduce_residual_norm_fp8_group_quant_ue8m0(
            comm.obj,
            partial,
            residual.clone() if res_out is None else residual,
            gamma,
            EPS,
            cluster_size=cluster_size,
            two_shot=two_shot,
            residual_out=res_out,
        )
        torch.cuda.synchronize()

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            (q_buf, s_buf), r_buf = (
                fused_all_reduce.push.all_reduce_residual_norm_fp8_group_quant_ue8m0(
                    comm.obj,
                    partial,
                    residual,
                    gamma,
                    EPS,
                    cluster_size=cluster_size,
                    two_shot=two_shot,
                    residual_out=res_out,
                )
            )

        partial_new = _rand(rows, hidden, scale=2.0)
        residual_new = _rand(rows, hidden, scale=0.5, same=True)
        partial.copy_(partial_new)
        residual.copy_(residual_new)
        g.replay()
        torch.cuda.synchronize()

        _assert_all_ranks_bit_identical(r_buf, "cg_residual")
        _assert_all_ranks_bit_identical(q_buf, "cg_q")
        _assert_all_ranks_bit_identical(s_buf, "cg_s")

        norm_ref, res_ref = fused_all_reduce.push.all_reduce_residual_norm(
            comm.obj,
            partial_new,
            residual_new.clone(),
            gamma,
            EPS,
            cluster_size=cluster_size,
            two_shot=two_shot,
        )
        _assert_bit_exact_vs_push_ref(q_buf, s_buf, r_buf, norm_ref, res_ref, hidden)


def test_all_reduce_rmsnorm_fp8_deepgemm_consumption():
    """Verify real DeepGEMM linear consumption of fused (q, packed_int32_ue8m0_s) with zero fallback."""
    deep_gemm = pytest.importorskip("deep_gemm")
    from sglang.srt.layers.quantization import fp8_utils

    _, comm = _init()
    hidden = 5120
    out_features = 2560
    cluster_size = get_cluster_size(hidden)
    gamma = _gamma(hidden)

    g_w = torch.Generator(device="cuda").manual_seed(99)
    weight = (
        torch.randn((out_features, hidden), device="cuda", generator=g_w) * 0.2
    ).to(torch.float8_e4m3fn)
    ws_f32 = torch.full(
        (out_features // 128, hidden // 128), 0.5, dtype=torch.float32, device="cuda"
    )
    ws_dg = deep_gemm.transform_sf_into_required_layout(
        ws_f32,
        mn=out_features,
        k=hidden,
        recipe=(1, 128, 128),
        num_groups=None,
        is_sfa=False,
        disable_ue8m0_cast=False,
    )
    assert ws_dg.dtype == torch.int32

    for rows in (1, 16, 44):
        two_shot = should_use_fused_ar_fp8_two_shot(comm.world_size, rows, hidden)
        partial = _rand(rows, hidden)
        residual = _rand(rows, hidden, same=True)

        (q_got, s_got), _ = (
            fused_all_reduce.push.all_reduce_residual_norm_fp8_group_quant_ue8m0(
                comm.obj,
                partial,
                residual.clone(),
                gamma,
                EPS,
                cluster_size=cluster_size,
                two_shot=two_shot,
            )
        )
        norm_ref, _ = fused_all_reduce.push.all_reduce_residual_norm(
            comm.obj,
            partial,
            residual.clone(),
            gamma,
            EPS,
            cluster_size=cluster_size,
            two_shot=two_shot,
        )

        with (
            mock.patch.object(
                fp8_utils,
                "get_fp8_gemm_runner_backend",
                return_value=fp8_utils.Fp8GemmRunnerBackend.DEEP_GEMM,
            ),
            mock.patch.object(
                fp8_utils,
                "sglang_per_token_group_quant_fp8",
                side_effect=AssertionError(
                    "DeepGEMM unexpectedly fell back to re-quantizing input!"
                ),
            ),
        ):
            y_fused = fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback(
                q_got,
                weight,
                block_size=[128, 128],
                weight_scale=ws_dg,
                input_scale=s_got,
                act_scale_ue8m0=True,
            )
        with mock.patch.object(
            fp8_utils,
            "get_fp8_gemm_runner_backend",
            return_value=fp8_utils.Fp8GemmRunnerBackend.DEEP_GEMM,
        ):
            y_ref = fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback(
                norm_ref,
                weight,
                block_size=[128, 128],
                weight_scale=ws_dg,
                act_scale_ue8m0=True,
            )
        torch.testing.assert_close(y_fused, y_ref, rtol=0, atol=0)


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(4,))
