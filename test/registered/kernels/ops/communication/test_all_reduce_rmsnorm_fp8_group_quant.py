"""Multi-GPU correctness, cross-rank bit-identity, DeepGEMM consumption, and CUDA Graph
tests for Blackwell fused push AllReduce + Residual Add + RMSNorm + 1x128 UE8M0 FP8 quant.

Run with ``python3 <this file> --num-gpu 2,4,8`` (uses SGLang multigpu_pytest_main launcher).
"""

from __future__ import annotations

import atexit
import logging
import os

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
    # When num_groups % 4 == 2 (odd warps, e.g. H=1280), verify trailing 2 bytes are zeroed
    if (hidden // 128) % 4 != 0:
        m = s_got.shape[0]
        raw = s_got.contiguous().view(torch.uint8).reshape(m, -1)
        assert torch.all(raw[:, hidden // 128 :] == 0)


@pytest.mark.parametrize(
    "hidden",
    [1280, 2048, 2560, 3072, 3584, 4096, 5120, 6144, 8192],
)
@pytest.mark.parametrize("rows", [1, 7, 16, 43, 44, 128])
@pytest.mark.parametrize("pack_via_smem", [False, True])
def test_all_reduce_rmsnorm_fp8_group_quant_parity(hidden, rows, pack_via_smem):
    _, comm = _init()
    cluster_size = get_cluster_size(hidden)
    two_shot = should_use_fused_ar_fp8_two_shot(comm.world_size, rows, hidden)
    partial = _rand(rows, hidden)
    residual = _rand(rows, hidden, same=True)
    gamma = _gamma(hidden)

    res_got = residual.clone()
    (q_got, s_got), res_got = (
        fused_all_reduce.push.all_reduce_residual_norm_fp8_group_quant_ue8m0(
            comm.obj,
            partial,
            res_got,
            gamma,
            EPS,
            cluster_size=cluster_size,
            two_shot=two_shot,
            pack_via_smem=pack_via_smem,
        )
    )

    # 1. Cross-rank bit-identity
    _assert_all_ranks_bit_identical(res_got, "residual")
    _assert_all_ranks_bit_identical(q_got, "output_q")
    _assert_all_ranks_bit_identical(s_got, "output_s")

    # 2. Strict bit-exact parity vs same-push AR+RMSNorm + per_token_group_quant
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

    # 3. Cross-reduction check against #60985 (different BF16 reduction tree: 16 vs 8 elems/thread).
    #    Residual must match bit-for-bit; dequantized outputs must have cosine >= 0.9999
    #    and any elementwise delta must stay within at most 1 FP8 ULP at its group scale.
    if rows in (1, 16, 128) and not pack_via_smem:
        ar_ref = _all_reduce_ref(partial)
        (q_60985, s_60985), res_60985 = fused_rmsnorm_fp8_group_quant_ue8m0(
            ar_ref, gamma, EPS, residual=residual.clone()
        )
        torch.testing.assert_close(res_got, res_60985, rtol=0, atol=0)
        dq_got = _dequant_ue8m0(q_got, s_got)
        dq_ref = _dequant_ue8m0(q_60985, s_60985)
        # First reject any NaN/Inf (e.g. E4M3 code 0x7F / 0xFF) before integer code comparison.
        assert torch.isfinite(dq_got).all(), (
            f"Non-finite fused output (H={hidden}, M={rows})"
        )
        assert torch.isfinite(dq_ref).all(), (
            f"Non-finite ref output (H={hidden}, M={rows})"
        )
        cos = torch.nn.functional.cosine_similarity(
            dq_got.flatten().unsqueeze(0), dq_ref.flatten().unsqueeze(0)
        ).item()
        assert cos >= 0.9999, f"cosine={cos} too low for H={hidden}, M={rows}"

        # Exact elementwise <= 1 FP8 E4M3 ULP check across differing BF16 reduction trees:
        # Map finite E4M3 sign-magnitude uint8 codes (0x00..0x7E) to monotonic signed ints.
        u_got = q_got.contiguous().view(torch.uint8).to(torch.int16)
        u_ref = q_60985.contiguous().view(torch.uint8).to(torch.int16)
        m_got = torch.where((u_got & 0x80) == 0, u_got, -(u_got & 0x7F))
        m_ref = torch.where((u_ref & 0x80) == 0, u_ref, -(u_ref & 0x7F))
        sb_got = _valid_scale_bytes(s_got, hidden).to(torch.int16)
        sb_ref = _valid_scale_bytes(s_60985, hidden).to(torch.int16)
        assert (sb_got - sb_ref).abs().max().item() <= 1, (
            "UE8M0 scale exponent diverged by >1"
        )
        same_scale = (
            (sb_got == sb_ref)
            .unsqueeze(-1)
            .expand(rows, hidden // 128, 128)
            .reshape(rows, hidden)
        )
        if same_scale.any():
            max_ulp_diff = (m_got[same_scale] - m_ref[same_scale]).abs().max().item()
            assert max_ulp_diff <= 1, (
                f"FP8 code diverged by {max_ulp_diff} ULPs (H={hidden}, M={rows})"
            )
        if (~same_scale).any():
            # Exact coarse-scale E4M3 1-ULP step at each element (no arbitrary floor):
            # In E4M3, subnormals (|v| < 2^-6) have spacing 2^-9 (= 1/512); normal values
            # with unbiased exponent e >= -6 have spacing 2^(e - 3).
            coarse_scale = (
                (torch.maximum(sb_got, sb_ref).to(torch.int32) << 23)
                .view(torch.float32)
                .unsqueeze(-1)
                .expand(rows, hidden // 128, 128)
                .reshape(rows, hidden)
            )
            v_unscaled = torch.maximum(dq_got.abs(), dq_ref.abs()) / coarse_scale
            # Exponent of the bin containing v_unscaled, clamped at -6 for subnormals
            exp_bin = torch.floor(torch.log2(torch.clamp(v_unscaled, min=2.0**-6)))
            ulp_coarse = (
                torch.ldexp(torch.ones_like(exp_bin), (exp_bin - 3).to(torch.int32))
                * coarse_scale
            )
            diff_cross = (dq_got[~same_scale] - dq_ref[~same_scale]).abs()
            assert torch.all(diff_cross <= ulp_coarse[~same_scale] * 1.0001), (
                f"Cross-scale element exceeded 1 coarse FP8 ULP (max ratio="
                f"{(diff_cross / ulp_coarse[~same_scale]).max().item():.3f})"
            )


@pytest.mark.parametrize("hidden", [4096, 5120, 8192])
@pytest.mark.parametrize("rows", [1, 16, 17, 43, 44, 64])
def test_all_reduce_rmsnorm_fp8_multicast_and_two_shot(hidden, rows):
    _, comm = _init()
    cluster_size = get_cluster_size(hidden)
    partial = _rand(rows, hidden)
    residual = _rand(rows, hidden, same=True)
    gamma = _gamma(hidden)

    modes = [(False, False)]
    if comm.has_multicast:
        modes.append((False, True))
    if comm.world_size > 2:
        modes.append((True, False))

    for two_shot, use_mc in modes:
        res_got = residual.clone()
        (q_got, s_got), res_got = (
            fused_all_reduce.push.all_reduce_residual_norm_fp8_group_quant_ue8m0(
                comm.obj,
                partial,
                res_got,
                gamma,
                EPS,
                cluster_size=cluster_size,
                two_shot=two_shot,
                use_multicast=use_mc,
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
    assert (
        q0.shape == (0, hidden) and q0.dtype == torch.float8_e4m3fn and q0.numel() == 0
    )
    assert s0.shape == expected_s0.shape and s0.dtype == torch.int32 and s0.numel() == 0
    assert s0.stride() == expected_s0.stride()
    assert r0.shape == (0, hidden)


def test_all_reduce_rmsnorm_fp8_rejects_broadcast_residual():
    _, comm = _init()
    hidden = 5120
    cluster_size = get_cluster_size(hidden)
    gamma = _gamma(hidden)
    x2 = _rand(2, hidden)
    bcast_res = torch.zeros((1, hidden), dtype=torch.bfloat16, device="cuda").expand(
        2, -1
    )
    with pytest.raises(RuntimeError):
        fused_all_reduce.push.all_reduce_residual_norm_fp8_group_quant_ue8m0(
            comm.obj,
            x2,
            bcast_res,
            gamma,
            EPS,
            cluster_size=cluster_size,
            two_shot=False,
        )


@pytest.mark.parametrize("mode", ["disjoint", "inplace", "rank0_shifted_overlap"])
def test_all_reduce_rmsnorm_fp8_cuda_graph_replay(mode):
    coord, comm = _init()
    hidden = 5120
    cluster_size = get_cluster_size(hidden)
    gamma = _gamma(hidden)

    cases = [(8, False)]
    if comm.world_size > 2:
        two_shot_rows = 16 if comm.world_size == 8 else 64
        assert should_use_fused_ar_fp8_two_shot(comm.world_size, two_shot_rows, hidden)
        cases.append((two_shot_rows, True))

    for rows, two_shot in cases:
        partial = _rand(rows, hidden)
        residual_init = _rand(rows, hidden, same=True)
        is_shifted = mode == "rank0_shifted_overlap" and coord.rank_in_group == 0
        if mode == "rank0_shifted_overlap":
            shifted_count = torch.tensor([int(is_shifted)], dtype=torch.int32)
            dist.all_reduce(shifted_count, group=coord.cpu_group)
            assert shifted_count.item() == 1
        if is_shifted:
            buf = torch.empty((rows + 1, hidden), dtype=torch.bfloat16, device="cuda")
            buf[:-1].copy_(residual_init)
            residual = buf[:-1]
            res_out = buf[1:]
        elif mode == "disjoint":
            residual = residual_init
            res_out = torch.empty_like(residual)
        else:
            residual = residual_init
            res_out = None

        # Eager warmup before CUDA Graph capture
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
        if res_out is None:
            assert r_buf is residual
        else:
            assert r_buf.data_ptr() == res_out.data_ptr()

        # Replay with completely new input data (save pre-replay residual for ref)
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


def test_all_reduce_rmsnorm_fp8_overlapping_residual_out():
    """Verify exact in-place, disjoint, forward/reverse shifted residual_out overlap,
    and residual_out overlapping partial/norm_weight all match the reference without races."""
    _, comm = _init()
    hidden = 5120
    rows = 16
    cluster_size = get_cluster_size(hidden)
    two_shot = should_use_fused_ar_fp8_two_shot(comm.world_size, rows, hidden)
    partial = _rand(rows, hidden)
    residual_base = _rand(rows, hidden, same=True)
    gamma = _gamma(hidden)

    norm_ref, res_ref = fused_all_reduce.push.all_reduce_residual_norm(
        comm.obj,
        partial,
        residual_base.clone(),
        gamma,
        EPS,
        cluster_size=cluster_size,
        two_shot=two_shot,
    )

    # 1. Exact in-place
    res_in = residual_base.clone()
    (q, s), r_out = (
        fused_all_reduce.push.all_reduce_residual_norm_fp8_group_quant_ue8m0(
            comm.obj,
            partial,
            res_in,
            gamma,
            EPS,
            cluster_size=cluster_size,
            two_shot=two_shot,
        )
    )
    assert r_out.data_ptr() == res_in.data_ptr()
    _assert_bit_exact_vs_push_ref(q, s, r_out, norm_ref, res_ref, hidden)

    # 2. Disjoint output
    res_disjoint = torch.empty_like(residual_base)
    (q, s), r_out = (
        fused_all_reduce.push.all_reduce_residual_norm_fp8_group_quant_ue8m0(
            comm.obj,
            partial,
            residual_base.clone(),
            gamma,
            EPS,
            cluster_size=cluster_size,
            two_shot=two_shot,
            residual_out=res_disjoint,
        )
    )
    assert r_out.data_ptr() == res_disjoint.data_ptr()
    _assert_bit_exact_vs_push_ref(q, s, r_out, norm_ref, res_ref, hidden)

    # 3. Forward shifted overlap: residual=buf[:-1], residual_out=buf[1:]
    buf_fwd = torch.empty((rows + 1, hidden), dtype=torch.bfloat16, device="cuda")
    buf_fwd[:-1].copy_(residual_base)
    buf_fwd[-1].fill_(-7.0)
    (q, s), r_out = (
        fused_all_reduce.push.all_reduce_residual_norm_fp8_group_quant_ue8m0(
            comm.obj,
            partial,
            buf_fwd[:-1],
            gamma,
            EPS,
            cluster_size=cluster_size,
            two_shot=two_shot,
            residual_out=buf_fwd[1:],
        )
    )
    assert r_out.data_ptr() == buf_fwd[1:].data_ptr()
    _assert_bit_exact_vs_push_ref(q, s, r_out, norm_ref, res_ref, hidden)

    # 4. Reverse shifted overlap: residual=buf[1:], residual_out=buf[:-1]
    buf_rev = torch.empty((rows + 1, hidden), dtype=torch.bfloat16, device="cuda")
    buf_rev[1:].copy_(residual_base)
    buf_rev[0].fill_(9.0)
    (q, s), r_out = (
        fused_all_reduce.push.all_reduce_residual_norm_fp8_group_quant_ue8m0(
            comm.obj,
            partial,
            buf_rev[1:],
            gamma,
            EPS,
            cluster_size=cluster_size,
            two_shot=two_shot,
            residual_out=buf_rev[:-1],
        )
    )
    assert r_out.data_ptr() == buf_rev[:-1].data_ptr()
    _assert_bit_exact_vs_push_ref(q, s, r_out, norm_ref, res_ref, hidden)

    # 5. residual_out aliasing partial
    partial_alias = partial.clone()
    (q, s), r_out = (
        fused_all_reduce.push.all_reduce_residual_norm_fp8_group_quant_ue8m0(
            comm.obj,
            partial_alias,
            residual_base.clone(),
            gamma,
            EPS,
            cluster_size=cluster_size,
            two_shot=two_shot,
            residual_out=partial_alias,
        )
    )
    assert r_out.data_ptr() == partial_alias.data_ptr()
    _assert_bit_exact_vs_push_ref(q, s, r_out, norm_ref, res_ref, hidden)

    # 6. residual_out overlapping norm_weight storage (first row shares gamma)
    shared = torch.empty((rows, hidden), dtype=torch.bfloat16, device="cuda")
    shared[0].copy_(gamma)
    (q, s), r_out = (
        fused_all_reduce.push.all_reduce_residual_norm_fp8_group_quant_ue8m0(
            comm.obj,
            partial,
            residual_base.clone(),
            shared[0],
            EPS,
            cluster_size=cluster_size,
            two_shot=two_shot,
            residual_out=shared,
        )
    )
    assert r_out.data_ptr() == shared.data_ptr()
    _assert_bit_exact_vs_push_ref(q, s, r_out, norm_ref, res_ref, hidden)


def test_all_reduce_rmsnorm_fp8_deepgemm_consumption():
    """Verify real DeepGEMM linear consumption of fused (q, packed_int32_ue8m0_s) with zero fallback."""
    deep_gemm = pytest.importorskip("deep_gemm")
    from unittest import mock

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

        # Explicitly pin DEEP_GEMM so both pre-quantized and BF16 reference paths execute
        # w8a8_block_fp8_matmul_deepgemm (even when small-M GEMV fast paths exist under AUTO),
        # and verify the fused path never re-invokes activation quantization.
        real_dg = fp8_utils.w8a8_block_fp8_matmul_deepgemm
        dg_calls = {"count": 0}

        def spy_dg(*args, **kwargs):
            dg_calls["count"] += 1
            return real_dg(*args, **kwargs)

        with (
            mock.patch.object(
                fp8_utils,
                "get_fp8_gemm_runner_backend",
                return_value=fp8_utils.Fp8GemmRunnerBackend.DEEP_GEMM,
            ),
            mock.patch.object(
                fp8_utils,
                "w8a8_block_fp8_matmul_deepgemm",
                side_effect=spy_dg,
            ),
        ):
            with mock.patch.object(
                fp8_utils,
                "sglang_per_token_group_quant_fp8",
                side_effect=AssertionError(
                    "DeepGEMM unexpectedly fell back to re-quantizing input!"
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
            y_ref = fp8_utils.deepgemm_w8a8_block_fp8_linear_with_fallback(
                norm_ref,
                weight,
                block_size=[128, 128],
                weight_scale=ws_dg,
                act_scale_ue8m0=True,
            )
        assert dg_calls["count"] == 2
        torch.testing.assert_close(y_fused, y_ref, rtol=0, atol=0)


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(4,))
