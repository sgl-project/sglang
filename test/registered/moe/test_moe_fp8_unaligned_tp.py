"""Block-FP8 MoE alignment padding and rank-aware scale slicing for unaligned TP shards."""

import socket
from contextlib import contextmanager
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype, fp8_max
from sglang.srt import runtime_context
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.layers.quantization import fp8 as fp8_module
from sglang.srt.layers.quantization.fp8 import Fp8Config, _compute_block_quant_alignment
from sglang.srt.layers.quantization.fp8_utils import block_quant_dequant
from sglang.srt.runtime_context import get_context, get_flags, get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.layer_ut_utils import init_single_process_dist

register_cuda_ci(est_time=45, stage="base-a", runner_config="1-gpu-small")


@pytest.fixture(scope="module", autouse=True)
def _init_dist():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        port = sock.getsockname()[1]
    init_single_process_dist(master_port=port)


def _quantize_block_fp8(weight: torch.Tensor, bm: int = 128, bk: int = 128):
    e, m, k = weight.shape
    wb = weight.float().view(e, m // bm, bm, k // bk, bk)
    amax = wb.abs().amax(dim=(2, 4))
    scale = torch.where(amax > 0, amax / float(fp8_max), torch.ones_like(amax))
    q = (wb / scale[:, :, None, :, None]).clamp(-float(fp8_max), float(fp8_max)).to(fp8_dtype)
    return q.reshape(e, m, k), scale


@contextmanager
def _moe_runtime(backend, tp_size: int, tp_rank: int):
    with (
        get_context().override_server_args(model_path="dummy"),
        get_flags().moe.override(runner_backend=backend),
        patch.object(runtime_context, "_validate_parallel"),
        get_parallel().override(
            tp_size=tp_size,
            tp_rank=tp_rank,
            attn_tp_size=tp_size,
            attn_tp_rank=tp_rank,
            moe_ep_size=1,
            moe_ep_rank=0,
            moe_tp_size=tp_size,
            moe_tp_rank=tp_rank,
            tp_group=None,
            attn_tp_group=None,
        ),
    ):
        yield


def _build_and_load_layer(
    tp_size, e_cnt, h, global_inter, topk, gq, gs, uq, us, dq, ds, bias=None
):
    quant_cfg = Fp8Config(
        is_checkpoint_fp8_serialized=True, activation_scheme="dynamic", weight_block_size=[128, 128]
    )
    layer = FusedMoE(
        num_experts=e_cnt,
        hidden_size=h,
        intermediate_size=global_inter,
        layer_id=0,
        top_k=topk,
        params_dtype=torch.bfloat16,
        reduce_results=False,
        quant_config=quant_cfg,
        with_bias=bias is not None,
        inplace=False,
    ).cuda()
    for e in range(e_cnt):
        for param, src, wtype, sid in (
            (layer.w13_weight, gq[e], f"experts.{e}.gate_proj.weight", "w1"),
            (layer.w13_weight_scale_inv, gs[e], f"experts.{e}.gate_proj.weight_scale_inv", "w1"),
            (layer.w13_weight, uq[e], f"experts.{e}.up_proj.weight", "w3"),
            (layer.w13_weight_scale_inv, us[e], f"experts.{e}.up_proj.weight_scale_inv", "w3"),
            (layer.w2_weight, dq[e], f"experts.{e}.down_proj.weight", "w2"),
            (layer.w2_weight_scale_inv, ds[e], f"experts.{e}.down_proj.weight_scale_inv", "w2"),
        ):
            layer.weight_loader(param, src, wtype, sid, e)
    if bias is not None:
        b1, b3, b2 = bias
        n = global_inter // tp_size
        layer.w13_weight_bias.data[:, :n].copy_(b1)
        layer.w13_weight_bias.data[:, n:].copy_(b3)
        layer.w2_weight_bias.data.copy_(b2)
    layer.quant_method.process_weights_after_loading(layer)
    return layer


@pytest.mark.parametrize(
    "n,tp_rank,expected",
    [
        (256, 0, (256, 128, 0, True)),
        (256, 3, (256, 128, 0, True)),
        (320, 0, (384, 128, 0, True)),
        (320, 1, (384, 128, 64, True)),
        (160, 2, (256, 128, 64, True)),
        (192, 1, (256, 128, 64, True)),
        (80, 0, (128, 128, 0, True)),
        (80, 1, (128, 128, 0, False)),
        (80, 2, (128, 128, 32, True)),
        (96, 1, (128, 128, 0, False)),
        (96, 3, (128, 128, 32, True)),
    ],
)
def test_block_quant_alignment_geometry(n, tp_rank, expected):
    assert _compute_block_quant_alignment(n, [128, 128], tp_rank=tp_rank) == expected


@pytest.mark.parametrize(
    "backend,e_cnt,topk,h,global_inter,tp_sizes,max_rel_err_by_tp,seed",
    [
        (MoeRunnerBackend.TRITON, 8, 2, 256, 640, (8,), {8: 0.05}, 3),
        (MoeRunnerBackend.DEEP_GEMM, 16, 4, 512, 640, (2, 4, 8), {2: 0.02, 4: 0.03, 8: 0.05}, 4),
        (MoeRunnerBackend.DEEP_GEMM, 16, 4, 512, 768, (4, 8), {4: 0.03, 8: 0.05}, 5),
    ],
)
def test_unaligned_tp_multi_rank_equivalence(
    backend, e_cnt, topk, h, global_inter, tp_sizes, max_rel_err_by_tp, seed
):
    if backend == MoeRunnerBackend.DEEP_GEMM and not (
        deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM and not deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
    ):
        pytest.skip("needs Hopper SM90 DeepGEMM without UE8M0 scales")

    torch.manual_seed(seed)
    gq, gs = _quantize_block_fp8(torch.randn((e_cnt, global_inter, h), dtype=torch.bfloat16, device="cuda") * 0.02)
    uq, us = _quantize_block_fp8(torch.randn((e_cnt, global_inter, h), dtype=torch.bfloat16, device="cuda") * 0.02)
    dq, ds = _quantize_block_fp8(torch.randn((e_cnt, h, global_inter), dtype=torch.bfloat16, device="cuda") * 0.02)
    x = torch.randn((32, h), dtype=torch.bfloat16, device="cuda") * 0.5
    topk_w, topk_ids = torch.topk(torch.randn((32, e_cnt), dtype=torch.float32, device="cuda"), topk, dim=-1)
    topk_out = StandardTopKOutput(F.softmax(topk_w, dim=-1).float(), topk_ids.int(), None)

    with _moe_runtime(backend, tp_size=1, tp_rank=0):
        layer_tp1 = _build_and_load_layer(1, e_cnt, h, global_inter, topk, gq, gs, uq, us, dq, ds)
        with torch.no_grad():
            y_tp1 = layer_tp1(x.clone(), topk_out).float()
        tp1_w13 = block_quant_dequant(layer_tp1.w13_weight, layer_tp1.w13_weight_scale_inv, [128, 128], torch.float32)
        tp1_w2 = block_quant_dequant(layer_tp1.w2_weight, layer_tp1.w2_weight_scale_inv, [128, 128], torch.float32)

    for tp_size in tp_sizes:
        n = global_inter // tp_size
        y_sum = torch.zeros_like(y_tp1)
        for r in range(tp_size):
            with _moe_runtime(backend, tp_size=tp_size, tp_rank=r):
                layer_r = _build_and_load_layer(tp_size, e_cnt, h, global_inter, topk, gq, gs, uq, us, dq, ds)
                assert layer_r.quant_method.w2_weight_block_size is None
                assert layer_r.quant_method.weights_padded_for_block_quant
                with torch.no_grad():
                    y_sum += layer_r(x.clone(), topk_out).float()

            n_al, _, lead_pad, can_shift = _compute_block_quant_alignment(n, [128, 128], tp_rank=r)
            r_w13 = block_quant_dequant(layer_r.w13_weight, layer_r.w13_weight_scale_inv, [128, 128], torch.float32)
            r_w2 = block_quant_dequant(layer_r.w2_weight, layer_r.w2_weight_scale_inv, [128, 128], torch.float32)
            g0, g1 = r * n, (r + 1) * n
            for got_w, ref_w in (
                (r_w13[:, lead_pad : lead_pad + n, :], tp1_w13[:, g0:g1, :]),
                (r_w13[:, n_al + lead_pad : n_al + lead_pad + n, :], tp1_w13[:, global_inter + g0 : global_inter + g1, :]),
                (r_w2[:, :, lead_pad : lead_pad + n], tp1_w2[:, :, g0:g1]),
            ):
                if can_shift:
                    assert float((got_w - ref_w).abs().max()) == 0.0
                else:
                    assert float((got_w - ref_w).norm() / ref_w.norm()) < 0.04

        assert F.cosine_similarity(y_sum.flatten(), y_tp1.flatten(), dim=0).item() > 0.998
        assert float((y_sum - y_tp1).norm() / y_tp1.norm()) < max_rel_err_by_tp[tp_size]


@pytest.mark.parametrize("tp_size,tp_rank", [(8, 0), (8, 1), (8, 2), (4, 1)])
def test_fp8_moe_method_align_with_bias(tp_size, tp_rank):
    torch.manual_seed(2)
    e_cnt, topk, h, global_inter = 8, 2, 256, 640 if tp_size == 8 else 768
    n = global_inter // tp_size
    gq, gs = _quantize_block_fp8(torch.randn((e_cnt, global_inter, h), dtype=torch.bfloat16, device="cuda") * 0.02)
    uq, us = _quantize_block_fp8(torch.randn((e_cnt, global_inter, h), dtype=torch.bfloat16, device="cuda") * 0.02)
    dq, ds = _quantize_block_fp8(torch.randn((e_cnt, h, global_inter), dtype=torch.bfloat16, device="cuda") * 0.02)
    b1 = torch.randn((e_cnt, n), dtype=torch.float32, device="cuda") * 0.05
    b3 = torch.randn((e_cnt, n), dtype=torch.float32, device="cuda") * 0.05
    b2 = torch.randn((e_cnt, h), dtype=torch.float32, device="cuda") * 0.05
    x = torch.randn((8, h), dtype=torch.bfloat16, device="cuda") * 0.5
    topk_w, topk_ids = torch.topk(torch.randn((8, e_cnt), dtype=torch.float32, device="cuda"), topk, dim=-1)
    topk_w = F.softmax(topk_w, dim=-1).float()

    with _moe_runtime(MoeRunnerBackend.TRITON, tp_size=tp_size, tp_rank=tp_rank):
        with patch.object(fp8_module, "_tp_refined_moe_block_sizes", return_value=None):
            layer = _build_and_load_layer(
                tp_size, e_cnt, h, global_inter, topk, gq, gs, uq, us, dq, ds, bias=(b1, b3, b2)
            )
        n_al, _, lead_pad, _ = _compute_block_quant_alignment(n, [128, 128], tp_rank=tp_rank)
        assert layer.intermediate_size_per_partition == n_al
        assert layer.w13_weight_bias.shape == (e_cnt, 2 * n_al)
        if lead_pad > 0:
            assert float(layer.w13_weight_bias[:, :lead_pad].abs().max()) == 0.0
            assert float(layer.w13_weight_bias[:, n_al : n_al + lead_pad].abs().max()) == 0.0

        with torch.no_grad():
            out = layer(x, StandardTopKOutput(topk_w, topk_ids.int(), None)).float()

    g0, g1 = tp_rank * n, (tp_rank + 1) * n
    w1_ref = block_quant_dequant(gq, gs, [128, 128], torch.float32)[:, g0:g1, :]
    w3_ref = block_quant_dequant(uq, us, [128, 128], torch.float32)[:, g0:g1, :]
    w2_ref = block_quant_dequant(dq, ds, [128, 128], torch.float32)[:, :, g0:g1]
    ref = torch.zeros_like(out)
    for t in range(x.shape[0]):
        xt = x[t].float()
        for k_i in range(topk):
            e, w = int(topk_ids[t, k_i]), float(topk_w[t, k_i])
            act = F.silu(F.linear(xt, w1_ref[e], b1[e])) * F.linear(xt, w3_ref[e], b3[e])
            ref[t] += w * F.linear(act, w2_ref[e], b2[e])

    assert F.cosine_similarity(out.flatten(), ref.flatten(), dim=0).item() > 0.995
    assert float((out - ref).norm() / ref.norm()) < 0.04
