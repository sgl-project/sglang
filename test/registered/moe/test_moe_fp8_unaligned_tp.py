"""Block-FP8 MoE alignment padding and rank-aware scale slicing for unaligned TP shards."""

import socket
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype, fp8_max
from sglang.srt import runtime_context
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.moe.fused_moe_triton.layer import (
    FusedMoE,
    _narrow_unaligned_tp_block_scale,
)
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.layers.quantization import fp8 as fp8_module
from sglang.srt.layers.quantization.fp8 import (
    Fp8Config,
    Fp8MoEMethod,
    _compute_block_quant_alignment,
)
from sglang.srt.layers.quantization.fp8_utils import block_quant_dequant
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    WeightUpdater,
)
from sglang.srt.model_executor.weight_checker_comparator import (
    Fp8BlockComparable,
    select_comparable_weight,
)
from sglang.srt.runtime_context import get_context, get_flags, get_lora, get_parallel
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


def test_aiter_keeps_existing_scale_allocation():
    """AITER unaligned TP8 shards must retain 1 scale block per shard, not _span's 2."""
    quant_cfg = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
    )
    method = Fp8MoEMethod(quant_cfg)
    layer = torch.nn.Module()
    layer.moe_tp_size = 8
    layer.moe_tp_rank = 1
    layer.use_presharded_weights = False
    layer.moe_runner_config = SimpleNamespace(is_gated=True)

    with patch.object(fp8_module, "_use_aiter", True), patch.object(
        fp8_module, "get_moe_padding_size", return_value=128
    ):
        assert not method._supports_blockwise_fp8_padding(layer)
        Fp8MoEMethod.create_fp8_moe_weight_(
            layer=layer,
            num_experts=2,
            hidden_size=256,
            intermediate_size_per_partition=96,
            block_quant=True,
            quant_config=quant_cfg,
            use_mxfp8=False,
            is_checkpoint_fp8_serialized=True,
            is_fp4_expert=False,
            params_dtype=torch.bfloat16,
            weight_block_size=[128, 128],
            allow_fp8_blockwise_tail=False,
            allow_fp8_blockwise_pad=method._supports_blockwise_fp8_padding(layer),
        )
    # AITER keeps 1 block per shard (not 2 from _span) for I=768 at TP=8 rank 1.
    assert layer.w13_weight_scale_inv.shape == (2, 2, 2)
    assert layer.w2_weight_scale_inv.shape == (2, 2, 1)


def test_ascend_npu_rejects_unaligned_shard():
    """Backends that skip post-load padding (e.g. NPU/override) must reject unaligned shards."""
    class _OverridingFp8MoEMethod(Fp8MoEMethod):
        def process_weights_after_loading(self, layer):
            return None

    quant_cfg = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
    )
    layer = torch.nn.Module()
    layer.moe_tp_size = 8
    layer.moe_tp_rank = 1
    layer.use_presharded_weights = False
    layer.moe_runner_config = SimpleNamespace(is_gated=True)

    override_method = _OverridingFp8MoEMethod(quant_cfg)
    assert not override_method._supports_blockwise_fp8_padding(layer)
    with pytest.raises(ValueError, match="not divisible by"):
        Fp8MoEMethod.create_fp8_moe_weight_(
            layer=layer,
            num_experts=2,
            hidden_size=256,
            intermediate_size_per_partition=80,
            block_quant=True,
            quant_config=quant_cfg,
            use_mxfp8=False,
            is_checkpoint_fp8_serialized=True,
            is_fp4_expert=False,
            params_dtype=torch.bfloat16,
            weight_block_size=[128, 128],
            allow_fp8_blockwise_pad=override_method._supports_blockwise_fp8_padding(
                layer
            ),
        )

    base_method = Fp8MoEMethod(quant_cfg)
    with patch.object(fp8_module, "_is_npu", True):
        assert not base_method._supports_blockwise_fp8_padding(layer)


def test_routed_lora_gates_out_blockwise_padding():
    """Blockwise padding must stay disabled when LoRA is enabled or uses a LoRA runner."""
    quant_cfg = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
    )
    with _moe_runtime(MoeRunnerBackend.LORA_TRITON, tp_size=4, tp_rank=1):
        method = Fp8MoEMethod(quant_cfg)
        layer = torch.nn.Module()
        layer.moe_tp_size = 4
        layer.moe_tp_rank = 1
        layer.use_presharded_weights = False
        layer.moe_runner_config = SimpleNamespace(is_gated=True)
        assert not method._supports_blockwise_fp8_padding(layer)

    with (
        _moe_runtime(MoeRunnerBackend.TRITON, tp_size=4, tp_rank=1),
        get_lora().override(enable_lora=True),
    ):
        method = Fp8MoEMethod(quant_cfg)
        assert not method._supports_blockwise_fp8_padding(layer)


def test_already_packed_ue8m0_scales_skipped_on_partial_update():
    """Restore and post-load must not truncate or unpack already packed UE8M0 scales."""
    quant_cfg = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
    )
    with _moe_runtime(MoeRunnerBackend.DEEP_GEMM, tp_size=1, tp_rank=0):
        method = Fp8MoEMethod(quant_cfg)
        layer = torch.nn.Module()
        layer.moe_tp_size = 1
        layer.moe_tp_rank = 0
        layer.use_presharded_weights = False
        layer.moe_runner_config = SimpleNamespace(is_gated=True)
        layer.w13_weight = torch.nn.Parameter(
            torch.zeros((2, 1536, 256), dtype=fp8_dtype), requires_grad=False
        )
        layer.w2_weight = torch.nn.Parameter(
            torch.zeros((2, 256, 768), dtype=fp8_dtype), requires_grad=False
        )
        packed_w13_s = torch.arange(2 * 1536 * 2, dtype=torch.int32).reshape(2, 1536, 2)
        packed_w2_s = torch.arange(2 * 256 * 2, dtype=torch.int32).reshape(2, 256, 2)
        layer.w13_weight_scale_inv = torch.nn.Parameter(
            packed_w13_s.clone(), requires_grad=False
        )
        layer.w2_weight_scale_inv = torch.nn.Parameter(
            packed_w2_s.clone(), requires_grad=False
        )
        layer.w13_weight_scale_inv.format_ue8m0 = True
        layer.w2_weight_scale_inv.format_ue8m0 = True

        with patch.object(
            fp8_module, "requant_block_scale_ue8m0_for_deepgemm", return_value=False
        ):
            method.restore_weights_before_loading(layer)
            method.process_weights_after_loading_block_quant(layer)

    assert layer.w13_weight_scale_inv.shape == (2, 1536, 2)
    assert layer.w2_weight_scale_inv.shape == (2, 256, 2)
    assert torch.equal(layer.w13_weight_scale_inv.data, packed_w13_s)
    assert torch.equal(layer.w2_weight_scale_inv.data, packed_w2_s)


def test_modelopt_mixed_mtp_uses_effective_fp8_method_block_size():
    """Mixed-precision MTP layers must read block size from the effective Fp8MoEMethod."""
    quant_cfg = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
    )
    with _moe_runtime(MoeRunnerBackend.TRITON, tp_size=8, tp_rank=1):
        method = Fp8MoEMethod(quant_cfg)
        layer = FusedMoE.__new__(FusedMoE)
        torch.nn.Module.__init__(layer)
        layer.use_presharded_weights = False
        layer.moe_tp_size = 8
        layer.moe_tp_rank = 1
        layer.intermediate_size_per_partition_unpadded = 80
        layer.moe_runner_config = SimpleNamespace(is_gated=True)
        # Simulate ModelOpt mixed MTP head: wrapper quant_config has no weight_block_size,
        # while the effective Fp8MoEMethod carries [128, 128].
        layer.quant_config = SimpleNamespace(weight_block_size=None)
        layer.scheme = None
        layer.quant_method = method

        global_w1_scale = torch.arange(5 * 2, dtype=torch.float32).reshape(5, 2)
        global_w2_scale = torch.arange(2 * 5, dtype=torch.float32).reshape(2, 5)
        w1_slice = _narrow_unaligned_tp_block_scale(
            layer=layer, loaded_weight=global_w1_scale, shard_dim=0, shard_id="w1"
        )
        w2_slice = _narrow_unaligned_tp_block_scale(
            layer=layer, loaded_weight=global_w2_scale, shard_dim=1, shard_id="w2"
        )

    assert w1_slice is not None and torch.equal(w1_slice, global_w1_scale[0:2, :])
    assert w2_slice is not None and torch.equal(w2_slice, global_w2_scale[:, 0:2])


@pytest.mark.parametrize(
    "tp_size,tp_rank,global_inter,explicit_restore",
    [
        (4, 1, 768, True),
        (4, 1, 768, False),
        (8, 1, 768, False),
    ],
)
def test_reload_padded_layer_restores_layout(
    tp_size, tp_rank, global_inter, explicit_restore
):
    """Full reload of a padded layer must reproduce the initial aligned weights and scales."""
    torch.manual_seed(7)
    e_cnt, topk, h = 4, 2, 256
    gq, gs = _quantize_block_fp8(
        torch.randn((e_cnt, global_inter, h), dtype=torch.bfloat16, device="cuda") * 0.02
    )
    uq, us = _quantize_block_fp8(
        torch.randn((e_cnt, global_inter, h), dtype=torch.bfloat16, device="cuda") * 0.02
    )
    dq, ds = _quantize_block_fp8(
        torch.randn((e_cnt, h, global_inter), dtype=torch.bfloat16, device="cuda") * 0.02
    )

    with (
        _moe_runtime(MoeRunnerBackend.TRITON, tp_size=tp_size, tp_rank=tp_rank),
        patch.object(fp8_module, "_tp_refined_moe_block_sizes", return_value=None),
    ):
        layer = _build_and_load_layer(
            tp_size=tp_size,
            e_cnt=e_cnt,
            h=h,
            global_inter=global_inter,
            topk=topk,
            gq=gq,
            gs=gs,
            uq=uq,
            us=us,
            dq=dq,
            ds=ds,
        )
        w13_first = layer.w13_weight.data.clone()
        w13_s_first = layer.w13_weight_scale_inv.data.clone()
        w2_first = layer.w2_weight.data.clone()
        w2_s_first = layer.w2_weight_scale_inv.data.clone()

        if explicit_restore:
            layer.quant_method.restore_weights_before_loading(layer)
        for e in range(e_cnt):
            _load_single_expert(
                layer=layer, e=e, gq=gq, gs=gs, uq=uq, us=us, dq=dq, ds=ds
            )
        layer.quant_method.process_weights_after_loading(layer)

    assert torch.equal(layer.w13_weight.data, w13_first)
    assert torch.equal(layer.w13_weight_scale_inv.data, w13_s_first)
    assert torch.equal(layer.w2_weight.data, w2_first)
    assert torch.equal(layer.w2_weight_scale_inv.data, w2_s_first)


def _load_single_expert(layer, e, gq, gs, uq, us, dq, ds):
    for param, src, wtype, sid in (
        (layer.w13_weight, gq[e], f"experts.{e}.gate_proj.weight", "w1"),
        (
            layer.w13_weight_scale_inv,
            gs[e],
            f"experts.{e}.gate_proj.weight_scale_inv",
            "w1",
        ),
        (layer.w13_weight, uq[e], f"experts.{e}.up_proj.weight", "w3"),
        (
            layer.w13_weight_scale_inv,
            us[e],
            f"experts.{e}.up_proj.weight_scale_inv",
            "w3",
        ),
        (layer.w2_weight, dq[e], f"experts.{e}.down_proj.weight", "w2"),
        (
            layer.w2_weight_scale_inv,
            ds[e],
            f"experts.{e}.down_proj.weight_scale_inv",
            "w2",
        ),
    ):
        layer.weight_loader(
            param=param,
            loaded_weight=src,
            weight_name=wtype,
            shard_id=sid,
            expert_id=e,
        )


def _make_weight_updater(model):
    return WeightUpdater(
        tp_rank=0,
        device="cuda",
        gpu_id=0,
        model_config=None,
        custom_weight_loaders={},
        get_model=lambda: model,
        update_model_fields=None,
        recapture_cuda_graph=None,
        get_model_runner=None,
    )


@pytest.mark.parametrize("tp_size,tp_rank,global_inter", [(4, 1, 768), (8, 1, 768)])
def test_partial_update_preserves_untouched_experts(tp_size, tp_rank, global_inter):
    """Weight-update sessions writing zero or one expert must not erase other experts."""
    e_cnt, topk, h = 4, 2, 256
    torch.manual_seed(11)
    ckpt_a = (
        *_quantize_block_fp8(
            torch.randn((e_cnt, global_inter, h), dtype=torch.bfloat16, device="cuda") * 0.02
        ),
        *_quantize_block_fp8(
            torch.randn((e_cnt, global_inter, h), dtype=torch.bfloat16, device="cuda") * 0.02
        ),
        *_quantize_block_fp8(
            torch.randn((e_cnt, h, global_inter), dtype=torch.bfloat16, device="cuda") * 0.02
        ),
    )
    torch.manual_seed(29)
    ckpt_b = (
        *_quantize_block_fp8(
            torch.randn((e_cnt, global_inter, h), dtype=torch.bfloat16, device="cuda") * 0.02
        ),
        *_quantize_block_fp8(
            torch.randn((e_cnt, global_inter, h), dtype=torch.bfloat16, device="cuda") * 0.02
        ),
        *_quantize_block_fp8(
            torch.randn((e_cnt, h, global_inter), dtype=torch.bfloat16, device="cuda") * 0.02
        ),
    )

    with (
        _moe_runtime(MoeRunnerBackend.TRITON, tp_size=tp_size, tp_rank=tp_rank),
        patch.object(fp8_module, "_tp_refined_moe_block_sizes", return_value=None),
    ):
        model = torch.nn.Module()
        model.experts = _build_and_load_layer(
            tp_size, e_cnt, h, global_inter, topk, *ckpt_a
        )
        cold_b = _build_and_load_layer(tp_size, e_cnt, h, global_inter, topk, *ckpt_b)
        updater = _make_weight_updater(model)
        ptrs = {n: p.data_ptr() for n, p in model.named_parameters()}

        orig = {
            "w13": model.experts.w13_weight.data.clone(),
            "w13_s": model.experts.w13_weight_scale_inv.data.clone(),
            "w2": model.experts.w2_weight.data.clone(),
            "w2_s": model.experts.w2_weight_scale_inv.data.clone(),
        }

        # 0-expert session must preserve all experts and pointers bit-for-bit.
        updater.begin_weight_update()
        assert updater.end_weight_update(run_post_load=False) is None
        assert torch.equal(model.experts.w13_weight.data, orig["w13"])
        assert torch.equal(model.experts.w13_weight_scale_inv.data, orig["w13_s"])
        assert torch.equal(model.experts.w2_weight.data, orig["w2"])
        assert torch.equal(model.experts.w2_weight_scale_inv.data, orig["w2_s"])
        assert {n: p.data_ptr() for n, p in model.named_parameters()} == ptrs

        # Partial update of expert 1 only must keep experts 0, 2, 3 untouched.
        updater.begin_weight_update()
        _load_single_expert(model.experts, 1, *ckpt_b)
        assert updater.end_weight_update(run_post_load=False) is None

    for untouched in (0, 2, 3):
        assert torch.equal(
            model.experts.w13_weight.data[untouched], orig["w13"][untouched]
        )
        assert torch.equal(
            model.experts.w13_weight_scale_inv.data[untouched], orig["w13_s"][untouched]
        )
        assert torch.equal(
            model.experts.w2_weight.data[untouched], orig["w2"][untouched]
        )
        assert torch.equal(
            model.experts.w2_weight_scale_inv.data[untouched], orig["w2_s"][untouched]
        )

    assert torch.equal(model.experts.w13_weight.data[1], cold_b.w13_weight.data[1])
    assert torch.equal(
        model.experts.w13_weight_scale_inv.data[1],
        cold_b.w13_weight_scale_inv.data[1],
    )
    assert torch.equal(model.experts.w2_weight.data[1], cold_b.w2_weight.data[1])
    assert torch.equal(
        model.experts.w2_weight_scale_inv.data[1],
        cold_b.w2_weight_scale_inv.data[1],
    )
    assert {n: p.data_ptr() for n, p in model.named_parameters()} == ptrs


def test_packed_ue8m0_padded_layer_restore_and_partial_update():
    """Restoring or partially updating a packed UE8M0 padded layer keeps other slots intact."""
    e_cnt, topk, h, tp_size, tp_rank, global_inter = 4, 2, 256, 4, 1, 768
    torch.manual_seed(17)
    ckpt_a = (
        *_quantize_block_fp8(
            torch.randn((e_cnt, global_inter, h), dtype=torch.bfloat16, device="cuda") * 0.02
        ),
        *_quantize_block_fp8(
            torch.randn((e_cnt, global_inter, h), dtype=torch.bfloat16, device="cuda") * 0.02
        ),
        *_quantize_block_fp8(
            torch.randn((e_cnt, h, global_inter), dtype=torch.bfloat16, device="cuda") * 0.02
        ),
    )
    torch.manual_seed(31)
    ckpt_b = (
        *_quantize_block_fp8(
            torch.randn((e_cnt, global_inter, h), dtype=torch.bfloat16, device="cuda") * 0.02
        ),
        *_quantize_block_fp8(
            torch.randn((e_cnt, global_inter, h), dtype=torch.bfloat16, device="cuda") * 0.02
        ),
        *_quantize_block_fp8(
            torch.randn((e_cnt, h, global_inter), dtype=torch.bfloat16, device="cuda") * 0.02
        ),
    )

    def _stub_requant_ue8m0(weight, weight_scale_inv, weight_block_size):
        assert weight_scale_inv.dtype == torch.float32
        assert weight_block_size == [128, 128]
        tag = int(weight.float().abs().sum().item() * 100) % 1000
        packed_s = torch.full(
            (weight.shape[0], weight.shape[1], 1),
            tag,
            dtype=torch.int32,
            device=weight.device,
        )
        return weight.clone(), packed_s

    with (
        _moe_runtime(MoeRunnerBackend.TRITON, tp_size=tp_size, tp_rank=tp_rank),
        patch.object(fp8_module, "_tp_refined_moe_block_sizes", return_value=None),
    ):
        layer = _build_and_load_layer(
            tp_size, e_cnt, h, global_inter, topk, *ckpt_a
        )
        packed_w13_s = torch.arange(
            e_cnt * layer.w13_weight.shape[1], dtype=torch.int32, device="cuda"
        ).reshape(e_cnt, layer.w13_weight.shape[1], 1)
        packed_w2_s = torch.arange(
            e_cnt * layer.w2_weight.shape[1], dtype=torch.int32, device="cuda"
        ).reshape(e_cnt, layer.w2_weight.shape[1], 1)
        layer.w13_weight_scale_inv.data = packed_w13_s.clone()
        layer.w2_weight_scale_inv.data = packed_w2_s.clone()
        layer.w13_weight_scale_inv.format_ue8m0 = True
        layer.w2_weight_scale_inv.format_ue8m0 = True
        w13_orig = layer.w13_weight.data.clone()
        w2_orig = layer.w2_weight.data.clone()

        # 0-expert restore + post-load must keep packed UE8M0 scales and weights intact.
        layer.quant_method.restore_weights_before_loading(layer)
        layer.quant_method.process_weights_after_loading_block_quant(layer)
        assert torch.equal(layer.w13_weight.data, w13_orig)
        assert torch.equal(layer.w2_weight.data, w2_orig)
        assert torch.equal(layer.w13_weight_scale_inv.data, packed_w13_s)
        assert torch.equal(layer.w2_weight_scale_inv.data, packed_w2_s)

        # Partial update of expert 1 only repacks slot 1 and leaves 0, 2, 3 untouched.
        with patch.object(
            fp8_module, "requant_weight_ue8m0", autospec=True, side_effect=_stub_requant_ue8m0
        ):
            layer.quant_method.restore_weights_before_loading(layer)
            _load_single_expert(layer, 1, *ckpt_b)
            layer.quant_method.process_weights_after_loading_block_quant(layer)

    for untouched in (0, 2, 3):
        assert torch.equal(layer.w13_weight.data[untouched], w13_orig[untouched])
        assert torch.equal(layer.w2_weight.data[untouched], w2_orig[untouched])
        assert torch.equal(
            layer.w13_weight_scale_inv.data[untouched], packed_w13_s[untouched]
        )
        assert torch.equal(
            layer.w2_weight_scale_inv.data[untouched], packed_w2_s[untouched]
        )
    assert not torch.equal(layer.w13_weight.data[1], w13_orig[1])
    assert not torch.equal(layer.w2_weight.data[1], w2_orig[1])
    assert not torch.equal(layer.w13_weight_scale_inv.data[1], packed_w13_s[1])
    assert not torch.equal(layer.w2_weight_scale_inv.data[1], packed_w2_s[1])


def test_partial_requant_incomplete_expert_raises_without_mutating_untouched():
    """Incomplete partial updates on requantized padded experts must fail without mutation."""
    e_cnt, topk, h, tp_size, tp_rank, global_inter = 4, 2, 256, 8, 1, 768
    torch.manual_seed(23)
    ckpt_a = (
        *_quantize_block_fp8(
            torch.randn((e_cnt, global_inter, h), dtype=torch.bfloat16, device="cuda") * 0.02
        ),
        *_quantize_block_fp8(
            torch.randn((e_cnt, global_inter, h), dtype=torch.bfloat16, device="cuda") * 0.02
        ),
        *_quantize_block_fp8(
            torch.randn((e_cnt, h, global_inter), dtype=torch.bfloat16, device="cuda") * 0.02
        ),
    )

    with (
        _moe_runtime(MoeRunnerBackend.TRITON, tp_size=tp_size, tp_rank=tp_rank),
        patch.object(fp8_module, "_tp_refined_moe_block_sizes", return_value=None),
    ):
        layer = _build_and_load_layer(tp_size, e_cnt, h, global_inter, topk, *ckpt_a)
        w13_orig = layer.w13_weight.data.clone()
        w13_s_orig = layer.w13_weight_scale_inv.data.clone()
        w2_orig = layer.w2_weight.data.clone()
        w2_s_orig = layer.w2_weight_scale_inv.data.clone()

        layer.quant_method.restore_weights_before_loading(layer)
        layer.weight_loader(
            param=layer.w13_weight,
            loaded_weight=ckpt_a[0][1],
            weight_name="experts.1.gate_proj.weight",
            shard_id="w1",
            expert_id=1,
        )
        with pytest.raises(ValueError, match="Incomplete partial block-FP8 MoE update"):
            layer.quant_method.process_weights_after_loading(layer)

    assert torch.equal(layer.w13_weight.data, w13_orig)
    assert torch.equal(layer.w13_weight_scale_inv.data, w13_s_orig)
    assert torch.equal(layer.w2_weight.data, w2_orig)
    assert torch.equal(layer.w2_weight_scale_inv.data, w2_s_orig)


def test_concurrent_gate_up_staging():
    """Concurrent gate and up loads must populate both halves of the same expert."""
    param = torch.nn.Parameter(torch.zeros(1, 256, 1), requires_grad=False)
    layer = SimpleNamespace(w13_weight=param)
    with _moe_runtime(MoeRunnerBackend.TRITON, tp_size=8, tp_rank=1):
        method = Fp8MoEMethod(
            Fp8Config(
                is_checkpoint_fp8_serialized=True,
                activation_scheme="dynamic",
                weight_block_size=[128, 128],
            )
        )
    method.weights_padded_for_block_quant = True
    method._block_quant_pad_state = (96, 128, 0, False, (1, 4, 1), (1, 1, 2), True, 1)
    allocated = Barrier(2, timeout=10)

    def allocate(**kwargs):
        data = torch.zeros(1, 192, 1)
        allocated.wait()
        return data

    def load(half):
        staged = method._stage_padded_expert_param(
            layer=layer, param=param, local_expert_id=0, shard_id=("w1", "w3")[half]
        )
        staged.data.chunk(2, dim=1)[half].fill_(half + 1)

    with (
        patch.object(method, "_init_staged_expert_tensor", side_effect=allocate),
        ThreadPoolExecutor(max_workers=2) as pool,
    ):
        list(pool.map(load, (0, 1)))

    gate, up = method._pending_padded_expert_loads[0]["w13_weight"].chunk(2, dim=1)
    assert torch.all(gate == 1)
    assert torch.all(up == 2)


def _reload_checkpoint():
    def quantize(rows, cols):
        return _quantize_block_fp8(
            torch.randn((2, rows, cols), dtype=torch.bfloat16, device="cuda") * 0.02
        )

    return (*quantize(768, 256), *quantize(768, 256), *quantize(256, 768))


@pytest.mark.parametrize("tp_size", [4, 8])
def test_fnuz_padded_expert_reload(tp_size):
    """FNUZ conversion must keep loader metadata and normalize each reload exactly once."""
    checkpoint = _reload_checkpoint()
    with (
        _moe_runtime(MoeRunnerBackend.TRITON, tp_size=tp_size, tp_rank=1),
        patch.object(fp8_module, "_tp_refined_moe_block_sizes", return_value=None),
        patch.object(fp8_module, "_is_fp8_fnuz", True),
    ):
        layer = _build_and_load_layer(tp_size, 2, 256, 768, 1, *checkpoint)
        for scale in (layer.w13_weight_scale_inv, layer.w2_weight_scale_inv):
            assert not scale.format_ue8m0
            assert callable(scale.weight_loader)
        before = {
            name: param.data.view(torch.uint8).clone()
            for name, param in layer.named_parameters()
        }
        method = layer.quant_method
        method.restore_weights_before_loading(layer)
        _load_single_expert(layer, 1, *checkpoint)
        method.process_weights_after_loading(layer)
        if tp_size == 4:
            method.restore_weights_before_loading(layer)
            layer.weight_loader(
                param=layer.w13_weight,
                loaded_weight=checkpoint[0][1],
                weight_name="experts.1.gate_proj.weight",
                shard_id="w1",
                expert_id=1,
            )
            method.process_weights_after_loading(layer)

    for name, param in layer.named_parameters():
        assert torch.equal(param.data.view(torch.uint8), before[name]), name


@pytest.mark.parametrize("shard_id", ["w1", "w3"])
def test_partial_requant_bias_preserves_other_half(shard_id):
    """Replacing one bias on a requantized shard must preserve its sibling and padding."""
    bias = (
        torch.full((2, 96), 1.0, device="cuda"),
        torch.full((2, 96), 2.0, device="cuda"),
        torch.zeros((2, 256), device="cuda"),
    )
    with (
        _moe_runtime(MoeRunnerBackend.TRITON, tp_size=8, tp_rank=1),
        patch.object(fp8_module, "_tp_refined_moe_block_sizes", return_value=None),
    ):
        layer = _build_and_load_layer(
            8, 2, 256, 768, 1, *_reload_checkpoint(), bias=bias
        )
        expected = layer.w13_weight_bias.data.clone()
        start = 0 if shard_id == "w1" else 128
        expected[1, start : start + 96] = 3.0
        layer.quant_method.restore_weights_before_loading(layer)
        layer.weight_loader(
            param=layer.w13_weight_bias,
            loaded_weight=torch.full((768,), 3.0, device="cuda"),
            weight_name="experts.w13_weight_bias",
            shard_id=shard_id,
            expert_id=1,
        )
        layer.quant_method.process_weights_after_loading(layer)

    assert torch.equal(layer.w13_weight_bias.data, expected)


def test_weight_checker_rejects_padded_block_fp8_moe():
    """Weight checker must reject padded block-FP8 MoE layers rather than mis-scaling."""
    quant_cfg = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        activation_scheme="dynamic",
        weight_block_size=[128, 128],
    )
    with _moe_runtime(MoeRunnerBackend.TRITON, tp_size=4, tp_rank=1):
        method = Fp8MoEMethod(quant_cfg)
        assert select_comparable_weight(method) is Fp8BlockComparable
        method.weights_padded_for_block_quant = True
        with pytest.raises(NotImplementedError, match="refined or padded"):
            select_comparable_weight(method)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
