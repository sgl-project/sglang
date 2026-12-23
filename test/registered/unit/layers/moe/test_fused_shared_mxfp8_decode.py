"""CPU unit tests for fused shared-expert MXFP8 decode eligibility and online weight-update guards."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.moe import fp8_block_decode_moe as fm
from sglang.srt.layers.moe import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm
from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
from sglang.srt.layers.quantization.fp8_utils import Mxfp8DenseGemmBackend
from sglang.srt.model_executor.model_runner_components import (
    load_model_utils,
    weight_updater,
)
from sglang.srt.models import deepseek_v2
from sglang.srt.models.deepseek_v2 import DeepseekV2MLP, DeepseekV2MoE
from sglang.srt.runtime_context import get_flags
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_moe_model(
    *,
    top_k: int = 8,
    num_experts: int = 256,
    num_local_experts: int = 256,
    hidden: int = 6144,
    inter: int = 256,
    use_mxfp8: bool = True,
    gu_backend: Mxfp8DenseGemmBackend = Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL,
    dn_backend: Mxfp8DenseGemmBackend = Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL,
    with_shared: bool = True,
    mxfp8_trtllm_layout: bool = True,
    existing_moe_error: str | None = None,
    existing_shared_error: str | None = None,
):
    moe = DeepseekV2MoE.__new__(DeepseekV2MoE)
    torch.nn.Module.__init__(moe)
    moe._shared_expert_tp1 = False
    moe.num_fused_shared_experts = 0
    moe.shared_experts_is_fp8 = True
    moe.shared_experts_weight_block_size = [1, 32] if use_mxfp8 else [128, 128]
    if existing_moe_error is not None:
        moe._derived_weight_cache_error = existing_moe_error

    w13 = torch.nn.Parameter(torch.empty((1,), dtype=torch.uint8), requires_grad=False)
    w13.mxfp8_trtllm_layout = mxfp8_trtllm_layout
    moe.experts = SimpleNamespace(
        supports_routed_deferred_finalize=True,
        w13_weight=w13,
        moe_ep_rank=0,
        num_local_experts=num_local_experts,
        num_experts=num_experts,
        hidden_size=hidden,
        intermediate_size_per_partition=inter,
        moe_runner_config=SimpleNamespace(
            activation="silu",
            is_gated=True,
            gemm1_alpha=None,
            gemm1_beta=None,
            gemm1_clamp_limit=None,
            swiglu_limit=None,
        ),
    )
    moe.topk = SimpleNamespace(topk_config=SimpleNamespace(top_k=top_k))

    if with_shared:
        shared = DeepseekV2MLP.__new__(DeepseekV2MLP)
        torch.nn.Module.__init__(shared)
        shared.swiglu_limit = None
        if existing_shared_error is not None:
            shared._derived_weight_cache_error = existing_shared_error

        def _make_proj(out_dim, in_dim, backend):
            proj = torch.nn.Module()
            proj.bias = None
            proj.weight = torch.nn.Parameter(
                torch.ones((out_dim, in_dim), dtype=torch.float32).to(
                    torch.float8_e4m3fn
                ),
                requires_grad=False,
            )
            scale_dtype = torch.uint8 if use_mxfp8 else torch.float32
            proj.weight_scale_inv = torch.nn.Parameter(
                torch.full((out_dim, in_dim // 32), 127, dtype=scale_dtype),
                requires_grad=False,
            )
            qm = Fp8LinearMethod.__new__(Fp8LinearMethod)
            qm.use_mxfp8 = use_mxfp8
            qm.mxfp8_dense_backend = backend
            proj.quant_method = qm
            return proj

        shared.add_module("gate_up_proj", _make_proj(2 * inter, hidden, gu_backend))
        shared.add_module("down_proj", _make_proj(hidden, inter, dn_backend))
        moe.add_module("shared_experts", shared)
    else:
        moe.shared_experts = None

    model = torch.nn.Module()
    model.add_module("moe", moe)
    return model, moe


def test_shape_predicates_separate_ordinary_topk16_from_fused_shared():
    assert fm.is_supported_shape(256, 16, 6144, 256)
    assert not fm.is_fused_shared_supported_shape(256, 16, 6144, 256)
    assert fm.is_fused_shared_supported_shape(256, 15, 6144, 256)
    assert fm.is_fused_shared_supported_shape(256, 10, 6144, 256)
    assert fm.is_fused_shared_supported_shape(256, 8, 6144, 256)
    assert not fm.is_packed_router_supported_shape(256, 16, 6144, 256)
    assert fm.is_packed_router_supported_shape(256, 8, 6144, 256)


def test_fused_router_smem_predicate_and_jit_exports(monkeypatch):
    # Matrix of (E, K, ordinary, fused_router, fused_shared, packed_router, expected_bytes)
    cases = [
        (256, 8, True, True, True, True, 20608),
        (256, 16, True, True, False, False, 28800),
        (768, 16, True, False, False, False, 53376),
        (896, 8, True, False, True, False, 51328),
        (896, 16, True, False, False, False, 59520),
        # Exact static-smem boundary around 48 KiB (49152 bytes) with E % 32 == 0.
        (800, 10, True, True, True, False, 48768),
        (800, 11, True, False, True, False, 49792),
        (832, 8, True, True, True, False, 48256),
        (864, 8, True, False, True, False, 49792),
    ]
    for e, k, exp_ord, exp_fr, exp_fs, exp_pk, exp_bytes in cases:
        assert fm.fused_router_static_smem_bytes(e, k) == exp_bytes
        assert fm.is_supported_shape(e, k, 6144, 256) is exp_ord
        assert fm.is_fused_router_supported_shape(e, k, 6144, 256) is exp_fr
        assert fm.is_fused_shared_supported_shape(e, k, 6144, 256) is exp_fs
        assert fm.is_packed_router_supported_shape(e, k, 6144, 256) is exp_pk

    captured = []

    class _FakeMod:
        def workspace_bytes(self):
            return 1024

    def _fake_load_jit(*args, cuda_wrappers=None, **kwargs):
        captured.append((args[0], [name for name, _ in cuda_wrappers]))
        return _FakeMod()

    monkeypatch.setattr(fm, "load_jit", _fake_load_jit)
    for e, k, expected_ord_exports in [
        (256, 8, ["run", "run_fused_router", "workspace_bytes"]),
        (256, 16, ["run", "run_fused_router", "workspace_bytes"]),
        (768, 16, ["run", "workspace_bytes"]),
        (896, 8, ["run", "workspace_bytes"]),
        (896, 16, ["run", "workspace_bytes"]),
    ]:
        captured.clear()
        fm._jit_module.__wrapped__(e, k, 6144, 256, 16)
        assert captured == [("fp8_block_decode_moe", expected_ord_exports)]

    for e, k, expected_fs_exports in [
        (
            256,
            8,
            [
                "run_shared",
                "run_fused_router_shared",
                "run_packed_router_shared",
                "workspace_bytes",
            ],
        ),
        (
            512,
            8,
            ["run_shared", "run_fused_router_shared", "workspace_bytes"],
        ),
        (896, 8, ["run_shared", "workspace_bytes"]),
    ]:
        captured.clear()
        fm._jit_fused_shared_module.__wrapped__(e, k, 6144, 256, 16)
        assert captured == [("fp8_block_decode_moe_fused_shared", expected_fs_exports)]

    # Direct wrapper calls fail cleanly before JIT lookup when shape exceeds fused-router smem.
    x = torch.empty((1, 6144), dtype=torch.bfloat16)
    logits = torch.empty((1, 896), dtype=torch.bfloat16)
    bias = torch.empty((896,), dtype=torch.float32)
    w13 = torch.empty((896, 512, 6144), dtype=torch.uint8)
    w13_s = torch.empty((896, 512, 192), dtype=torch.uint8)
    w2 = torch.empty((896, 6144, 256), dtype=torch.uint8)
    w2_s = torch.empty((896, 6144, 8), dtype=torch.uint8)
    sh_w13 = torch.empty((512, 6144), dtype=torch.uint8)
    sh_w13_s = torch.empty((512, 192), dtype=torch.uint8)
    sh_w2 = torch.empty((6144, 256), dtype=torch.uint8)
    sh_w2_s = torch.empty((6144, 8), dtype=torch.uint8)
    with pytest.raises(ValueError, match="fp8_block_decode_moe_fused_router"):
        fm.fp8_block_decode_moe_fused_router(
            x,
            logits,
            bias,
            w13,
            w13_s,
            w2,
            w2_s,
            top_k=16,
            renormalize=True,
            routed_scaling_factor=1.0,
            apply_scale=True,
        )
    with pytest.raises(ValueError, match="fp8_block_decode_moe_fused_router_shared"):
        fm.fp8_block_decode_moe_fused_router_shared(
            x,
            logits,
            bias,
            w13,
            w13_s,
            w2,
            w2_s,
            sh_w13,
            sh_w13_s,
            sh_w2,
            sh_w2_s,
            top_k=8,
            renormalize=True,
            routed_scaling_factor=1.0,
            apply_scale=True,
        )
    packed_ka = torch.empty((1, 896), dtype=torch.int64)
    with pytest.raises(ValueError, match="fp8_block_decode_moe_packed_router_shared"):
        fm.fp8_block_decode_moe_packed_router_shared(
            x,
            packed_ka,
            w13,
            w13_s,
            w2,
            w2_s,
            sh_w13,
            sh_w13_s,
            sh_w2,
            sh_w2_s,
            top_k=8,
            renormalize=True,
            routed_scaling_factor=1.0,
            apply_scale=True,
        )


def test_fused_router_runtime_fallback_when_smem_exceeds_limit(monkeypatch):
    monkeypatch.setattr(fm, "is_supported_arch", lambda: True)
    called = []
    monkeypatch.setattr(
        fm,
        "fp8_block_decode_moe_fused_router",
        lambda *a, **kw: called.append("fused_router"),
    )
    monkeypatch.setattr(
        fm,
        "fp8_block_decode_moe_fused_router_shared",
        lambda *a, **kw: called.append("fused_router_shared"),
    )

    hidden_states = torch.empty((2, 6144), dtype=torch.bfloat16)
    w13 = torch.empty((1,), dtype=torch.uint8)
    w13.mxfp8_trtllm_layout = True
    quant_info = SimpleNamespace(
        w13_weight=w13,
        local_num_experts=896,
        local_expert_offset=0,
        weight_block_k=32,
        intermediate_size=256,
    )
    topk_output = SimpleNamespace(
        num_token_non_padded=None,
        expert_location_dispatch_info=None,
        router_logits=torch.empty((2, 896), dtype=torch.bfloat16),
        topk_config=SimpleNamespace(
            correction_bias=torch.empty((896,), dtype=torch.float32),
            aot_gate_numerics=True,
            scoring_func="sigmoid",
            num_expert_group=1,
            shared_experts=SimpleNamespace(num_fused_shared_experts=0),
            top_k=8,
        ),
    )
    runner_config = SimpleNamespace(
        activation="silu",
        is_gated=True,
        gemm1_alpha=None,
        gemm1_beta=None,
        gemm1_clamp_limit=None,
        swiglu_limit=None,
    )

    with get_flags().moe.override(
        a2a_backend=MoeA2ABackend.NONE,
        runner_backend=MoeRunnerBackend.FLASHINFER_TRTLLM_FP8_BLOCK_DECODE,
    ):
        res = flashinfer_trtllm._try_cuda_fp8_block_decode_moe_fused_router(
            hidden_states, topk_output, quant_info, runner_config
        )
    assert res is None
    assert called == []


def test_startup_registration_rejects_online_weight_updates_before_mutation(
    monkeypatch,
):
    monkeypatch.setattr(deepseek_v2, "_is_cuda", True)
    monkeypatch.setattr(fm, "is_supported_arch", lambda: True)
    monkeypatch.setattr(
        flashinfer_trtllm,
        "pack_shared_expert_block_fp8_for_mxfp8_moe",
        lambda w13, s13, w2, s2: (w13.clone(), s13.clone(), w2.clone(), s2.clone()),
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(flashinfer_trtllm, "_SHARED_EXPERT_MXFP8_CACHE", {})

    with get_flags().moe.override(
        a2a_backend=MoeA2ABackend.NONE,
        runner_backend=MoeRunnerBackend.FLASHINFER_TRTLLM_FP8_BLOCK_DECODE,
    ):
        model, moe = _make_moe_model(top_k=8, hidden=256, inter=128)
        assert moe._supports_fused_shared_mxfp8_decode is True

        # Startup registration runs before any forward and marks both moe and shared_experts.
        load_model_utils.maybe_precompile_model_kernels_after_loading(model, "cpu")
        err_before_fwd = weight_updater._unsupported_derived_weight_cache_error(model)
        assert (
            err_before_fwd == flashinfer_trtllm._FUSED_SHARED_MXFP8_WEIGHT_UPDATE_ERROR
        )
        assert "Reload the model" in err_before_fwd
        assert "--moe-runner-backend" in err_before_fwd

        updater = weight_updater.WeightUpdater(
            tp_rank=0,
            device="cpu",
            gpu_id=0,
            model_config=None,
            custom_weight_loaders={},
            get_model=lambda: model,
            update_model_fields=lambda *args, **kwargs: None,
            recapture_cuda_graph=lambda: None,
            get_model_runner=lambda: None,
        )
        monkeypatch.setattr(
            weight_updater,
            "get_model",
            lambda: SimpleNamespace(weight_cache_mode="off"),
        )
        original = moe.shared_experts.gate_up_proj.weight.detach().clone()
        replacement = torch.full_like(original.float(), 7.0).to(torch.float8_e4m3fn)
        for fmt in ("direct", None, "flattened_bucket"):
            ok, msg = updater.update_weights_from_tensor(
                [("moe.shared_experts.gate_up_proj.weight", replacement)],
                load_format=fmt,
            )
            assert ok is False
            assert msg == err_before_fwd
            assert torch.equal(
                moe.shared_experts.gate_up_proj.weight.view(torch.uint8),
                original.view(torch.uint8),
            )

        # Also remains protected after packing during forward.
        packed = moe._get_fused_shared_mxfp8_weights()
        assert packed is not None
        assert (
            weight_updater._unsupported_derived_weight_cache_error(model)
            == err_before_fwd
        )


def test_preserves_existing_derived_error_and_ignores_non_eligible_configs(monkeypatch):
    monkeypatch.setattr(deepseek_v2, "_is_cuda", True)
    monkeypatch.setattr(fm, "is_supported_arch", lambda: True)

    with get_flags().moe.override(
        a2a_backend=MoeA2ABackend.NONE,
        runner_backend=MoeRunnerBackend.FLASHINFER_TRTLLM_FP8_BLOCK_DECODE,
    ):
        # Existing _derived_weight_cache_error is preserved on both moe and shared_experts.
        model_pre, moe_pre = _make_moe_model(
            top_k=8,
            hidden=256,
            inter=128,
            existing_moe_error="prior-moe-error",
            existing_shared_error="prior-shared-error",
        )
        load_model_utils.maybe_precompile_model_kernels_after_loading(model_pre, "cpu")
        assert moe_pre._derived_weight_cache_error == "prior-moe-error"
        assert (
            moe_pre.shared_experts._derived_weight_cache_error == "prior-shared-error"
        )

        # Non-eligible configs must NOT register any restriction.
        non_eligible_cases = [
            dict(top_k=16, hidden=256, inter=128),
            dict(top_k=8, hidden=256, inter=128, use_mxfp8=False),
            dict(
                top_k=8,
                hidden=256,
                inter=128,
                gu_backend=Mxfp8DenseGemmBackend.FLASHINFER_TRTLLM,
            ),
            dict(
                top_k=8,
                hidden=256,
                inter=128,
                dn_backend=Mxfp8DenseGemmBackend.FLASHINFER_TRTLLM,
            ),
            dict(top_k=8, hidden=256, inter=128, with_shared=False),
            dict(top_k=8, hidden=256, inter=128, mxfp8_trtllm_layout=False),
            dict(top_k=8, hidden=256, inter=128, num_local_experts=32),
        ]
        for kwargs in non_eligible_cases:
            model_ne, moe_ne = _make_moe_model(**kwargs)
            assert moe_ne._supports_fused_shared_mxfp8_decode is False
            load_model_utils.maybe_precompile_model_kernels_after_loading(
                model_ne, "cpu"
            )
            assert (
                weight_updater._unsupported_derived_weight_cache_error(model_ne) is None
            )

        # Non-SM10x arch also remains ineligible.
        monkeypatch.setattr(fm, "is_supported_arch", lambda: False)
        model_arch, moe_arch = _make_moe_model(top_k=8, hidden=256, inter=128)
        assert moe_arch._supports_fused_shared_mxfp8_decode is False
        load_model_utils.maybe_precompile_model_kernels_after_loading(model_arch, "cpu")
        assert (
            weight_updater._unsupported_derived_weight_cache_error(model_arch) is None
        )

    # Switching away from flashinfer_trtllm_fp8_block_decode runner disables fusion cleanly.
    monkeypatch.setattr(fm, "is_supported_arch", lambda: True)
    with get_flags().moe.override(
        a2a_backend=MoeA2ABackend.NONE,
        runner_backend=MoeRunnerBackend.TRITON,
    ):
        model_triton, moe_triton = _make_moe_model(top_k=8, hidden=256, inter=128)
        assert moe_triton._supports_fused_shared_mxfp8_decode is False
        load_model_utils.maybe_precompile_model_kernels_after_loading(
            model_triton, "cpu"
        )
        assert (
            weight_updater._unsupported_derived_weight_cache_error(model_triton) is None
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
