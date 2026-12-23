"""Host-side eligibility and allocation guards for MegaMoE fused shared experts."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from sglang.srt.layers.moe import MoeA2ABackend, mega_moe
from sglang.srt.layers.quantization.fp8_utils import Mxfp8DenseGemmBackend
from sglang.srt.model_executor.model_runner_components import weight_updater
from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
from sglang.srt.runtime_context import get_flags
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_mxfp8_shared_moe(
    *,
    gu_backend=None,
    dn_backend=None,
    gu_keep_plain: bool = False,
    dn_keep_plain: bool = False,
    w13_shape=(256, 512, 6144),
    w2_shape=(256, 6144, 256),
    layout="gate_up_block8",
    blockwise_128: bool = False,
    num_fused_shared_experts: int = 0,
    shared_is_fp8: bool = True,
    weight_block_size=(1, 32),
    w13_dtype=torch.float8_e4m3fn,
    nvfp4: bool = False,
    w4a4: bool = False,
):
    def _linear(shape, backend, keep_plain):
        lin = SimpleNamespace(
            weight=torch.empty(shape, dtype=torch.float8_e4m3fn, device="meta"),
            bias=None,
            quant_method=SimpleNamespace(mxfp8_dense_backend=backend),
        )
        if keep_plain:
            lin.keep_plain_weight_layout = True
        return lin

    moe = DeepseekV2MoE.__new__(DeepseekV2MoE)
    torch.nn.Module.__init__(moe)
    moe.moe_a2a_backend = MoeA2ABackend.MEGAMOE
    moe.experts = SimpleNamespace(
        _mega_moe_weights_built=True,
        _mega_moe_weight_layout=layout,
        _mega_moe_blockwise_128=blockwise_128,
        _mega_moe_nvfp4=nvfp4,
        _mega_moe_w4a4=w4a4,
        w13_weight=torch.empty(w13_shape, dtype=w13_dtype, device="meta"),
        w2_weight=torch.empty(w2_shape, dtype=w13_dtype, device="meta"),
    )
    moe.shared_experts = SimpleNamespace(
        gate_up_proj=_linear((512, 6144), gu_backend, gu_keep_plain),
        down_proj=_linear((6144, 256), dn_backend, dn_keep_plain),
    )
    moe.num_fused_shared_experts = num_fused_shared_experts
    moe.shared_experts_is_fp8 = shared_is_fp8
    moe.shared_experts_weight_block_size = list(weight_block_size)
    moe.mega_shared_l1_weights = None
    moe.mega_shared_l2_weights = None
    return moe


@pytest.mark.parametrize(
    "gu_backend,dn_backend,gu_keep_plain,dn_keep_plain,expected",
    [
        (
            Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL,
            Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL,
            False,
            False,
            True,
        ),
        (
            Mxfp8DenseGemmBackend.FLASHINFER_CUTLASS,
            Mxfp8DenseGemmBackend.FLASHINFER_CUTLASS,
            False,
            False,
            True,
        ),
        (
            Mxfp8DenseGemmBackend.DEEP_GEMM,
            Mxfp8DenseGemmBackend.DEEP_GEMM,
            False,
            False,
            True,
        ),
        (None, None, False, False, True),
        (
            Mxfp8DenseGemmBackend.FLASHINFER_TRTLLM,
            Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL,
            False,
            False,
            False,
        ),
        (
            Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL,
            Mxfp8DenseGemmBackend.FLASHINFER_TRTLLM,
            False,
            False,
            False,
        ),
        (
            Mxfp8DenseGemmBackend.FLASHINFER_TRTLLM,
            Mxfp8DenseGemmBackend.FLASHINFER_TRTLLM,
            True,
            True,
            True,
        ),
        (
            Mxfp8DenseGemmBackend.FLASHINFER_TRTLLM,
            Mxfp8DenseGemmBackend.FLASHINFER_TRTLLM,
            True,
            False,
            False,
        ),
    ],
)
def test_should_fuse_shared_checks_canonical_dense_layout(
    monkeypatch, gu_backend, dn_backend, gu_keep_plain, dn_keep_plain, expected
):
    monkeypatch.setattr(mega_moe, "is_sm100_supported", lambda: True)
    monkeypatch.setattr(mega_moe, "_is_mega_moe_localization_enabled", lambda: False)
    moe = _make_mxfp8_shared_moe(
        gu_backend=gu_backend,
        dn_backend=dn_backend,
        gu_keep_plain=gu_keep_plain,
        dn_keep_plain=dn_keep_plain,
    )
    with get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE):
        assert mega_moe.should_fuse_mega_moe_shared_experts(moe) is expected


def test_should_fuse_shared_rejects_shuffled_markers_and_incompatible_layouts(
    monkeypatch,
):
    monkeypatch.setattr(mega_moe, "is_sm100_supported", lambda: True)
    monkeypatch.setattr(mega_moe, "_is_mega_moe_localization_enabled", lambda: False)
    with get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE):
        moe_shuffled_scale = _make_mxfp8_shared_moe()
        moe_shuffled_scale.shared_experts.gate_up_proj.weight_scale_inv_shuffled = (
            torch.empty((1,), dtype=torch.uint8, device="meta")
        )
        assert not mega_moe.should_fuse_mega_moe_shared_experts(moe_shuffled_scale)

        moe_shuffled_attr = _make_mxfp8_shared_moe()
        moe_shuffled_attr.shared_experts.down_proj.weight.is_shuffled = True
        assert not mega_moe.should_fuse_mega_moe_shared_experts(moe_shuffled_attr)

        assert not mega_moe.should_fuse_mega_moe_shared_experts(
            _make_mxfp8_shared_moe(blockwise_128=True)
        )
        assert not mega_moe.should_fuse_mega_moe_shared_experts(
            _make_mxfp8_shared_moe(layout="row_shuffled")
        )
        assert not mega_moe.should_fuse_mega_moe_shared_experts(
            _make_mxfp8_shared_moe(num_fused_shared_experts=1)
        )
        assert not mega_moe.should_fuse_mega_moe_shared_experts(
            _make_mxfp8_shared_moe(shared_is_fp8=False)
        )
        assert not mega_moe.should_fuse_mega_moe_shared_experts(
            _make_mxfp8_shared_moe(w4a4=True)
        )
        assert mega_moe.should_fuse_mega_moe_shared_experts(
            _make_mxfp8_shared_moe(w13_dtype=torch.uint8)
        )


def test_should_fuse_shared_rejects_localized_mxfp8_routed_weights(monkeypatch):
    monkeypatch.setattr(mega_moe, "is_sm100_supported", lambda: True)
    monkeypatch.setattr(mega_moe, "_is_mega_moe_localization_enabled", lambda: False)
    with get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE):
        assert mega_moe.should_fuse_mega_moe_shared_experts(_make_mxfp8_shared_moe())
        assert not mega_moe.should_fuse_mega_moe_shared_experts(
            _make_mxfp8_shared_moe(w13_shape=(256, 2, 256, 6144))
        )
        assert not mega_moe.should_fuse_mega_moe_shared_experts(
            _make_mxfp8_shared_moe(w2_shape=(256, 2, 3072, 256))
        )

        monkeypatch.setattr(mega_moe, "_is_mega_moe_localization_enabled", lambda: True)
        assert not mega_moe.should_fuse_mega_moe_shared_experts(
            _make_mxfp8_shared_moe()
        )
        # Pre-existing fp8xfp4 localized shared fusion stays enabled.
        assert mega_moe.should_fuse_mega_moe_shared_experts(
            _make_mxfp8_shared_moe(w13_dtype=torch.uint8)
        )


def test_should_auto_fuse_shared_requires_mxfp8_sm100_and_deepgemm_030(monkeypatch):
    monkeypatch.setattr(mega_moe, "_is_mega_moe_localization_enabled", lambda: False)

    fake_dg_030 = ModuleType("deep_gemm")
    fake_dg_030.get_symm_buffer_for_mega_moe = lambda group, num_experts, recipe=None: (
        None
    )
    fake_dg_029 = ModuleType("deep_gemm")
    fake_dg_029.get_symm_buffer_for_mega_moe = lambda group, num_experts: None

    with get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE):
        monkeypatch.setattr(mega_moe, "is_sm100_supported", lambda: True)
        monkeypatch.setitem(sys.modules, "deep_gemm", fake_dg_030)
        assert mega_moe.should_auto_fuse_mega_moe_shared_experts(
            _make_mxfp8_shared_moe()
        )
        # Block-128 FP8 never auto-fuses (both default and blockwise_128=True).
        assert not mega_moe.should_auto_fuse_mega_moe_shared_experts(
            _make_mxfp8_shared_moe(weight_block_size=(128, 128), blockwise_128=False)
        )
        assert not mega_moe.should_auto_fuse_mega_moe_shared_experts(
            _make_mxfp8_shared_moe(weight_block_size=(128, 128), blockwise_128=True)
        )
        # W4A8 fp8xfp4 stays on DeepSeek-V4's explicit precompile path, not auto-fuse.
        assert not mega_moe.should_auto_fuse_mega_moe_shared_experts(
            _make_mxfp8_shared_moe(w13_dtype=torch.uint8)
        )
        # Older DeepGEMM (< 0.3.0) stays off.
        monkeypatch.setitem(sys.modules, "deep_gemm", fake_dg_029)
        assert not mega_moe.should_auto_fuse_mega_moe_shared_experts(
            _make_mxfp8_shared_moe()
        )
        # Missing deep_gemm stays off cleanly.
        monkeypatch.setitem(sys.modules, "deep_gemm", None)
        assert not mega_moe.should_auto_fuse_mega_moe_shared_experts(
            _make_mxfp8_shared_moe()
        )
        # Hopper / non-SM100 stays off even with DeepGEMM 0.3.0.
        monkeypatch.setitem(sys.modules, "deep_gemm", fake_dg_030)
        monkeypatch.setattr(mega_moe, "is_sm100_supported", lambda: False)
        assert not mega_moe.should_auto_fuse_mega_moe_shared_experts(
            _make_mxfp8_shared_moe()
        )


def test_should_auto_fuse_shared_declines_lora_config_and_wrappers(monkeypatch):
    from sglang.srt.lora.layers import RowParallelLinearWithLoRA

    fake_dg_030 = ModuleType("deep_gemm")
    fake_dg_030.get_symm_buffer_for_mega_moe = lambda group, num_experts, recipe=None: (
        None
    )
    fake_dg_030.transform_weights_for_mega_moe = lambda *a: a
    fake_dg_030.transform_sf_into_required_layout = lambda *a, **k: a[0]
    fake_buf = SimpleNamespace(buffer=torch.empty(0, dtype=torch.uint8))

    monkeypatch.setitem(sys.modules, "deep_gemm", fake_dg_030)
    monkeypatch.setattr(mega_moe, "is_sm100_supported", lambda: True)
    monkeypatch.setattr(mega_moe, "_is_mega_moe_localization_enabled", lambda: False)
    monkeypatch.setattr(mega_moe, "_use_amd_flydsl_mega_moe", lambda _: False)
    monkeypatch.setattr(mega_moe, "is_mega_moe_experts_ready", lambda _: True)
    monkeypatch.setattr(mega_moe, "_ep_fp8_block_experts", lambda _: False)
    monkeypatch.setattr(mega_moe, "_mega_moe_buffer", lambda _: fake_buf)
    monkeypatch.setattr(mega_moe, "_destroy_mega_moe_localizer", lambda: None)

    with get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE):
        # 1) Pre-attachment config gate: enable_lora or lora_paths suppresses auto-fusion.
        monkeypatch.setattr(
            mega_moe,
            "get_context",
            lambda: SimpleNamespace(
                is_config_namespace_published=lambda n: n == "lora"
            ),
        )
        for enable_lora, lora_paths, expected in (
            (False, None, True),
            (True, None, False),
            (False, ["adapter"], False),
        ):
            monkeypatch.setattr(
                mega_moe,
                "get_lora",
                lambda el=enable_lora, lp=lora_paths: SimpleNamespace(
                    enable_lora=el, lora_paths=lp
                ),
            )
            assert (
                mega_moe.should_auto_fuse_mega_moe_shared_experts(
                    _make_mxfp8_shared_moe()
                )
                is expected
            )

        # 2) Post-attachment defensive wrapper check: real RowParallelLinearWithLoRA on
        # shared down_proj with real build_mega_moe_shared_weights (unmocked) must NOT crash.
        monkeypatch.setattr(
            mega_moe,
            "get_context",
            lambda: SimpleNamespace(is_config_namespace_published=lambda _: False),
        )
        moe = _make_mxfp8_shared_moe()
        for attr in ("gate_up_proj", "down_proj"):
            src = getattr(moe.shared_experts, attr)
            base = torch.nn.Module()
            base.weight = torch.nn.Parameter(src.weight, requires_grad=False)
            base.bias = None
            base.weight_scale_inv = torch.nn.Parameter(
                torch.empty(
                    (src.weight.shape[0], src.weight.shape[1] // 32), device="meta"
                ),
                requires_grad=False,
            )
            base.quant_method = SimpleNamespace(
                mxfp8_dense_backend=None,
                quant_config=SimpleNamespace(weight_block_size=[1, 32]),
            )
            setattr(
                moe.shared_experts,
                attr,
                RowParallelLinearWithLoRA(base, None) if attr == "down_proj" else base,
            )
        model = torch.nn.Module()
        model.add_module("moe", moe)
        assert not mega_moe.should_auto_fuse_mega_moe_shared_experts(moe)
        mega_moe.allocate_mega_moe_buffers(model)
        assert moe.mega_shared_l1_weights is None
        assert moe.mega_shared_l2_weights is None


def test_allocate_mega_moe_buffers_guards_shuffled_and_localized_weights(monkeypatch):
    def _run_alloc(moe, *, localized_flag: bool = False, dg_030: bool = True):
        model = torch.nn.Module()
        model.add_module("moe", moe)
        fake_buf = SimpleNamespace(buffer=torch.empty(0, dtype=torch.uint8))
        build_mock = MagicMock(return_value=("l1_packed", "l2_packed"))
        monkeypatch.setattr(mega_moe, "_use_amd_flydsl_mega_moe", lambda _: False)
        monkeypatch.setattr(mega_moe, "is_sm100_supported", lambda: True)
        monkeypatch.setattr(mega_moe, "is_mega_moe_experts_ready", lambda _: True)
        monkeypatch.setattr(mega_moe, "_ep_fp8_block_experts", lambda _: False)
        monkeypatch.setattr(
            mega_moe, "_deep_gemm_supports_mega_moe_030", lambda: dg_030
        )
        monkeypatch.setattr(mega_moe, "_mega_moe_buffer", lambda _: fake_buf)
        monkeypatch.setattr(
            mega_moe, "_is_mega_moe_localization_enabled", lambda: localized_flag
        )
        monkeypatch.setattr(mega_moe, "_destroy_mega_moe_localizer", lambda: None)
        monkeypatch.setattr(mega_moe, "build_mega_moe_shared_weights", build_mock)
        with get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE):
            mega_moe.allocate_mega_moe_buffers(model)
        return build_mock

    moe_ok = _make_mxfp8_shared_moe(
        gu_backend=Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL,
        dn_backend=Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL,
    )
    assert _run_alloc(moe_ok).call_count == 1
    assert moe_ok.mega_shared_l1_weights == "l1_packed"
    assert moe_ok.mega_shared_l2_weights == "l2_packed"

    moe_old_dg = _make_mxfp8_shared_moe(
        gu_backend=Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL,
        dn_backend=Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL,
    )
    assert _run_alloc(moe_old_dg, dg_030=False).call_count == 0
    assert moe_old_dg.mega_shared_l1_weights is None

    moe_block128 = _make_mxfp8_shared_moe(
        gu_backend=Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL,
        dn_backend=Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL,
        weight_block_size=(128, 128),
    )
    assert _run_alloc(moe_block128).call_count == 0
    assert moe_block128.mega_shared_l1_weights is None

    moe_shuffled = _make_mxfp8_shared_moe(
        gu_backend=Mxfp8DenseGemmBackend.FLASHINFER_TRTLLM,
        dn_backend=Mxfp8DenseGemmBackend.FLASHINFER_TRTLLM,
    )
    assert _run_alloc(moe_shuffled).call_count == 0
    assert moe_shuffled.mega_shared_l1_weights is None

    moe_localized_4d = _make_mxfp8_shared_moe(w13_shape=(256, 2, 256, 6144))
    assert _run_alloc(moe_localized_4d, localized_flag=True).call_count == 0
    assert moe_localized_4d.mega_shared_l1_weights is None
    assert _run_alloc(moe_localized_4d, localized_flag=False).call_count == 0
    assert moe_localized_4d.mega_shared_l1_weights is None

    moe_fp8xfp4_4d = _make_mxfp8_shared_moe(
        w13_shape=(256, 2, 256, 6144), w13_dtype=torch.uint8
    )
    assert _run_alloc(moe_fp8xfp4_4d, localized_flag=True).call_count == 0
    assert moe_fp8xfp4_4d.mega_shared_l1_weights is None


def test_fused_shared_blocks_online_weight_update_before_mutation(monkeypatch):
    def _build_cpu_model(
        *,
        gu_backend=Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL,
        w13_shape=(2, 8, 16),
        w2_shape=(2, 16, 4),
    ):
        moe = DeepseekV2MoE.__new__(DeepseekV2MoE)
        torch.nn.Module.__init__(moe)
        moe.moe_a2a_backend = MoeA2ABackend.MEGAMOE
        moe.experts = SimpleNamespace(
            _mega_moe_weights_built=True,
            _mega_moe_weight_layout="gate_up_block8",
            _mega_moe_blockwise_128=False,
            _mega_moe_nvfp4=False,
            _mega_moe_w4a4=False,
            w13_weight=torch.empty(w13_shape, dtype=torch.float8_e4m3fn),
            w2_weight=torch.empty(w2_shape, dtype=torch.float8_e4m3fn),
        )
        gu = torch.nn.Module()
        gu.weight = torch.nn.Parameter(
            torch.ones((8, 16), dtype=torch.float32).to(torch.float8_e4m3fn),
            requires_grad=False,
        )
        gu.bias = None
        gu.quant_method = SimpleNamespace(mxfp8_dense_backend=gu_backend)
        dn = torch.nn.Module()
        dn.weight = torch.nn.Parameter(
            torch.ones((16, 4), dtype=torch.float32).to(torch.float8_e4m3fn),
            requires_grad=False,
        )
        dn.bias = None
        dn.quant_method = SimpleNamespace(mxfp8_dense_backend=gu_backend)
        se = torch.nn.Module()
        se.add_module("gate_up_proj", gu)
        se.add_module("down_proj", dn)
        moe.add_module("shared_experts", se)
        moe.num_fused_shared_experts = 0
        moe.shared_experts_is_fp8 = True
        moe.shared_experts_weight_block_size = [1, 32]
        moe.mega_shared_l1_weights = None
        moe.mega_shared_l2_weights = None
        model = torch.nn.Module()
        model.add_module("moe", moe)
        return model, moe

    def _run_alloc(model, *, dg_030: bool = True, localized_flag: bool = False):
        fake_buf = SimpleNamespace(buffer=torch.empty(0, dtype=torch.uint8))
        monkeypatch.setattr(mega_moe, "_use_amd_flydsl_mega_moe", lambda _: False)
        monkeypatch.setattr(mega_moe, "is_sm100_supported", lambda: True)
        monkeypatch.setattr(mega_moe, "is_mega_moe_experts_ready", lambda _: True)
        monkeypatch.setattr(mega_moe, "_ep_fp8_block_experts", lambda _: False)
        monkeypatch.setattr(
            mega_moe, "_deep_gemm_supports_mega_moe_030", lambda: dg_030
        )
        monkeypatch.setattr(mega_moe, "_mega_moe_buffer", lambda _: fake_buf)
        monkeypatch.setattr(
            mega_moe, "_is_mega_moe_localization_enabled", lambda: localized_flag
        )
        monkeypatch.setattr(mega_moe, "_destroy_mega_moe_localizer", lambda: None)
        monkeypatch.setattr(
            mega_moe,
            "build_mega_moe_shared_weights",
            lambda se: (
                (se.gate_up_proj.weight.detach().clone(), None),
                (se.down_proj.weight.detach().clone(), None),
            ),
        )
        with get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE):
            mega_moe.allocate_mega_moe_buffers(model)

    model_fused, moe_fused = _build_cpu_model()
    _run_alloc(model_fused, dg_030=True)
    err = weight_updater._unsupported_derived_weight_cache_error(model_fused)
    assert err == mega_moe.mega_moe_online_update_error()
    assert moe_fused._derived_weight_cache_error == (
        mega_moe._FUSED_SHARED_WEIGHT_UPDATE_ERROR
    )

    original = moe_fused.shared_experts.gate_up_proj.weight.detach().clone()
    replacement = torch.full((8, 16), 7.0, dtype=torch.float32).to(torch.float8_e4m3fn)
    updater = weight_updater.WeightUpdater(
        tp_rank=0,
        device="cpu",
        gpu_id=0,
        model_config=None,
        custom_weight_loaders={},
        get_model=lambda: model_fused,
        update_model_fields=lambda *args, **kwargs: None,
        recapture_cuda_graph=lambda: None,
        get_model_runner=lambda: None,
    )
    monkeypatch.setattr(
        weight_updater,
        "assert_weight_cache_inactive",
        lambda op: None,
    )
    ok, msg = updater.update_weights_from_tensor(
        [("moe.shared_experts.gate_up_proj.weight", replacement)],
        load_format="direct",
    )
    assert ok is False
    assert msg == err
    assert torch.equal(
        moe_fused.shared_experts.gate_up_proj.weight.view(torch.uint8),
        original.view(torch.uint8),
    )

    model_disabled, moe_disabled = _build_cpu_model()
    _run_alloc(model_disabled, dg_030=False)
    assert getattr(moe_disabled, "_derived_weight_cache_error", None) is None

    model_shuffled, moe_shuffled = _build_cpu_model(
        gu_backend=Mxfp8DenseGemmBackend.FLASHINFER_TRTLLM
    )
    _run_alloc(model_shuffled, dg_030=True)
    assert getattr(moe_shuffled, "_derived_weight_cache_error", None) is None

    model_localized, moe_localized = _build_cpu_model(w13_shape=(2, 2, 4, 16))
    _run_alloc(model_localized, dg_030=True, localized_flag=True)
    assert getattr(moe_localized, "_derived_weight_cache_error", None) is None


def test_precompile_installed_fused_shared_blocks_online_weight_update(monkeypatch):
    moe = DeepseekV2MoE.__new__(DeepseekV2MoE)
    torch.nn.Module.__init__(moe)
    moe.moe_a2a_backend = MoeA2ABackend.MEGAMOE
    moe.experts = SimpleNamespace(
        _mega_moe_weights_built=True,
        _mega_moe_weight_layout="gate_up_block8",
        _mega_moe_blockwise_128=False,
        _mega_moe_nvfp4=False,
        _mega_moe_w4a4=False,
        w13_weight=torch.empty((2, 8, 16), dtype=torch.float8_e4m3fn),
        w2_weight=torch.empty((2, 16, 4), dtype=torch.float8_e4m3fn),
    )
    gu = torch.nn.Module()
    gu.weight = torch.nn.Parameter(
        torch.ones((8, 16), dtype=torch.float32).to(torch.float8_e4m3fn),
        requires_grad=False,
    )
    gu.bias = None
    gu.quant_method = SimpleNamespace(
        mxfp8_dense_backend=Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL
    )
    dn = torch.nn.Module()
    dn.weight = torch.nn.Parameter(
        torch.ones((16, 4), dtype=torch.float32).to(torch.float8_e4m3fn),
        requires_grad=False,
    )
    dn.bias = None
    dn.quant_method = SimpleNamespace(
        mxfp8_dense_backend=Mxfp8DenseGemmBackend.FLASHINFER_CUTEDSL
    )
    se = torch.nn.Module()
    se.add_module("gate_up_proj", gu)
    se.add_module("down_proj", dn)
    moe.add_module("shared_experts", se)
    moe.num_fused_shared_experts = 0
    moe.shared_experts_is_fp8 = True
    moe.shared_experts_weight_block_size = [1, 32]
    moe.mega_shared_l1_weights = None
    moe.mega_shared_l2_weights = None
    model = torch.nn.Module()
    model.add_module("moe", moe)

    fake_deep_gemm = ModuleType("deep_gemm")
    fake_deep_gemm.transform_weights_for_mega_moe = lambda l1, l2: (
        (l1[0].detach().clone(), l1[1]),
        (l2[0].detach().clone(), l2[1]),
    )
    fake_buf = SimpleNamespace(buffer=torch.empty(0, dtype=torch.uint8))
    monkeypatch.setitem(sys.modules, "deep_gemm", fake_deep_gemm)
    monkeypatch.setattr(mega_moe, "_transform_mega_moe_shared_sf", lambda _: None)
    monkeypatch.setattr(mega_moe, "_use_amd_flydsl_mega_moe", lambda _: False)
    monkeypatch.setattr(mega_moe, "is_sm100_supported", lambda: True)
    monkeypatch.setattr(mega_moe, "is_mega_moe_experts_ready", lambda _: True)
    monkeypatch.setattr(mega_moe, "_ep_fp8_block_experts", lambda _: False)
    monkeypatch.setattr(mega_moe, "_deep_gemm_supports_mega_moe_030", lambda: False)
    monkeypatch.setattr(mega_moe, "_mega_moe_buffer", lambda _: fake_buf)
    monkeypatch.setattr(mega_moe, "_is_mega_moe_localization_enabled", lambda: False)
    monkeypatch.setattr(mega_moe, "_destroy_mega_moe_localizer", lambda: None)

    with get_flags().moe.override(a2a_backend=MoeA2ABackend.MEGAMOE):
        assert mega_moe.should_fuse_mega_moe_shared_experts(moe)
        moe.mega_shared_l1_weights, moe.mega_shared_l2_weights = (
            mega_moe.build_mega_moe_shared_weights(moe.shared_experts)
        )
        err_after_precompile = weight_updater._unsupported_derived_weight_cache_error(
            model
        )
        assert err_after_precompile is not None

        mega_moe.allocate_mega_moe_buffers(model)
        err_after_alloc = weight_updater._unsupported_derived_weight_cache_error(model)
        assert err_after_alloc == mega_moe.mega_moe_online_update_error()
        assert getattr(moe, "_derived_weight_cache_error", None) == err_after_precompile

    original = moe.shared_experts.gate_up_proj.weight.detach().clone()
    replacement = torch.full((8, 16), 7.0, dtype=torch.float32).to(torch.float8_e4m3fn)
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
        "assert_weight_cache_inactive",
        lambda op: None,
    )
    ok, msg = updater.update_weights_from_tensor(
        [("moe.shared_experts.gate_up_proj.weight", replacement)],
        load_format="direct",
    )
    assert ok is False
    assert msg == err_after_alloc
    assert torch.equal(
        moe.shared_experts.gate_up_proj.weight.view(torch.uint8),
        original.view(torch.uint8),
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
