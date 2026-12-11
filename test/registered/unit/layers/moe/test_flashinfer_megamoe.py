import importlib.util
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _load_megamoe_module(monkeypatch):
    """Load the adapter with only its small import-time dependencies stubbed."""

    class MoeQuantInfo:
        pass

    class MoeRunnerConfig:
        pass

    def register_fused_func(*_args, **_kwargs):
        return lambda fn: fn

    fake_modules = {
        "sglang": types.ModuleType("sglang"),
        "sglang.srt": types.ModuleType("sglang.srt"),
        "sglang.srt.environ": types.ModuleType("sglang.srt.environ"),
        "sglang.srt.layers": types.ModuleType("sglang.srt.layers"),
        "sglang.srt.layers.moe": types.ModuleType("sglang.srt.layers.moe"),
        "sglang.srt.layers.moe.moe_runner": types.ModuleType(
            "sglang.srt.layers.moe.moe_runner"
        ),
        "sglang.srt.layers.moe.moe_runner.base": types.ModuleType(
            "sglang.srt.layers.moe.moe_runner.base"
        ),
        "sglang.srt.layers.moe.token_dispatcher": types.ModuleType(
            "sglang.srt.layers.moe.token_dispatcher"
        ),
        "sglang.srt.runtime_context": types.ModuleType("sglang.srt.runtime_context"),
        "sglang.srt.utils.device": types.ModuleType("sglang.srt.utils.device"),
        "deep_gemm": types.ModuleType("deep_gemm"),
        "deep_gemm.utils": types.ModuleType("deep_gemm.utils"),
        "deep_gemm.utils.math": types.ModuleType("deep_gemm.utils.math"),
    }
    fake_modules["sglang.srt.environ"].envs = types.SimpleNamespace(
        SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16=types.SimpleNamespace(get=lambda: False),
        SGLANG_FLASHINFER_MEGAMOE_MAX_TOKENS_PER_RANK=types.SimpleNamespace(
            get=lambda: 0
        ),
        SGLANG_FLASHINFER_MEGAMOE_DECODE_MAX_TOKENS_PER_RANK=types.SimpleNamespace(
            get=lambda: 0
        ),
        SGLANG_FLASHINFER_MEGAMOE_SHARE_SCRATCH=types.SimpleNamespace(
            get=lambda: False
        ),
        SGLANG_FLASHINFER_MEGAMOE_COMBINE_DTYPE=types.SimpleNamespace(
            get=lambda: "bf16"
        ),
        SGLANG_FLASHINFER_MEGAMOE_IN_KERNEL_FC2_REDUCE=types.SimpleNamespace(
            get=lambda: False
        ),
    )
    runtime_context = fake_modules["sglang.srt.runtime_context"]
    runtime_context.cutedsl_moe_max_num_tokens = lambda: 2048
    runtime_context.get_platform = lambda: types.SimpleNamespace(is_sm120=False)
    fake_modules["sglang.srt.utils.device"].get_device_sm = lambda: 100
    base = fake_modules["sglang.srt.layers.moe.moe_runner.base"]
    base.MoeQuantInfo = MoeQuantInfo
    base.MoeRunnerConfig = MoeRunnerConfig
    base.register_fused_func = register_fused_func
    token_dispatcher = fake_modules["sglang.srt.layers.moe.token_dispatcher"]

    class StandardCombineInput:
        def __init__(self, *, hidden_states):
            self.hidden_states = hidden_states

    token_dispatcher.StandardCombineInput = StandardCombineInput
    for name, module in fake_modules.items():
        monkeypatch.setitem(sys.modules, name, module)

    _load_autotune_module(monkeypatch)
    module_path = (
        Path(__file__).resolve().parents[5]
        / "python/sglang/srt/layers/moe/flashinfer_megamoe.py"
    )
    module_name = "sglang_flashinfer_megamoe_adapter_test"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, module_name, module)
    spec.loader.exec_module(module)
    return module


def _load_autotune_module(monkeypatch):
    name = "sglang.srt.layers.moe.flashinfer_megamoe_autotune"
    path = (
        Path(__file__).resolve().parents[5]
        / "python/sglang/srt/layers/moe/flashinfer_megamoe_autotune.py"
    )
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def _load_weight_binding(monkeypatch, adapter):
    spec = importlib.util.spec_from_file_location(
        "sglang.srt.layers.utils.common",
        Path(adapter.__file__).parents[1] / "utils/common.py",
    )
    common = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, common)
    spec.loader.exec_module(common)


def _profile_fixture(monkeypatch, *, num_tokens, world_size=1, **settings):
    from dataclasses import dataclass

    module = _load_autotune_module(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    @dataclass
    class Tensors:
        hidden_states: torch.Tensor
        topk_ids: torch.Tensor
        topk_weights: torch.Tensor
        fc1_alpha: torch.Tensor
        scales: torch.Tensor | None = None

        @property
        def num_tokens(self):
            return self.hidden_states.shape[0]

    @dataclass
    class Fleet:
        max_tokens_per_rank: int = 4
        num_experts: int = 4
        token_hidden_size: int = 4

    tensors = Tensors(
        torch.ones(num_tokens, 4, dtype=torch.bfloat16),
        torch.arange(num_tokens * 2, dtype=torch.int32).reshape(num_tokens, 2) % 4,
        torch.full((num_tokens, 2), 0.5, dtype=torch.float32),
        torch.ones(4, dtype=torch.float32),
    )
    forward = module.MegaMoeTunedForward(
        types.SimpleNamespace(world_size=world_size, rank=0, process_group=None),
        Fleet(),
        types.SimpleNamespace(
            megakernel=types.SimpleNamespace(kernel_variant="inference", knobs=None),
            preprocess_weights=False,
            transformed_weights=object(),
        ),
        **settings,
    )
    calls = []

    class Mega:
        supports_output_view = False

        def forward(self, inputs, **kwargs):
            calls.append((inputs, kwargs.get("workspace")))
            return inputs.hidden_states

    return module, forward, tensors, Mega(), calls


@pytest.mark.parametrize("share_scratch", [False, True])
def test_megamoe_binds_native_tuning_results_before_forward(monkeypatch, share_scratch):
    module, forward, tensors, mega, calls = _profile_fixture(
        monkeypatch, num_tokens=2, share_scratch=share_scratch
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    created = {}

    def create_workspace(max_tokens_per_rank, **kwargs):
        workspace = object()
        created[max_tokens_per_rank] = (workspace, kwargs)
        return workspace

    warmed = []

    def tune_workspace(inputs, capacity, *, kernel_variant):
        assert kernel_variant == "auto"
        assert inputs.num_tokens == capacity
        return types.SimpleNamespace(
            kernel_variant="genphase" if capacity <= 2 else "inference",
            knobs={"tile_n": 128},
        )

    def create_workspace_group(profiles):
        assert share_scratch
        return tuple(create_workspace(**profile) for profile in profiles)

    mega.tune_workspace = tune_workspace
    mega.create_workspace = create_workspace
    mega.create_workspace_group = create_workspace_group

    def warmup(inputs, *, workspace):
        torch.testing.assert_close(inputs.hidden_states, tensors.hidden_states[:1])
        torch.testing.assert_close(inputs.topk_ids, tensors.topk_ids[:1])
        torch.testing.assert_close(inputs.topk_weights, tensors.topk_weights[:1])
        assert inputs.fc1_alpha is tensors.fc1_alpha
        warmed.append(workspace)

    mega.warmup = warmup

    with module.megamoe_autotune_context(
        decode_num_tokens=2, prefill_num_tokens=4, managed=False
    ):
        forward(mega, tensors)

    assert [created[capacity][1] for capacity in (1, 2, 4)] == [
        {"kernel_variant": "genphase", "knobs": {"tile_n": 128}},
        {"kernel_variant": "genphase", "knobs": {"tile_n": 128}},
        {"kernel_variant": "inference", "knobs": {"tile_n": 128}},
    ]
    assert warmed == [created[capacity][0] for capacity in (1, 2, 4)]
    assert calls[-1][1] is created[2][0]
    forward(mega, tensors)
    assert calls[-1][1] is created[2][0]


def test_megamoe_keeps_retained_knob_tuning(monkeypatch):
    module, forward, tensors, mega, _ = _profile_fixture(monkeypatch, num_tokens=2)

    @dataclass
    class RetainedConfig:
        knobs: str | None = None

    @dataclass
    class Backend:
        megakernel: RetainedConfig

    forward.backend = Backend(RetainedConfig())
    calls = []

    class Temporary:
        def __init__(self, *, bootstrap, fleet_params, weights, backend):
            assert backend.megakernel.knobs == "auto"
            assert weights is None
            calls.append(("create", fleet_params.max_tokens_per_rank))

        def warmup(self, inputs):
            calls.append(("warmup", inputs.num_tokens))

        def get_tuned_knobs(self):
            return {"tile_n": 128}

        def destroy(self):
            calls.append(("destroy",))

    moe_ep = types.ModuleType("flashinfer.moe_ep")
    moe_ep.MoEEpMegaLayer = Temporary
    monkeypatch.setitem(sys.modules, "flashinfer.moe_ep", moe_ep)

    from flashinfer.autotuner import AutoTuner

    namespaced_records = {}
    tuner = types.SimpleNamespace(
        get_namespaced_records=lambda _: {},
        publish_namespaced_records=lambda _, records: namespaced_records.update(
            records
        ),
    )
    monkeypatch.setattr(AutoTuner, "get", lambda: tuner)

    with module.megamoe_autotune_context(2, 4, managed=False):
        assert forward._profile_options(mega, tensors, 2) == {"knobs": {"tile_n": 128}}
        assert forward._profile_options(mega, tensors, 2) == {"knobs": {"tile_n": 128}}
    assert list(namespaced_records.values()) == [{"tile_n": 128}]
    assert calls == [("create", 2), ("warmup", 2), ("destroy",)]
    assert forward.backend.megakernel.knobs is None


def test_megamoe_cleans_up_prepared_handles_on_failure(monkeypatch):
    _, forward, tensors, mega, _ = _profile_fixture(monkeypatch, num_tokens=1)
    destroyed = []
    mega.tune_workspace = lambda inputs, capacity, *, kernel_variant: None
    mega.create_workspace = lambda capacity: types.SimpleNamespace(
        capacity=capacity, destroy=lambda: destroyed.append(capacity)
    )

    def warmup(inputs, *, workspace):
        if workspace.capacity == 2:
            raise RuntimeError("warmup failed")

    mega.warmup = warmup
    with pytest.raises(RuntimeError, match="warmup failed"):
        forward._prepare_profiles(mega, tensors, [1, 2])

    assert destroyed == [2, 1]
    assert not forward.workspaces


def test_untuned_decode_and_main_handles_can_share_scratch(monkeypatch):
    _, forward, tensors, mega, calls = _profile_fixture(
        monkeypatch,
        num_tokens=2,
        decode_max_tokens_per_rank=2,
        share_scratch=True,
    )
    group_args = []
    handles = (object(), object())

    def create_workspace_group(profiles):
        group_args.append(profiles)
        return handles

    mega.create_workspace_group = create_workspace_group
    dp = types.ModuleType("sglang.srt.layers.dp_attention")
    dp.get_is_extend_in_batch = lambda: False
    monkeypatch.setitem(sys.modules, "sglang.srt.layers.dp_attention", dp)
    forward(mega, tensors)
    dp.get_is_extend_in_batch = lambda: True
    forward(mega, tensors)

    assert group_args == [[{"max_tokens_per_rank": 2}, {"max_tokens_per_rank": 4}]]
    assert [workspace for _, workspace in calls] == list(handles)


def test_adapter_keeps_router_ids_int32(monkeypatch):
    module = _load_megamoe_module(monkeypatch)

    class FakeMoEEpTensors:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    fake_moe_ep = types.ModuleType("flashinfer.moe_ep")
    fake_moe_ep.MoEEpTensors = FakeMoEEpTensors
    fake_flashinfer = types.ModuleType("flashinfer")
    fake_flashinfer.moe_ep = fake_moe_ep
    monkeypatch.setitem(sys.modules, "flashinfer", fake_flashinfer)
    monkeypatch.setitem(sys.modules, "flashinfer.moe_ep", fake_moe_ep)

    hidden_states = torch.randn((3, 4), dtype=torch.bfloat16)
    topk_ids = torch.tensor([[0, 1], [1, 0], [0, 1]], dtype=torch.int32)
    topk_weights = torch.randn((3, 2), dtype=torch.float32)
    output = torch.randn_like(hidden_states)

    class Mega:
        supports_output_view = False

        def forward(self, tensors, *, workspace=None):
            self.tensors = tensors
            return output

    mega = Mega()
    dispatch_output = types.SimpleNamespace(
        hidden_states=hidden_states,
        topk_output=types.SimpleNamespace(
            topk_ids=topk_ids,
            topk_weights=topk_weights,
        ),
    )
    quant_info = module.FlashInferMegaMoeQuantInfo(mega=mega)
    runner_config = types.SimpleNamespace(routed_scaling_factor=1.0)

    result = module.run_flashinfer_megamoe(
        dispatch_output,
        quant_info,
        runner_config,
    )

    assert mega.tensors.topk_ids.data_ptr() == topk_ids.data_ptr()
    assert mega.tensors.topk_ids.dtype == torch.int32
    assert result.hidden_states is output


@pytest.mark.parametrize("supports_output_view", [False, True])
def test_adapter_requests_workspace_output_view(monkeypatch, supports_output_view):
    module = _load_megamoe_module(monkeypatch)

    class FakeMoEEpTensors:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    fake_moe_ep = types.ModuleType("flashinfer.moe_ep")
    fake_moe_ep.MoEEpTensors = FakeMoEEpTensors
    fake_flashinfer = types.ModuleType("flashinfer")
    fake_flashinfer.moe_ep = fake_moe_ep
    monkeypatch.setitem(sys.modules, "flashinfer", fake_flashinfer)
    monkeypatch.setitem(sys.modules, "flashinfer.moe_ep", fake_moe_ep)

    hidden_states = torch.randn((2, 4), dtype=torch.bfloat16)
    topk_ids = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32)
    topk_weights = torch.ones((2, 2), dtype=torch.float32)
    output = torch.randn_like(hidden_states)

    class Mega:
        def forward(self, tensors, *, workspace=None, return_workspace_view=False):
            self.tensors = tensors
            self.return_workspace_view = return_workspace_view
            return output

    mega = Mega()
    mega.supports_output_view = supports_output_view
    dispatch_output = types.SimpleNamespace(
        hidden_states=hidden_states,
        topk_output=types.SimpleNamespace(
            topk_ids=topk_ids,
            topk_weights=topk_weights,
        ),
    )

    result = module.run_flashinfer_megamoe(
        dispatch_output,
        module.FlashInferMegaMoeQuantInfo(mega=mega),
        types.SimpleNamespace(routed_scaling_factor=1.0),
    )

    assert result.hidden_states is output
    assert mega.tensors.topk_ids.data_ptr() == topk_ids.data_ptr()
    assert mega.tensors.topk_ids.dtype == torch.int32
    assert mega.return_workspace_view is supports_output_view


@pytest.mark.parametrize(
    "activation,situ_linear_beta", [("silu", None), ("situ", 25.0), ("situ", None)]
)
@pytest.mark.parametrize("sm,use_w4a16", [(100, False), (100, True), (107, False)])
def test_nvfp4_reload_preserves_layer_and_prepared_weight_storage(
    monkeypatch, activation, situ_linear_beta, sm, use_w4a16
):
    module = _load_megamoe_module(monkeypatch)
    monkeypatch.setattr(module, "get_device_sm", lambda: sm)
    monkeypatch.setattr(
        module.envs.SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16, "get", lambda: use_w4a16
    )
    _load_weight_binding(monkeypatch, module)
    hidden, intermediate = (32, 64) if use_w4a16 else (128, 128)
    layer = torch.nn.Module()
    layer.hidden_size = hidden
    layer.intermediate_size_per_partition = intermediate
    layer.num_local_experts = layer.num_experts = 2
    layer.moe_ep_size = 1
    layer.quant_config = types.SimpleNamespace(use_per_token_activation=use_w4a16)
    layer.moe_runner_config = types.SimpleNamespace(
        is_gated=True,
        activation=activation,
        swiglu_limit=None,
        gemm1_alpha=4.0 if activation == "situ" else None,
        gemm1_clamp_limit=situ_linear_beta,
        apply_router_weight_on_input=False,
    )
    layer.g1_alphas = layer.g1_alphas_up = torch.ones(2)
    layer.g2_alphas = torch.ones(2)
    layer.w13_input_scale_quant = torch.tensor(1.0)
    layer.w2_input_scale_quant = torch.ones(2)
    for prefix, rows, columns in (
        ("w13", 2 * intermediate, hidden),
        ("w2", hidden, intermediate),
    ):
        for suffix, divisor, dtype in (
            ("weight", 2, torch.uint8),
            ("weight_scale", 16, torch.float8_e4m3fn),
        ):
            layer.register_parameter(
                f"{prefix}_{suffix}",
                torch.nn.Parameter(
                    torch.zeros(2, rows, columns // divisor, dtype=dtype),
                    requires_grad=False,
                ),
            )
    canonical = {name: (p.shape, p.dtype) for name, p in layer.named_parameters()}

    def preprocess(
        weights,
        *,
        intermediate_size,
        hidden_size,
        gate_up_clamp=None,
        activation_clamp=None,
    ):
        assert (intermediate_size, hidden_size) == (intermediate, hidden)
        result = []
        for weight, scale in (
            (weights.w13, weights.w13_scale),
            (weights.w2, weights.w2_scale),
        ):
            # Both modes expose FP4 weights with their typed view. W4A4
            # exposes prepared FP8 scales as bytes; W4A16 keeps their FP8 view.
            padded = torch.zeros(
                2, ((scale[0].numel() + 511) // 512) * 512, dtype=scale.dtype
            )
            padded[:, : scale[0].numel()].copy_(scale.flatten(1))
            scale_dtype = torch.float8_e4m3fn if use_w4a16 or sm == 107 else torch.uint8
            # W4A4 FC2 preprocessing returns a view of the canonical bytes.
            prepared_weight = (
                weight if not use_w4a16 and weight is weights.w2 else weight.clone()
            )
            result.append(
                (
                    prepared_weight.view(torch.float4_e2m1fn_x2).transpose(1, 2),
                    padded.view(scale_dtype),
                )
            )
        return tuple(result)

    def make_weight_pack(*, w13, w2, w13_scale, w2_scale):
        return types.SimpleNamespace(
            w13=w13, w2=w2, w13_scale=w13_scale, w2_scale=w2_scale
        )

    fake_moe_ep = types.ModuleType("flashinfer.moe_ep")
    fake_moe_ep.MoEWeightPack = make_weight_pack
    fake_moe_ep.preprocess_bf16_nvfp4_cutedsl_mega_weights = preprocess
    if sm == 107:
        fake_moe_ep.preprocess_sm107_nvfp4_mega_weights = preprocess
    else:
        fake_moe_ep.preprocess_nvfp4_cutedsl_mega_weights = preprocess
    monkeypatch.setitem(sys.modules, "flashinfer.moe_ep", fake_moe_ep)
    module.prepare_nvfp4_moe_weights_for_flashinfer_megamoe(layer)
    prepared = {
        name: (p.shape, p.stride(), p.dtype, p.data_ptr())
        for name, p in layer.named_parameters()
    }
    mega = types.SimpleNamespace(
        _workspace=object(),
        _transformed_weights={name: p.data for name, p in layer.named_parameters()},
    )
    forward = object()
    layer._flashinfer_megamoe_layer = mega
    layer._flashinfer_megamoe_forward = forward

    def load(param, value):
        for name, p in layer.named_parameters():
            assert (p.shape, p.dtype) == canonical[name]
        param.data.fill_(value)

    loader = module.make_nvfp4_megamoe_weight_loader(layer, load)
    for value in (1, 2):
        for param in layer.parameters():
            loader(param, value)
        module.prepare_nvfp4_moe_weights_for_flashinfer_megamoe(layer)
        assert layer._flashinfer_megamoe_layer is mega
        assert layer._flashinfer_megamoe_forward is forward
        for name, p in layer.named_parameters():
            assert (p.shape, p.stride(), p.dtype, p.data_ptr()) == prepared[name]
            # Views held by the live backend and captured graphs see new bytes.
            p = mega._transformed_weights[name]
            if name.endswith("_weight"):
                assert (p.view(torch.uint8) == value).all()
            else:
                scale = p.view(torch.float8_e4m3fn).float()
                assert (scale[:, : canonical[name][0].numel() // 2] == value).all()

    if not use_w4a16:
        # FlashInfer 0.7.1 embeds this scalar in the live kernel configuration;
        # accepting a changed scalar would keep a stale captured quantizer.
        layer.w13_input_scale_quant.fill_(2.0)
        with pytest.raises(ValueError, match="input activation scale"):
            module.prepare_nvfp4_moe_weights_for_flashinfer_megamoe(layer)
        assert layer._flashinfer_megamoe_layer is mega
        assert layer._flashinfer_megamoe_forward is forward
        assert layer._flashinfer_megamoe_input_norm_const == 1.0


@pytest.mark.parametrize("weight_format", ["mxfp4", "mxfp8"])
@pytest.mark.parametrize("scale_dtype", [torch.uint8, torch.float32])
def test_rubin_mx_uses_sm107_kernel_and_preserves_encoded_weights(
    monkeypatch, weight_format, scale_dtype
):
    adapter = _load_megamoe_module(monkeypatch)
    monkeypatch.setattr(adapter, "get_device_sm", lambda: 107)
    packed_fp4 = weight_format == "mxfp4"
    scale_byte = torch.full((1, 128, 4), 124, dtype=torch.uint8)
    scale = (
        scale_byte
        if scale_dtype == torch.uint8
        else scale_byte.new_full(scale_byte.shape, 0.125, dtype=torch.float32)
    )
    weight = torch.full((1, 128, 64 if packed_fp4 else 128), -97, dtype=torch.int8)
    if not packed_fp4:
        weight = weight.view(torch.float8_e4m3fn)
    layer = types.SimpleNamespace(
        moe_runner_config=types.SimpleNamespace(
            is_gated=True, activation="silu", swiglu_limit=10.0
        ),
        num_experts=1,
        moe_ep_size=1,
        intermediate_size_per_partition=128,
        hidden_size=128,
        top_k=1,
        w13_weight=weight,
        w2_weight=weight,
        w13_weight_scale_inv=scale,
        w2_weight_scale_inv=scale,
    )

    def preprocess(weights, *, intermediate_size, hidden_size):
        assert (intermediate_size, hidden_size) == (128, 128)
        for data, sf in (
            (weights.w13, weights.w13_scale),
            (weights.w2, weights.w2_scale),
        ):
            assert data.dtype == (torch.uint8 if packed_fp4 else torch.float8_e4m3fn)
            assert data.data_ptr() == weight.data_ptr()
            assert sf.dtype == torch.float8_e8m0fnu
            assert torch.equal(sf.view(torch.uint8), scale_byte)
        return weights

    fake_moe_ep = types.ModuleType("flashinfer.moe_ep")
    fake_moe_ep.MoEWeightPack = types.SimpleNamespace
    fake_moe_ep.preprocess_sm107_mxfp4_mega_weights = preprocess
    fake_moe_ep.preprocess_sm107_mxfp8_mega_weights = preprocess
    config_name = (
        "Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig"
        if packed_fp4
        else "Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig"
    )
    setattr(fake_moe_ep, config_name, types.SimpleNamespace)
    monkeypatch.setitem(sys.modules, "flashinfer.moe_ep", fake_moe_ep)
    monkeypatch.setattr(adapter, "_bind_transformed_weights", lambda *a, **kw: None)
    monkeypatch.setattr(
        adapter,
        "_ensure_flashinfer_megamoe_layer",
        lambda _, **kw: kw["megakernel_config"],
    )
    prepare = getattr(
        adapter,
        f"prepare_{'fp4' if packed_fp4 else 'mxfp8'}_moe_weights_for_flashinfer_megamoe",
    )
    ensure = getattr(
        adapter,
        f"ensure_{'fp4' if packed_fp4 else 'mxfp8'}_moe_layer_for_flashinfer_megamoe",
    )
    prepare(layer)
    config = ensure(layer)
    assert config.intermediate_size == 128 and config.top_k == 1
    assert config.gate_up_clamp == 10.0


def test_megamoe_binding_preserves_kernel_stride_for_square_weights(monkeypatch):
    adapter = _load_megamoe_module(monkeypatch)
    _load_weight_binding(monkeypatch, adapter)
    layer = torch.nn.Module()
    weight = torch.nn.Parameter(
        torch.zeros(1, 32, 32, dtype=torch.float8_e4m3fn), requires_grad=False
    )
    layer.w13_weight = weight
    scale = torch.empty(1, 32, dtype=torch.uint8)

    def bind(prepared):
        adapter._bind_transformed_weights(
            layer,
            ((prepared, scale), (prepared, scale)),
            w13_scale_name="w13_weight_scale",
            w2_scale_name="w2_weight_scale",
        )

    prepared = torch.empty_like(weight).transpose(1, 2)
    bind(prepared)
    assert layer.w13_weight is weight
    assert weight.stride() == prepared.stride()
    assert weight.data_ptr() == prepared.data_ptr()

    reloaded = torch.full_like(prepared, 0.5)
    bind(reloaded)
    assert weight.data_ptr() == prepared.data_ptr()
    assert torch.equal(weight.float(), reloaded.float())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
