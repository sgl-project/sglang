import enum
import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _load_megamoe_module(monkeypatch):
    """Load the adapter with only its small import-time dependencies stubbed."""
    from sglang.srt.runtime_context import ForwardFlags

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
        SGLANG_FLASHINFER_MEGAMOE_TOPK_REDUCE_PERSISTENT=types.SimpleNamespace(
            get=lambda: True
        ),
        SGLANG_FLASHINFER_MEGAMOE_DECODE_MAX_TOKENS_PER_RANK=types.SimpleNamespace(
            get=lambda: 0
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
    buffers = {}

    def get_buffer(name, factory):
        if name not in buffers:
            buffers[name] = factory()
        return buffers[name]

    runtime_context.get_buffer = get_buffer
    forward_flags = ForwardFlags()
    runtime_context.get_forward = lambda: forward_flags
    resources = types.SimpleNamespace(flashinfer_megamoe_workspaces={})
    runtime_context.get_resources = lambda: resources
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


def _profile_fixture(monkeypatch, world_size=1, num_tokens=3):
    import enum
    from dataclasses import dataclass

    module = _load_autotune_module(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    tuner = types.SimpleNamespace(
        get_namespaced_records=lambda _: {},
        publish_namespaced_records=lambda *_: None,
    )
    monkeypatch.setitem(
        sys.modules,
        "flashinfer.autotuner",
        types.SimpleNamespace(AutoTuner=types.SimpleNamespace(get=lambda: tuner)),
    )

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

    class FinalizeMode(enum.Enum):
        AUTO = "auto"

    @dataclass
    class Config:
        knobs: str | None = None
        kernel_name: str = "test_backend"
        input_norm_const: float = 1.0
        # flashinfer's MegaMoE config carries enum fields such as finalize_mode.
        finalize_mode: FinalizeMode = FinalizeMode.AUTO

    @dataclass
    class Fleet:
        max_tokens_per_rank: int = 4
        num_experts: int = 4
        token_hidden_size: int = 4

    @dataclass
    class Backend:
        megakernel: Config
        transformed_weights: object
        preprocess_weights: bool = False

    tensors = Tensors(
        torch.ones(num_tokens, 4, dtype=torch.bfloat16),
        torch.arange(num_tokens * 2, dtype=torch.int32).reshape(num_tokens, 2) % 4,
        torch.full((num_tokens, 2), 0.5, dtype=torch.float32),
        torch.ones(4, dtype=torch.float32),
    )
    forward = module.MegaMoeTunedForward(
        types.SimpleNamespace(world_size=world_size, rank=0, process_group=None),
        Fleet(),
        Backend(Config(), object()),
    )
    calls = []

    class Mega:
        supports_output_view = False

        def forward(self, inputs, **kwargs):
            calls.append((inputs, kwargs.get("workspace")))
            return inputs.hidden_states

    return module, forward, tensors, Mega(), calls


@pytest.mark.parametrize("failure", ["warmup", "get_tuned_knobs"])
def test_megamoe_tuning_failure_destroys_temporary_layer(monkeypatch, failure):
    _, forward, tensors, _, _ = _profile_fixture(monkeypatch, num_tokens=1)
    events = []

    class Mega:
        def __init__(self, **kwargs):
            pass

        def warmup(self, inputs):
            events.append("warmup")
            if failure == "warmup":
                raise RuntimeError(failure)

        def get_tuned_knobs(self):
            events.append("get_tuned_knobs")
            raise RuntimeError(failure)

        def destroy(self):
            events.append("destroy")

    fake_moe = types.ModuleType("flashinfer.moe_ep")
    fake_moe.MoEEpMegaLayer = Mega
    monkeypatch.setitem(sys.modules, "flashinfer", types.ModuleType("flashinfer"))
    monkeypatch.setitem(sys.modules, "flashinfer.moe_ep", fake_moe)

    with pytest.raises(RuntimeError, match=failure):
        forward._tune(tensors, capacity=1)

    assert events == (
        ["warmup", "destroy"]
        if failure == "warmup"
        else ["warmup", "get_tuned_knobs", "destroy"]
    )


class _FakeFinalizeMode(enum.Enum):
    # Mirrors flashinfer.moe_ep.FinalizeMode.
    AUTO = 0
    DEFAULT = 1
    PERSISTENT = 2
    CAKE = 3
    NONE = 4


def _install_fake_finalize_mode(monkeypatch):
    fake_moe_ep = types.ModuleType("flashinfer.moe_ep")
    fake_moe_ep.FinalizeMode = _FakeFinalizeMode
    monkeypatch.setitem(sys.modules, "flashinfer", types.ModuleType("flashinfer"))
    monkeypatch.setitem(sys.modules, "flashinfer.moe_ep", fake_moe_ep)


def _use_cpu_for_shared_tensor(monkeypatch):
    # The shared tensor is allocated on the current CUDA device; CPU CI has none.
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")


def test_persistent_finalize_kwargs_share_one_tensor(monkeypatch):
    """The shared workspace borrows the first layer's tensor, so every layer
    must hand out the same object or later layers update a tensor nobody reads."""
    module = _load_megamoe_module(monkeypatch)
    _use_cpu_for_shared_tensor(monkeypatch)
    _install_fake_finalize_mode(monkeypatch)

    first_layer = types.SimpleNamespace(_flashinfer_megamoe_num_valid_tokens=None)
    second_layer = types.SimpleNamespace(_flashinfer_megamoe_num_valid_tokens=None)
    first = module._persistent_finalize_kwargs(layer=first_layer)
    second = module._persistent_finalize_kwargs(layer=second_layer)

    # AUTO, not PERSISTENT: FlashInfer picks CAKE where it supports the problem
    # and falls back to persistent because the tensor is set.
    assert first["finalize_mode"] is _FakeFinalizeMode.AUTO
    tensor = first["num_valid_tokens_tensor"]
    assert tensor.dtype == torch.int32 and tuple(tensor.shape) == (1,)
    assert second["num_valid_tokens_tensor"] is tensor
    assert first_layer._flashinfer_megamoe_num_valid_tokens is tensor
    assert second_layer._flashinfer_megamoe_num_valid_tokens is tensor


def test_persistent_finalize_env_off_requests_nothing(monkeypatch):
    module = _load_megamoe_module(monkeypatch)
    module.envs.SGLANG_FLASHINFER_MEGAMOE_TOPK_REDUCE_PERSISTENT = (
        types.SimpleNamespace(get=lambda: False)
    )

    layer = types.SimpleNamespace(_flashinfer_megamoe_num_valid_tokens=None)
    assert module._persistent_finalize_kwargs(layer=layer) == {}
    assert layer._flashinfer_megamoe_num_valid_tokens is None


def test_autotune_stages_capacity_as_live_count_and_restores_it(monkeypatch):
    """The persistent finalize rejects a live count above the rows staged for
    tuning, so each profile runs with `capacity`; the real forward needs the
    count its caller wrote."""
    module, forward, tensors, _, _ = _profile_fixture(monkeypatch, num_tokens=1)
    live = torch.tensor([3], dtype=torch.int32)
    forward._num_valid_tokens = live
    seen = []

    class Temporary:
        def __init__(self, **kwargs):
            pass

        def warmup(self, inputs):
            seen.append(("tune", int(live.item())))

        def get_tuned_knobs(self):
            return {"native_tactic": 1}

        def destroy(self):
            pass

    class Mega:
        supports_output_view = False

        def create_workspace(self, capacity, knobs=None):
            return capacity

        def warmup(self, inputs, workspace=None):
            seen.append(("warmup", int(live.item())))

        def forward(self, inputs, workspace=None):
            seen.append(("forward", int(live.item())))
            return inputs.hidden_states

    fake_moe = types.ModuleType("flashinfer.moe_ep")
    fake_moe.MoEEpMegaLayer = Temporary
    monkeypatch.setitem(sys.modules, "flashinfer", types.ModuleType("flashinfer"))
    monkeypatch.setitem(sys.modules, "flashinfer.moe_ep", fake_moe)

    with module.megamoe_autotune_context(
        decode_num_tokens=2, prefill_num_tokens=4, managed=False
    ):
        forward(Mega(), tensors)

    assert seen == [
        (kind, capacity)
        for capacity in (1, 2, 4)
        for kind in ("tune", "warmup")
    ] + [("forward", 3)]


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


def _fake_megamoe_run(monkeypatch):
    """(module, run, seen, owned): `run(rows, tensor)` launches the adapter and
    `seen` collects the count the kernel would read at each launch."""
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

    owned = torch.zeros(1, dtype=torch.int32)
    seen = []

    class Mega:
        supports_output_view = False

        def forward(self, tensors, workspace=None):
            seen.append(int(owned.item()))
            return tensors.hidden_states

    def run(rows, num_valid_tokens):
        module.run_flashinfer_megamoe(
            types.SimpleNamespace(
                hidden_states=torch.zeros((rows, 4), dtype=torch.bfloat16),
                topk_output=types.SimpleNamespace(
                    topk_ids=torch.zeros((rows, 2), dtype=torch.int32),
                    topk_weights=torch.ones((rows, 2)),
                ),
            ),
            module.FlashInferMegaMoeQuantInfo(
                mega=Mega(), num_valid_tokens=num_valid_tokens
            ),
            types.SimpleNamespace(routed_scaling_factor=1.0),
        )

    return module, run, seen, owned


def test_adapter_refreshes_the_tensor_the_quant_info_holds_on_every_call(monkeypatch):
    """The kernel reads the count at launch, so a stale value from an earlier
    batch (or another graph shape) would make it reduce the wrong row count."""
    _, run, seen, owned = _fake_megamoe_run(monkeypatch)

    run(5, owned)
    run(3, owned)
    run(9, None)

    assert seen == [5, 3, 3]


def test_forward_scope_fills_once_and_never_carries_over_to_the_next_forward(
    monkeypatch,
):
    """Layers of one forward share a fill. The next forward must refill even
    with the same row count: a CUDA graph replay in between overwrites the
    tensor with the value baked at capture time, so a skip that survived the
    forward would hand the kernel that stale count."""
    module, run, seen, owned = _fake_megamoe_run(monkeypatch)
    forward = sys.modules["sglang.srt.runtime_context"].get_forward()

    with module.megamoe_forward_scope():
        run(5, owned)
        owned.fill_(99)  # stands in for anything else that touches the tensor
        run(5, owned)  # same rows in this forward: no second fill
        run(3, owned)  # rows changed (e.g. two overlapped sub-batches): refill
    assert forward.megamoe_valid_rows is None

    owned.fill_(99)  # a graph replay between two forwards
    with module.megamoe_forward_scope():
        run(3, owned)  # new forward, same rows as the last one: must refill
    owned.fill_(99)
    run(3, owned)  # outside any forward scope every call fills

    assert seen == [5, 99, 3, 3, 3]


def test_autotune_geometry_key_serializes_enum_and_skips_tensor():
    """Startup autotune keys on the megakernel config; the persistent finalize
    config carries an enum and a tensor, neither of which json.dumps accepts."""
    import dataclasses

    from sglang.srt.layers.moe.flashinfer_megamoe_autotune import MegaMoeTunedForward

    @dataclasses.dataclass
    class Config:
        knobs: object = None
        finalize_mode: _FakeFinalizeMode = _FakeFinalizeMode.PERSISTENT
        num_valid_tokens_tensor: torch.Tensor = dataclasses.field(
            default_factory=lambda: torch.zeros(1, dtype=torch.int32)
        )

    tuned = MegaMoeTunedForward(
        types.SimpleNamespace(world_size=4),
        types.SimpleNamespace(token_hidden_size=4096, num_experts=256),
        types.SimpleNamespace(
            megakernel=Config(),
            preprocess_weights=False,
            transformed_weights=object(),
        ),
    )

    assert '"finalize_mode": "PERSISTENT"' in tuned._geometry_key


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


def _install_fake_fp4_moe_ep(monkeypatch, calls):
    """flashinfer.moe_ep with the FP8 x FP4 (DeepGEMM) and SM107 MXFP4 x MXFP4
    MegaMoE pieces the FP4-expert path uses."""
    fake_moe_ep = types.ModuleType("flashinfer.moe_ep")

    def deepgemm_preprocess(weights, *, intermediate_size, hidden_size):
        calls.append(("deepgemm", weights, intermediate_size, hidden_size))
        return (weights.w13, weights.w13_scale), (weights.w2, weights.w2_scale)

    def deepgemm_config(*, intermediate_size, top_k, activation_clamp=None):
        return types.SimpleNamespace(
            kernel_name="sm100_fp8_fp4_bf16_deepgemm",
            intermediate_size=intermediate_size,
            top_k=top_k,
            activation_clamp=activation_clamp,
        )

    class Mega:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    fake_moe_ep.MoEWeightPack = lambda **kwargs: types.SimpleNamespace(**kwargs)
    fake_moe_ep.preprocess_mega_weights = deepgemm_preprocess
    fake_moe_ep.DeepGemmMegaMoeConfig = deepgemm_config
    fake_moe_ep.BootstrapConfig = types.SimpleNamespace
    fake_moe_ep.FleetParams = types.SimpleNamespace
    fake_moe_ep.MegaConfig = types.SimpleNamespace
    fake_moe_ep.MoEEpMegaLayer = Mega
    monkeypatch.setitem(sys.modules, "flashinfer", types.ModuleType("flashinfer"))
    monkeypatch.setitem(sys.modules, "flashinfer.moe_ep", fake_moe_ep)

    def sm107_config(*, intermediate_size, top_k, gate_up_clamp=None, knobs=None):
        return types.SimpleNamespace(
            kernel_name="sm107_mxfp4_mxfp4_bf16_cutedsl",
            intermediate_size=intermediate_size,
            top_k=top_k,
            gate_up_clamp=gate_up_clamp,
            knobs=knobs,
        )

    def sm107_preprocess(weights, *, intermediate_size, hidden_size):
        calls.append(("sm107", weights, intermediate_size, hidden_size))
        # FlashInfer returns logical [E, K/2, N] weights and flat scale planes.
        return (
            (weights.w13.clone().transpose(1, 2), weights.w13_sf.clone().flatten(1)),
            (weights.w2.clone().transpose(1, 2), weights.w2_sf.clone().flatten(1)),
        )

    fake_moe_ep.PrequantizedMoEWeights = lambda w13, w2, w13_sf, w2_sf: (
        types.SimpleNamespace(w13=w13, w2=w2, w13_sf=w13_sf, w2_sf=w2_sf)
    )
    fake_moe_ep.Sm107_Mxfp4_Mxfp4_Bf16_Cutedsl_MegaMoeConfig = sm107_config
    fake_moe_ep.preprocess_sm107_mxfp4_mega_weights = sm107_preprocess


def _fp4_expert_layer(*, w4a4, num_local=2, hidden=256, intermediate=128):
    param = lambda t: torch.nn.Parameter(t, requires_grad=False)  # noqa: E731
    return types.SimpleNamespace(
        layer_id=3,
        hidden_size=hidden,
        num_experts=num_local,
        moe_ep_size=1,
        moe_ep_rank=0,
        intermediate_size_per_partition=intermediate,
        top_k=2,
        _mega_moe_w4a4=w4a4,
        moe_runner_config=types.SimpleNamespace(
            is_gated=True, activation="silu", swiglu_limit=10.0
        ),
        # FP4 weights packed two per byte; FP32 power-of-two scales per 32 values.
        w13_weight=param(
            torch.zeros(num_local, 2 * intermediate, hidden // 2, dtype=torch.uint8)
        ),
        w2_weight=param(
            torch.zeros(num_local, hidden, intermediate // 2, dtype=torch.uint8)
        ),
        w13_weight_scale_inv=param(
            torch.full((num_local, 2 * intermediate, hidden // 32), 0.5)
        ),
        w2_weight_scale_inv=param(
            torch.full((num_local, hidden, intermediate // 32), 4.0)
        ),
    )


def test_mxfp4_w4a4_runs_sm107_megamoe_on_expert_byte_views(monkeypatch):
    module = _load_megamoe_module(monkeypatch)
    calls = []
    _install_fake_fp4_moe_ep(monkeypatch, calls)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    layer = _fp4_expert_layer(w4a4=True)

    module.prepare_fp4_moe_weights_for_flashinfer_megamoe(layer)

    ((kind, weights, intermediate, hidden),) = calls
    assert (kind, intermediate, hidden) == ("sm107", 128, 256)
    # FP32 scales reach FlashInfer as E8M0 exponents: 0.5 -> 126, 4.0 -> 129.
    assert weights.w13_sf.dtype == weights.w2_sf.dtype == torch.float8_e8m0fnu
    assert bool((weights.w13_sf.view(torch.uint8) == 126).all())
    assert bool((weights.w2_sf.view(torch.uint8) == 129).all())

    # Each routed-expert parameter is an (E, bytes) view of FlashInfer's tensor,
    # so an EPLB copy into one expert's row moves the kernel's weights.
    transformed = layer._flashinfer_megamoe_mxfp4_weights
    (l1_w, l1_sf), (l2_w, l2_sf) = transformed
    for view, tensor in (
        (layer.w13_weight, l1_w),
        (layer.w13_weight_scale_inv, l1_sf),
        (layer.w2_weight, l2_w),
        (layer.w2_weight_scale_inv, l2_sf),
    ):
        assert view.dtype == torch.uint8
        assert tuple(view.shape) == (2, tensor[0].numel())
        assert view.is_contiguous()
        for expert in range(2):
            assert view[expert].data_ptr() == tensor[expert].data_ptr()
        first = tensor[0].view(torch.uint8).clone()
        view.data[1].fill_(7)
        assert bool((tensor[1].view(torch.uint8) == 7).all())
        assert torch.equal(tensor[0].view(torch.uint8), first)

    mega = module.ensure_fp4_moe_layer_for_flashinfer_megamoe(layer)
    config = mega.backend.megakernel
    assert config.kernel_name == "sm107_mxfp4_mxfp4_bf16_cutedsl"
    assert (config.intermediate_size, config.top_k) == (128, 2)
    assert config.gate_up_clamp == 10.0
    # knobs=None: the backend's startup tuning picks them per capacity profile.
    assert config.knobs is None
    assert isinstance(layer._flashinfer_megamoe_forward, module.MegaMoeTunedForward)
    # The kernel gets FlashInfer's own tensors, not the byte views.
    assert mega.backend.transformed_weights is transformed
    assert mega.backend.preprocess_weights is False
    assert mega.fleet_params.max_tokens_per_rank == 2048
    assert module.ensure_fp4_moe_layer_for_flashinfer_megamoe(layer) is mega


def test_fp4_experts_without_w4a4_keep_deepgemm_megamoe(monkeypatch):
    module = _load_megamoe_module(monkeypatch)
    calls = []
    _install_fake_fp4_moe_ep(monkeypatch, calls)
    # Import the real parameter-binding helper without the full runtime.
    spec = importlib.util.spec_from_file_location(
        "sglang.srt.layers.utils.common",
        Path(module.__file__).parents[1] / "utils/common.py",
    )
    common = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, common)
    spec.loader.exec_module(common)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    layer = _fp4_expert_layer(w4a4=False)
    w13 = layer.w13_weight.data

    module.prepare_fp4_moe_weights_for_flashinfer_megamoe(layer)
    mega = module.ensure_fp4_moe_layer_for_flashinfer_megamoe(layer)

    assert [call[0] for call in calls] == ["deepgemm"]
    assert layer._flashinfer_megamoe_mxfp4_weights is None
    assert mega.backend.megakernel.kernel_name == "sm100_fp8_fp4_bf16_deepgemm"
    assert mega.backend.megakernel.activation_clamp == 10.0
    (fc1_w, _), _ = mega.backend.transformed_weights
    assert fc1_w.data_ptr() == w13.data_ptr()


@pytest.mark.parametrize("weight_format", ["mxfp4", "mxfp8"])
@pytest.mark.parametrize("scale_dtype", [torch.uint8, torch.float32])
def test_rubin_mx_uses_sm107_kernel_and_preserves_encoded_weights(
    monkeypatch, weight_format, scale_dtype
):
    adapter = _load_megamoe_module(monkeypatch)
    monkeypatch.setattr(adapter, "get_device_sm", lambda: 107)
    # With the persistent finalize on (the default), the SM107 configs still get
    # no finalize kwargs: they have no such fields, and the fakes below reject them.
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
        _mega_moe_w4a4=False,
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

    # Init keywords the adapter may pass to FlashInfer's SM107 config classes;
    # only the MXFP8 class takes `kind`, and an unknown keyword raises TypeError.
    def mxfp4_config(
        *, intermediate_size, top_k, gate_up_clamp=None, in_kernel_fc2_reduce=False
    ):
        return types.SimpleNamespace(
            intermediate_size=intermediate_size,
            top_k=top_k,
            gate_up_clamp=gate_up_clamp,
        )

    def mxfp8_config(*, kind="mxfp8_e4m3", **kwargs):
        return mxfp4_config(**kwargs)

    fake_moe_ep = types.ModuleType("flashinfer.moe_ep")
    fake_moe_ep.MoEWeightPack = types.SimpleNamespace
    fake_moe_ep.preprocess_sm107_mxfp4_mega_weights = preprocess
    fake_moe_ep.preprocess_sm107_mxfp8_mega_weights = preprocess
    config_name = (
        "Sm107_Mxfp8_Mxfp4_Bf16_Cutedsl_MegaMoeConfig"
        if packed_fp4
        else "Sm107_Mxfp8_Mxfp8_Bf16_Cutedsl_MegaMoeConfig"
    )
    setattr(fake_moe_ep, config_name, mxfp4_config if packed_fp4 else mxfp8_config)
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
