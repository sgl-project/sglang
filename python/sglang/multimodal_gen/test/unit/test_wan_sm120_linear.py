"""Hardware/service gating, strict JIT compilation, live LoRA, and per-shape parity invariants for Wan SM120 fixed-tile linear."""

import logging
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from torch.nn import functional as F

from sglang.multimodal_gen.configs.pipeline_configs.wan import (
    Wan2_2_I2V_A14B_Config,
    Wan2_2_T2V_A14B_Config,
    WanT2V480PConfig,
)
from sglang.multimodal_gen.runtime.breakable_cuda_graph.replay_token import (
    set_request_lora_graph_key,
)
from sglang.multimodal_gen.runtime.cache.conditioning import (
    invalidate_conditioning_caches,
)
from sglang.multimodal_gen.runtime.layers import wan_sm120_linear
from sglang.multimodal_gen.runtime.layers.lora.linear import LinearWithLoRA
from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import LoRAPipeline


class _StubLoRAPipeline(LoRAPipeline):
    def __init__(self) -> None:
        self.lora_initialized = False
        self.cur_adapter_name = {}
        self.cur_adapter_config = {}
        self.is_lora_merged = {}
        self.lora_layers = {}
        self.lora_layers_transformer_2 = {}
        self.lora_layers_critic = {}
        self._request_lora = None

    def create_pipeline_stages(self, server_args) -> None:
        pass


class _ExactModule:
    def __init__(self) -> None:
        self.calls = 0

    def fixed_tile_linear(self, out, x_2d, weight, bias, workspace):
        self.calls += 1
        out.copy_(F.linear(x_2d, weight, bias))
        return 0


@pytest.fixture(autouse=True)
def _reset_wan_sm120_state():
    def _clear():
        wan_sm120_linear._STATE.clear()
        wan_sm120_linear._jit_module.cache_clear()
        wan_sm120_linear.is_wan_sm120_hardware.cache_clear()
        wan_sm120_linear._cublaslt_version.cache_clear()
        wan_sm120_linear.logger.warning_once.cache_clear()
        set_request_lora_graph_key(None)

    _clear()
    yield
    _clear()


def _args(pipeline_config, **overrides):
    values = dict(
        pipeline_config=pipeline_config,
        model_id=None,
        num_gpus=1,
        quantization=None,
        lora_path=None,
        lora_paths=None,
        allow_request_lora_paths=False,
        enable_torch_compile=False,
        enable_breakable_cuda_graph=False,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_resolved_a14b_pipeline_does_not_need_model_id():
    config = Wan2_2_T2V_A14B_Config()
    assert wan_sm120_linear._supported_service(_args(config))
    assert not wan_sm120_linear._supported_service(_args(config, num_gpus=2))
    assert not wan_sm120_linear._supported_service(_args(config, quantization="fp8"))
    assert not wan_sm120_linear._supported_service(_args(config, lora_path="adapter"))
    assert not wan_sm120_linear._supported_service(
        _args(config, lora_paths=["a=adapter"])
    )
    assert not wan_sm120_linear._supported_service(
        _args(config, allow_request_lora_paths=True)
    )
    assert not wan_sm120_linear._supported_service(
        _args(config, enable_torch_compile=True)
    )
    assert not wan_sm120_linear._supported_service(
        _args(config, enable_breakable_cuda_graph=True)
    )


def test_other_wan_pipelines_are_rejected():
    for config in (WanT2V480PConfig(), Wan2_2_I2V_A14B_Config()):
        assert not wan_sm120_linear._supported_service(
            _args(config, model_id="Wan-AI/Wan2.2-T2V-A14B-Diffusers")
        )


def test_prepare_gates_jit_on_rtx_5090_and_cublaslt_13_1_1(monkeypatch):
    """Startup pre-compilation skips non-5090 GPUs and non-13.1.1 cuBLASLt without triggering strict JIT crashes."""
    args = _args(Wan2_2_T2V_A14B_Config())
    device = torch.device("cuda", 0)

    def _fail(*_args, **_kwargs):
        raise RuntimeError("missing prebuilt artifact")

    monkeypatch.setattr(wan_sm120_linear, "load_jit", _fail)
    monkeypatch.setattr(wan_sm120_linear, "cuda_lib_dir", lambda: "/tmp")
    monkeypatch.setenv("SGLANG_CRASH_ON_JIT_COMPILE", "1")

    # Non-RTX-5090 GPU: must not compile or raise.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (9, 0))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _d: "NVIDIA H200")
    monkeypatch.setattr(wan_sm120_linear, "_cublaslt_version", lambda: 130101)
    wan_sm120_linear.prepare_wan_sm120_linear(args, device)

    # RTX 5090 with a different cuBLASLt version: must not compile or raise.
    wan_sm120_linear.is_wan_sm120_hardware.cache_clear()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (12, 0))
    monkeypatch.setattr(
        torch.cuda, "get_device_name", lambda _d: "NVIDIA GeForce RTX 5090"
    )
    monkeypatch.setattr(wan_sm120_linear, "_cublaslt_version", lambda: 120804)
    wan_sm120_linear.prepare_wan_sm120_linear(args, device)

    # RTX 5090 + cuBLASLt 13.1.1 + eligible service: reaches _jit_module and respects strict mode.
    wan_sm120_linear.is_wan_sm120_hardware.cache_clear()
    monkeypatch.setattr(wan_sm120_linear, "_cublaslt_version", lambda: 130101)
    with pytest.raises(RuntimeError, match="missing prebuilt artifact"):
        wan_sm120_linear.prepare_wan_sm120_linear(args, device)


def test_live_lora_adapter_disables_service_and_logs_once(monkeypatch, caplog):
    """Empty wrappers from a rejected /v1/set_lora keep the fast path; installed adapters disable it and log once."""
    args = _args(Wan2_2_T2V_A14B_Config())
    pipeline = _StubLoRAPipeline()
    monkeypatch.setattr(
        wan_sm120_linear,
        "peek_global_component_residency_manager",
        lambda: SimpleNamespace(pipeline=pipeline),
    )

    with caplog.at_level(logging.WARNING, logger=wan_sm120_linear.logger.name):
        # Simulate a rejected /v1/set_lora (e.g. unknown nickname): layers are
        # wrapped and lora_initialized is True, but no adapter is installed.
        wrapper = LinearWithLoRA(nn.Linear(2, 2, dtype=torch.bfloat16))
        pipeline.lora_initialized = True
        pipeline.lora_layers["blocks.0.attn1.to_q"] = wrapper
        assert wan_sm120_linear._supported_service(
            args, pipeline=wan_sm120_linear._current_pipeline()
        )
        assert wan_sm120_linear._supported_service(
            args, pipeline=wan_sm120_linear._current_pipeline()
        )
        assert not caplog.records

        # Fixed-tile execution still succeeds when only empty wrappers exist.
        monkeypatch.setattr(wan_sm120_linear, "_WORKSPACE_BYTES", 16)
        x = torch.ones((2, 2), dtype=torch.bfloat16)
        w = torch.eye(2, dtype=torch.bfloat16)
        b = torch.zeros(2, dtype=torch.bfloat16)
        out = wan_sm120_linear._run_fixed_tile(
            x, w, b, rows=2, weight_shape=(2, 2), module=_ExactModule(), stream_id=1
        )
        assert out is not None and torch.equal(out, F.linear(x, w, b))
        assert wan_sm120_linear._STATE.gates[(x.device, 1, 2, (2, 2))].verified

        # A dynamic weight-update adapter leaves cur_adapter_name/config empty
        # and is_lora_merged False, but populates wrapped layer state after an
        # epoch bump.
        invalidate_conditioning_caches()
        wrapper.set_lora_weights(
            torch.ones((1, 2), dtype=torch.bfloat16),
            torch.ones((2, 1), dtype=torch.bfloat16),
            merge_weights=False,
        )
        pipeline.is_lora_merged["transformer"] = False
        assert not wan_sm120_linear._supported_service(
            args, pipeline=wan_sm120_linear._current_pipeline()
        )
        assert not wan_sm120_linear._supported_service(
            args, pipeline=wan_sm120_linear._current_pipeline()
        )
        disabled_msgs = [
            rec.getMessage()
            for rec in caplog.records
            if "LoRA adapter is installed" in rec.getMessage()
        ]
        assert len(disabled_msgs) == 1

    # Server /v1/set_lora merged adapter and subsequent unmerge stay disabled.
    merged_pipeline = _StubLoRAPipeline()
    merged_pipeline.lora_initialized = True
    merged_pipeline.cur_adapter_name["transformer"] = "style"
    merged_pipeline.is_lora_merged["transformer"] = True
    assert not wan_sm120_linear._supported_service(args, pipeline=merged_pipeline)
    merged_pipeline.is_lora_merged["transformer"] = False
    assert not wan_sm120_linear._supported_service(args, pipeline=merged_pipeline)

    # Request-scoped LoRA disables while mounted and re-enables once cleared.
    clean = _StubLoRAPipeline()
    clean.lora_initialized = True
    clean.lora_layers["blocks.0.attn1.to_q"] = LinearWithLoRA(
        nn.Linear(2, 2, dtype=torch.bfloat16)
    )
    set_request_lora_graph_key(("req_style",))
    assert not wan_sm120_linear._supported_service(args, pipeline=clean)
    set_request_lora_graph_key(None)
    assert wan_sm120_linear._supported_service(args, pipeline=clean)


def test_jit_module_reraises_under_strict_compile_mode(monkeypatch):
    """SGLANG_CRASH_ON_JIT_COMPILE=1 must propagate JIT build errors without caching None."""

    def _fail(*args, **kwargs):
        raise RuntimeError("missing prebuilt artifact")

    monkeypatch.setattr(wan_sm120_linear, "load_jit", _fail)
    monkeypatch.setattr(wan_sm120_linear, "cuda_lib_dir", lambda: "/tmp")

    monkeypatch.setenv("SGLANG_CRASH_ON_JIT_COMPILE", "1")
    with pytest.raises(RuntimeError, match="missing prebuilt artifact"):
        wan_sm120_linear._jit_module()
    # Second call still raises rather than serving a cached None.
    with pytest.raises(RuntimeError, match="missing prebuilt artifact"):
        wan_sm120_linear._jit_module()

    monkeypatch.setenv("SGLANG_CRASH_ON_JIT_COMPILE", "0")
    assert wan_sm120_linear._jit_module() is None


def test_per_key_bitexact_gate_verifies_and_isolates_shape_failures(monkeypatch):
    """First-use parity uses int16 bit equality and disables only the failing shape key."""
    monkeypatch.setattr(wan_sm120_linear, "_WORKSPACE_BYTES", 16)

    x = torch.zeros((1, 2, 2), dtype=torch.bfloat16)
    w_ok = torch.eye(2, dtype=torch.bfloat16)
    b_ok = torch.tensor([1.0, -2.0], dtype=torch.bfloat16)
    w_bad = torch.zeros((4, 2), dtype=torch.bfloat16)
    b_bad = torch.zeros(4, dtype=torch.bfloat16)

    calls = {"ok": 0, "bad": 0}

    class _FakeModule:
        def fixed_tile_linear(self, out, x_2d, weight, bias, workspace):
            if weight.shape == (2, 2):
                calls["ok"] += 1
                out.copy_(F.linear(x_2d, weight, bias))
                return 0
            calls["bad"] += 1
            # -0.0 matches +0.0 under torch.equal, but differs in int16 bits.
            out.fill_(-0.0)
            return 0

    module = _FakeModule()

    # Shape A verifies bit-exact and reuses the cached verified gate on the next call.
    out_ok_1 = wan_sm120_linear._run_fixed_tile(
        x, w_ok, b_ok, rows=2, weight_shape=(2, 2), module=module, stream_id=1
    )
    ref_ok = F.linear(x, w_ok, b_ok)
    assert out_ok_1 is not None
    assert torch.equal(out_ok_1.view(torch.int16), ref_ok.view(torch.int16))
    key_ok = (x.device, 1, 2, (2, 2))
    assert wan_sm120_linear._STATE.gates[key_ok].verified
    assert key_ok in wan_sm120_linear._STATE.workspaces

    # Shape B fails int16 parity (+0.0 vs -0.0): falls back to reference and disables only B.
    out_bad_1 = wan_sm120_linear._run_fixed_tile(
        x, w_bad, b_bad, rows=2, weight_shape=(4, 2), module=module, stream_id=1
    )
    ref_bad = F.linear(x, w_bad, b_bad)
    assert out_bad_1 is not None
    assert torch.equal(out_bad_1.view(torch.int16), ref_bad.view(torch.int16))
    key_bad = (x.device, 1, 2, (4, 2))
    assert wan_sm120_linear._STATE.gates[key_bad].disabled
    assert key_bad not in wan_sm120_linear._STATE.workspaces

    # Subsequent call on shape B skips the kernel, while shape A stays active.
    assert (
        wan_sm120_linear._run_fixed_tile(
            x, w_bad, b_bad, rows=2, weight_shape=(4, 2), module=module, stream_id=1
        )
        is None
    )
    assert calls["bad"] == 1
    out_ok_2 = wan_sm120_linear._run_fixed_tile(
        x, w_ok, b_ok, rows=2, weight_shape=(2, 2), module=module, stream_id=1
    )
    assert out_ok_2 is not None
    assert calls["ok"] == 2

    # Advancing conditioning weights epoch clears stale verification state.
    old_gate = wan_sm120_linear._STATE.gates[key_ok]
    invalidate_conditioning_caches()
    out_ok_3 = wan_sm120_linear._run_fixed_tile(
        x, w_ok, b_ok, rows=2, weight_shape=(2, 2), module=module, stream_id=1
    )
    assert out_ok_3 is not None
    assert key_bad not in wan_sm120_linear._STATE.gates
    assert wan_sm120_linear._STATE.gates[key_ok] is not old_gate
    assert wan_sm120_linear._STATE.gates[key_ok].verified


def test_fixed_tile_status_and_oom_disable_only_affected_key(monkeypatch):
    """Non-zero cuBLASLt status and first-use parity OOM return reference and disable that shape."""
    monkeypatch.setattr(wan_sm120_linear, "_WORKSPACE_BYTES", 16)

    x = torch.ones((2, 2), dtype=torch.bfloat16)
    w = torch.eye(2, dtype=torch.bfloat16)
    b = torch.zeros(2, dtype=torch.bfloat16)
    ref = F.linear(x, w, b)

    class _StatusModule:
        def fixed_tile_linear(self, out, x_2d, weight, bias, workspace):
            return 15  # CUBLAS_STATUS_NOT_SUPPORTED

    out_status = wan_sm120_linear._run_fixed_tile(
        x, w, b, rows=2, weight_shape=(2, 2), module=_StatusModule(), stream_id=1
    )
    assert out_status is not None and torch.equal(out_status, ref)
    assert wan_sm120_linear._STATE.gates[(x.device, 1, 2, (2, 2))].disabled
    assert (
        wan_sm120_linear._run_fixed_tile(
            x, w, b, rows=2, weight_shape=(2, 2), module=_StatusModule(), stream_id=1
        )
        is None
    )

    real_empty = torch.empty

    def _oom_workspace(*args, **kwargs):
        if kwargs.get("dtype") == torch.uint8:
            raise torch.OutOfMemoryError("parity buffer OOM")
        return real_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _oom_workspace)
    out_oom = wan_sm120_linear._run_fixed_tile(
        x, w, b, rows=2, weight_shape=(2, 2), module=_StatusModule(), stream_id=2
    )
    assert out_oom is not None and torch.equal(out_oom, ref)
    assert wan_sm120_linear._STATE.gates[(x.device, 2, 2, (2, 2))].disabled


def test_first_use_comparison_oom_returns_reference_and_disables_key(monkeypatch):
    """An OOM during first-use equality comparison falls back to reference without caching workspace."""
    monkeypatch.setattr(wan_sm120_linear, "_WORKSPACE_BYTES", 16)

    x = torch.ones((2, 2), dtype=torch.bfloat16)
    w = torch.eye(2, dtype=torch.bfloat16)
    b = torch.tensor([0.5, -1.5], dtype=torch.bfloat16)
    ref = F.linear(x, w, b)
    module = _ExactModule()

    def _oom_equal(a, b):
        raise torch.OutOfMemoryError("equality temp buffer OOM")

    monkeypatch.setattr(torch, "equal", _oom_equal)
    out = wan_sm120_linear._run_fixed_tile(
        x, w, b, rows=2, weight_shape=(2, 2), module=module, stream_id=3
    )
    assert module.calls == 1
    assert out is not None
    assert out.view(torch.int16).tolist() == ref.view(torch.int16).tolist()
    key = (x.device, 3, 2, (2, 2))
    assert wan_sm120_linear._STATE.gates[key].disabled
    assert not wan_sm120_linear._STATE.gates[key].verified
    assert key not in wan_sm120_linear._STATE.workspaces
    assert (
        wan_sm120_linear._run_fixed_tile(
            x, w, b, rows=2, weight_shape=(2, 2), module=module, stream_id=3
        )
        is None
    )
    assert module.calls == 1
