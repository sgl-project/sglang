"""Gating, strict JIT compilation, live LoRA, and per-shape parity invariants for Wan SM120 fixed-tile linear."""

from types import SimpleNamespace

import pytest
import torch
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
from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import LoRAPipeline


class _StubLoRAPipeline(LoRAPipeline):
    def __init__(self) -> None:
        self.lora_initialized = False
        self.cur_adapter_name = {}
        self.cur_adapter_config = {}
        self.is_lora_merged = {}
        self._request_lora = None

    def create_pipeline_stages(self, server_args) -> None:
        pass


@pytest.fixture(autouse=True)
def _reset_wan_sm120_state():
    wan_sm120_linear._STATE.clear()
    wan_sm120_linear._jit_module.cache_clear()
    set_request_lora_graph_key(None)
    yield
    wan_sm120_linear._STATE.clear()
    wan_sm120_linear._jit_module.cache_clear()
    set_request_lora_graph_key(None)


def _args(pipeline_config, **overrides):
    values = dict(
        pipeline_config=pipeline_config,
        model_id=None,
        num_gpus=1,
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


def test_live_lora_adapter_disables_service(monkeypatch):
    """Adapters installed after startup via /v1/set_lora or per-request LoRA must disable the fast path."""
    args = _args(Wan2_2_T2V_A14B_Config())
    pipeline = _StubLoRAPipeline()
    monkeypatch.setattr(
        wan_sm120_linear,
        "peek_global_component_residency_manager",
        lambda: SimpleNamespace(pipeline=pipeline),
    )
    assert wan_sm120_linear._supported_service(
        args, pipeline=wan_sm120_linear._current_pipeline()
    )

    pipeline.lora_initialized = True
    pipeline.cur_adapter_name["transformer"] = "style"
    pipeline.is_lora_merged["transformer"] = True
    assert not wan_sm120_linear._supported_service(
        args, pipeline=wan_sm120_linear._current_pipeline()
    )

    # Unmerging keeps the installed adapter record and stays on the Torch path.
    pipeline.is_lora_merged["transformer"] = False
    assert not wan_sm120_linear._supported_service(
        args, pipeline=wan_sm120_linear._current_pipeline()
    )

    clean = _StubLoRAPipeline()
    set_request_lora_graph_key(("req_style",))
    assert not wan_sm120_linear._supported_service(args, pipeline=clean)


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
