"""Model dispatch and changing-input graph replay; kernel numerics are tested separately."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.arch._cuda import CudaArch
from sglang.kernels.arch._hip import HipArch
from sglang.kernels.arch.base import DeviceArch
from sglang.srt.environ import envs
from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.layers.rotary_embedding import factory
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig, PhaseConfig
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import qwen3
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(autouse=True)
def runtime():
    defaults = dict(
        enable_fused_qk_norm_rope=True,
        bf16_gemm_backend="torch",
        attention_backend="fa3",
        cuda_graph_config=CudaGraphConfig(),
    )
    with (
        torch.inference_mode(),
        get_context().override_server_args(**defaults),
        get_parallel().override(attn_tp_size=1, attn_tp_group=None, tp_group=None),
        envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.override(False),
        patch.dict(factory._ROPE_DICT, clear=True),
    ):
        torch.manual_seed(19)
        yield defaults


def make_layer(d=128, dtype=torch.bfloat16, enable_prefill_qk_norm_rope=True, **kwargs):
    layer = qwen3.Qwen3Attention(
        hidden_size=8 * d,
        num_heads=8,
        num_kv_heads=2,
        head_dim=d,
        rms_norm_eps=1e-6,
        max_position_embeddings=4096,
        enable_prefill_qk_norm_rope=enable_prefill_qk_norm_rope,
        **kwargs,
    )
    # Moving model parameters must not downcast the FP32 RoPE table.
    cache = layer.rotary_emb.cos_sin_cache.cuda()
    layer = layer.to("cuda", dtype)
    layer.rotary_emb.cos_sin_cache = cache
    for name, weight in layer.named_parameters():
        weight.normal_(std=0.05)
        if "norm" in name:
            weight.add_(1)
    return layer


MROPE = {
    "rope_type": "default",
    "mrope_section": [24, 20, 20],
    "mrope_interleaved": True,
}


def decode_positions(layer, positions):
    if layer.table_rope_positions_ndim == 2:
        # Distinct axes also cover models with precomputed spatial decode positions;
        # the decode graph runner passes a [:, :bs] slice of a [3, max_bs] buffer.
        padded = torch.nn.functional.pad(positions, (0, 8))
        axes = torch.stack([padded, padded + 5, padded * 3])
        return (axes % len(layer.rotary_emb.cos_sin_cache))[:, : len(positions)]
    return positions


def separate(layer, positions, x, batch):
    with (
        patch.object(layer, "use_table_qk_norm_rope", False),
        patch.object(layer, "use_prefill_qk_norm_rope", False),
    ):
        return layer.forward_prepare_native(positions, x, batch)


def assert_same_qkv(actual, expected):
    for got, ref in zip(actual, expected, strict=True):
        assert torch.equal(got.view(torch.int16), ref.view(torch.int16))


@pytest.mark.parametrize("rope_scaling", [None, MROPE])
@pytest.mark.parametrize(
    "mode,dtype,should_fuse",
    [
        (ForwardMode.DECODE, torch.bfloat16, True),
        (ForwardMode.EXTEND, torch.bfloat16, False),
        (ForwardMode.TARGET_VERIFY, torch.bfloat16, False),
        (ForwardMode.MIXED, torch.bfloat16, False),
        (ForwardMode.DRAFT_EXTEND_V2, torch.bfloat16, False),
        (ForwardMode.DECODE, torch.float16, False),
    ],
)
def test_model_dispatch(rope_scaling, mode, dtype, should_fuse):
    layer = make_layer(dtype=dtype, rope_scaling=rope_scaling)
    assert layer.use_table_qk_norm_rope
    should_prefill = (
        rope_scaling is None
        and mode == ForwardMode.EXTEND
        and torch.cuda.get_device_capability()[0] == 9
    )
    if rope_scaling is not None:
        assert not layer.use_prefill_qk_norm_rope
    if should_prefill:
        assert layer.use_prefill_qk_norm_rope
    x = torch.randn(4, layer.hidden_size, device="cuda", dtype=dtype)
    positions = decode_positions(layer, torch.arange(4, device="cuda") + 17)
    batch = SimpleNamespace(forward_mode=mode)
    expected = separate(layer, positions, x, batch)
    # Only attention itself is stubbed: construction, projections, norm and RoPE are real.
    with (
        patch.object(layer.attn, "forward", side_effect=lambda q, *a, **kw: q) as attn,
        patch.object(
            qwen3, "table_qk_norm_rope_", wraps=qwen3.table_qk_norm_rope_
        ) as fused,
        patch.object(qwen3, "qk_norm_rope", wraps=qwen3.qk_norm_rope) as prefill,
    ):
        layer(positions, x, batch)
    assert fused.call_count == int(should_fuse)
    if should_prefill:
        prefill.assert_called_once()
    else:
        prefill.assert_not_called()
    if should_fuse:
        assert fused.call_args.kwargs["match_cuda"] is True
    assert_same_qkv(attn.call_args.args[:3], expected)
    if should_prefill:
        assert attn.call_args.args[0].is_contiguous()


@pytest.mark.parametrize(
    "settings,layer_args,deterministic_env",
    [
        ({"enable_fused_qk_norm_rope": False}, {}, False),
        ({"enable_deterministic_inference": True}, {}, False),
        ({"rl_on_policy_target": "fsdp"}, {}, False),
        (
            {
                "cuda_graph_config": CudaGraphConfig(
                    prefill=PhaseConfig(tc_compiler="inductor")
                )
            },
            {},
            False,
        ),
        ({}, {"d": 512}, False),
        ({}, {"rope_scaling": {"rope_type": "linear", "factor": 2.0}}, False),
        (
            {},
            {"d": 256, "rope_scaling": {**MROPE, "mrope_section": [48, 40, 40]}},
            False,
        ),
        ({}, {}, True),
    ],
)
def test_constructor_exclusions(runtime, settings, layer_args, deterministic_env):
    with (
        get_context().override_server_args(**{**runtime, **settings}),
        envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.override(deterministic_env),
    ):
        layer = make_layer(**layer_args)
        assert not layer.use_table_qk_norm_rope
        assert not layer.use_prefill_qk_norm_rope


def cuda_arch(major, minor):
    arch = CudaArch()
    arch.props = SimpleNamespace(major=major, minor=minor)
    return arch


@pytest.mark.parametrize(
    "arch,should_prefill",
    [
        (cuda_arch(9, 0), True),
        (cuda_arch(10, 0), False),
        (cuda_arch(10, 3), False),
        (cuda_arch(12, 0), False),
        (HipArch(), False),
        (DeviceArch(), False),
    ],
    ids=["sm90", "sm100", "sm103", "sm120", "hip", "other"],
)
def test_prefill_path_follows_architecture_family(arch, should_prefill):
    with patch.object(qwen3, "current_arch", return_value=arch):
        layer = make_layer()
    # The decode-side table kernel is not tied to one family.
    assert layer.use_table_qk_norm_rope
    assert layer.use_prefill_qk_norm_rope == should_prefill


@pytest.mark.parametrize("excluded", ["caller", "backend", "head_dim", "weights"])
def test_prefill_fallbacks(runtime, excluded):
    settings = (
        {**runtime, "attention_backend": "triton"} if excluded == "backend" else runtime
    )
    with get_context().override_server_args(**settings):
        layer = make_layer(
            d=64 if excluded == "head_dim" else 128,
            enable_prefill_qk_norm_rope=excluded != "caller",
        )
    if excluded == "weights":
        layer.q_norm.weight = torch.nn.Parameter(layer.q_norm.weight.float())
        layer.k_norm.weight = torch.nn.Parameter(layer.k_norm.weight.float())
    x = torch.randn(4, layer.hidden_size, device="cuda", dtype=torch.bfloat16)
    positions = torch.arange(4, device="cuda")
    batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
    if excluded == "weights":
        # The separate CUDA norm also rejects mixed activation/weight dtypes.
        with pytest.raises(RuntimeError, match="Dtype value"):
            layer.forward_prepare_native(positions, x, batch)
        with pytest.raises(RuntimeError, match="Dtype value"):
            separate(layer, positions, x, batch)
        return
    actual = layer.forward_prepare_native(positions, x, batch)
    assert_same_qkv(actual, separate(layer, positions, x, batch))
    assert not actual[0].is_contiguous()


class _StubQuantConfig(QuantizationConfig):
    """Minimal non-None quant_config whose linear layers run unquantized."""

    def get_name(self):
        return "stub_quant"

    def get_supported_act_dtypes(self):
        return [torch.bfloat16, torch.float16, torch.float32]

    @classmethod
    def get_min_capability(cls):
        return 0

    @staticmethod
    def get_config_filenames():
        return []

    @classmethod
    def from_config(cls, config):
        return cls()

    def get_scaled_act_names(self):
        return []

    def get_quant_method(self, layer, prefix):
        if isinstance(layer, LinearBase):
            return UnquantizedLinearMethod()
        return None


@pytest.mark.parametrize("d", [128, 256])
@pytest.mark.parametrize("attn_tp_size", [1, 2, 4])
@pytest.mark.parametrize("use_quant_config", [False, True])
def test_prefill_head_dim_tp_and_quant_dispatch(d, attn_tp_size, use_quant_config):
    quant_config = _StubQuantConfig() if use_quant_config else None
    with (
        get_parallel().override(
            tp_size=attn_tp_size,
            moe_tp_size=attn_tp_size,
            attn_tp_size=attn_tp_size,
            attn_tp_rank=0,
            attn_tp_group=None,
            tp_group=None,
        ),
        patch.object(qwen3, "current_arch", return_value=cuda_arch(9, 0)),
    ):
        layer = make_layer(d=d, quant_config=quant_config)
        assert layer.use_prefill_qk_norm_rope
        if torch.cuda.get_device_capability()[0] == 9:
            x = torch.randn(4, layer.hidden_size, device="cuda", dtype=torch.bfloat16)
            positions = torch.arange(4, device="cuda") + 7
            batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
            expected = separate(layer, positions, x, batch)
            with patch.object(
                qwen3, "qk_norm_rope", wraps=qwen3.qk_norm_rope
            ) as prefill:
                actual = layer.forward_prepare_native(positions, x, batch)
            prefill.assert_called_once()
            assert actual[0].is_contiguous()
            assert_same_qkv(actual, expected)


def test_prefill_quant_runtime_qkv_dtype_guard():
    """Weight-quantized layers still fall back when runtime qkv dtype is not FP16/BF16."""
    with patch.object(qwen3, "current_arch", return_value=cuda_arch(9, 0)):
        layer = make_layer(d=128, dtype=torch.float32, quant_config=_StubQuantConfig())
    assert layer.use_prefill_qk_norm_rope
    x = torch.randn(4, layer.hidden_size, device="cuda", dtype=torch.float32)
    positions = torch.arange(4, device="cuda")
    batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
    with (
        patch.object(qwen3, "qk_norm_rope", wraps=qwen3.qk_norm_rope) as prefill,
        patch.object(
            qwen3, "apply_qk_norm_rope", side_effect=lambda q, k, **kw: (q, k)
        ) as fallback,
    ):
        q, k, v = layer.forward_prepare_native(positions, x, batch)
    prefill.assert_not_called()
    fallback.assert_called_once()
    assert q.dtype == k.dtype == v.dtype == torch.float32
    assert q.shape == (4, layer.q_size)
    assert k.shape == v.shape == (4, layer.kv_size)


@pytest.mark.parametrize(
    "rope_scaling,mode,dtype,batch_size",
    [
        (None, ForwardMode.DECODE, torch.bfloat16, 1),
        (None, ForwardMode.DECODE, torch.bfloat16, 4),
        (None, ForwardMode.DECODE, torch.bfloat16, 128),
        (MROPE, ForwardMode.DECODE, torch.bfloat16, 1),
        (MROPE, ForwardMode.DECODE, torch.bfloat16, 4),
        (MROPE, ForwardMode.DECODE, torch.bfloat16, 128),
        (None, ForwardMode.EXTEND, torch.bfloat16, 17),
        (None, ForwardMode.EXTEND, torch.float16, 17),
    ],
)
def test_changing_input_graph_replay(rope_scaling, mode, dtype, batch_size):
    layer = make_layer(dtype=dtype, rope_scaling=rope_scaling)
    x = torch.randn(batch_size, layer.hidden_size, device="cuda", dtype=dtype)
    positions = decode_positions(layer, torch.arange(batch_size, device="cuda"))
    batch = SimpleNamespace(forward_mode=mode)
    layer.forward_prepare_native(positions, x, batch)  # JIT warmup before capture.
    graph = torch.cuda.CUDAGraph()
    with (
        patch.object(
            qwen3, "table_qk_norm_rope_", wraps=qwen3.table_qk_norm_rope_
        ) as fused,
        torch.cuda.graph(graph),
    ):
        actual = layer.forward_prepare_native(positions, x, batch)
    assert fused.call_count == int(mode == ForwardMode.DECODE)
    for offset in (0, 17, 2048):
        x.normal_()
        positions.copy_(
            decode_positions(layer, torch.arange(batch_size, device="cuda") + offset)
        )
        graph.replay()
        assert_same_qkv(actual, separate(layer, positions, x, batch))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
