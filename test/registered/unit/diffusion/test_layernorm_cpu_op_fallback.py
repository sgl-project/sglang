# SPDX-License-Identifier: Apache-2.0

import sys
import warnings
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.diffusion.modulate import scale_shift_triton
from sglang.multimodal_gen.runtime.layers import layernorm
from sglang.multimodal_gen.runtime.layers.layernorm import (
    LayerNormScaleShift,
    RMSNormScaleShift,
    ScaleResidualLayerNormScaleShift,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_cpu_ci(est_time=10, suite="extra-test-cpu-intel")

H = 256

_CASES = [
    (LayerNormScaleShift, "fused_norm_scale_shift_cpu", 3),
    (RMSNormScaleShift, "fused_norm_scale_shift_cpu", 3),
    (
        ScaleResidualLayerNormScaleShift,
        "fused_scale_residual_norm_scale_shift_cpu",
        5,
    ),
]


def _make_inputs(num_inputs: int, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    x = torch.randn(1, 4, H, dtype=dtype)
    shift = torch.randn(1, 1, H, dtype=torch.float32)
    scale = torch.randn(1, 1, H, dtype=torch.float32)
    if num_inputs == 3:
        return (x, shift, scale)
    residual = torch.randn(1, 4, H, dtype=dtype)
    gate = torch.randn(1, 1, H, dtype=torch.float32)
    return (residual, x, gate, shift, scale)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("layer_cls,op_name,num_inputs", _CASES)
def test_missing_cpu_op_falls_back_to_native_and_preserves_dtype(
    monkeypatch, dtype, layer_cls, op_name, num_inputs
):
    monkeypatch.setattr(layernorm, "_has_sgl_kernel_op", lambda name: False)
    monkeypatch.setattr(scale_shift_triton, "_HAS_FUSED_SCALE_SHIFT_CPU", False)
    monkeypatch.setattr(
        layernorm,
        "fuse_scale_shift_kernel",
        scale_shift_triton._fuse_scale_shift_kernel_cpu,
    )

    layer = layer_cls(H, dtype=torch.float32)
    # On a CUDA CI host RMSNorm dispatches to sgl_kernel.rmsnorm (CUDA-only) even for CPU tensors.
    monkeypatch.setattr(layer.norm, "_forward_method", layer.norm.forward_native)
    inputs = _make_inputs(num_inputs, dtype)
    tol = {"rtol": 1e-2, "atol": 1e-2} if dtype == torch.bfloat16 else {}

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = layer.forward_cpu(*inputs)

    assert not any("lru_cache" in str(w.message) for w in caught)
    if num_inputs == 3:
        x, shift, scale = inputs
        expected = (layer.norm(x) * (1 + scale) + shift).to(dtype)
        assert out.dtype == dtype
        torch.testing.assert_close(out, expected, **tol)
    else:
        residual, x, gate, shift, scale = inputs
        res = residual + x * gate
        expected_mod = (layer.norm(res) * (1 + scale) + shift).to(dtype)
        modulated, residual_out = out
        assert modulated.dtype == dtype and residual_out.dtype == dtype
        torch.testing.assert_close(modulated, expected_mod, **tol)
        torch.testing.assert_close(residual_out, res.to(dtype), **tol)


@pytest.mark.parametrize("layer_cls,op_name,num_inputs", _CASES)
def test_present_cpu_op_is_used(monkeypatch, layer_cls, op_name, num_inputs):
    sentinel = object()
    monkeypatch.setattr(layernorm, "_has_sgl_kernel_op", lambda name: True)
    monkeypatch.setattr(
        torch.ops.sgl_kernel, op_name, lambda *a: sentinel, raising=False
    )
    layer = layer_cls(H)
    inputs = _make_inputs(num_inputs, torch.float32)

    with patch.object(layer, "forward_native") as native:
        out = layer.forward_cpu(*inputs)

    assert out is sentinel
    native.assert_not_called()


def test_fuse_scale_shift_cpu_uses_op_when_present(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(scale_shift_triton, "_HAS_FUSED_SCALE_SHIFT_CPU", True)
    monkeypatch.setattr(
        torch.ops.sgl_kernel,
        "fused_scale_shift_cpu",
        lambda *a: sentinel,
        raising=False,
    )
    x, _, scale = _make_inputs(3, torch.float32)
    assert scale_shift_triton._fuse_scale_shift_kernel_cpu(x, scale, scale) is sentinel


def test_has_sgl_kernel_op_probes_and_warns_once(monkeypatch):
    mock_logger = MagicMock()
    monkeypatch.setattr(
        "sglang.multimodal_gen.runtime.utils.logging_utils.init_logger",
        lambda name: mock_logger,
    )
    layernorm._has_sgl_kernel_op.cache_clear()
    try:
        assert layernorm._has_sgl_kernel_op("sglang_test_missing_op") is False
        assert layernorm._has_sgl_kernel_op("sglang_test_missing_op") is False
        mock_logger.warning.assert_called_once()

        monkeypatch.setitem(sys.modules, "sgl_kernel", SimpleNamespace())
        monkeypatch.setattr(
            torch.ops.sgl_kernel,
            "sglang_test_present_op",
            lambda *a: None,
            raising=False,
        )
        assert layernorm._has_sgl_kernel_op("sglang_test_present_op") is True
        assert mock_logger.warning.call_count == 1
    finally:
        layernorm._has_sgl_kernel_op.cache_clear()


def _make_layout_input(dtype, hidden_size, layout):
    if layout == "transposed":
        return torch.randn(2, hidden_size, 12, dtype=dtype).transpose(1, 2)
    if layout == "strided":
        return torch.randn(2, 12, 2 * hidden_size, dtype=dtype)[..., ::2]
    if layout == "contiguous":
        return torch.randn(2, 12, hidden_size, dtype=dtype)
    raise ValueError(f"Unknown input layout: {layout}")


@pytest.fixture
def single_process_model_parallel():
    pytest.importorskip("diffusers")
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        cleanup_dist_env_and_memory,
        maybe_init_distributed_environment_and_model_parallel,
        model_parallel_is_initialized,
    )
    from sglang.multimodal_gen.runtime.server_args import (
        server_args as server_args_module,
    )
    from sglang.srt.utils.network import get_free_port_below_ephemeral

    initialized_here = False
    previous_server_args = server_args_module._global_server_args
    server_args_module.set_global_server_args(
        SimpleNamespace(
            attention_backend=None,
            attention_backend_config=None,
            comfyui_mode=False,
            disable_autocast=False,
            enable_cfg_parallel=False,
            enable_breakable_cuda_graph=False,
            enable_layerwise_nvtx_marker=False,
            enable_torch_compile=False,
            kv_gather_degree=1,
            sp_split_auto=False,
            model_loaded={},
            model_paths={},
            pipeline_config=SimpleNamespace(
                dit_config=SimpleNamespace(
                    hidden_size=64,
                    num_attention_heads=4,
                    boundary_ratio=None,
                    arch_config=SimpleNamespace(in_channels=16, patch_size=2),
                ),
                vae_config=SimpleNamespace(
                    vae_tiling=False,
                    arch_config=SimpleNamespace(
                        vae_scale_factor=8,
                        spatial_compression_ratio=8,
                        z_dim=16,
                        scale_factor_spatial=8,
                    ),
                    get_vae_scale_factor=lambda: 8,
                ),
                dit_precision="bfloat16",
                vae_precision="bfloat16",
                get_latent_dtype=lambda dtype: dtype,
            ),
        )
    )
    try:
        with pytest.MonkeyPatch.context() as mp:
            if not model_parallel_is_initialized():
                for key, value in dict(
                    MASTER_ADDR="127.0.0.1",
                    MASTER_PORT=str(get_free_port_below_ephemeral()),
                    RANK="0",
                    LOCAL_RANK="0",
                    WORLD_SIZE="1",
                ).items():
                    mp.setenv(key, value)
                maybe_init_distributed_environment_and_model_parallel(
                    tp_size=1, sp_size=1
                )
                initialized_here = True
            yield
    finally:
        if initialized_here:
            cleanup_dist_env_and_memory()
        server_args_module.set_global_server_args(previous_server_args)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("hidden_size", [256, 3072])
@pytest.mark.parametrize("layer_cls", [LayerNormScaleShift, RMSNormScaleShift])
@pytest.mark.parametrize("layout", ["contiguous", "transposed", "strided"])
def test_cpu_norm_accepts_noncontiguous_input(dtype, hidden_size, layer_cls, layout):
    if not layernorm._has_sgl_kernel_op("fused_norm_scale_shift_cpu"):
        pytest.skip("requires the real CPU fused normalization kernel")
    torch.manual_seed(42)
    x = _make_layout_input(dtype, hidden_size, layout)
    modulation = torch.randn(2, 3, 6, hidden_size, dtype=torch.float32)
    shift, scale, *_ = modulation.chunk(6, dim=2)
    layer = layer_cls(hidden_size, elementwise_affine=False, dtype=torch.float32)
    before = x.clone()
    actual = layer.forward_cpu(x, shift, scale)
    expected = layer.forward_cpu(x.contiguous(), shift, scale)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(x, before, rtol=0, atol=0)
    assert actual.dtype == dtype

    normalized = (
        F.layer_norm(x.float(), (hidden_size,), eps=layer.eps)
        if layer_cls is LayerNormScaleShift
        else x.float()
        * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + layer.eps)
    )
    scale = scale_shift_triton.expand_scale_shift_cpu_param(scale, x)
    shift = scale_shift_triton.expand_scale_shift_cpu_param(shift, x)
    reference = (normalized * (1 + scale) + shift).to(dtype)
    tolerance = 2e-2 if dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(actual, reference, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("hidden_size", [256, 3072])
@pytest.mark.parametrize("tensor_gate", [False, True])
@pytest.mark.parametrize(
    "residual_layout,input_layout",
    [
        ("contiguous", "contiguous"),
        ("transposed", "contiguous"),
        ("contiguous", "transposed"),
        ("strided", "strided"),
    ],
)
def test_cpu_residual_norm_accepts_noncontiguous_inputs(
    dtype, hidden_size, tensor_gate, residual_layout, input_layout
):
    if not layernorm._has_sgl_kernel_op("fused_scale_residual_norm_scale_shift_cpu"):
        pytest.skip("requires the real CPU fused residual normalization kernel")
    torch.manual_seed(42)
    residual = _make_layout_input(dtype, hidden_size, residual_layout)
    x = _make_layout_input(dtype, hidden_size, input_layout)
    shift, scale, gate, *_ = torch.randn(
        2, 3, 6, hidden_size, dtype=torch.float32
    ).chunk(6, dim=2)
    gate = gate if tensor_gate else 1
    layer = ScaleResidualLayerNormScaleShift(
        hidden_size, elementwise_affine=False, dtype=torch.float32
    )
    before = (residual.clone(), x.clone())
    actual = layer.forward_cpu(residual, x, gate, shift, scale)
    expected = layer.forward_cpu(
        residual.contiguous(), x.contiguous(), gate, shift, scale
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close((residual, x), before, rtol=0, atol=0)
    assert all(output.dtype == dtype for output in actual)

    gate = (
        scale_shift_triton.expand_scale_shift_cpu_param(gate, x) if tensor_gate else 1
    )
    residual_reference = (residual.float() + x.float() * gate).to(dtype)
    normalized = F.layer_norm(residual_reference.float(), (hidden_size,), eps=layer.eps)
    scale = scale_shift_triton.expand_scale_shift_cpu_param(scale, x)
    shift = scale_shift_triton.expand_scale_shift_cpu_param(shift, x)
    reference = ((normalized * (1 + scale) + shift).to(dtype), residual_reference)
    tolerance = 2e-2 if dtype == torch.bfloat16 else 2e-3
    torch.testing.assert_close(actual, reference, rtol=tolerance, atol=tolerance)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_patch_embed_tokens_true_is_contiguous_and_bit_exact(dtype):
    pytest.importorskip("diffusers")
    from sglang.multimodal_gen.runtime.layers.visual_embedding import PatchEmbed

    torch.manual_seed(42)
    pe = PatchEmbed(
        in_chans=4,
        embed_dim=256,
        patch_size=(1, 2, 2),
        flatten=False,
        dtype=dtype,
    )
    latents = torch.randn(1, 4, 2, 4, 4, dtype=dtype)
    expected = pe(latents).flatten(2).transpose(1, 2)
    assert not expected.is_contiguous()

    actual = pe(latents, tokens=True).contiguous()
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected.contiguous(), rtol=0, atol=0)


@torch.no_grad()
def test_causal_wan_forward_passes_contiguous_tokens_to_blocks(
    single_process_model_parallel,
):
    from sglang.multimodal_gen.configs.models.dits.longlive2 import (
        LongLive2ArchConfig,
        LongLive2VideoConfig,
    )
    from sglang.multimodal_gen.runtime.models.dits.longlive2 import (
        LongLive2Transformer3DModel,
    )

    arch = LongLive2ArchConfig(
        num_attention_heads=2,
        attention_head_dim=128,
        in_channels=4,
        out_channels=4,
        text_dim=16,
        freq_dim=16,
        ffn_dim=32,
        num_layers=1,
    )
    model = LongLive2Transformer3DModel(
        LongLive2VideoConfig(arch_config=arch), hf_config={}
    ).to(dtype=torch.bfloat16)

    seen_contiguity = []
    seen_shapes = []

    class _ContiguityRecorder(torch.nn.Module):
        def forward(self, hidden_states, *args, **kwargs):
            seen_contiguity.append(hidden_states.is_contiguous())
            seen_shapes.append(tuple(hidden_states.shape))
            return hidden_states

    model.blocks = torch.nn.ModuleList([_ContiguityRecorder()])
    output = model(
        hidden_states=torch.randn(1, 4, 2, 4, 4, dtype=torch.bfloat16),
        encoder_hidden_states=torch.randn(1, 3, 16, dtype=torch.bfloat16),
        timestep=torch.tensor([[500, 500]]),
        kv_cache=[None],
        crossattn_cache=[None],
    )
    assert seen_contiguity == [True]
    assert seen_shapes == [(1, 8, 256)]
    assert output.shape == (1, 4, 2, 4, 4)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
