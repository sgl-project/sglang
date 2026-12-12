import os
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.diffusion import (
    try_fused_flux2_qkv_epilogue,
    try_fused_flux2_qkv_epilogue_vibecuda,
)
from sglang.kernels.selector import select_kernel
from sglang.kernels.spec import KernelBackend
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.flux2_qkv_epilogue import (
    DEVICE,
    DTYPE,
    HEAD_DIM,
)
from sglang.test.kernels.flux2_qkv_epilogue import invoke as _invoke
from sglang.test.kernels.flux2_qkv_epilogue import make_case as _make_case
from sglang.test.kernels.flux2_qkv_epilogue import reference as _reference

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

BACKENDS = {
    "kda": try_fused_flux2_qkv_epilogue,
    "vibecuda": try_fused_flux2_qkv_epilogue_vibecuda,
}


@pytest.fixture(scope="module")
def single_process_model_parallel():
    from sglang.multimodal_gen.runtime.distributed.parallel_state import (
        maybe_init_distributed_environment_and_model_parallel,
        model_parallel_is_initialized,
    )
    from sglang.srt.utils.network import get_free_port_below_ephemeral

    if not model_parallel_is_initialized():
        with patch.dict(
            os.environ,
            {
                "MASTER_ADDR": "127.0.0.1",
                "MASTER_PORT": str(get_free_port_below_ephemeral()),
                "RANK": "0",
                "LOCAL_RANK": "0",
                "WORLD_SIZE": "1",
            },
        ):
            maybe_init_distributed_environment_and_model_parallel(tp_size=1, sp_size=1)
    yield


def _initialize_fp8_linear(layer, generator: torch.Generator) -> None:
    weight = torch.randn(
        layer.weight.shape,
        device=DEVICE,
        dtype=torch.float32,
        generator=generator,
    )
    layer.weight.data.copy_(weight.to(torch.float8_e4m3fn))
    layer.weight_scale.data.fill_(0.02)
    layer.input_scale.data.fill_(1.0)
    layer.quant_method.process_weights_after_loading(layer)


@pytest.fixture(params=list(BACKENDS))
def backend(request):
    return BACKENDS[request.param]


@pytest.fixture
def without_optional_torchaudio():
    with patch("transformers.utils.is_torchaudio_available", return_value=False):
        yield


@pytest.mark.parametrize(
    "img_tokens,txt_tokens,heads",
    [(17, 7, 4), (256, 64, 8), (1024, 512, 24)],
)
def test_flux2_qkv_epilogue_is_bit_exact(
    backend, img_tokens: int, txt_tokens: int, heads: int
) -> None:
    img_qkv, txt_qkv, norms, cache = _make_case(img_tokens, txt_tokens, heads)
    expected = _reference(img_qkv, txt_qkv, norms, cache)
    actual = _invoke(backend, img_qkv, txt_qkv, norms, cache)

    assert actual is not None
    assert all(
        torch.equal(result, reference)
        for result, reference in zip(actual, expected, strict=True)
    )


@pytest.mark.parametrize("heads", [6, 12, 24, 32])
def test_vibecuda_even_head_specialization_is_bit_exact(heads: int) -> None:
    img_qkv, txt_qkv, norms, cache = _make_case(17, 7, heads)
    expected = _reference(img_qkv, txt_qkv, norms, cache)
    actual = _invoke(
        try_fused_flux2_qkv_epilogue_vibecuda, img_qkv, txt_qkv, norms, cache
    )
    assert actual is not None
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))


def test_vibecuda_large_token_grouped_epilogue_is_bit_exact() -> None:
    img_qkv, txt_qkv, norms, cache = _make_case(16384, 512, 24)
    expected = _reference(img_qkv, txt_qkv, norms, cache)
    actual = _invoke(
        try_fused_flux2_qkv_epilogue_vibecuda, img_qkv, txt_qkv, norms, cache
    )
    assert actual is not None
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))


@pytest.mark.parametrize("img_tokens,txt_tokens,heads", [(31, 11, 3), (800, 50, 5)])
def test_vibecuda_generic_shape_is_bit_exact(
    img_tokens: int, txt_tokens: int, heads: int
) -> None:
    img_qkv, txt_qkv, norms, cache = _make_case(img_tokens, txt_tokens, heads)
    expected = _reference(img_qkv, txt_qkv, norms, cache)
    actual = _invoke(
        try_fused_flux2_qkv_epilogue_vibecuda, img_qkv, txt_qkv, norms, cache
    )
    assert actual is not None
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))


def test_vibecuda_rejects_noncontiguous_output() -> None:
    img_qkv, txt_qkv, norms, cache = _make_case(17, 7, 4)
    expected = _reference(img_qkv, txt_qkv, norms, cache)
    out = tuple(
        torch.empty((1, 24, 4, HEAD_DIM + 1), device=DEVICE, dtype=DTYPE)[
            ..., :HEAD_DIM
        ]
        for _ in range(3)
    )
    assert all(not tensor.is_contiguous() for tensor in out)
    with pytest.raises((RuntimeError, ValueError)):
        _invoke(
            try_fused_flux2_qkv_epilogue_vibecuda,
            img_qkv,
            txt_qkv,
            norms,
            cache,
            out=out,
        )


@pytest.mark.parametrize(
    "guard",
    ["torch.compiler.is_compiling", "torch.cuda.is_current_stream_capturing"],
    ids=["compile", "capture"],
)
def test_flux2_qkv_epilogue_rejects_unsafe_execution(backend, guard) -> None:
    tensor = torch.empty((1, 1, 1, HEAD_DIM), device=DEVICE, dtype=DTYPE)
    weight = torch.empty((HEAD_DIM,), device=DEVICE, dtype=DTYPE)
    cache = torch.empty((2, HEAD_DIM), device=DEVICE, dtype=torch.float32)
    with patch(guard, return_value=True):
        assert (
            backend(
                *([tensor] * 6),
                *([weight] * 4),
                cache,
                1e-6,
                1e-6,
            )
            is None
        )


def test_flux2_qkv_epilogue_output_and_input_ownership(backend) -> None:
    img_qkv, txt_qkv, norms, cache = _make_case(17, 7, 4)
    expected = _reference(img_qkv, txt_qkv, norms, cache)
    inputs = (*img_qkv, *txt_qkv, *(norm.weight for norm in norms), cache)
    snapshots = [tensor.clone() for tensor in inputs]
    out = tuple(torch.full_like(expected[0], float("nan")) for _ in range(3))
    actual = _invoke(backend, img_qkv, txt_qkv, norms, cache, out=out)

    assert actual is not None
    assert all(result is buffer for result, buffer in zip(actual, out, strict=True))
    assert all(torch.isfinite(result).all() for result in actual)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))
    assert all(torch.equal(a, b) for a, b in zip(inputs, snapshots, strict=True))


def test_flux2_qkv_epilogue_uses_current_stream(backend) -> None:
    img_qkv, txt_qkv, norms, cache = _make_case(17, 7, 4)
    expected = _reference(img_qkv, txt_qkv, norms, cache)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        actual = _invoke(backend, img_qkv, txt_qkv, norms, cache)
    stream.synchronize()
    assert actual is not None
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))


def test_vibecuda_backend_registration() -> None:
    spec = select_kernel("diffusion.flux2_qkv_epilogue", KernelBackend.VIBECUDA)
    assert spec.load() is try_fused_flux2_qkv_epilogue_vibecuda


@pytest.mark.parametrize("sm", [(9, 0), (12, 0)], ids=["sm90", "sm120"])
def test_vibecuda_rejects_unsupported_arch(
    sm: tuple[int, int], without_optional_torchaudio
) -> None:
    img_qkv, txt_qkv, norms, cache = _make_case(17, 7, 4)
    unsupported = SimpleNamespace(
        is_sm=lambda major, minor=None: (
            major == sm[0] and (minor is None or minor == sm[1])
        )
    )
    with patch(
        "sglang.kernels.ops.diffusion.rope.flux2_qkv_epilogue_vibecuda.current_arch",
        return_value=unsupported,
    ):
        assert (
            _invoke(
                try_fused_flux2_qkv_epilogue_vibecuda, img_qkv, txt_qkv, norms, cache
            )
            is None
        )

    pytest.importorskip("diffusers")
    from sglang.multimodal_gen.runtime.models.dits import flux_2

    projections = tuple(tensor.flatten(2) for tensor in (*img_qkv, *txt_qkv))
    module = _attention_for_forward_test(flux_2, norms)
    hidden = torch.empty((1, 17, 4 * HEAD_DIM), device=DEVICE, dtype=DTYPE)
    encoder = torch.empty((1, 7, 4 * HEAD_DIM), device=DEVICE, dtype=DTYPE)
    with (
        patch.dict(
            os.environ,
            {"SGLANG_DIFFUSION_FLUX2_QKV_EPILOGUE_BACKEND": "vibecuda"},
        ),
        patch.object(flux_2, "_get_qkv_projections", return_value=projections),
        patch(
            "sglang.kernels.ops.diffusion.rope.flux2_qkv_epilogue_vibecuda.current_arch",
            return_value=unsupported,
        ),
        pytest.raises(RuntimeError, match="VibeCUDA FLUX.2 QKV epilogue"),
    ):
        module(hidden, encoder, cos_sin_cache=cache)


class _IdentityProjection(torch.nn.Module):
    def forward(self, tensor):
        return tensor, None


class _CaptureAttention(torch.nn.Module):
    def forward(self, query, key, value, **kwargs):
        self.inputs = tuple(tensor.clone() for tensor in (query, key, value))
        return query


def _attention_for_forward_test(flux_2, norms):
    module = object.__new__(flux_2.Flux2Attention)
    torch.nn.Module.__init__(module)
    module.head_dim = HEAD_DIM
    module.local_heads = 4
    module.added_kv_proj_dim = 4 * HEAD_DIM
    module.use_fused_qkv_epilogue = True
    module.norm_q, module.norm_k, module.norm_added_q, module.norm_added_k = norms
    module.attn = _CaptureAttention()
    module.to_out = torch.nn.ModuleList([_IdentityProjection(), torch.nn.Identity()])
    module.to_add_out = _IdentityProjection()
    return module


@pytest.mark.parametrize("backend_name", list(BACKENDS))
def test_flux2_attention_forward_selects_backend(
    backend_name: str, without_optional_torchaudio
) -> None:
    pytest.importorskip("diffusers")
    from sglang.multimodal_gen.runtime.models.dits import flux_2

    img_qkv, txt_qkv, norms, cache = _make_case(17, 7, 4)
    expected = _reference(img_qkv, txt_qkv, norms, cache)
    projections = tuple(tensor.flatten(2) for tensor in (*img_qkv, *txt_qkv))
    module = _attention_for_forward_test(flux_2, norms)
    hidden = torch.empty((1, 17, 4 * HEAD_DIM), device=DEVICE, dtype=DTYPE)
    encoder = torch.empty((1, 7, 4 * HEAD_DIM), device=DEVICE, dtype=DTYPE)

    with (
        patch.dict(
            os.environ,
            {"SGLANG_DIFFUSION_FLUX2_QKV_EPILOGUE_BACKEND": backend_name},
        ),
        patch.object(flux_2, "_get_qkv_projections", return_value=projections),
        patch.object(
            flux_2, "try_fused_flux2_qkv_epilogue", wraps=BACKENDS["kda"]
        ) as kda_call,
        patch.object(
            flux_2,
            "try_fused_flux2_qkv_epilogue_vibecuda",
            wraps=BACKENDS["vibecuda"],
        ) as vibecuda_call,
    ):
        image_out, text_out = module(hidden, encoder, cos_sin_cache=cache)

    assert (kda_call.call_count, vibecuda_call.call_count) == (
        (1, 0) if backend_name == "kda" else (0, 1)
    )
    assert all(
        torch.equal(actual, reference)
        for actual, reference in zip(module.attn.inputs, expected, strict=True)
    )
    assert torch.equal(image_out, expected[0][:, 7:].flatten(2, 3))
    assert torch.equal(text_out, expected[0][:, :7].flatten(2, 3))


@pytest.mark.parametrize("backend_name", list(BACKENDS))
@torch.inference_mode()
def test_flux2_attention_real_fp8_forward_matches_unfused_reference(
    backend_name: str, single_process_model_parallel, without_optional_torchaudio
) -> None:
    """Packed projection views must stay exact through real attention and output GEMMs."""
    pytest.importorskip("diffusers")
    from sglang.kernels.ops.gemm import _FP8_SCALED_MM
    from sglang.multimodal_gen.runtime.layers.quantization.modelopt_quant import (
        ModelOptFp8Config,
    )
    from sglang.multimodal_gen.runtime.managers.forward_context import (
        set_forward_context,
    )
    from sglang.multimodal_gen.runtime.models.dits import flux_2
    from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
    from sglang.multimodal_gen.runtime.platforms.interface import DeviceCapability

    server_args = SimpleNamespace(
        attention_backend=None, kv_gather_degree=1, sp_split_auto=False
    )
    with (
        torch.device(DEVICE),
        patch(
            "sglang.multimodal_gen.runtime.layers.attention.layer.get_compute_dtype",
            return_value=DTYPE,
        ),
        patch(
            "sglang.multimodal_gen.runtime.models.dits.flux_2.current_platform.get_device_capability",
            return_value=DeviceCapability(*torch.cuda.get_device_capability()),
        ),
        patch(
            "sglang.multimodal_gen.runtime.server_args.get_global_server_args",
            return_value=server_args,
        ),
        patch(
            "sglang.multimodal_gen.runtime.layers.attention.selector.get_global_server_args",
            return_value=server_args,
        ),
    ):
        module = flux_2.Flux2Attention(
            query_dim=3072,
            num_heads=24,
            dim_head=HEAD_DIM,
            added_kv_proj_dim=3072,
            bias=False,
            added_proj_bias=False,
            out_bias=False,
            eps=1e-6,
            supported_attention_backends={AttentionBackendEnum.TORCH_SDPA},
            quant_config=ModelOptFp8Config(is_checkpoint_fp8_serialized=True),
        )

    assert module.use_fused_qkv_epilogue
    generator = torch.Generator(device=DEVICE)
    generator.manual_seed(20261127)
    for layer in (
        module.to_qkv,
        module.to_added_qkv,
        module.to_out[0],
        module.to_add_out,
    ):
        _initialize_fp8_linear(layer, generator)
    for norm in (
        module.norm_q,
        module.norm_k,
        module.norm_added_q,
        module.norm_added_k,
    ):
        norm.to(device=DEVICE, dtype=DTYPE)
        norm.weight.data.normal_(mean=1.0, std=0.02, generator=generator)

    hidden = torch.randn((1, 17, 3072), device=DEVICE, dtype=DTYPE, generator=generator)
    encoder = torch.randn((1, 7, 3072), device=DEVICE, dtype=DTYPE, generator=generator)
    angles = torch.randn((24, HEAD_DIM // 2), device=DEVICE, generator=generator)
    cache = torch.cat([angles.cos(), angles.sin()], dim=-1).contiguous()
    selected_name = "try_fused_flux2_qkv_epilogue" + (
        "_vibecuda" if backend_name == "vibecuda" else ""
    )

    def native_fp8_scaled_mm(mat_a, mat_b, scales_a, scales_b, out_dtype, bias=None):
        if scales_a.numel() == 1 and scales_b.numel() == mat_b.shape[1]:
            scales_a = scales_a.expand(mat_a.shape[0], 1).contiguous()
        if scales_b.numel() == 1 and scales_a.numel() == mat_a.shape[0]:
            scales_b = scales_b.expand(1, mat_b.shape[1]).contiguous()
        return _FP8_SCALED_MM.forward_native(
            mat_a, mat_b, scales_a, scales_b, out_dtype, bias
        )

    with (
        set_forward_context(current_timestep=0, attn_metadata=None),
        patch(
            "sglang.srt.layers.quantization.fp8_utils.fp8_scaled_mm",
            side_effect=native_fp8_scaled_mm,
        ),
        patch.dict(
            os.environ,
            {"SGLANG_DIFFUSION_FLUX2_QKV_EPILOGUE_BACKEND": backend_name},
        ),
        patch.object(
            flux_2, selected_name, wraps=BACKENDS[backend_name]
        ) as selected_call,
    ):
        actual = module(hidden, encoder, cos_sin_cache=cache)
        assert selected_call.call_count == 1
        module.use_fused_qkv_epilogue = False
        expected = module(hidden, encoder, cos_sin_cache=cache)

    assert all(
        torch.equal(actual_tensor, expected_tensor)
        for actual_tensor, expected_tensor in zip(actual, expected, strict=True)
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
