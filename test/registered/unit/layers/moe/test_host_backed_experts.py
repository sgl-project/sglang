"""Unit tests for Ergo host-backed expert validation, residency, and FP8 cache scoping."""

import contextlib
import sys
import types
from unittest.mock import patch

import pytest
import torch
from torch.nn import Parameter

from sglang.srt.configs.ergo import ErgoConfig
from sglang.srt.environ import envs
from sglang.srt.layers.moe import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.moe.host_backed_experts import host_backed_like
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.quantization import fp8
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod
from sglang.srt.layers.quantization.mxfp4 import Mxfp4Config
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.models import ergo
from sglang.srt.models.ergo import ErgoModel, ErgoMoEFeedForward
from sglang.srt.runtime_context import (
    get_context,
    get_flags,
    get_parallel,
    override_platform,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _ergo_config() -> ErgoConfig:
    return ErgoConfig(
        vocab_size=1024,
        hidden_size=512,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
        max_position_embeddings=512,
        rope_theta=1000000.0,
        rms_norm_eps=1e-12,
        global_attention_every_n_layers=2,
        local_attention_window=16,
        num_experts=4,
        num_experts_per_tok=2,
        num_dense_blocks=1,
        first_dense_intermediate_size=512,
        moe_intermediate_size=512,
        shared_intermediate_size=256,
        moe_routed_scaling_factor=2.0,
        moe_load_balance_strategy="deepseek",
        moe_expert_output_rms_norm=True,
    )


@contextlib.contextmanager
def _ergo_context(
    *,
    runner_backend: MoeRunnerBackend = MoeRunnerBackend.DEEP_GEMM,
    a2a_backend: MoeA2ABackend = MoeA2ABackend.NONE,
    ep_size: int = 1,
    ep_rank: int = 0,
):
    with (
        get_context().override_server_args(model_path="dummy"),
        override_platform(is_sm100=True),
        get_flags().moe.override(
            runner_backend=runner_backend,
            a2a_backend=a2a_backend,
        ),
        get_parallel().override(
            moe_ep_size=ep_size,
            moe_ep_rank=ep_rank,
            moe_tp_size=1,
            moe_tp_rank=0,
            tp_size=ep_size,
            tp_rank=ep_rank,
            attn_tp_size=ep_size,
            attn_tp_rank=ep_rank,
            enable_shared_experts_attn_tp=False,
            enable_dp_lm_head=False,
        ),
        set_default_torch_dtype(torch.bfloat16),
    ):
        yield


def _fake_deep_gemm() -> types.ModuleType:
    fake = types.ModuleType("deep_gemm")
    fake.transform_sf_into_required_layout = lambda sf, **kwargs: torch.zeros(
        (*sf.shape[:-1], sf.shape[-1] // 4), dtype=torch.int32
    )
    return fake


def _cpu_host_backed_like(
    tensor: torch.Tensor, *, context: str = ""
) -> tuple[torch.Tensor, torch.Tensor]:
    host = torch.empty(tensor.numel() * tensor.element_size(), dtype=torch.uint8)
    host = host.view(tensor.dtype).view(tensor.shape)
    return host, host


def test_mxfp8_post_load_empty_cache_scoped_to_host_backed() -> None:
    import sglang.srt.layers.deep_gemm_wrapper.configurer as configurer

    method = object.__new__(Fp8MoEMethod)
    for host_backed in (False, True):
        layer = torch.nn.Module()
        layer.w13_weight = Parameter(
            torch.empty(2, 512, 512, dtype=torch.float8_e4m3fn), requires_grad=False
        )
        layer.w2_weight = Parameter(
            torch.empty(2, 512, 512, dtype=torch.float8_e4m3fn), requires_grad=False
        )
        layer.w13_weight_scale_inv = Parameter(
            torch.full((2, 512, 16), 127, dtype=torch.uint8), requires_grad=False
        )
        layer.w2_weight_scale_inv = Parameter(
            torch.full((2, 512, 16), 127, dtype=torch.uint8), requires_grad=False
        )
        layer.moe_runner_config = MoeRunnerConfig(is_gated=False)
        if host_backed:
            layer._has_host_backed_weights = True
        ptrs = (layer.w13_weight.data_ptr(), layer.w2_weight.data_ptr())
        with (
            get_flags().moe.override(
                runner_backend=MoeRunnerBackend.DEEP_GEMM,
                a2a_backend=MoeA2ABackend.NONE,
            ),
            override_platform(is_sm100=True),
            patch.object(fp8, "_is_cuda", True),
            patch.object(fp8, "_is_hip", False),
            patch.object(configurer, "DEEPGEMM_SCALE_UE8M0", False),
            envs.SGLANG_ERGO_GPU_EXPERT_LAYERS.override(None),
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.empty_cache") as empty_cache,
        ):
            method._process_mxfp8_moe_weights(layer, quantize=False)
        assert empty_cache.call_count == (1 if host_backed else 0)
        assert (layer.w13_weight.data_ptr(), layer.w2_weight.data_ptr()) == ptrs


@pytest.mark.parametrize(
    ("runner_backend", "quant_config", "match"),
    [
        (
            MoeRunnerBackend.DEEP_GEMM,
            Mxfp4Config(is_checkpoint_mxfp4_serialized=False),
            r"rank=2, layer=1.*static pre-quantized MXFP4",
        ),
        (
            MoeRunnerBackend.FLASHINFER_MXFP4,
            Mxfp4Config(is_checkpoint_mxfp4_serialized=True),
            r"rank=2, layer=1.*deep_gemm",
        ),
        (
            MoeRunnerBackend.FLASHINFER_TRTLLM,
            Fp8Config(is_checkpoint_fp8_serialized=True, use_mxfp8=True),
            r"rank=2, layer=1.*deep_gemm",
        ),
        (
            MoeRunnerBackend.DEEP_GEMM,
            Fp8Config(is_checkpoint_fp8_serialized=True, use_mxfp8=False),
            r"rank=2, layer=1.*BF16, MXFP8, and static MXFP4",
        ),
    ],
)
def test_host_backed_validation_rejects_unsupported_configs(
    runner_backend: MoeRunnerBackend,
    quant_config,
    match: str,
) -> None:
    config = _ergo_config()
    with (
        _ergo_context(runner_backend=runner_backend, ep_size=4, ep_rank=2),
        envs.SGLANG_ERGO_GPU_EXPERT_LAYERS.override(0),
        patch.object(ergo, "FusedMoE") as fused_moe,
        pytest.raises(ValueError, match=match),
    ):
        ErgoMoEFeedForward(
            config,
            layer_id=1,
            quant_config=quant_config,
            prefix="layers.1.feed_forward",
        )
    fused_moe.assert_not_called()

    with (
        _ergo_context(runner_backend=runner_backend, ep_size=4, ep_rank=2),
        envs.SGLANG_ERGO_GPU_EXPERT_LAYERS.override(0),
        patch.object(ergo, "VocabParallelEmbedding") as embed,
        pytest.raises(ValueError, match=match),
    ):
        ErgoModel(config, quant_config=quant_config)
    embed.assert_not_called()


@pytest.mark.parametrize(
    ("quant_config", "num_gpu_layers", "a2a_backend"),
    [
        (None, 1, MoeA2ABackend.NONE),
        (
            Fp8Config(is_checkpoint_fp8_serialized=False, use_mxfp8=True),
            0,
            MoeA2ABackend.NONE,
        ),
        (
            Fp8Config(is_checkpoint_fp8_serialized=True, use_mxfp8=True),
            0,
            MoeA2ABackend.MEGAMOE,
        ),
        (
            Mxfp4Config(is_checkpoint_mxfp4_serialized=True),
            0,
            MoeA2ABackend.MEGAMOE,
        ),
    ],
)
def test_host_backed_preserves_residency_across_supported_formats(
    monkeypatch: pytest.MonkeyPatch,
    quant_config,
    num_gpu_layers: int,
    a2a_backend: MoeA2ABackend,
) -> None:
    import sglang.srt.layers.deep_gemm_wrapper.configurer as configurer

    monkeypatch.setitem(sys.modules, "deep_gemm", _fake_deep_gemm())
    config = _ergo_config()
    ep_size = 2 if a2a_backend.is_megamoe() else 1
    with (
        _ergo_context(a2a_backend=a2a_backend, ep_size=ep_size, ep_rank=0),
        envs.SGLANG_ERGO_GPU_EXPERT_LAYERS.override(num_gpu_layers),
        patch.object(ergo, "host_backed_like", side_effect=_cpu_host_backed_like),
        patch.object(fp8, "_is_cuda", True),
        patch.object(fp8, "_is_hip", False),
        patch.object(configurer, "DEEPGEMM_SCALE_UE8M0", False),
        patch("torch.cuda.empty_cache"),
    ):
        layers = torch.nn.ModuleList(
            ErgoMoEFeedForward(
                config,
                layer_id=layer_id,
                quant_config=quant_config,
                prefix=f"layers.{layer_id}.feed_forward",
            )
            for layer_id in range(config.num_dense_blocks, config.num_hidden_layers)
        )
        for layer in layers:
            for scale_name in ("w13_weight_scale_inv", "w2_weight_scale_inv"):
                scale = getattr(layer.experts, scale_name, None)
                if scale is not None and scale.dtype == torch.uint8:
                    scale.data.fill_(127)
        DefaultModelLoader.postprocess_weights(layers, torch.device("cpu"))

    for layer_id, layer in zip(
        range(config.num_dense_blocks, config.num_hidden_layers), layers
    ):
        expect_host = layer_id - config.num_dense_blocks >= num_gpu_layers
        if not expect_host:
            assert layer.host_expert_weights == {}
            assert not getattr(layer.experts, "_has_host_backed_weights", False)
            continue
        assert getattr(layer.experts, "_has_host_backed_weights", False) is True
        assert set(layer.host_expert_weights) == {"up_proj", "down_proj"}
        w13_ptr = layer.host_expert_weights["up_proj"].data_ptr()
        w2_ptr = layer.host_expert_weights["down_proj"].data_ptr()
        assert layer.experts.w13_weight.data_ptr() == w13_ptr
        assert layer.experts.w2_weight.data_ptr() == w2_ptr
        if a2a_backend.is_megamoe():
            assert layer.experts.mega_l1_weights[0].data_ptr() == w13_ptr
            assert layer.experts.mega_l2_weights[0].data_ptr() == w2_ptr


def test_host_backed_like_error_context() -> None:
    sample = torch.empty((2, 64, 64), dtype=torch.bfloat16)
    expected_bytes = sample.numel() * sample.element_size()
    ctx = "rank=3, layer=17, stack=up_proj"

    with (
        patch("torch.cuda.mem_get_info", return_value=(63, 1024)),
        patch("torch.empty") as allocate,
        pytest.raises(RuntimeError) as low_mem_exc,
    ):
        host_backed_like(sample, context=ctx)
    allocate.assert_not_called()
    low_mem_msg = str(low_mem_exc.value)
    assert ctx in low_mem_msg
    assert "device=cpu" in low_mem_msg
    assert f"{expected_bytes} bytes" in low_mem_msg

    # Non-CUDA view returned by torch.as_tensor triggers the alias check.
    with (
        patch("torch.cuda.mem_get_info", return_value=(1024, 1024)),
        patch(
            "torch.empty", return_value=torch.zeros(expected_bytes, dtype=torch.uint8)
        ),
        patch("torch.cuda.device", return_value=contextlib.nullcontext()),
        patch(
            "torch.as_tensor",
            return_value=torch.zeros(expected_bytes, dtype=torch.uint8),
        ),
        pytest.raises(RuntimeError) as alias_exc,
    ):
        host_backed_like(sample, context=ctx)
    alias_msg = str(alias_exc.value)
    assert ctx in alias_msg
    assert "device=cpu" in alias_msg
    assert f"{expected_bytes} bytes" in alias_msg


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
