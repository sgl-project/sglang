"""Nemotron Shortcut's serving setup on CPU: expert runner selection and
routing, MXFP8 CuTe-DSL expert gates, and SDSA backend gates."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention import sdsa_backend  # noqa: E402
from sglang.srt.layers.attention.trtllm_mha_backend import (  # noqa: E402
    TRTLLMHAAttnBackend,
)
from sglang.srt.layers.moe import MoeRunnerConfig  # noqa: E402
from sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl import (  # noqa: E402
    _cutedsl_wrapper_activation_type,
)
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend  # noqa: E402
from sglang.srt.layers.quantization.mxfp8_cutedsl_moe import (  # noqa: E402
    Mxfp8CuteDslMoEMethod,
)
from sglang.srt.mem_cache.sdsa_kv_pool import SdsaTokenToKVPool  # noqa: E402
from sglang.srt.models.nemotron_shortcut import (  # noqa: E402
    _check_clamped_relu2_backend,
    route_logit_space,
)

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


_ACTIVATIONS = SimpleNamespace(
    Swiglu="Swiglu", Relu2="Relu2", ClampedRelu2="ClampedRelu2"
)


def _check_backend(backend: MoeRunnerBackend):
    with patch(
        "sglang.srt.models.nemotron_shortcut.get_moe_runner_backend",
        return_value=backend,
    ):
        _check_clamped_relu2_backend()


class TestExpertActivation(CustomTestCase):
    def test_clamp_limit_selects_clamped_relu2(self):
        pick = _cutedsl_wrapper_activation_type
        self.assertEqual(pick("relu2", _ACTIVATIONS, 16.0), "ClampedRelu2")
        # Without a limit the plain squared ReLU stays plain.
        self.assertEqual(pick("relu2", _ACTIVATIONS, None), "Relu2")
        self.assertEqual(pick("silu", _ACTIVATIONS, None), "Swiglu")
        with self.assertRaises(ValueError):
            pick("gelu", _ACTIVATIONS, None)

    def test_only_runners_with_the_soft_clamp_are_accepted(self):
        _check_backend(MoeRunnerBackend.FLASHINFER_CUTEDSL)
        # These would run a plain squared ReLU.
        for backend in (MoeRunnerBackend.MARLIN, MoeRunnerBackend.FLASHINFER_TRTLLM):
            with self.assertRaises(ValueError):
                _check_backend(backend)

    def test_triton_serves_the_bf16_mtp_experts(self):
        _check_backend(MoeRunnerBackend.TRITON)


def _mxfp8_cutedsl_method(*, serialized: bool = True) -> Mxfp8CuteDslMoEMethod:
    method = Mxfp8CuteDslMoEMethod.__new__(Mxfp8CuteDslMoEMethod)
    method.quant_config = SimpleNamespace(is_checkpoint_fp8_serialized=serialized)
    return method


class TestMxfp8CuteDsl(CustomTestCase):
    def test_online_quantization_is_rejected(self):
        # --quantization mxfp8 on a BF16 checkpoint leaves the experts BF16 with
        # zero scales; the kernel would fail at the first forward.
        method = _mxfp8_cutedsl_method(serialized=False)
        config = MoeRunnerConfig(activation="relu2", is_gated=False)
        with self.assertRaisesRegex(NotImplementedError, "online"):
            method.create_moe_runner(SimpleNamespace(), config)

    def test_gated_experts_are_rejected(self):
        # Gated experts would need w13 interleaved for the kernel; serving them
        # as stored would silently pair the wrong rows.
        method = _mxfp8_cutedsl_method()
        config = MoeRunnerConfig(activation="silu", is_gated=True)
        with self.assertRaises(NotImplementedError):
            method.create_moe_runner(SimpleNamespace(), config)

    def test_a2a_dispatch_is_rejected(self):
        # The DeepEP and NVLink dispatch paths quantize activations to NVFP4
        # and would run them against the E4M3 weights.
        method = _mxfp8_cutedsl_method()
        config = MoeRunnerConfig(activation="relu2", is_gated=False)
        with (
            patch(
                "sglang.srt.layers.quantization.mxfp8_cutedsl_moe.get_moe_a2a_backend",
                return_value=MoeA2ABackend.DEEPEP,
            ),
            self.assertRaises(NotImplementedError),
        ):
            method.create_moe_runner(SimpleNamespace(), config)


class TestLogitSpaceRouting(CustomTestCase):
    def test_selects_on_biased_logits_and_weights_unbiased_scores(self):
        # topk(logits + bias) picks experts {0, 2}; topk(sigmoid(logits) + bias)
        # would pick {0, 1}, so this case tells the two bias spaces apart.
        logits = torch.tensor([[4.0, 0.0, 3.5]])
        bias = torch.tensor([0.0, 0.6, 0.0])
        weights, ids = route_logit_space(
            hidden_states=torch.zeros(1, 8),
            gating_output=logits,
            topk=2,
            renormalize=True,
            bias=bias,
        )
        self.assertEqual(ids.dtype, torch.int32)
        self.assertEqual(sorted(ids[0].tolist()), [0, 2])
        expected = logits[0, ids[0].long()].sigmoid()
        torch.testing.assert_close(weights[0], expected / expected.sum())


_MODULE = "sglang.srt.layers.attention.sdsa_backend"


def _runner(*, kv_dtype=torch.bfloat16, num_kv_heads=1):
    model_config = SimpleNamespace(
        hf_config="hf_config",
        dtype=torch.bfloat16,
        hf_text_config=SimpleNamespace(index_topk=2048),
        get_num_kv_heads=lambda tp: num_kv_heads,
    )
    return SimpleNamespace(
        model_config=model_config,
        kv_cache_dtype=kv_dtype,
        token_to_kv_pool=SdsaTokenToKVPool.__new__(SdsaTokenToKVPool),
        req_to_token_pool=SimpleNamespace(req_to_token=torch.zeros(1, 4096)),
    )


def _create(*, disagg="null", hicache=False, full_backend=None, index_head_dim=128):
    full_backend = full_backend or TRTLLMHAAttnBackend.__new__(TRTLLMHAAttnBackend)
    with (
        patch(
            "sglang.srt.configs.nemotron_shortcut.sdsa_index_head_dim",
            return_value=index_head_dim,
        ),
        patch(
            f"{_MODULE}.get_disagg",
            return_value=SimpleNamespace(disaggregation_mode=disagg),
        ),
        patch(
            f"{_MODULE}.get_memory",
            return_value=SimpleNamespace(enable_hierarchical_cache=hicache),
        ),
        patch(f"{_MODULE}.SdsaAttnBackend", return_value="sdsa"),
    ):
        return sdsa_backend.create_sdsa_backend(_runner(), full_backend)


class TestCreateSdsaBackend(CustomTestCase):
    def test_dense_models_keep_the_configured_backend(self):
        full = object()
        self.assertIs(_create(full_backend=full, index_head_dim=None), full)

    def test_supported_setup_gets_sdsa(self):
        self.assertEqual(_create(), "sdsa")

    def test_unsupported_setups_are_rejected(self):
        with self.assertRaises(ValueError):
            _create(full_backend=object())
        # The index-key cache is not part of PD transfer or HiCache offload.
        with self.assertRaises(NotImplementedError):
            _create(disagg="decode")
        with self.assertRaises(NotImplementedError):
            _create(hicache=True)


class TestSdsaAttnBackendInit(CustomTestCase):
    def _init(self, runner):
        def base_init(backend, model_runner):
            backend.data_type = model_runner.kv_cache_dtype

        with (
            patch.object(TRTLLMHAAttnBackend, "__init__", base_init),
            patch(
                f"{_MODULE}.get_parallel",
                return_value=SimpleNamespace(attn_tp_size=1),
            ),
        ):
            sdsa_backend.SdsaAttnBackend(runner)

    def test_kv_cache_dtypes(self):
        self._init(_runner(kv_dtype=torch.float8_e4m3fn))
        # The sparse path casts the query to E4M3 only.
        for kv_dtype in (torch.float8_e5m2, torch.uint8):
            with self.assertRaises(NotImplementedError):
                self._init(_runner(kv_dtype=kv_dtype))

    def test_more_than_one_kv_head_per_rank_is_rejected(self):
        # Top-k slots index one-token pages of a single KV head.
        with self.assertRaises(NotImplementedError):
            self._init(_runner(num_kv_heads=2))


if __name__ == "__main__":
    unittest.main()
