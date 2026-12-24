"""Nemotron Shortcut's serving setup on CPU: expert runner selection and
routing, MXFP8 CuTe-DSL expert gates, SDSA backend gates, and launch defaults."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.arg_groups import nemotron_shortcut_hook  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.layers.attention import sdsa_backend  # noqa: E402
from sglang.srt.layers.attention.linear import gdp_backend  # noqa: E402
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
from sglang.srt.mem_cache.sdsa_kv_pool import (  # noqa: E402
    SdsaTokenToKVPool,
    index_key_pool_info,
)
from sglang.srt.models.nemotron_shortcut import (  # noqa: E402
    _check_clamped_relu2_backend,
    route_logit_space,
)
from sglang.srt.runtime_context import override_platform  # noqa: E402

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
        _check_backend(MoeRunnerBackend.MARLIN)
        # This would run a plain squared ReLU.
        with self.assertRaises(ValueError):
            _check_backend(MoeRunnerBackend.FLASHINFER_TRTLLM)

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


def _create(*, disagg="null", full_backend=None, index_head_dim=128):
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
        # The index-key cache is not part of PD transfer.
        with self.assertRaises(NotImplementedError):
            _create(disagg="decode")


class TestSdsaIndexKeySidecar(CustomTestCase):
    def test_index_keys_are_an_indexer_sidecar_of_the_kv_pool(self):
        from sglang.srt.mem_cache.device_pool_info import (
            IndexKeyBufferInfo,
            IndexKeyLayout,
        )
        from sglang.srt.mem_cache.hicache_storage import PoolName

        index_k_buffer_pool = list(torch.zeros(3, 128, 16).unbind(0))
        info = index_key_pool_info(64, (0, 3, 7), index_k_buffer_pool)
        self.assertIs(info.pool_name, PoolName.INDEXER)
        self.assertIs(info.indices_from_pool, PoolName.KV)
        self.assertEqual(info.layer_ids, (0, 3, 7))
        # A dense MTP draft has no index keys of its own.
        self.assertTrue(info.draft_may_omit)
        buffer_info = info.buffer_info
        self.assertIsInstance(buffer_info, IndexKeyBufferInfo)
        self.assertIs(buffer_info.key_layout, IndexKeyLayout.KEY_ROWS)
        self.assertEqual(buffer_info.compress_ratio, 1)
        # One key per KV slot, viewed as [slots, 1, dim] rows without a copy.
        for buffer, source in zip(buffer_info.buffers, index_k_buffer_pool):
            self.assertEqual(tuple(buffer.shape), (128, 1, 16))
            self.assertEqual(buffer.data_ptr(), source.data_ptr())


class TestSdsaAttnBackendInit(CustomTestCase):
    def _init(self, runner, *, sm90=False):
        def base_init(backend, model_runner):
            backend.data_type = model_runner.kv_cache_dtype

        with (
            patch.object(TRTLLMHAAttnBackend, "__init__", base_init),
            patch(
                f"{_MODULE}.get_parallel",
                return_value=SimpleNamespace(attn_tp_size=1),
            ),
            override_platform(is_sm90=sm90),
        ):
            return sdsa_backend.SdsaAttnBackend(runner)

    def test_kv_cache_dtypes(self):
        self._init(_runner(kv_dtype=torch.float8_e4m3fn))
        # The sparse path casts the query to E4M3 only.
        for kv_dtype in (torch.float8_e5m2, torch.uint8):
            with self.assertRaises(NotImplementedError):
                self._init(_runner(kv_dtype=kv_dtype))

    def test_hopper_attends_on_fa4_over_a_bf16_cache(self):
        self.assertTrue(self._init(_runner(), sm90=True).fa4_core)
        self.assertFalse(self._init(_runner()).fa4_core)
        # FA4 on SM90 dequantizes FP8 K/V only for non-paged caches.
        with self.assertRaises(NotImplementedError):
            self._init(_runner(kv_dtype=torch.float8_e4m3fn), sm90=True)

    def test_more_than_one_kv_head_per_rank_is_rejected(self):
        # Top-k slots index one-token pages of a single KV head.
        with self.assertRaises(NotImplementedError):
            self._init(_runner(num_kv_heads=2))


class TestGdpStateRounding(CustomTestCase):
    def _config(self, ssm_dtype, prefill_backend="cake", stochastic=True, rounds=0):
        mamba = SimpleNamespace(
            enable_mamba_cache_stochastic_rounding=stochastic,
            mamba_cache_philox_rounds=rounds,
        )
        with patch.object(
            gdp_backend, "get_exec", return_value=SimpleNamespace(mamba=mamba)
        ):
            return gdp_backend._state_rounding_config(
                ssm_dtype=ssm_dtype, prefill_backend=prefill_backend
            )

    def test_fp16_state_rounds_stochastically_on_cake_only(self):
        self.assertEqual(self._config(torch.float16), (True, 10))
        # An FP32 pool takes no seed; the kernels reject one.
        self.assertEqual(self._config(torch.float32), (False, 10))
        # cuDNN prefill reads and writes FP32 state only.
        with self.assertRaises(NotImplementedError):
            self._config(torch.float16, prefill_backend="cudnn")
        with self.assertRaises(NotImplementedError):
            self._config(torch.bfloat16)
        with self.assertRaises(ValueError):
            self._config(torch.float16, rounds=4)


_PER_TOKEN = envs.SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION.name
_MODEL_PATH = "/models/checkpoint"


def _launch_view(**overrides):
    fields = dict(
        model_path=_MODEL_PATH,
        quantization=None,
        _quantization_explicitly_unset=False,
        moe_runner_backend="auto",
        attention_backend=None,
        prefill_attention_backend=None,
        decode_attention_backend=None,
        speculative_algorithm=None,
        speculative_draft_model_path=None,
        speculative_moe_runner_backend=None,
        speculative_num_steps=None,
        speculative_eagle_topk=None,
        speculative_num_draft_tokens=None,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


class TestLaunchDefaults(CustomTestCase):
    """A launch with no backend flags must pick runners that have the experts'
    soft clamp, and the MTP head's own settings."""

    def _apply(
        self,
        *,
        ckpt_quant="modelopt_mixed",
        model_type="nemotron4_text",
        env=None,
        sm90=False,
        **flags,
    ):
        model_config = SimpleNamespace(
            hf_text_config=SimpleNamespace(
                model_type=model_type, num_nextn_predict_layers=2
            ),
            quantization=ckpt_quant,
        )
        declared = {}
        environ = {} if env is None else {_PER_TOKEN: env}
        with (
            patch.dict(os.environ, environ, clear=False),
            patch.object(
                nemotron_shortcut_hook,
                "resolving_view",
                return_value=_launch_view(**flags),
            ),
            patch.object(
                nemotron_shortcut_hook, "model_config_of", return_value=model_config
            ),
            patch.object(
                nemotron_shortcut_hook,
                "declare_resolution",
                side_effect=lambda _args, _source, **fields: declared.update(fields),
            ),
            override_platform(is_sm90=sm90),
        ):
            if env is None:
                os.environ.pop(_PER_TOKEN, None)
            nemotron_shortcut_hook.apply_nemotron_shortcut_launch_defaults(None)
            return declared, os.environ.get(_PER_TOKEN)

    def test_quantized_experts_default_to_cutedsl(self):
        for quant in ("modelopt_mixed", "mxfp8"):
            declared, _ = self._apply(ckpt_quant=quant)
            self.assertEqual(
                declared,
                dict(quantization=quant, moe_runner_backend="flashinfer_cutedsl"),
            )

    def test_bf16_experts_default_to_triton(self):
        declared, per_token = self._apply(ckpt_quant=None)
        self.assertEqual(declared, dict(moe_runner_backend="triton"))
        self.assertIsNone(per_token)

    def test_mtp_defaults_to_the_checkpoints_head(self):
        declared, _ = self._apply(speculative_algorithm="EAGLE")
        self.assertEqual(declared["speculative_draft_model_path"], _MODEL_PATH)
        self.assertEqual(declared["speculative_moe_runner_backend"], "triton")
        self.assertEqual(
            (
                declared["speculative_num_steps"],
                declared["speculative_eagle_topk"],
                declared["speculative_num_draft_tokens"],
            ),
            (2, 1, 3),
        )

    def test_hopper_runs_nvfp4_experts_on_marlin(self):
        declared, per_token = self._apply(sm90=True, speculative_algorithm="EAGLE")
        self.assertEqual(declared["moe_runner_backend"], "marlin")
        self.assertEqual(declared["speculative_moe_runner_backend"], "marlin")
        self.assertEqual(declared["attention_backend"], "trtllm_mha")
        self.assertIsNone(per_token)
        # CuTe-DSL MXFP8 and Triton BF16 experts have no Hopper-specific runner.
        self.assertEqual(
            self._apply(sm90=True, ckpt_quant=None)[0]["moe_runner_backend"], "triton"
        )
        declared, _ = self._apply(sm90=True, attention_backend="fa3")
        self.assertNotIn("attention_backend", declared)

    def test_explicit_flags_and_other_models_are_left_alone(self):
        declared, _ = self._apply(
            quantization="modelopt_mixed",
            moe_runner_backend="marlin",
            speculative_algorithm="EAGLE",
            speculative_draft_model_path="/draft",
            speculative_moe_runner_backend="flashinfer_cutedsl",
            speculative_num_steps=3,
        )
        self.assertEqual(declared, {})
        self.assertEqual(self._apply(model_type="other"), ({}, None))

    def test_nvfp4_experts_on_cutedsl_default_to_per_token(self):
        self.assertEqual(self._apply()[1], "True")
        self.assertEqual(self._apply(ckpt_quant="modelopt_fp4")[1], "True")
        self.assertIsNone(self._apply(ckpt_quant="mxfp8")[1])
        self.assertEqual(self._apply(env="0")[1], "0")


if __name__ == "__main__":
    unittest.main()
