"""Nemotron Shortcut's serving setup on CPU: expert runner selection and
routing, MXFP8 CuTe-DSL expert gates, SDSA backend gates, Mistral 5 sparse MQA
rows, kernels and gates, and launch defaults."""

import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.arg_groups import nemotron_shortcut_hook  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.layers.attention import (  # noqa: E402
    sdsa_backend,
    sparse_mqa_backend,
)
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
from sglang.srt.mem_cache.sparse_mqa_kv_pool import (  # noqa: E402
    SparseMqaTokenToKVPool,
)
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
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

    def test_logit_space_ties_keep_lowest_expert_ids(self):
        logits = torch.tensor([[2.0, 3.0, 1.0, 4.0]])
        weights, ids = route_logit_space(
            hidden_states=torch.zeros(1, 8),
            gating_output=logits,
            topk=2,
            renormalize=True,
            bias=4.0 - logits[0],
            stable_ties=True,
        )
        self.assertEqual(ids.tolist(), [[0, 1]])
        expected = logits[0, :2].sigmoid()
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


_SPARSE_MQA = "sglang.srt.layers.attention.sparse_mqa_backend"


def _batch(mode, positions, **fields):
    return SimpleNamespace(
        forward_mode=mode,
        positions=torch.tensor(positions, dtype=torch.int64),
        **fields,
    )


class TestSparseMqaRows(CustomTestCase):
    def _rows(self, batch, num_rows):
        rows = sparse_mqa_backend.query_rows(batch, num_rows)
        self.assertEqual(rows.requests.dtype, torch.int32)
        self.assertEqual(rows.context_lens.dtype, torch.int32)
        return rows.requests.tolist(), rows.context_lens.tolist()

    def test_decode_rows_count_keys_from_positions(self):
        # Draft decode steps advance positions but not seq_lens.
        batch = _batch(ForwardMode.DECODE, [9, 4, 0])
        self.assertEqual(self._rows(batch, 3), ([0, 1, 2], [10, 5, 1]))

    def test_target_verify_rows_follow_contiguous_drafts(self):
        batch = _batch(
            ForwardMode.TARGET_VERIFY,
            [5, 6, 7, 2, 3, 4],
            spec_info=SimpleNamespace(draft_token_num=3),
        )
        self.assertEqual(self._rows(batch, 6), ([0, 0, 0, 1, 1, 1], [6, 7, 8, 3, 4, 5]))

    def test_extend_rows_map_tokens_to_their_request(self):
        for mode in (ForwardMode.EXTEND, ForwardMode.DRAFT_EXTEND_V2):
            batch = _batch(
                mode,
                [3, 4, 0, 7, 8, 9],
                extend_seq_lens=torch.tensor([2, 1, 3]),
                batch_size=3,
            )
            self.assertEqual(
                self._rows(batch, 6), ([0, 0, 1, 2, 2, 2], [4, 5, 1, 8, 9, 10])
            )

    def test_extend_padding_rows_stay_inside_the_batch(self):
        # Rows past the batch's tokens must not index a page table out of range.
        batch = _batch(
            ForwardMode.EXTEND,
            [3, 4, 0, 0],
            extend_seq_lens=torch.tensor([2, 1]),
            batch_size=2,
        )
        self.assertEqual(self._rows(batch, 4)[0], [0, 0, 1, 1])


class TestSparseMqaKernels(CustomTestCase):
    def test_flashmla_when_installed_else_triton(self):
        for installed, kernels in ((True, "flashmla"), (False, "triton")):
            with (
                patch.object(torch.version, "hip", None),
                patch.dict(
                    sys.modules,
                    {
                        "sglang.kernels.ops.attention.flash_mla_interface": (
                            SimpleNamespace(has_sparse_mqa=lambda: installed)
                        ),
                    },
                ),
            ):
                self.assertEqual(
                    sparse_mqa_backend._select_kernels(torch.device("cuda")), kernels
                )

    def test_rocm_selects_gfx950_only(self):
        device = torch.device("cuda")
        with (
            patch.object(torch.version, "hip", "1.0"),
            patch.object(torch.cuda, "get_device_properties") as props,
        ):
            props.return_value.gcnArchName = "gfx950:sramecc+:xnack-"
            self.assertEqual(sparse_mqa_backend._select_kernels(device), "gfx950")
            props.return_value.gcnArchName = "gfx942"
            with self.assertRaisesRegex(NotImplementedError, "requires gfx950"):
                sparse_mqa_backend._select_kernels(device)


class TestCreateSparseMqaBackend(CustomTestCase):
    def _create(self, *, disagg="null", hicache=False):
        with (
            patch(
                f"{_SPARSE_MQA}.get_disagg",
                return_value=SimpleNamespace(disaggregation_mode=disagg),
            ),
            patch(
                f"{_SPARSE_MQA}.get_memory",
                return_value=SimpleNamespace(enable_hierarchical_cache=hicache),
            ),
            patch(f"{_SPARSE_MQA}.SparseMqaAttnBackend", return_value="sparse_mqa"),
        ):
            return sparse_mqa_backend.create_sparse_mqa_backend(object())

    def test_supported_setup_gets_sparse_mqa(self):
        self.assertEqual(self._create(), "sparse_mqa")

    def test_index_key_cache_is_not_transferred_or_offloaded(self):
        with self.assertRaises(NotImplementedError):
            self._create(disagg="decode")
        with self.assertRaises(NotImplementedError):
            self._create(hicache=True)


class TestSparseMqaPoolBytes(CustomTestCase):
    def test_bytes_per_token(self):
        # A [K | V] row (bf16, or 528-byte fp8_ds_mla) plus a 132-byte FP8 index key.
        self.assertEqual(
            SparseMqaTokenToKVPool.bytes_per_token(dtype=torch.bfloat16, num_layers=2),
            2 * (1024 + 132),
        )
        self.assertEqual(
            SparseMqaTokenToKVPool.bytes_per_token(
                dtype=torch.float8_e4m3fn, num_layers=2
            ),
            2 * (528 + 132),
        )


_PER_TOKEN = envs.SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION.name
_MODEL_PATH = "/models/checkpoint"


def _launch_view(**overrides):
    fields = dict(
        model_path=_MODEL_PATH,
        quantization=None,
        _quantization_explicitly_unset=False,
        moe_runner_backend="auto",
        speculative_algorithm=None,
        speculative_draft_model_path=None,
        speculative_moe_runner_backend=None,
        speculative_num_steps=None,
        speculative_eagle_topk=None,
        speculative_num_draft_tokens=None,
        enable_fp32_lm_head=False,
        kv_cache_dtype="auto",
        page_size=None,
        attention_backend=None,
        prefill_attention_backend=None,
        decode_attention_backend=None,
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
        nextn=2,
        env=None,
        hip=False,
        gfx95=False,
        **flags,
    ):
        model_config = SimpleNamespace(
            hf_text_config=SimpleNamespace(
                model_type=model_type,
                num_nextn_predict_layers=nextn,
                lm_head_in_fp32=True,
                dsa_fp8_kv_cache=True,
            ),
            quantization=ckpt_quant,
        )
        declared = {}
        environ = {} if env is None else {_PER_TOKEN: env}
        with (
            patch.dict(os.environ, environ, clear=False),
            patch.object(
                nemotron_shortcut_hook,
                "get_platform",
                return_value=SimpleNamespace(is_hip=hip, is_gfx95=gfx95),
            ),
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
        # The MTP head is unquantized in every checkpoint.
        self.assertEqual(declared["speculative_moe_runner_backend"], "triton")
        self.assertEqual(
            (
                declared["speculative_num_steps"],
                declared["speculative_eagle_topk"],
                declared["speculative_num_draft_tokens"],
            ),
            (2, 1, 3),
        )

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

    def test_mistral_large_5_serves_its_mxfp4_head_and_fp32_logits(self):
        # Mistral 5's MTP experts are MXFP4 like the target's, and its
        # checkpoint computes the unembedding logits in FP32.
        declared, per_token = self._apply(
            ckpt_quant="mistral5_mx",
            model_type="mistral_large_5_text",
            nextn=3,
            speculative_algorithm="EAGLE",
        )
        self.assertEqual(declared["quantization"], "mistral5_mx")
        self.assertEqual(declared["moe_runner_backend"], "flashinfer_cutedsl")
        self.assertEqual(
            declared["speculative_moe_runner_backend"], "flashinfer_cutedsl"
        )
        self.assertTrue(declared["enable_fp32_lm_head"])
        # Sparse MQA reads fp8_ds_mla rows and 64-token index-key pages.
        self.assertEqual(declared["attention_backend"], "sparse_mqa")
        self.assertEqual(declared["kv_cache_dtype"], "fp8_e4m3")
        self.assertEqual(declared["page_size"], 64)
        self.assertEqual(
            (
                declared["speculative_num_steps"],
                declared["speculative_num_draft_tokens"],
            ),
            (3, 4),
        )
        # MXFP4 experts take MXFP8 activations, not per-token NVFP4 scales.
        self.assertIsNone(per_token)

    def test_mistral_large_5_explicit_kv_cache_flags_win(self):
        declared, _ = self._apply(
            ckpt_quant="mistral5_mx",
            model_type="mistral_large_5_text",
            kv_cache_dtype="bfloat16",
            page_size=128,
        )
        self.assertNotIn("kv_cache_dtype", declared)
        self.assertNotIn("page_size", declared)

    def test_mistral_large_5_gfx950_defaults(self):
        declared, _ = self._apply(
            ckpt_quant="mistral5_mx",
            model_type="mistral_large_5_text",
            hip=True,
            gfx95=True,
        )
        self.assertEqual(declared["moe_runner_backend"], "triton")
        self.assertEqual(declared["kv_cache_dtype"], "bfloat16")
        self.assertEqual(declared["attention_backend"], "sparse_mqa")
        self.assertEqual(declared["page_size"], 64)

    def test_mistral_large_5_rejects_unsupported_rocm_paths(self):
        for gfx95, flags, error in (
            (False, {}, "requires gfx950"),
            (True, {"moe_runner_backend": "flashinfer_cutedsl"}, "requires .* triton"),
            (True, {"speculative_algorithm": "EAGLE"}, "MTP is not supported"),
        ):
            with self.assertRaisesRegex(ValueError, error):
                self._apply(
                    model_type="mistral_large_5_text",
                    hip=True,
                    gfx95=gfx95,
                    **flags,
                )

    def test_mistral_large_5_rejects_other_attention_backends(self):
        # Only the sparse MQA backend reads the sparse MQA KV pool.
        for flags in (
            dict(attention_backend="trtllm_mha"),
            dict(decode_attention_backend="triton"),
        ):
            with self.assertRaises(ValueError, msg=str(flags)):
                self._apply(model_type="mistral_large_5_text", **flags)

    def test_nvfp4_experts_on_cutedsl_default_to_per_token(self):
        self.assertEqual(self._apply()[1], "True")
        self.assertEqual(self._apply(ckpt_quant="modelopt_fp4")[1], "True")
        self.assertIsNone(self._apply(ckpt_quant="mxfp8")[1])
        self.assertEqual(self._apply(env="0")[1], "0")


if __name__ == "__main__":
    unittest.main()
