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


def _runner(*, kv_dtype=torch.bfloat16, num_kv_heads=1, index_topk=2048):
    model_config = SimpleNamespace(
        hf_config="hf_config",
        dtype=torch.bfloat16,
        head_dim=256,
        hf_text_config=SimpleNamespace(index_topk=index_topk),
        get_num_kv_heads=lambda tp: num_kv_heads,
    )
    pool = SdsaTokenToKVPool.__new__(SdsaTokenToKVPool)
    pool.sdsa_index_dtype = "bf16"
    pool.sdsa_index_head_dim = 128
    return SimpleNamespace(
        model_config=model_config,
        kv_cache_dtype=kv_dtype,
        device="cpu",
        token_to_kv_pool=pool,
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
    def _init(self, runner):
        def base_init(backend, model_runner):
            backend.data_type = model_runner.kv_cache_dtype
            backend.is_nvfp4_kvcache = backend.data_type == torch.float4_e2m1fn_x2
            backend.is_xqa_impl = False

        with (
            patch.object(TRTLLMHAAttnBackend, "__init__", base_init),
            patch(
                f"{_MODULE}.get_parallel",
                return_value=SimpleNamespace(attn_tp_size=1),
            ),
        ):
            return sdsa_backend.SdsaAttnBackend(runner)

    def test_kv_cache_dtypes(self):
        self._init(_runner(kv_dtype=torch.float8_e4m3fn))
        # NVFP4 is converted into FP8 pages, whole programs of top-512 or 2048;
        # the row after the converted tokens is the zero row.
        backend = self._init(_runner(kv_dtype=torch.float4_e2m1fn_x2))
        self.assertEqual(
            backend.nvfp4_workspace.kv.shape,
            (sdsa_backend._NVFP4_CONVERTED_ROWS * 2048 + 1, 1, 1, 512),
        )
        with self.assertRaises(NotImplementedError):
            self._init(_runner(kv_dtype=torch.float4_e2m1fn_x2, index_topk=1024))
        # The sparse path casts the query to E4M3 only.
        for kv_dtype in (torch.float8_e5m2, torch.uint8):
            with self.assertRaises(NotImplementedError):
                self._init(_runner(kv_dtype=kv_dtype))

    def test_nvfp4_union_groups_cover_rows_and_fit_the_workspace(self):
        # A fresh prefill, a request with more keys than the workspace holds,
        # and a single row; chunks of 5 rows clip the first two.
        top_k, capacity, max_rows, chunk_rows = 4, 16, 3, 5
        spans = [(0, 7, 1), (7, 4, 30), (11, 1, 5)]
        chunks = sdsa_backend._plan_union_groups(
            spans=spans,
            chunk_rows=chunk_rows,
            max_rows=max_rows,
            top_k=top_k,
            capacity=capacity,
        )
        self.assertEqual(len(chunks), 3)
        covered = []
        for c, launches in enumerate(chunks):
            for groups in launches:
                self.assertLessEqual(sum(g[1] for g in groups), max_rows)
                self.assertLessEqual(
                    sum(min(n * top_k, keys) for _, n, _, keys in groups), capacity
                )
                for start, n, request, keys in groups:
                    first, rows, first_keys = spans[request]
                    last = c * chunk_rows + start + n - 1
                    # One request's rows; keys are its last row's causal keys.
                    self.assertTrue(first <= last - n + 1 and last < first + rows)
                    self.assertEqual(keys, first_keys + last - first)
                    covered += range(last - n + 1, last + 1)
        # Every row once, in order, so a launch's groups are contiguous rows.
        self.assertEqual(covered, list(range(12)))

    def test_fused_select_gate_by_new_rows_times_context(self):
        pays = sdsa_backend._fused_select_pays
        # (context, new rows) per request.
        for batch, expected in (
            ([(131072, 512)], True),
            ([(524288, 128)], True),
            ([(131072, 64)], False),  # near break-even
            ([(4096, 4096)], False),  # long extend, short context
            ([(1048576, 16)], False),  # short extend, long context
            ([(262144, 32)] * 8, True),  # 4x tile padding
            ([(1048576, 1)] * 64, False),  # single-row requests: 128x padding
        ):
            with self.subTest(batch=batch[:1], requests=len(batch)):
                self.assertEqual(
                    pays(
                        seq_lens=[c for c, _ in batch],
                        extend_lens=[n for _, n in batch],
                    ),
                    expected,
                )

    def test_fused_select_tiles_cover_rows_and_sample_before_row_ends(self):
        # A fresh prefill over two tiles, a single row, exactly one tile, and a
        # row past whole sample runs; a tiny panel budget splits the tiles.
        seq_lens, extend_lens = [129, 70000, 5128, 300], [129, 1, 128, 3]
        with patch(f"{_MODULE}._SELECT_PANEL_BYTES", 1):
            layout = sdsa_backend._select_layout(
                seq_lens=seq_lens, extend_lens=extend_lens, top_k=2048
            )
        tile, run, samples = 128, 128, 3  # rows per tile, keys per sample run
        rows = [
            (r, s - n + 1 + i)
            for r, (s, n) in enumerate(zip(seq_lens, extend_lens))
            for i in range(n)
        ]
        # Every row once, in token order, in a tile of its own request, seeing
        # its causal keys; the padding rows see none.
        self.assertEqual(len(layout.token_rows), len(rows))
        self.assertTrue((layout.token_rows[1:] > layout.token_rows[:-1]).all())
        for tiled, (request, keys) in zip(layout.token_rows.tolist(), rows):
            self.assertEqual(layout.tile_requests[tiled // tile], request)
            self.assertEqual(layout.row_ends[tiled], keys)
        padding = set(range(len(layout.row_ends))) - set(layout.token_rows.tolist())
        self.assertTrue((layout.row_ends[sorted(padding)] == 0).all())
        self.assertEqual(len(layout.tile_requests), 2 + 1 + 1 + 1)
        # A row samples the whole runs before its end, within its request's
        # samples, and its 8-row group scores the longest of them.
        ends = layout.row_ends
        sample_ends = layout.sample_row_ends
        self.assertTrue((sample_ends // samples * run <= ends).all())
        self.assertTrue((ends < (sample_ends // samples + 1) * run).all())
        requests = layout.tile_requests.repeat(tile)
        self.assertTrue((sample_ends <= layout.sample_ends[requests]).all())
        self.assertTrue((layout.sample_ends <= layout.sample_capacity).all())
        self.assertEqual(layout.sample_capacity % tile, 0)
        self.assertEqual(
            layout.group_sample_ends.tolist(),
            sample_ends.reshape(-1, 8).max(1).tolist(),
        )
        self.assertEqual(layout.max_context, 70000)
        # Panels run every tile once, in order; here one tile each.
        self.assertEqual(layout.panels, tuple((t, t + 1) for t in range(5)))

    def test_sampled_select_only_for_large_extends(self):
        """The fused selector's fixed cost is repaid only from 2e7 (extend row,
        context key) pairs in the whole batch (measured on GB300); smaller
        extends keep the dense selector."""
        backend = self._init(_runner(kv_dtype=torch.float4_e2m1fn_x2))
        backend.extend_select_enabled = True
        backend.index_head_dim = backend.sample_generator = None
        cases = [
            ([32064], [64], False),  # 32k context x 64 new rows
            ([150000] * 16, [8] * 16, False),  # short tails of 16 requests
            ([19999], [1000], False),
            ([20000], [1000], True),
            ([10000, 10000], [1000, 1000], True),  # only the batch reaches it
            ([182400], [2400], True),
        ]
        for seq_lens, extend_lens, sampled in cases:
            batch = SimpleNamespace(
                forward_mode=SimpleNamespace(
                    is_extend=lambda: True, is_target_verify=lambda: False
                ),
                seq_lens=torch.tensor(seq_lens),
                seq_lens_cpu=torch.tensor(seq_lens),
                extend_seq_lens_cpu=extend_lens,
            )
            with (
                self.subTest(seq_lens=seq_lens, extend_lens=extend_lens),
                patch.object(TRTLLMHAAttnBackend, "init_forward_metadata"),
                patch.object(sdsa_backend.SdsaAttnBackend, "_extend_rows"),
                patch.object(sdsa_backend.SdsaAttnBackend, "_union_plan"),
                patch(f"{_MODULE}._SelectPlan.build", return_value="plan"),
            ):
                backend.init_forward_metadata(batch)
                self.assertEqual(backend.extend_select, "plan" if sampled else None)

    def test_more_than_one_kv_head_per_rank_is_rejected(self):
        # Top-k slots index one-token pages of a single KV head.
        with self.assertRaises(NotImplementedError):
            self._init(_runner(num_kv_heads=2))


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
        kv_cache_dtype="auto",
        speculative_draft_kv_cache_dtype=None,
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
        kv_cache_scheme=None,
        **flags,
    ):
        model_config = SimpleNamespace(
            hf_text_config=SimpleNamespace(
                model_type=model_type, num_nextn_predict_layers=2
            ),
            quantization=ckpt_quant,
            hf_quant_config=(
                {} if kv_cache_scheme is None else {"kv_cache_scheme": kv_cache_scheme}
            ),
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

    def test_nvfp4_kv_cache_follows_the_checkpoint(self):
        nvfp4 = {"type": "float", "num_bits": 4}
        for scheme in ("NVFP4", nvfp4):
            declared, _ = self._apply(kv_cache_scheme=scheme)
            self.assertEqual(declared["kv_cache_dtype"], "nvfp4")
        # The checkpoint has no KV scales for the MTP head: its cache stays BF16.
        declared, _ = self._apply(
            kv_cache_scheme="NVFP4", speculative_algorithm="EAGLE"
        )
        self.assertEqual(declared["speculative_draft_kv_cache_dtype"], "bf16")
        declared, _ = self._apply(kv_cache_dtype="nvfp4", speculative_algorithm="EAGLE")
        self.assertEqual(declared["speculative_draft_kv_cache_dtype"], "bf16")
        # Explicit KV dtypes, and FP8 checkpoints, are left alone.
        for flags in (
            dict(kv_cache_scheme="NVFP4", kv_cache_dtype="bf16"),
            dict(kv_cache_scheme={"type": "float", "num_bits": 8}),
        ):
            declared, _ = self._apply(**flags)
            self.assertNotIn("kv_cache_dtype", declared)
        declared, _ = self._apply(
            kv_cache_scheme="NVFP4",
            speculative_algorithm="EAGLE",
            speculative_draft_kv_cache_dtype="nvfp4",
        )
        self.assertNotIn("speculative_draft_kv_cache_dtype", declared)

    def test_nvfp4_experts_on_cutedsl_default_to_per_token(self):
        self.assertEqual(self._apply()[1], "True")
        self.assertEqual(self._apply(ckpt_quant="modelopt_fp4")[1], "True")
        self.assertIsNone(self._apply(ckpt_quant="mxfp8")[1])
        self.assertEqual(self._apply(env="0")[1], "0")


if __name__ == "__main__":
    unittest.main()
