# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""SCALA selection and hook contracts (no GPU, no server).

Critical-path bookkeeping: server-args resolution must fail closed for every
unsupported configuration and select exact decode graphs; the model runner
must build the engine only for enabled, supported models; the two attention
hook sites must call the engine with the right layer/phase and must stay
called for every layer so their memops are recorded as graph nodes.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from sglang.srt.arg_groups.auto_kv_sizing import (
    auto_kv_sizing_candidate,
    decide_auto_kv_sizing,
)
from sglang.srt.arg_groups.cuda_graph_hook import handle_cuda_graph_config
from sglang.srt.arg_groups.memory_hook import handle_gpu_memory_settings
from sglang.srt.arg_groups.overrides import declare_resolution, resolution_result
from sglang.srt.arg_groups.scala_hook import (
    apply_scala_prefill_buckets,
    scala_prefill_bucket_gaps,
    validate_scala_final_configuration,
)
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.environ import envs
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    enable_breakable_cuda_graph,
)
from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA
from sglang.srt.runtime_context import get_context, override_platform
from sglang.srt.scala.kimi import (
    KIMI_LINEAR_48B_KDA_LAYER_IDS,
    KIMI_LINEAR_48B_MLA_LAYER_IDS,
)
from sglang.srt.scala.kimi_k3 import (
    KIMI_K3_KDA_LAYER_IDS,
    KIMI_K3_MLA_LAYER_IDS,
)
from sglang.srt.server_args import ServerArgs

BUILD_TARGET = "sglang.srt.scala.build.build_scala_engine"


def kimi_config(**overrides):
    values = dict(
        model_type="kimi_linear",
        architectures=("KimiLinearForCausalLM",),
        num_hidden_layers=27,
        num_attention_heads=32,
        linear_attn_config={"num_heads": 32},
        linear_layer_ids=KIMI_LINEAR_48B_KDA_LAYER_IDS,
        full_attention_layer_ids=KIMI_LINEAR_48B_MLA_LAYER_IDS,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def qwen_config():
    return SimpleNamespace(model_type="qwen3", architectures=("Qwen3ForCausalLM",))


def kimi_k3_config(**overrides):
    text_values = dict(
        model_type="kimi_linear",
        num_hidden_layers=93,
        num_attention_heads=96,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        v_head_dim=128,
        mla_use_nope=True,
        linear_attn_config={
            "num_heads": 96,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
            "use_full_rank_gate": True,
        },
        linear_layer_ids=KIMI_K3_KDA_LAYER_IDS,
        full_attention_layer_ids=KIMI_K3_MLA_LAYER_IDS,
    )
    text_values.update(overrides.pop("text_overrides", {}))
    values = dict(
        model_type="kimi_k3",
        architectures=("KimiK3ForConditionalGeneration",),
        language_only=True,
        text_config=SimpleNamespace(**text_values),
    )
    values.update(overrides)
    return SimpleNamespace(**values)


class TestScalaServerArgsSelection(unittest.TestCase):
    @staticmethod
    def _args(hf_config, *, enable_scala=True, **overrides):
        values = dict(
            model_path="dummy",
            enable_scala=enable_scala,
            tp_size=1,
            pp_size=1,
            kv_cache_dtype="bfloat16",
            page_size=64,
            disable_decode_cuda_graph=False,
            max_running_requests=1,
            disable_radix_cache=hf_config.model_type == "kimi_linear",
        )
        values.update(overrides)
        args = ServerArgs(**values)
        args._model_config = SimpleNamespace(hf_config=hf_config)
        return args

    @staticmethod
    def _handle(args):
        with ExitStack() as stack:
            stack.enter_context(
                patch("sglang.srt.arg_groups.scala_hook.is_cuda", return_value=True)
            )
            for stage in (
                "apply_cuda_graph_compatibility",
                "validate_cuda_graph_config",
            ):
                stack.enter_context(
                    patch(f"sglang.srt.arg_groups.cuda_graph_hook.{stage}")
                )
            handle_cuda_graph_config(args)

    def test_scala_disables_post_capture_kv_sizing(self):
        """SCALA sizes its pools before capture even when auto sizing is forced."""
        for enabled in (False, True):
            with (
                self.subTest(enable_scala=enabled),
                override_platform(is_cuda=True),
                envs.SGLANG_ENABLE_POST_CAPTURE_KV_SIZING.override(True),
            ):
                args = self._args(
                    qwen_config(),
                    device="cuda",
                    enable_scala=enabled,
                    chunked_prefill_size=128,
                    cuda_graph_backend_prefill="breakable",
                    cuda_graph_bs_prefill=[2, 128],
                    cuda_graph_max_bs_decode=1,
                )
                args._model_config.attention_arch = AttentionArch.MHA
                args.resolve_once()
                self._handle(args)
                for decide in (auto_kv_sizing_candidate, decide_auto_kv_sizing):
                    decision = decide(args)
                    self.assertEqual(decision.active, not enabled, decision.reason)

    def test_kimi_selects_exact_full_decode_graphs_through_capacity(self):
        for capacity in (1, 4, 8):
            with self.subTest(capacity=capacity):
                args = self._args(kimi_config(), max_running_requests=capacity)
                self._handle(args)
                graph = resolution_result(args, "cuda_graph_config")
                self.assertEqual(graph.prefill.backend, Backend.BREAKABLE)
                self.assertEqual(graph.decode.backend, Backend.FULL)
                self.assertEqual(graph.decode.max_bs, capacity)
                self.assertEqual(graph.decode.bs, list(range(1, capacity + 1)))
                self.assertTrue(resolution_result(args, "disable_cuda_graph_padding"))
                validate_scala_final_configuration(args)

    def test_pd_only_requires_graphs_for_the_served_phase(self):
        for role in ("prefill", "decode"):
            for limit in (None, 4):
                with self.subTest(role=role, limit=limit):
                    args = self._args(
                        kimi_config(),
                        disaggregation_mode=role,
                        disaggregation_transfer_backend="nixl",
                        device="cuda",
                        max_running_requests=limit,
                    )
                    args._model_config.attention_arch = AttentionArch.MLA
                    args.resolve_once()
                    self._handle(args)
                    with patch(
                        "sglang.srt.arg_groups.memory_hook.get_device_memory_capacity",
                        return_value=192 * 1024,
                    ):
                        handle_gpu_memory_settings(args)
                    apply_scala_prefill_buckets(args)
                    graph = resolution_result(args, "cuda_graph_config")
                    self.assertEqual(
                        resolution_result(args, "max_running_requests"), limit or 512
                    )
                    if role == "prefill":
                        self.assertEqual(graph.decode.backend, Backend.DISABLED)
                        self.assertEqual(graph.prefill.backend, Backend.BREAKABLE)
                    else:
                        self.assertEqual(graph.prefill.backend, Backend.DISABLED)
                        self.assertEqual(graph.decode.backend, Backend.FULL)
                        self.assertEqual(
                            graph.decode.bs, list(range(1, (limit or 512) + 1))
                        )
                    validate_scala_final_configuration(args)

    def test_unset_running_limit_follows_materialized_decode_graphs(self):
        """Pre-capture pool sizing would otherwise admit more rows than can replay."""
        for enabled, overrides, expected in (
            (True, {}, 512),
            (True, {"cuda_graph_max_bs_decode": 7}, 7),
            (True, {"cuda_graph_bs_decode": [1, 2, 3]}, 3),
            (False, {}, None),
        ):
            with self.subTest(enable_scala=enabled, overrides=overrides):
                args = self._args(
                    qwen_config(),
                    enable_scala=enabled,
                    device="cuda",
                    max_running_requests=None,
                    chunked_prefill_size=4096,
                    **overrides,
                )
                args._model_config.attention_arch = AttentionArch.MHA
                args.resolve_once()
                self._handle(args)
                with patch(
                    "sglang.srt.arg_groups.memory_hook.get_device_memory_capacity",
                    return_value=192 * 1024,
                ):
                    handle_gpu_memory_settings(args)
                apply_scala_prefill_buckets(args)
                self.assertIsNone(args.max_running_requests)
                self.assertEqual(
                    resolution_result(args, "max_running_requests"), expected
                )
                if enabled:
                    decode = resolution_result(args, "cuda_graph_config").decode
                    self.assertEqual(decode.bs, list(range(1, expected + 1)))
                    validate_scala_final_configuration(args)

    @staticmethod
    def _resolve_prefill(args):
        TestScalaServerArgsSelection._handle(args)
        apply_scala_prefill_buckets(args)
        return resolution_result(args, "cuda_graph_config").prefill

    def test_prefill_buckets_cover_one_token_extends(self):
        """A radix hit can leave one or two uncached tokens; bucket 2 keeps them on the graph path.

        An explicit list that already starts at 1 (the benchmark harness) must
        still gain 2: a two-token extend would otherwise pad past the 2x limit.
        """
        prefill = self._resolve_prefill(
            self._args(kimi_config(), cuda_graph_bs_prefill=[4, 8, 4096])
        )
        self.assertEqual(prefill.bs[:3], [2, 4, 8])
        harness = self._resolve_prefill(
            self._args(kimi_config(), cuda_graph_bs_prefill=[1, 2048, 4096])
        )
        self.assertEqual(harness.bs, [1, 2, 2048, 4096])
        native = self._resolve_prefill(
            self._args(kimi_config(), enable_scala=False, cuda_graph_bs_prefill=[4, 8])
        )
        self.assertEqual(native.bs, [4, 8])

    def test_standard_chunk_sizes_prefill_graphs_without_capture_flags(self):
        """The standard 4096-token configuration needs no prefill capture flags.

        SCALA raises the capture range to the chunk (default and explicit) and
        the generated list leaves no extend size without a bucket within 2x, so
        every radix remainder from one token to a full chunk replays a graph.
        """
        for overrides in ({}, {"chunked_prefill_size": 4096}):
            with self.subTest(overrides=overrides):
                args = self._args(kimi_config(), max_running_requests=4, **overrides)
                prefill = self._resolve_prefill(args)
                self.assertEqual(resolution_result(args, "chunked_prefill_size"), 4096)
                self.assertEqual(prefill.max_bs, 4096)
                self.assertEqual((min(prefill.bs), max(prefill.bs)), (2, 4096))
                self.assertEqual(
                    scala_prefill_bucket_gaps(sorted(prefill.bs), max_tokens=4096),
                    [],
                )
                with self.assertNoLogs(
                    "sglang.srt.arg_groups.scala_hook", level="WARNING"
                ):
                    validate_scala_final_configuration(args)
        native = self._args(qwen_config(), enable_scala=False, max_running_requests=4)
        self._handle(native)
        self.assertIsNone(resolution_result(native, "chunked_prefill_size"))
        self.assertNotEqual(
            resolution_result(native, "cuda_graph_config").prefill.max_bs, 4096
        )

    def test_locked_prefill_capture_below_the_chunk_fails_early(self):
        """An explicit capture range that stops short of the chunk is refused at startup.

        Both spellings lock the range: a bucket list, or a maximum without a
        list. Either would otherwise fail on the first oversized prefill batch.
        """
        for overrides in (
            {"cuda_graph_bs_prefill": [2048], "cuda_graph_max_bs_prefill": 2048},
            {"cuda_graph_bs_prefill": [1, 2048]},
            {"cuda_graph_max_bs_prefill": 2048},
        ):
            with self.subTest(overrides=overrides):
                short = self._args(
                    kimi_config(), chunked_prefill_size=4096, **overrides
                )
                self._resolve_prefill(short)
                with self.assertRaisesRegex(
                    ValueError,
                    r"prefill CUDA graphs up to --chunked-prefill-size \(4096\)",
                ):
                    validate_scala_final_configuration(short)

    def test_generated_prefill_buckets_include_off_grid_maximum(self):
        """The last regular bucket is 5632, short of a page-aligned 6000-token chunk."""
        for maximum in (None, 6000):
            with self.subTest(maximum=maximum):
                args = self._args(
                    qwen_config(),
                    page_size=16,
                    chunked_prefill_size=6000,
                    cuda_graph_max_bs_prefill=maximum,
                )
                prefill = self._resolve_prefill(args)
                self.assertEqual(prefill.bs[-2:], [5632, 6000])
                self.assertEqual(prefill.bs, sorted(set(prefill.bs)))
                self.assertEqual(
                    scala_prefill_bucket_gaps(prefill.bs, max_tokens=6000), []
                )
                validate_scala_final_configuration(args)

    def test_sparse_explicit_prefill_capture_warns_about_uncovered_sizes(self):
        """A locked list that reaches the chunk but skips sizes is accepted with a warning.

        The benchmark harness captures {1, chunk, remainder}; sizes between the
        buckets cannot replay within 2x padding, and SCALA has no eager fallback.
        """
        args = self._args(
            kimi_config(),
            chunked_prefill_size=4096,
            cuda_graph_bs_prefill=[1, 2048, 4096],
        )
        self._resolve_prefill(args)
        with self.assertLogs(
            "sglang.srt.arg_groups.scala_hook", level="WARNING"
        ) as logs:
            validate_scala_final_configuration(args)
        self.assertIn("3..1023 tokens", logs.output[0])
        self.assertEqual(
            scala_prefill_bucket_gaps([1, 2, 2048, 4096], max_tokens=4096),
            [(3, 1023)],
        )
        self.assertEqual(scala_prefill_bucket_gaps([4, 8], max_tokens=8), [(1, 1)])

    def test_disabled_chunked_prefill_sizes_capture_from_the_input_cap(self):
        """Without chunking a prefill batch grows to --max-prefill-tokens, not to a chunk.

        Upstream's default capture range follows the chunk and is empty without
        one, so SCALA sizes it from the input cap, and refuses a locked range
        that stops short of it: a two-token capture list must not start a server.
        """

        def resolve(**overrides):
            args = self._args(
                kimi_config(),
                max_running_requests=4,
                device="cuda",
                mem_fraction_static=0.8,
                **overrides,
            )
            args._model_config.attention_arch = AttentionArch.MLA
            # The dummy-model pipeline resolves the default input cap before
            # returning, just as it does before graph selection at startup.
            args.resolve_once()
            self._handle(args)
            # The step that fills an unset prefill capture range from the chunk.
            with patch(
                "sglang.srt.arg_groups.memory_hook.get_device_memory_capacity",
                return_value=183000.0,
            ):
                handle_gpu_memory_settings(args)
            apply_scala_prefill_buckets(args)
            return args, resolution_result(args, "cuda_graph_config").prefill

        for chunk in (-1, 0):
            with self.subTest(chunked_prefill_size=chunk):
                args, prefill = resolve(chunked_prefill_size=chunk)
                cap = resolution_result(args, "max_prefill_tokens")
                self.assertEqual(cap, 16384)
                self.assertEqual(prefill.max_bs, cap)
                self.assertEqual((min(prefill.bs), max(prefill.bs)), (2, cap))
                self.assertEqual(
                    scala_prefill_bucket_gaps(sorted(prefill.bs), max_tokens=cap), []
                )
                with self.assertNoLogs(
                    "sglang.srt.arg_groups.scala_hook", level="WARNING"
                ):
                    validate_scala_final_configuration(args)
        for overrides in (
            {"cuda_graph_bs_prefill": [4, 8]},
            {"cuda_graph_max_bs_prefill": 2048},
        ):
            with self.subTest(overrides=overrides):
                short, _ = resolve(chunked_prefill_size=-1, **overrides)
                with self.assertRaisesRegex(
                    ValueError,
                    r"chunked prefill disabled \(--chunked-prefill-size -1\) needs "
                    r"prefill CUDA graphs up to --max-prefill-tokens \(16384\)",
                ):
                    validate_scala_final_configuration(short)
        # The capture range follows the cap: a smaller cap needs a smaller range.
        fitted, prefill = resolve(
            chunked_prefill_size=-1,
            max_prefill_tokens=2048,
            cuda_graph_max_bs_prefill=2048,
        )
        self.assertEqual(max(prefill.bs), 2048)
        validate_scala_final_configuration(fitted)
        chunked, prefill = resolve()
        self.assertEqual((min(prefill.bs), max(prefill.bs)), (2, 4096))
        validate_scala_final_configuration(chunked)

    def test_kimi_accepts_bf16_kv_dtype_alias(self):
        args = self._args(kimi_config(), kv_cache_dtype="bf16")
        self._handle(args)
        self.assertEqual(resolution_result(args, "kv_cache_dtype"), "bf16")
        validate_scala_final_configuration(args)

    def test_kimi_accepts_native_valid_tensor_parallel_sizes(self):
        for tp_size in (1, 2, 4, 8, 16, 32):
            with self.subTest(tp_size=tp_size):
                args = self._args(kimi_config(), tp_size=tp_size)
                self._handle(args)
                validate_scala_final_configuration(args)

    def test_kimi_tp2_dcp2_uses_eager_prefill_and_full_decode_graphs(self):
        args = self._args(kimi_config(), tp_size=2, dcp_size=2, max_running_requests=4)
        self._handle(args)
        graph = resolution_result(args, "cuda_graph_config")
        self.assertEqual(graph.prefill.backend, Backend.DISABLED)
        self.assertEqual(graph.decode.backend, Backend.FULL)
        self.assertEqual(graph.decode.bs, [1, 2, 3, 4])
        validate_scala_final_configuration(args)

    def test_kimi_k3_accepts_plain_tp_and_rejects_unsupported_modes(self):
        for tp_size in (1, 2, 4, 8, 16):
            with self.subTest(tp_size=tp_size):
                args = self._args(
                    kimi_k3_config(),
                    tp_size=tp_size,
                    disable_radix_cache=True,
                )
                self._handle(args)
                validate_scala_final_configuration(args)

        for config, message in (
            (kimi_k3_config(language_only=False), "--language-only"),
            (
                kimi_k3_config(text_overrides={"num_hidden_layers": 92}),
                "93 text layers",
            ),
        ):
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                self._handle(self._args(config, tp_size=8, disable_radix_cache=True))

        with self.assertRaisesRegex(ValueError, "divide both native head counts"):
            self._handle(
                self._args(kimi_k3_config(), tp_size=5, disable_radix_cache=True)
            )

        # K3 accepts its own KDA and MLA ids as resident layers (KDA keeps the
        # native state pool, MLA one arena per layer) and rejects an id outside
        # the model.
        for layers in ([0], [3], [0, 3, 92]):
            with self.subTest(resident=layers):
                self._handle(
                    self._args(
                        kimi_k3_config(),
                        tp_size=8,
                        disable_radix_cache=True,
                        scala_resident_layers=layers,
                    )
                )
        with self.assertRaisesRegex(ValueError, "resident-layers"):
            self._handle(
                self._args(
                    kimi_k3_config(),
                    tp_size=8,
                    disable_radix_cache=True,
                    scala_resident_layers=[93],
                )
            )

    def test_kimi_k3_tp16_dcp2_uses_eager_prefill_and_full_decode_graphs(self):
        args = self._args(
            kimi_k3_config(),
            tp_size=16,
            dcp_size=2,
            max_running_requests=4,
            disable_radix_cache=True,
        )
        self._handle(args)
        graph = resolution_result(args, "cuda_graph_config")
        self.assertEqual(graph.prefill.backend, Backend.DISABLED)
        self.assertEqual(graph.decode.backend, Backend.FULL)
        self.assertEqual(graph.decode.bs, [1, 2, 3, 4])
        validate_scala_final_configuration(args)

    def test_kimi_k3_tp8_dcp8_uses_eager_prefill_and_full_decode_graphs(self):
        args = self._args(
            kimi_k3_config(),
            tp_size=8,
            dcp_size=8,
            max_running_requests=4,
            disable_radix_cache=True,
        )
        self._handle(args)
        graph = resolution_result(args, "cuda_graph_config")
        self.assertEqual(graph.prefill.backend, Backend.DISABLED)
        self.assertEqual(graph.decode.backend, Backend.FULL)
        validate_scala_final_configuration(args)

    def test_kimi_k3_rejects_unqualified_dcp_topologies(self):
        for tp_size, dcp_size in ((8, 2), (8, 4), (16, 4), (16, 8)):
            with (
                self.subTest(tp_size=tp_size, dcp_size=dcp_size),
                self.assertRaisesRegex(ValueError, "only for TP16/DCP2"),
            ):
                self._handle(
                    self._args(
                        kimi_k3_config(),
                        tp_size=tp_size,
                        dcp_size=dcp_size,
                        disable_radix_cache=True,
                    )
                )

    def test_kimi_k3_tp16_dcp16_uses_eager_prefill_and_full_decode_graphs(self):
        args = self._args(
            kimi_k3_config(),
            tp_size=16,
            dcp_size=16,
            max_running_requests=4,
            disable_radix_cache=True,
        )
        self._handle(args)
        graph = resolution_result(args, "cuda_graph_config")
        self.assertEqual(graph.prefill.backend, Backend.DISABLED)
        self.assertEqual(graph.decode.backend, Backend.FULL)
        self.assertEqual(graph.decode.bs, [1, 2, 3, 4])
        validate_scala_final_configuration(args)

    def test_rejects_non_divisible_kimi_tp_and_unsupported_parallel_axes(self):
        invalid = (
            ({"tp_size": 3}, "divide both native head counts"),
            ({"pp_size": 2}, "PP1"),
            ({"tp_size": 4, "dcp_size": 2}, "only for TP2/DCP2"),
            ({"tp_size": 4, "dcp_size": 4}, "only for TP2/DCP2"),
            ({"attn_cp_size": 2}, "context parallelism"),
            ({"enable_prefill_cp": True}, "context parallelism"),
            ({"kv_cache_dtype": "float16"}, "BF16"),
            ({"page_size": 1}, "paged KV allocator"),
        )
        for overrides, message in invalid:
            with (
                self.subTest(overrides=overrides),
                self.assertRaisesRegex(ValueError, message),
            ):
                self._handle(self._args(kimi_config(), **overrides))

    def test_qwen_remains_tp1_only(self):
        with self.assertRaisesRegex(ValueError, "Qwen3 dense requires TP1"):
            self._handle(self._args(qwen_config(), tp_size=2))

    def test_unrelated_model_is_rejected_and_scala_off_is_untouched(self):
        unrelated = SimpleNamespace(
            model_type="other_hybrid",
            architectures=("OtherHybridForCausalLM",),
        )
        with self.assertRaisesRegex(
            ValueError, "only Qwen3 dense, Qwen3.8-27B, and Kimi"
        ):
            self._handle(self._args(unrelated))
        wrong_topology = kimi_config(full_attention_layer_ids=(3, 7))
        with self.assertRaisesRegex(ValueError, "MLA topology"):
            self._handle(self._args(wrong_topology))
        # Radix-enabled Kimi needs the ping-pong checkpoint strategy; the
        # device-copy strategy and int8 checkpoints are rejected.
        radix_kimi = self._args(
            kimi_config(),
            disable_radix_cache=False,
            mamba_radix_cache_strategy="no_buffer",
        )
        self._handle(radix_kimi)
        with self.assertRaisesRegex(ValueError, "extra_buffer"):
            validate_scala_final_configuration(radix_kimi)
        radix_kimi = self._args(
            kimi_config(),
            disable_radix_cache=False,
            mamba_radix_cache_strategy="extra_buffer",
        )
        self._handle(radix_kimi)
        validate_scala_final_configuration(radix_kimi)
        # a 2048-token chunk with deterministic inference and the radix cache can
        # never admit a cached chunked request natively: fail before serving
        small_chunk = self._args(
            kimi_config(),
            disable_radix_cache=False,
            mamba_radix_cache_strategy="extra_buffer",
            enable_deterministic_inference=True,
            chunked_prefill_size=2048,
        )
        self._handle(small_chunk)
        with self.assertRaisesRegex(ValueError, "4096"):
            validate_scala_final_configuration(small_chunk)
        int8_kimi = self._args(kimi_config(), enable_int8_mamba_checkpoint=True)
        self._handle(int8_kimi)
        with self.assertRaisesRegex(ValueError, "int8"):
            validate_scala_final_configuration(int8_kimi)

        disabled = self._args(unrelated, enable_scala=False)
        self._handle(disabled)
        self.assertFalse(resolution_result(disabled, "disable_cuda_graph_padding"))

        native_graph = self._args(
            unrelated,
            enable_scala=False,
            max_running_requests=8,
            cuda_graph_backend_decode=Backend.BREAKABLE,
            cuda_graph_max_bs_decode=7,
            cuda_graph_bs_decode=[2, 7],
        )
        self._handle(native_graph)
        self.assertEqual(resolution_result(native_graph, "max_running_requests"), 8)
        graph = resolution_result(native_graph, "cuda_graph_config")
        self.assertEqual(graph.decode.backend, Backend.BREAKABLE)
        self.assertEqual(graph.decode.max_bs, 7)
        self.assertEqual(graph.decode.bs, [2, 7])
        self.assertFalse(resolution_result(native_graph, "disable_cuda_graph_padding"))

    def test_resolved_page_size_one_is_rejected_after_the_default_pass(self):
        """An omitted --page-size is None at the graph stage and resolves to 1 on CUDA."""
        unpaged = self._args(kimi_config(), page_size=None)
        self._handle(unpaged)
        declare_resolution(unpaged, "_page_size_default", page_size=1)
        with self.assertRaisesRegex(ValueError, "paged KV allocator"):
            validate_scala_final_configuration(unpaged)
        paged = self._args(kimi_config(), page_size=None)
        self._handle(paged)
        declare_resolution(paged, "_page_size_default", page_size=64)
        validate_scala_final_configuration(paged)

    def test_final_validation_rejects_features_scala_cannot_serve(self):
        """Each feature below bypasses a SCALA mechanism, so none may start."""
        decode = dict(
            disaggregation_mode="decode", disaggregation_transfer_backend="nixl"
        )
        prefill = dict(
            disaggregation_mode="prefill", disaggregation_transfer_backend="nixl"
        )
        rejected = (
            ({"enable_paged_experts": True}, "paged experts"),
            (
                {
                    **decode,
                    "hicache_storage_backend": "file",
                    "disaggregation_decode_enable_offload_kvcache": True,
                },
                "KV cache offload",
            ),
            ({"enable_unified_memory": True}, "unified memory"),
            ({"enable_kv_cache_sharding": True}, "KV cache sharding"),
            ({"kv_canary": "log"}, "--kv-canary"),
            ({"enable_megakernel": True}, "megakernel"),
            ({"enable_amd_monokernel": True}, "monokernel"),
            ({"enable_unified_cache_external_linker": True}, "external KV cache"),
            ({"enable_hisparse": True}, "HiSparse"),
            ({"enable_streaming_session": True}, "streaming sessions"),
            ({"enable_pd_role_switch": True}, "role switching"),
            ({**prefill, "disaggregation_enable_kv_checksum": True}, "KV checksums"),
            ({"cuda_graph_max_seq_len_prefill": 2048}, "sequence-length"),
            ({"cuda_graph_prefill_max_context": 8192}, "context-size"),
        )
        with envs.SGLANG_DISAGG_STAGING_BUFFER.override(False):
            for baseline in ({}, prefill):
                args = self._args(kimi_config(), **baseline)
                self._handle(args)
                validate_scala_final_configuration(args)
            for overrides, message in rejected:
                with self.subTest(overrides=overrides):
                    args = self._args(kimi_config(), **overrides)
                    self._handle(args)
                    with self.assertRaisesRegex(ValueError, message):
                        validate_scala_final_configuration(args)

    def test_prefix_cache_backend_is_declared_and_asserted(self):
        """SCALA frees name host pages, which only its own prefix cache records."""
        args = self._args(kimi_config())
        self._handle(args)
        self.assertEqual(resolution_result(args, "radix_cache_backend"), "scala")
        validate_scala_final_configuration(args)
        # A later declaration wins over the one the graph stage made.
        declare_resolution(args, "later_step", radix_cache_backend=None)
        with self.assertRaisesRegex(ValueError, "prefix-cache backend"):
            validate_scala_final_configuration(args)

        with self.assertRaisesRegex(ValueError, "prefix-cache backend"):
            self._handle(self._args(kimi_config(), radix_cache_backend="flexkv"))
        native = self._args(kimi_config(), enable_scala=False)
        self._handle(native)
        self.assertIsNone(resolution_result(native, "radix_cache_backend"))

    def test_decode_retraction_backup_is_declared_and_asserted(self):
        """An unset backup resolves to a host pool over a dense pool's aliased arenas."""
        backup = "disaggregation_decode_retraction_backup"
        decode = dict(
            disaggregation_mode="decode", disaggregation_transfer_backend="nixl"
        )
        with envs.SGLANG_DISAGG_STAGING_BUFFER.override(False):
            unset = self._args(kimi_config(), **decode)
            self._handle(unset)
            self.assertEqual(resolution_result(unset, backup), "cpu_tensor")
            validate_scala_final_configuration(unset)
            declare_resolution(unset, "later_step", **{backup: None})
            with self.assertRaisesRegex(ValueError, "CPU tensor"):
                validate_scala_final_configuration(unset)

            for explicit in ("cpu_tensor", "none"):
                with self.subTest(backup=explicit):
                    args = self._args(kimi_config(), **decode, **{backup: explicit})
                    self._handle(args)
                    self.assertEqual(resolution_result(args, backup), explicit)
                    validate_scala_final_configuration(args)
            host_pool = self._args(kimi_config(), **decode, **{backup: "host_pool"})
            self._handle(host_pool)
            with self.assertRaisesRegex(ValueError, "CPU tensor"):
                validate_scala_final_configuration(host_pool)

            prefill = self._args(
                kimi_config(),
                disaggregation_mode="prefill",
                disaggregation_transfer_backend="nixl",
            )
            self._handle(prefill)
            self.assertIsNone(resolution_result(prefill, backup))


class TestScalaModelRunnerSelection(unittest.TestCase):
    @staticmethod
    def _runner(hf_config, *, enable_scala=True, ledger=object()):
        return SimpleNamespace(
            server_args=SimpleNamespace(enable_scala=enable_scala),
            model_config=SimpleNamespace(hf_config=hf_config),
            token_to_kv_pool=object(),
            req_to_token_pool=object(),
            token_to_kv_pool_allocator=SimpleNamespace(scala_ledger=ledger),
            scala_runtime=None,
            capture_tail_hooks=[],
            pre_launch_hooks=[],
            max_running_requests=4,
            decode_num_tokens_per_req=Mock(return_value=1),
        )

    def test_enabled_runner_builds_one_engine_and_installs_its_capture_tail(self):
        for hf_config in (kimi_config(), qwen_config()):
            with self.subTest(model=hf_config.model_type):
                runner = self._runner(hf_config)
                tail_hook, launch_hook = object(), object()
                engine = SimpleNamespace(
                    finish_decode_graph_capture=tail_hook, launch_unit=launch_hook
                )
                with (
                    get_context().override_server_args(disaggregation_mode="null"),
                    patch(BUILD_TARGET, return_value=engine) as build,
                    patch(
                        "sglang.srt.model_executor.model_runner.get_batch_sizes_to_capture",
                        return_value=([1, 2, 3, 4], []),
                    ),
                    patch("sglang.srt.scala.state.install_runtime") as install_runtime,
                ):
                    ModelRunner.maybe_init_scala_runtime(runner)
                build.assert_called_once_with(
                    hf_config=hf_config,
                    token_to_kv_pool=runner.token_to_kv_pool,
                    req_to_token_pool=runner.req_to_token_pool,
                    ledger=runner.token_to_kv_pool_allocator.scala_ledger,
                    capture_batch_sizes=[1, 2, 3, 4],
                    max_running_requests=4,
                )
                self.assertEqual(runner.capture_tail_hooks, [tail_hook])
                self.assertEqual(runner.pre_launch_hooks, [launch_hook])
                self.assertIs(runner.scala_runtime, engine)
                install_runtime.assert_called_once_with(engine)

    def test_prefill_runner_does_not_materialize_decode_sizes(self):
        from sglang.srt.scala import state

        runner = self._runner(kimi_config())
        with (
            get_context().override_server_args(disaggregation_mode="prefill"),
            patch.object(state, "_runtime", None),
            patch(BUILD_TARGET) as build,
            patch(
                "sglang.srt.model_executor.model_runner.get_batch_sizes_to_capture"
            ) as sizes,
            patch.object(
                state, "install_runtime", wraps=state.install_runtime
            ) as install,
        ):
            ModelRunner.maybe_init_scala_runtime(runner)
            self.assertIsNotNone(runner.scala_runtime)
            self.assertIs(state.get_runtime(), runner.scala_runtime)
            self.assertEqual(
                runner.capture_tail_hooks,
                [runner.scala_runtime.finish_decode_graph_capture],
            )
            self.assertEqual(
                runner.pre_launch_hooks, [runner.scala_runtime.launch_unit]
            )
        sizes.assert_not_called()
        self.assertIsNone(build.call_args.kwargs["capture_batch_sizes"])
        install.assert_called_once_with(build.return_value)

    def test_disabled_runner_is_a_noop(self):
        disabled = self._runner(SimpleNamespace(), enable_scala=False)
        sentinel = object()
        disabled.scala_runtime = sentinel
        ModelRunner.maybe_init_scala_runtime(disabled)
        self.assertIs(disabled.scala_runtime, sentinel)


class TestStateConsumerHooks(unittest.TestCase):
    def test_mla_layer_owns_repeated_chunked_attention_consumers(self):
        """Chunked-prefix MHA may call one layer's RadixAttention repeatedly."""
        child = RadixAttention(
            num_heads=2,
            head_dim=4,
            scaling=0.5,
            num_kv_heads=1,
            layer_id=3,
        )
        batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
        child_output = object()
        output = object()
        runtime = SimpleNamespace(
            begin_state_consumer=Mock(), end_state_consumer=Mock()
        )

        def forward_prepare(**_kwargs):
            child.forward(None, None, None, batch, save_kv_cache=False)
            child.forward(None, None, None, batch, save_kv_cache=False)
            return object()

        attention = SimpleNamespace(
            layer_id=3,
            forward_prepare=forward_prepare,
            forward_core=Mock(return_value=output),
        )
        with (
            patch("sglang.srt.scala.state.get_runtime", return_value=runtime),
            patch(
                "sglang.srt.layers.radix_attention.get_runtime",
                return_value=runtime,
            ),
            patch.object(child, "_forward_impl", return_value=child_output),
        ):
            self.assertIs(
                DeepseekV2AttentionMLA.forward(
                    attention,
                    positions=None,
                    hidden_states=None,
                    forward_batch=batch,
                    zero_allocator=None,
                ),
                output,
            )

        runtime.begin_state_consumer.assert_called_once_with(3, decode=False)
        runtime.end_state_consumer.assert_called_once_with(3, decode=False)

    def test_radix_linear_attention_brackets_its_eager_break_with_engine_hooks(self):
        """KDA layers: the hooks must sit outside the eager linear-attention
        break (so they become graph nodes), before and after the state write."""
        layer = RadixLinearAttention(
            layer_id=5,
            num_q_heads=1,
            num_k_heads=1,
            num_v_heads=1,
            head_q_dim=4,
            head_k_dim=4,
            head_v_dim=4,
        )
        output = object()
        for mode, decode in ((ForwardMode.EXTEND, False), (ForwardMode.DECODE, True)):
            events = Mock()
            runtime = SimpleNamespace(
                begin_state_consumer=events.begin, end_state_consumer=events.end
            )
            batch = SimpleNamespace(forward_mode=mode)
            with (
                patch(
                    "sglang.srt.layers.radix_linear_attention.get_runtime",
                    return_value=runtime,
                ),
                patch.object(layer, "_forward_impl", events.forward),
            ):
                events.forward.return_value = output
                self.assertIs(layer.forward(batch, None, None, None), output)
            self.assertEqual(
                events.mock_calls,
                [
                    call.begin(5, decode=decode),
                    call.forward(batch, None, None, None),
                    call.end(5, decode=decode),
                ],
            )
        with (
            patch(
                "sglang.srt.layers.radix_linear_attention.get_runtime",
                return_value=None,
            ),
            patch.object(RadixLinearAttention, "_forward_impl", return_value=output),
        ):
            self.assertIs(
                layer.forward(
                    SimpleNamespace(forward_mode=ForwardMode.DECODE), None, None, None
                ),
                output,
            )

    def test_radix_attention_always_reaches_the_engine_hooks(self):
        """MLA/dense layers must register their breaks even for inactive units."""
        attention = RadixAttention(
            num_heads=2,
            head_dim=4,
            scaling=0.5,
            num_kv_heads=1,
            layer_id=3,
        )
        full_output = object()
        runtime = SimpleNamespace(
            unit_active=False,
            begin_state_consumer=Mock(),
            end_state_consumer=Mock(),
        )
        for mode, decode in ((ForwardMode.EXTEND, False), (ForwardMode.DECODE, True)):
            runtime.begin_state_consumer.reset_mock()
            runtime.end_state_consumer.reset_mock()
            batch = SimpleNamespace(forward_mode=mode)
            with (
                patch(
                    "sglang.srt.layers.radix_attention.get_runtime",
                    return_value=runtime,
                ),
                patch.object(attention, "_forward_impl", return_value=full_output),
                enable_breakable_cuda_graph(),
            ):
                self.assertIs(attention.forward(None, None, None, batch), full_output)
            runtime.begin_state_consumer.assert_called_once_with(3, decode=decode)
            runtime.end_state_consumer.assert_called_once_with(3, decode=decode)

        native_output = object()
        with (
            patch("sglang.srt.layers.radix_attention.get_runtime", return_value=None),
            patch.object(attention, "_forward_impl", return_value=native_output),
        ):
            self.assertIs(
                attention.forward(
                    None, None, None, SimpleNamespace(forward_mode=ForwardMode.DECODE)
                ),
                native_output,
            )


if __name__ == "__main__":
    unittest.main()
