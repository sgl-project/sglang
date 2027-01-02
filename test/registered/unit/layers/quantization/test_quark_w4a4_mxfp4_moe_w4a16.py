"""Quark MXFP4 MoE W4A16 (triton_kernels) path on consumer RDNA and gfx942.

The path replaces the AITER path on consumer RDNA (gfx11 / gfx120) and on gfx942
(CDNA3, no FP4 MoE kernel); other AMD GPUs, including gfx1250, keep AITER.
With EP > 1 the dispatcher maps experts owned by other ranks to -1; the W4A16
path must drop those slots instead of indexing with -1 (a GPU memory fault).
On gfx942 batches of up to 64 rows of the covered shapes leave triton_kernels for
moe.w4a16_experts_gfx942; everything else must stay.
"""

import importlib
import itertools
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.arch import current_arch
from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.quantization.quark.schemes import quark_w4a4_mxfp4_moe
from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe import (
    QuarkW4A4MXFp4MoE,
)
from sglang.srt.managers.scheduler_components.weight_updater import (
    _export_static_state,
    _import_static_state,
)
from sglang.srt.model_executor.weight_checker import WeightChecker
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=70, stage="base-b", runner_config="1-gpu-small-amd")

try:
    import triton_kernels  # noqa: F401

    _has_triton_kernels = True
except ImportError:
    _has_triton_kernels = False

NUM_EXPERTS, HIDDEN, INTERMEDIATE, TOP_K = 8, 512, 256, 2
EP_SIZE = 2
LOCAL_EXPERTS = NUM_EXPERTS // EP_SIZE


def _random_weights(
    seed: int, hidden: int = HIDDEN, intermediate: int = INTERMEDIATE
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cuda").manual_seed(seed)

    def u8(shape, low=0, high=256):
        return torch.randint(
            low, high, shape, dtype=torch.uint8, device="cuda", generator=g
        )

    # Scales stay near e8m0 bias 127 so outputs remain finite.
    return {
        "w13_weight": u8((NUM_EXPERTS, 2 * intermediate, hidden // 2)),
        "w2_weight": u8((NUM_EXPERTS, hidden, intermediate // 2)),
        "w13_weight_scale": u8(
            (NUM_EXPERTS, 2 * intermediate, hidden // 32), low=118, high=124
        ),
        "w2_weight_scale": u8(
            (NUM_EXPERTS, hidden, intermediate // 32), low=118, high=124
        ),
    }


def _build_rank(weights, experts: slice, runner_config: MoeRunnerConfig):
    scheme = QuarkW4A4MXFp4MoE(
        weight_config={"qscheme": "per_group"},
        input_config={"qscheme": "per_group", "is_dynamic": True},
    )
    layer = torch.nn.Module()
    for name, tensor in weights.items():
        param = torch.nn.Parameter(tensor[experts].clone(), requires_grad=False)
        layer.register_parameter(name, param)
    scheme.create_moe_runner(layer, runner_config)
    scheme.process_weights_after_loading(layer)
    return scheme, layer


def _run(scheme, layer, hidden_states, topk_weights, topk_ids):
    dispatch_output = StandardDispatchOutput(
        hidden_states=hidden_states,
        hidden_states_scale=None,
        topk_output=StandardTopKOutput(
            topk_weights=topk_weights, topk_ids=topk_ids, router_logits=None
        ),
    )
    return scheme.apply_weights(layer, dispatch_output).hidden_states


def _to_rank_local(topk_ids: torch.Tensor, rank: int) -> torch.Tensor:
    # Dispatcher contract under EP: local expert id, or -1 when another rank owns it.
    local = topk_ids - rank * LOCAL_EXPERTS
    owned = (local >= 0) & (local < LOCAL_EXPERTS)
    return torch.where(owned, local, -1).to(torch.int32)


def _w4a16_enabled_on(arch: str) -> bool:
    props = SimpleNamespace(gcnArchName=arch)
    with mock.patch("torch.cuda.get_device_properties", return_value=props):
        return importlib.reload(quark_w4a4_mxfp4_moe)._use_triton_w4a16


@unittest.skipUnless(is_hip(), "needs a ROCm build")
class TestQuarkMxfp4MoeW4A16Gate(unittest.TestCase):
    def setUp(self):
        # Re-import with the real device so later tests see the real gate.
        self.addCleanup(importlib.reload, quark_w4a4_mxfp4_moe)

    def test_gfx942_uses_the_w4a16_path(self):
        # gfx942 (CDNA3) has no FP4 MoE kernel, so it joins consumer RDNA on W4A16.
        self.assertTrue(_w4a16_enabled_on("gfx942:sramecc+:xnack-"))

    def test_gfx1250_keeps_the_aiter_path(self):
        # gfx1250 (MI455) also starts with gfx12, so a gfx12 prefix would misfire.
        self.assertFalse(_w4a16_enabled_on("gfx1250"))

    def test_consumer_rdna_uses_the_w4a16_path(self):
        for arch in ("gfx1100", "gfx1151", "gfx1200", "gfx1201:sramecc-:xnack-"):
            with self.subTest(arch=arch):
                self.assertTrue(_w4a16_enabled_on(arch))


class TestQuarkMxfp4MoeW4A16RowOrder(CustomTestCase):
    # (the handle, what the kernel logged) for a layer whose weight processing names
    # w13_rows; stand-in weights, so neither a GPU nor triton_kernels is needed.
    def _prepared(self, w13_rows: str):
        kernel_module = importlib.import_module(
            "sglang.kernels.ops.moe.w4a16_experts_gfx942"
        )
        scheme = QuarkW4A4MXFp4MoE(
            weight_config={"qscheme": "per_group"},
            input_config={"qscheme": "per_group", "is_dynamic": True},
        )
        scheme.moe_runner_config = MoeRunnerConfig(
            activation="silu", gemm1_alpha=1.702, gemm1_clamp_limit=7.0, top_k=4
        )
        scheme._w4a16_alpha, scheme._w4a16_clamp_limit = 1.702, 7.0
        scheme.num_experts, scheme.intermediate_size = NUM_EXPERTS, 768
        held = SimpleNamespace(storage=SimpleNamespace(data=torch.empty(0)))
        scheme.w13_triton_weight = scheme.w2_triton_weight = held
        precision = SimpleNamespace(b_mx_scale=held)
        scheme.w13_precision_config = scheme.w2_precision_config = precision
        layer = SimpleNamespace(
            w13_weight=SimpleNamespace(shape=(NUM_EXPERTS, 2 * 768, 6144 // 2))
        )
        with (
            mock.patch.object(quark_w4a4_mxfp4_moe, "_arch", "gfx942"),
            mock.patch.object(
                quark_w4a4_mxfp4_moe,
                "batch_invariant_or_deterministic",
                return_value=False,
            ),
            mock.patch.object(kernel_module, "_logged", set()),
            self.assertLogs(kernel_module.logger, level="INFO") as logs,
        ):
            experts = scheme._prepare_w4a16_experts_gfx942(layer, w13_rows=w13_rows)
        return experts, logs.output

    def test_w13_rows_in_another_order_stay_on_the_existing_path(self):
        # The kernel reads an expert's gate rows first and cannot tell another order
        # from the bytes: a weight processing that reorders w13 must not reach it.
        experts, logged = self._prepared("gate and up rows interleaved")
        self.assertIsNone(experts)
        self.assertEqual(len(logged), 1)
        self.assertIn("interleaved", logged[0])
        # The order the weight processing names today is not what declines a layer.
        _, logged = self._prepared(quark_w4a4_mxfp4_moe._W4A16_W13_ROWS)
        self.assertNotIn("w13 rows", " ".join(logged))


@unittest.skipUnless(
    is_hip() and _has_triton_kernels, "needs a ROCm GPU and triton_kernels"
)
class TestQuarkMxfp4MoeW4A16ExpertParallel(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(quark_w4a4_mxfp4_moe, "_use_triton_w4a16", True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.weights = _random_weights(seed=0)
        self.runner_config = MoeRunnerConfig(activation="silu")

        g = torch.Generator(device="cuda").manual_seed(1)
        num_tokens = 33
        self.hidden_states = (
            torch.randn(
                num_tokens, HIDDEN, dtype=torch.bfloat16, device="cuda", generator=g
            )
            * 0.1
        )
        logits = torch.randn(num_tokens, NUM_EXPERTS, device="cuda", generator=g)
        self.topk_weights, topk_ids = torch.topk(logits.softmax(-1), TOP_K, dim=-1)
        self.topk_ids = topk_ids.to(torch.int32)

    def test_ep_rank_outputs_sum_to_single_rank_output(self):
        full = _build_rank(self.weights, slice(None), self.runner_config)
        expected = _run(*full, self.hidden_states, self.topk_weights, self.topk_ids)

        combined = torch.zeros_like(expected, dtype=torch.float32)
        for rank in range(EP_SIZE):
            experts = slice(rank * LOCAL_EXPERTS, (rank + 1) * LOCAL_EXPERTS)
            scheme, layer = _build_rank(self.weights, experts, self.runner_config)
            local_ids = _to_rank_local(self.topk_ids, rank)
            self.assertTrue((local_ids < 0).any())
            out = _run(scheme, layer, self.hidden_states, self.topk_weights, local_ids)
            combined += out.float()

        torch.testing.assert_close(combined, expected.float(), rtol=2e-2, atol=2e-2)

    def test_tokens_routed_only_to_other_ranks_produce_zero_output(self):
        experts = slice(0, LOCAL_EXPERTS)
        scheme, layer = _build_rank(self.weights, experts, self.runner_config)
        all_remote = torch.full_like(self.topk_ids, -1)

        out = _run(scheme, layer, self.hidden_states, self.topk_weights, all_remote)

        self.assertEqual(out.shape, self.hidden_states.shape)
        self.assertTrue(torch.equal(out, torch.zeros_like(out)))

    def test_swiglu_limit_without_alpha_is_the_clamped_silu(self):
        # GLM-5.3-Flash sets swiglu_limit and no alpha: no + 1 as in SwiGLU-OAI, so
        # a limit no value reaches gives the plain SiLU, and one they reach does not.
        def run(hidden_states, **config):
            runner_config = MoeRunnerConfig(activation="silu", **config)
            rank = _build_rank(self.weights, slice(None), runner_config)
            return _run(*rank, hidden_states, self.topk_weights, self.topk_ids).float()

        plain = run(self.hidden_states)
        unreached = run(self.hidden_states, swiglu_limit=1e4)
        torch.testing.assert_close(unreached, plain, rtol=2e-2, atol=2e-2)

        large = self.hidden_states * 100
        plain = run(large)
        clamped = run(large, swiglu_limit=10.0)
        self.assertGreater(float((clamped - plain).norm() / plain.norm()), 0.1)

    def test_gemm1_clamp_limit_without_alpha_is_rejected(self):
        # It clamps after the SiLU (Ling-3), which this path does not implement.
        clamp_after_silu = MoeRunnerConfig(activation="silu", gemm1_clamp_limit=4.0)
        with self.assertRaises(NotImplementedError):
            _build_rank(self.weights, slice(None), clamp_after_silu)

    def test_clamped_swiglu_oai_config_is_supported(self):
        # The OpenAI variant (alpha + clamp, e.g. MiniMax-M3 / gpt-oss) is the
        # supported clamped path and must build and run.
        oai = MoeRunnerConfig(
            activation="silu", gemm1_alpha=1.702, gemm1_clamp_limit=7.0
        )
        scheme, layer = _build_rank(self.weights, slice(None), oai)
        out = _run(scheme, layer, self.hidden_states, self.topk_weights, self.topk_ids)
        self.assertEqual(out.shape, self.hidden_states.shape)


class TestQuarkMxfp4MoeW4A16SmallBatchKernel(CustomTestCase):
    # A shape moe.w4a16_experts_gfx942 covers: MiniMax-M3.1 at TP4, Mistral-Large-4 at
    # TP8.
    COVERED_HIDDEN, COVERED_INTERMEDIATE, COVERED_TOP_K = 6144, 768, 4
    OTHER_INTERMEDIATES = (384, 1536)  # at TP8 and TP2

    @classmethod
    def setUpClass(cls):
        hip = current_arch().hip
        if hip is None or hip.gcn_arch != "gfx942" or not _has_triton_kernels:
            raise unittest.SkipTest("needs gfx942 and triton_kernels")
        cls.kernel_module = importlib.import_module(
            "sglang.kernels.ops.moe.w4a16_experts_gfx942"
        )
        cls.weights = _random_weights(
            seed=2, hidden=cls.COVERED_HIDDEN, intermediate=cls.COVERED_INTERMEDIATE
        )

    # The weights stay in triton_kernels' layout where AITER has no grouped GEMMs.
    def setUp(self):
        super().setUp()
        patch = mock.patch(
            "sglang.kernels.ops.moe.w4a16_experts_gfx942.grouped.covers",
            return_value=False,
        )
        patch.start()
        self.addCleanup(patch.stop)

    # (scheme, layer) over a covered shape, SwiGLU-OAI unless config says otherwise.
    def _covered(self, weights=None, **config):
        base = dict(
            activation="silu",
            gemm1_alpha=1.702,
            gemm1_clamp_limit=7.0,
            top_k=self.COVERED_TOP_K,
        )
        return _build_rank(
            weights=self.weights if weights is None else weights,
            experts=slice(None),
            runner_config=MoeRunnerConfig(**base | config),
        )

    # A batch as the keywords of _run.
    def _batch(self, num_tokens: int, top_k: int = COVERED_TOP_K) -> dict:
        g = torch.Generator(device="cuda").manual_seed(num_tokens)
        hidden_states = 0.1 * torch.randn(
            num_tokens,
            self.COVERED_HIDDEN,
            dtype=torch.bfloat16,
            device="cuda",
            generator=g,
        )
        logits = torch.randn(num_tokens, NUM_EXPERTS, device="cuda", generator=g)
        topk_weights, topk_ids = torch.topk(logits.softmax(-1), top_k, dim=-1)
        return dict(
            hidden_states=hidden_states,
            topk_weights=topk_weights,
            topk_ids=topk_ids.to(torch.int32),
        )

    # The kernel's entry, wrapped so that its calls are counted.
    def _kernel_calls(self):
        entry = self.kernel_module.w4a16_experts_gfx942
        return mock.patch.object(
            self.kernel_module, "w4a16_experts_gfx942", wraps=entry
        )

    # Every row alone: in the norm of a batch, a lost row of a low weight is noise.
    def assert_rows_match(self, got, want):
        error = (got.double() - want.double()).norm(dim=1)
        limit = 0.01 * want.double().norm(dim=1) + 1e-4  # the floor is for a zero row
        self.assertTrue(bool((error <= limit).all()), "a row is off")

    def assert_matches_triton_kernels(
        self, *, scheme, layer, batch, from_kernel, min_same=0.99
    ):
        kernel, scheme._w4a16_experts = scheme._w4a16_experts, None
        try:
            stock = _run(scheme, layer, **batch)
        finally:
            scheme._w4a16_experts = kernel
        self.assert_rows_match(from_kernel, stock)
        got, want = from_kernel.double(), stock.double()
        # The two paths add the same products in another order: 1.2e-4, 0.26% here.
        # One routing weight off by 1% is 1.2e-3; a row routed to other experts 0.4.
        self.assertLess(float((got - want).norm() / want.norm()), 1e-3)
        same = from_kernel.view(torch.int16) == stock.view(torch.int16)
        self.assertGreaterEqual(float(same.float().mean()), min_same)

    def test_a_scheme_has_the_kernel_handle_before_its_weights_are_processed(self):
        # The dispatch reads the field on every call,
        # also when the weight processing returned before it built the handle.
        scheme = QuarkW4A4MXFp4MoE(
            weight_config={"qscheme": "per_group"},
            input_config={"qscheme": "per_group", "is_dynamic": True},
        )
        self.assertIsNone(scheme._w4a16_experts)

    def test_only_batches_up_to_the_row_limit_take_the_kernel(self):
        scheme, layer = self._covered()
        self.assertIsNotNone(scheme._w4a16_experts)
        limit = quark_w4a4_mxfp4_moe._W4A16_EXPERTS_GFX942_MAX_ROWS
        small, large = self._batch(limit), self._batch(limit + 1)

        with self._kernel_calls() as kernel:
            from_kernel = _run(scheme, layer, **small)
            self.assertEqual(kernel.call_count, 1)
            past_limit = _run(scheme, layer, **large)
            self.assertEqual(kernel.call_count, 1)

        self.assert_matches_triton_kernels(
            scheme=scheme, layer=layer, batch=small, from_kernel=from_kernel
        )
        scheme._w4a16_experts = None
        self.assertTrue(torch.equal(past_limit, _run(scheme, layer, **large)))

    def test_the_kernel_reads_the_gate_up_rows_as_the_loader_orders_them(self):
        # The kernel reads w13 in place, as the loader leaves it: gate rows first;
        # a loader that reorders the rows must fail here, in both forms of gate/up.
        plain = dict(gemm1_alpha=None, gemm1_clamp_limit=None)  # Mistral-Large-4
        alpha_only = dict(gemm1_clamp_limit=None)  # plain too: alpha alone is ignored
        # num_tokens: every slot one pair; slots of up to 16 pairs
        for config, num_tokens in itertools.product(({}, plain, alpha_only), (1, 33)):
            scheme, layer = self._covered(**config)
            batch = self._batch(num_tokens)
            with self.subTest(config=config, num_tokens=num_tokens):
                with self._kernel_calls() as kernel:
                    from_kernel = _run(scheme, layer, **batch)
                    self.assertEqual(kernel.call_count, 1)
                self.assert_matches_triton_kernels(
                    scheme=scheme, layer=layer, batch=batch, from_kernel=from_kernel
                )

    def test_the_kernel_gives_the_same_bits_after_the_weights_were_released(self):
        # Released weights come back at their old addresses with other bytes. The caller
        # loads the weights again; everything else the kernel reads must be a buffer.
        for config in ({}, dict(gemm1_alpha=None, gemm1_clamp_limit=None)):
            with self.subTest(config=config):
                scheme, layer = self._covered(**config)
                batch = self._batch(8)
                want = _run(scheme, layer, **batch)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    replayed = _run(scheme, layer, **batch)

                static_state = _export_static_state(layer)
                experts = scheme._w4a16_experts
                weights = [owner.clone() for owner in experts.owners]
                for tensor in (*experts.owners, experts.act_table):
                    tensor.zero_()
                for owner, saved in zip(experts.owners, weights):
                    owner.copy_(saved)
                _import_static_state(layer, static_state)

                graph.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(replayed, want))
                self.assertTrue(torch.equal(_run(scheme, layer, **batch), want))
                # A layer prepared afterwards shares the table.
                later = self._covered(**config)
                self.assertTrue(torch.equal(_run(*later, **batch), want))

    def test_the_other_widths_take_the_kernel_and_match_triton_kernels(self):
        for intermediate in self.OTHER_INTERMEDIATES:
            weights = _random_weights(
                seed=3, hidden=self.COVERED_HIDDEN, intermediate=intermediate
            )
            scheme, layer = self._covered(weights=weights)
            for num_tokens in (1, 8, 64):
                batch = self._batch(num_tokens)
                with self.subTest(intermediate=intermediate, num_tokens=num_tokens):
                    with self._kernel_calls() as kernel:
                        from_kernel = _run(scheme, layer, **batch)
                        self.assertEqual(kernel.call_count, 1)
                    self.assert_matches_triton_kernels(
                        scheme=scheme,
                        layer=layer,
                        batch=batch,
                        from_kernel=from_kernel,
                        min_same=0.96,
                    )

    def test_a_row_with_one_low_weight_local_expert_is_not_lost(self):
        # Expert parallelism can leave a row one local expert of a low weight.
        for intermediate in (self.COVERED_INTERMEDIATE, *self.OTHER_INTERMEDIATES):
            weights = _random_weights(
                seed=3, hidden=self.COVERED_HIDDEN, intermediate=intermediate
            )
            scheme, layer = self._covered(weights=weights)
            batch = self._batch(64)
            batch["topk_ids"][-1] = torch.tensor([0, -1, -1, -1])
            batch["topk_weights"][-1] = 1 / 256
            with self.subTest(intermediate=intermediate):
                with self._kernel_calls() as kernel:
                    from_kernel = _run(scheme, layer, **batch)
                    self.assertEqual(kernel.call_count, 1)
                self.assert_matches_triton_kernels(
                    scheme=scheme,
                    layer=layer,
                    batch=batch,
                    from_kernel=from_kernel,
                    min_same=0.96,
                )
                # The check that passed above fails when that row's output is lost.
                lost = from_kernel.clone()
                lost[-1] = 0
                with self.assertRaisesRegex(AssertionError, "a row is off"):
                    self.assert_rows_match(lost, from_kernel)

    def test_the_sigmoid_table_survives_a_weights_resume_without_a_backup(self):
        # Such a resume keeps the addresses and loses the bytes; the scheduler restores
        # the model's named buffers alone. The weights here stay, only the table is lost.
        for intermediate in (self.COVERED_INTERMEDIATE, *self.OTHER_INTERMEDIATES):
            with self.subTest(intermediate=intermediate):
                weights = _random_weights(
                    seed=3, hidden=self.COVERED_HIDDEN, intermediate=intermediate
                )
                first = self._covered(weights=weights)
                second = self._covered(weights=weights)
                model = torch.nn.ModuleList([first[1], second[1]])
                batch = self._batch(8)
                want = _run(*first, **batch).clone()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    replayed = _run(*first, **batch)

                table = first[0]._w4a16_experts.act_table
                address = table.data_ptr()
                state = _export_static_state(model)
                table.zero_()
                self.assertFalse(torch.equal(_run(*first, **batch), want))
                _import_static_state(model, state)

                self.assertEqual(table.data_ptr(), address)
                later = self._covered(weights=weights)  # prepared after the resume
                for scheme, layer in (first, second, later):
                    self.assertTrue(torch.equal(_run(scheme, layer, **batch), want))
                replayed.zero_()
                graph.replay()
                self.assertTrue(torch.equal(replayed, want))

    def test_a_weight_checker_reset_leaves_the_sigmoid_table(self):
        # A reset randomizes the model's buffers, and no weight load refills the table.
        scheme, layer = self._covered()
        table = scheme._w4a16_experts.act_table.view(torch.int32)  # it holds NaNs
        want = table.clone()
        parallel = SimpleNamespace(
            tp_rank=0, tp_size=1, dp_rank=0, attn_dp_size=1, pp_rank=0, pp_size=1
        )
        module = "sglang.srt.model_executor.weight_checker"
        with (
            mock.patch(f"{module}.get_parallel", return_value=parallel),
            mock.patch(f"{module}.assert_weight_cache_inactive"),
        ):
            checker = WeightChecker(get_model=lambda: layer)
            checker.handle("reset_tensors", role="target")
        self.assertTrue(torch.equal(table, want))

    def test_a_row_that_names_an_expert_twice_counts_it_as_triton_kernels_does(self):
        # No router does this; the two paths must still agree on what it means.
        scheme, layer = self._covered()
        batch = self._batch(8)
        batch["topk_ids"][::2, 2] = batch["topk_ids"][::2, 0]

        with self._kernel_calls() as kernel:
            from_kernel = _run(scheme, layer, **batch)
            self.assertEqual(kernel.call_count, 1)

        self.assert_matches_triton_kernels(
            scheme=scheme, layer=layer, batch=batch, from_kernel=from_kernel
        )

    def test_other_shapes_stay_on_triton_kernels(self):
        scheme, _ = _build_rank(
            weights=_random_weights(seed=0),
            experts=slice(None),
            runner_config=MoeRunnerConfig(
                activation="silu",
                gemm1_alpha=1.702,
                gemm1_clamp_limit=7.0,
                top_k=self.COVERED_TOP_K,
            ),
        )
        self.assertIsNone(scheme._w4a16_experts)

    def test_what_the_kernel_is_not_for_stays_on_triton_kernels(self):
        # The kernel has no clamped SiLU, takes top_k columns alone, and is not
        # batch invariant: its sums follow the batch's routing.
        for name, config, deterministic in (
            (
                "clamp without alpha",
                dict(gemm1_alpha=None, gemm1_clamp_limit=None, swiglu_limit=7.0),
                False,
            ),
            ("fused shared experts", dict(num_fused_shared_experts=1), False),
            ("deterministic inference", {}, True),
        ):
            with (
                self.subTest(case=name),
                mock.patch.object(
                    quark_w4a4_mxfp4_moe,
                    "batch_invariant_or_deterministic",
                    return_value=deterministic,
                ),
            ):
                scheme, layer = self._covered(**config)
                self.assertIsNone(scheme._w4a16_experts)
                with self._kernel_calls() as kernel:
                    _run(scheme, layer, **self._batch(8))
                    self.assertEqual(kernel.call_count, 0)

    def test_a_batch_the_kernel_does_not_take_stays_on_triton_kernels(self):
        scheme, layer = self._covered()
        batch = self._batch(8)
        more_columns = self._batch(8, top_k=self.COVERED_TOP_K + 1)
        other_dtype = batch | {
            "hidden_states": batch["hidden_states"].to(torch.float16)
        }

        for name, case in (("columns", more_columns), ("dtype", other_dtype)):
            with self.subTest(batch=name), self._kernel_calls() as kernel:
                out = _run(scheme, layer, **case)
                self.assertEqual(kernel.call_count, 0)
                self.assertEqual(out.dtype, case["hidden_states"].dtype)


class TestQuarkMxfp4MoeW4A16Preshuffled(TestQuarkMxfp4MoeW4A16SmallBatchKernel):
    # MiniMax-M3.1 at TP2: AITER's weight layout, no triton_kernels copy.
    COVERED_INTERMEDIATE = 1536
    OTHER_INTERMEDIATES = (768,)  # at TP4
    LIMIT = quark_w4a4_mxfp4_moe._W4A16_EXPERTS_GFX942_PRESHUFFLED_MAX_ROWS

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.grouped = importlib.import_module(
            "sglang.kernels.ops.moe.w4a16_experts_gfx942.grouped"
        )
        if not cls.grouped.covers(cls.COVERED_INTERMEDIATE, 1.702, 7.0):
            raise unittest.SkipTest("this AITER has no BF16 x MXFP4 grouped GEMMs")

    def setUp(self):
        CustomTestCase.setUp(self)

    # The same layer on triton_kernels.
    def _on_triton(self):
        with mock.patch.object(self.grouped, "covers", return_value=False):
            scheme, layer = self._covered()
        scheme._w4a16_experts = None
        return scheme, layer

    def test_every_batch_runs_from_the_one_preshuffled_copy(self):
        scheme, layer = self._covered()
        self.assertTrue(scheme._w4a16_experts.preshuffled)
        self.assertFalse(hasattr(scheme, "w13_triton_weight"))
        self.assertFalse(hasattr(layer, "w13_weight"))
        stock = self._on_triton()
        for num_tokens in (1, self.LIMIT, self.LIMIT + 1, 300):
            batch = self._batch(num_tokens)
            with self.subTest(num_tokens=num_tokens), self._kernel_calls() as kernel:
                got = _run(scheme, layer, **batch)
                self.assertEqual(kernel.call_count, int(num_tokens <= self.LIMIT))
                want = _run(*stock, **batch)
                error = (got.double() - want.double()).norm() / want.double().norm()
                self.assertLess(float(error), 1e-2)

    def test_other_ranks_experts_and_padded_rows_add_nothing(self):
        scheme, layer = self._covered()
        stock = self._on_triton()
        for num_tokens in (8, self.LIMIT + 1):
            batch = self._batch(num_tokens)
            batch["topk_ids"].view(-1)[::3] = -1
            batch["topk_ids"][num_tokens // 2 :] = -1
            batch["topk_weights"][num_tokens // 2 :] = 0.0
            with self.subTest(num_tokens=num_tokens):
                got = _run(scheme, layer, **batch).double()
                want = _run(*stock, **batch).double()
                self.assertTrue(bool((got[num_tokens // 2 :] == 0).all()))
                self.assertLess(float((got - want).norm() / want.norm()), 1e-2)

    def test_other_dtypes_come_back_in_their_own(self):
        scheme, layer = self._covered()
        batch = self._batch(8)
        batch["hidden_states"] = batch["hidden_states"].to(torch.float16)
        self.assertEqual(_run(scheme, layer, **batch).dtype, torch.float16)

    def test_the_tables_survive_a_weights_resume_without_a_backup(self):
        # As for the sigmoid table alone: the weights here stay, both tables are lost.
        for intermediate in (self.COVERED_INTERMEDIATE, *self.OTHER_INTERMEDIATES):
            weights = _random_weights(
                seed=3, hidden=self.COVERED_HIDDEN, intermediate=intermediate
            )
            first = self._covered(weights=weights)
            second = self._covered(weights=weights)
            model = torch.nn.ModuleList([first[1], second[1]])
            tables = [
                first[0]._w4a16_experts.act_table,
                self.grouped.expert_mask(NUM_EXPERTS, torch.device("cuda", 0)),
            ]
            buffers = {t.data_ptr() for t in model.buffers()}
            self.assertLessEqual({t.data_ptr() for t in tables}, buffers)
            self.assertEqual(tables[1].tolist(), [1] * NUM_EXPERTS + [0])
            for num_tokens in (8, self.LIMIT + 1, 300):
                with self.subTest(intermediate=intermediate, num_tokens=num_tokens):
                    batch = self._batch(num_tokens)
                    want = _run(*first, **batch).clone()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        replayed = _run(*first, **batch)

                    state = _export_static_state(model)
                    for table in tables:
                        table.zero_()
                    # A masked pair's row is never written: leave NaN in its place.
                    pairs = (num_tokens * self.COVERED_TOP_K, self.COVERED_HIDDEN)
                    stale = torch.full(
                        pairs, float("nan"), dtype=torch.bfloat16, device="cuda"
                    )
                    del stale
                    self.assertFalse(torch.equal(_run(*first, **batch), want))
                    _import_static_state(model, state)

                    later = self._covered(weights=weights)  # prepared after the resume
                    for scheme, layer in (first, second, later):
                        self.assertTrue(torch.equal(_run(scheme, layer, **batch), want))
                    replayed.zero_()
                    graph.replay()
                    self.assertTrue(torch.equal(replayed, want))

    def test_a_weight_checker_reset_leaves_the_tables(self):
        scheme, layer = self._covered()
        tables = [
            scheme._w4a16_experts.act_table.view(torch.int32),  # it holds NaNs
            self.grouped.expert_mask(NUM_EXPERTS, torch.device("cuda", 0)),
        ]
        want = [table.clone() for table in tables]
        parallel = SimpleNamespace(
            tp_rank=0, tp_size=1, dp_rank=0, attn_dp_size=1, pp_rank=0, pp_size=1
        )
        module = "sglang.srt.model_executor.weight_checker"
        with (
            mock.patch(f"{module}.get_parallel", return_value=parallel),
            mock.patch(f"{module}.assert_weight_cache_inactive"),
        ):
            WeightChecker(get_model=lambda: layer).handle(
                "reset_tensors", role="target"
            )
        for table, before in zip(tables, want):
            self.assertTrue(torch.equal(table, before))

    # The base class's cases about the choice between the kernel and triton_kernels.
    test_the_other_widths_take_the_kernel_and_match_triton_kernels = None
    test_a_row_with_one_low_weight_local_expert_is_not_lost = None
    # Both tables are covered above.
    test_the_sigmoid_table_survives_a_weights_resume_without_a_backup = None
    test_a_weight_checker_reset_leaves_the_sigmoid_table = None
    test_only_batches_up_to_the_row_limit_take_the_kernel = None
    test_the_kernel_reads_the_gate_up_rows_as_the_loader_orders_them = None
    test_a_row_that_names_an_expert_twice_counts_it_as_triton_kernels_does = None
    test_a_batch_the_kernel_does_not_take_stays_on_triton_kernels = None
    test_a_scheme_has_the_kernel_handle_before_its_weights_are_processed = None
    test_other_shapes_stay_on_triton_kernels = None


if __name__ == "__main__":
    unittest.main()
