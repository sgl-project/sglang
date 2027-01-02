"""Quark MXFP4 MoE W4A16 (triton_kernels) path on consumer RDNA and gfx942.

The path replaces the AITER path on consumer RDNA (gfx11 / gfx120) and on gfx942
(CDNA3, no FP4 MoE kernel); other AMD GPUs, including gfx1250, keep AITER.
With EP > 1 the dispatcher maps experts owned by other ranks to -1; the W4A16
path must drop those slots instead of indexing with -1 (a GPU memory fault).
On gfx942 batches of up to 64 rows of one shape leave triton_kernels for
moe.w4a16_experts_gfx942; everything else must stay.
"""

import importlib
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
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=70, stage="base-b", runner_config="1-gpu-small-amd")

try:
    import triton_kernels  # noqa: F401

    _has_triton_kernels = True
except ImportError:
    _has_triton_kernels = False

# Probed here, not through _fused_swiglu_oai, so that breaking it fails the tests.
try:
    from triton_kernels.matmul import FnSpecs, FusedActivation  # noqa: F401
    from triton_kernels.swiglu import swiglu_fn  # noqa: F401

    _has_fused_swiglu = quark_w4a4_mxfp4_moe._arch == "gfx942"
except ImportError:
    _has_fused_swiglu = False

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


def _process(weights, runner_config: MoeRunnerConfig):
    """The scheme after its weight processing, the names it converted in order, and
    the peak memory allocated above the loaded weights while it did."""
    scheme = QuarkW4A4MXFp4MoE(
        weight_config={"qscheme": "per_group"},
        input_config={"qscheme": "per_group", "is_dynamic": True},
    )
    layer = torch.nn.Module()
    for name, tensor in weights.items():
        param = torch.nn.Parameter(tensor.clone(), requires_grad=False)
        layer.register_parameter(name, param)
    names = {tuple(t.shape): n.split("_")[0] for n, t in weights.items()}
    converted = []
    swizzle = quark_w4a4_mxfp4_moe._swizzle_mxfp4

    def recorded(weight, *args):
        converted.append(names[tuple(weight.shape)])
        return swizzle(weight, *args)

    scheme.create_moe_runner(layer, runner_config)
    torch.cuda.synchronize()
    loaded = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with mock.patch.object(quark_w4a4_mxfp4_moe, "_swizzle_mxfp4", recorded):
        scheme.process_weights_after_loading(layer)
    return scheme, converted, torch.cuda.max_memory_allocated() - loaded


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

    @unittest.skipUnless(_has_fused_swiglu, "needs gfx942 and triton_kernels.swiglu")
    def test_fused_swiglu_oai_matches_the_unfused_path(self):
        # The gate-up GEMM fuses the clamped SwiGLU-OAI over interleaved gate/up
        # columns; it must match the split-halves torch path it replaces.
        oai = MoeRunnerConfig(
            activation="silu", gemm1_alpha=1.702, gemm1_clamp_limit=7.0
        )
        fused_rank = _build_rank(self.weights, slice(None), oai)
        self.assertIsNotNone(fused_rank[0]._w4a16_fused_act)
        with mock.patch.object(
            quark_w4a4_mxfp4_moe, "_fused_swiglu_oai", return_value=None
        ):
            unfused_rank = _build_rank(self.weights, slice(None), oai)
        self.assertIsNone(unfused_rank[0]._w4a16_fused_act)

        batch = (self.hidden_states, self.topk_weights, self.topk_ids)
        fused, unfused = _run(*fused_rank, *batch), _run(*unfused_rank, *batch)
        torch.testing.assert_close(fused.float(), unfused.float(), rtol=2e-2, atol=2e-2)

        # Inputs that push gate and up past the limit.
        batch = (self.hidden_states * 100, self.topk_weights, self.topk_ids)
        fused, unfused = _run(*fused_rank, *batch), _run(*unfused_rank, *batch)
        error = (fused.float() - unfused.float()).norm() / unfused.float().norm()
        self.assertLess(float(error), 2e-2)

    @unittest.skipUnless(_has_fused_swiglu, "needs gfx942 and triton_kernels.swiglu")
    def test_consumer_rdna_keeps_the_unfused_path(self):
        # The fused epilogue is measured on gfx942 alone.
        oai = MoeRunnerConfig(
            activation="silu", gemm1_alpha=1.702, gemm1_clamp_limit=7.0
        )
        with mock.patch.object(quark_w4a4_mxfp4_moe, "_arch", "gfx1151"):
            scheme, _ = _build_rank(self.weights, slice(None), oai)
        self.assertIsNone(scheme._w4a16_fused_act)

    @unittest.skipUnless(_has_fused_swiglu, "needs gfx942 and triton_kernels.swiglu")
    def test_fused_swiglu_oai_ep_rank_outputs_sum_to_single_rank_output(self):
        # The fused epilogue must also drop the -1 (other-rank) slots.
        oai = MoeRunnerConfig(
            activation="silu", gemm1_alpha=1.702, gemm1_clamp_limit=7.0
        )
        scheme, layer = _build_rank(self.weights, slice(None), oai)
        self.assertIsNotNone(scheme._w4a16_fused_act)
        expected = _run(
            scheme, layer, self.hidden_states, self.topk_weights, self.topk_ids
        )

        combined = torch.zeros_like(expected, dtype=torch.float32)
        for rank in range(EP_SIZE):
            experts = slice(rank * LOCAL_EXPERTS, (rank + 1) * LOCAL_EXPERTS)
            scheme, layer = _build_rank(self.weights, experts, oai)
            self.assertIsNotNone(scheme._w4a16_fused_act)
            local_ids = _to_rank_local(self.topk_ids, rank)
            self.assertTrue((local_ids < 0).any())
            out = _run(scheme, layer, self.hidden_states, self.topk_weights, local_ids)
            combined += out.float()

        torch.testing.assert_close(combined, expected.float(), rtol=2e-2, atol=2e-2)

    @unittest.skipUnless(_has_fused_swiglu, "needs gfx942 and triton_kernels.swiglu")
    def test_fused_swiglu_oai_remote_only_tokens_produce_zero_output(self):
        oai = MoeRunnerConfig(
            activation="silu", gemm1_alpha=1.702, gemm1_clamp_limit=7.0
        )
        scheme, layer = _build_rank(self.weights, slice(0, LOCAL_EXPERTS), oai)
        self.assertIsNotNone(scheme._w4a16_fused_act)
        all_remote = torch.full_like(self.topk_ids, -1)

        out = _run(scheme, layer, self.hidden_states, self.topk_weights, all_remote)

        self.assertEqual(out.shape, self.hidden_states.shape)
        self.assertTrue(torch.equal(out, torch.zeros_like(out)))


@unittest.skipUnless(_has_fused_swiglu, "needs gfx942 and triton_kernels.swiglu")
class TestQuarkMxfp4MoeW4A16LoadMemory(CustomTestCase):
    OAI = dict(activation="silu", gemm1_alpha=1.702, gemm1_clamp_limit=7.0, top_k=4)

    def test_the_fused_layout_needs_no_second_copy_of_w13(self):
        # MiniMax-M3.1's experts at TP2 and TP8, shapes the small-batch kernel does
        # not cover: W13 is converted once, already interleaved, and loading peaks
        # no more than one expert above the path that keeps the gate rows first.
        for tp_size, intermediate in ((2, 1536), (8, 384)):
            with self.subTest(tp_size=tp_size):
                weights = _random_weights(
                    seed=3, hidden=6144, intermediate=intermediate
                )
                config = MoeRunnerConfig(**self.OAI)
                _process(weights, config)  # what the first layer allocates to keep
                with mock.patch.object(
                    quark_w4a4_mxfp4_moe, "_fused_swiglu_oai", return_value=None
                ):
                    unfused, _, unfused_peak = _process(weights, config)
                self.assertIsNone(unfused._w4a16_fused_act)
                del unfused
                fused, converted, fused_peak = _process(weights, config)
                self.assertIsNotNone(fused._w4a16_fused_act)
                self.assertIsNone(fused._w4a16_experts)
                self.assertEqual(converted, ["w13", "w2"])
                one_expert = weights["w13_weight"][0].numel()
                self.assertLessEqual(fused_peak, unfused_peak + 2 * one_expert)

    def test_a_layout_the_kernel_cannot_read_falls_back_to_the_fused_path(self):
        # The one check that needs the converted weights: the kernel's shape in a
        # layout it cannot read is interleaved afterwards, from the loaded rows.
        weights = _random_weights(seed=4, hidden=6144, intermediate=768)
        config = MoeRunnerConfig(**self.OAI)
        kernel_module = importlib.import_module(
            "sglang.kernels.ops.moe.w4a16_experts_gfx942"
        )
        covered, converted, _ = _process(weights, config)
        self.assertIsNotNone(covered._w4a16_experts)
        self.assertIsNone(covered._w4a16_fused_act)
        self.assertEqual(converted, ["w13", "w2"])
        with mock.patch.object(kernel_module, "_row_major_bytes", return_value=False):
            fallback, converted, _ = _process(weights, config)
        self.assertIsNone(fallback._w4a16_experts)
        self.assertIsNotNone(fallback._w4a16_fused_act)
        self.assertEqual(converted, ["w13", "w2", "w13"])

        g = torch.Generator(device="cuda").manual_seed(5)
        x = 0.1 * torch.randn(
            80, 6144, dtype=torch.bfloat16, device="cuda", generator=g
        )
        logits = torch.randn(80, NUM_EXPERTS, device="cuda", generator=g)
        topk_weights, topk_ids = torch.topk(logits.softmax(-1), 4, dim=-1)
        batch = (x, topk_weights, topk_ids.to(torch.int32))
        got, want = (_run(s, None, *batch).float() for s in (fallback, covered))
        self.assertLess(float((got - want).norm() / want.norm()), 2e-2)


class TestQuarkMxfp4MoeW4A16SmallBatchKernel(CustomTestCase):
    # The one shape moe.w4a16_experts_gfx942 covers: MiniMax-M3.1 at TP4.
    COVERED_HIDDEN, COVERED_INTERMEDIATE, COVERED_TOP_K = 6144, 768, 4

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

    # (scheme, layer) over the covered shape, SwiGLU-OAI unless config says otherwise.
    def _covered(self, **config):
        base = dict(
            activation="silu",
            gemm1_alpha=1.702,
            gemm1_clamp_limit=7.0,
            top_k=self.COVERED_TOP_K,
        )
        return _build_rank(
            weights=self.weights,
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

    def assert_matches_triton_kernels(self, *, scheme, layer, batch, from_kernel):
        kernel, scheme._w4a16_experts = scheme._w4a16_experts, None
        try:
            stock = _run(scheme, layer, **batch)
        finally:
            scheme._w4a16_experts = kernel
        got, want = from_kernel.double(), stock.double()
        # The two paths add the same products in another order: 1.2e-4, 0.26% here.
        # One routing weight off by 1% is 1.2e-3; a row routed to other experts 0.4.
        self.assertLess(float((got - want).norm() / want.norm()), 1e-3)
        same = from_kernel.view(torch.int16) == stock.view(torch.int16)
        self.assertGreaterEqual(float(same.float().mean()), 0.99)

    def test_a_scheme_has_the_kernel_handle_before_its_weights_are_processed(self):
        # The dispatch reads the field on every call,
        # also when the weight processing returned before it built the handle.
        scheme = QuarkW4A4MXFp4MoE(
            weight_config={"qscheme": "per_group"},
            input_config={"qscheme": "per_group", "is_dynamic": True},
        )
        self.assertIsNone(scheme._w4a16_experts)
        self.assertIsNone(scheme._w4a16_fused_act)

    def test_only_batches_up_to_the_row_limit_take_the_kernel(self):
        scheme, layer = self._covered()
        self.assertIsNotNone(scheme._w4a16_experts)
        self.assertIsNone(scheme._w4a16_fused_act)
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
        scheme, layer = self._covered()
        for num_tokens in (1, 33):  # every slot one pair; slots of up to 16 pairs
            batch = self._batch(num_tokens)
            with self.subTest(num_tokens=num_tokens):
                with self._kernel_calls() as kernel:
                    from_kernel = _run(scheme, layer, **batch)
                    self.assertEqual(kernel.call_count, 1)
                self.assert_matches_triton_kernels(
                    scheme=scheme, layer=layer, batch=batch, from_kernel=from_kernel
                )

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
        # The kernel is SwiGLU-OAI with a clamp, takes top_k columns alone,
        # and is not batch invariant: its sums follow the batch's routing.
        for name, config, deterministic in (
            ("no clamp", dict(gemm1_alpha=None, gemm1_clamp_limit=None), False),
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

    def test_an_expert_with_a_bias_stays_on_triton_kernels(self):
        # The kernel adds no bias: either one alone has to keep it off.
        config = MoeRunnerConfig(
            activation="silu",
            gemm1_alpha=1.702,
            gemm1_clamp_limit=7.0,
            top_k=self.COVERED_TOP_K,
        )
        for name, rows in (
            (None, 0),
            ("w13_weight_bias", 2 * self.COVERED_INTERMEDIATE),
            ("w2_weight_bias", self.COVERED_HIDDEN),
        ):
            with self.subTest(bias=name):
                weights = dict(self.weights)
                if name is not None:
                    weights[name] = torch.zeros(NUM_EXPERTS, rows, device="cuda")
                scheme, _ = _build_rank(weights, slice(None), config)
                self.assertEqual(scheme._w4a16_experts is None, name is not None)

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


if __name__ == "__main__":
    unittest.main()
