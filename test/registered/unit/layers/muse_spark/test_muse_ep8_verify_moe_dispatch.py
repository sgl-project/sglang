"""CPU checks (no launch) for the Muse Spark TP8 / EP8 verify MoE options SGLANG_ROCM_MUSE_FINALIZE_AR_TWOSHOT and
SGLANG_ROCM_MUSE_COMPACT_A4_SPLIT_N, and its EP4 form SGLANG_ROCM_MUSE_COMPACT_A4_SPLIT_N_EP4: which rows each serves,
the column-split launch geometry and argument layout, the split-N fast-path guard on meta tensors, and the split-N
load step on a partially quantized model.
"""

import contextlib
import ctypes
import importlib.abc
import importlib.machinery
import importlib.util
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Served:
    """Stands in for MuseFinalizeAllreduce at TP8: one-shot below 16 rows, two-stage from 128."""

    nr, rank, max_rows = 8, 0, 512

    def applies(self, rows):
        return 0 < rows <= 512 and rows % 8 == 0 and (rows < 16 or rows >= 128)

    def __call__(self, *args):
        return "served"


class TestFinalizeAllreduceCols(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.srt.rocm_muse_spark import finalize_allreduce as far

        cls.far = far

    def cols(self):
        # Exercise the real host dispatch without constructing HIP peer inboxes.
        cls = self.far._MuseFinalizeAllreduceCols
        return SimpleNamespace(served=_Served(), _uses_cols=cls._uses_cols)

    def test_rows_served_by_the_column_split_form(self):
        cols = self.far._MuseFinalizeAllreduceCols._uses_cols
        self.assertEqual([m for m in range(0, 513) if cols(m)], list(range(16, 89, 8)))

    def test_applies_fills_the_gap_and_keeps_the_served_forms(self):
        op = self.cols()
        applies = self.far._MuseFinalizeAllreduceCols.applies
        for m in range(8, 513, 8):
            with self.subTest(rows=m):
                self.assertEqual(applies(op, m), m < 96 or m >= 128)
        self.assertFalse(applies(op, 20))

    def test_rows_outside_the_window_run_the_served_op(self):
        op = self.cols()
        dispatch = self.far._MuseFinalizeAllreduceCols.__call__
        for m in (8, 96, 128, 256):
            ids = torch.zeros((m, 8), dtype=torch.int32)
            self.assertEqual(
                dispatch(op, None, None, None, ids, 0, 32, 1e-6, 0.0), "served"
            )

    def test_grid_stays_within_one_block_per_cu(self):
        spb = self.far._MuseFinalizeAllreduceCols._slices_per_block
        expected = {
            16: 1,
            24: 1,
            32: 1,
            40: 2,
            48: 2,
            56: 2,
            64: 2,
            72: 4,
            80: 4,
            88: 4,
        }
        for m, want in expected.items():
            with self.subTest(rows=m):
                self.assertEqual(spb(m), want)
                self.assertLessEqual(8 * m // spb(m), 256)
                self.assertEqual(8 % spb(m), 0)

    def test_launch_arguments_match_the_kernel_struct(self):
        # finalize_allreduce_cols.hip static_asserts the same size and offsets for its struct Args.
        args = self.far._ColsArgs
        self.assertEqual(ctypes.sizeof(args), 144)
        self.assertEqual(args.state.offset, 104)
        self.assertEqual(args.local_start.offset, 112)
        self.assertEqual(args.spb.offset, 140)


class _Unavailable:
    def __new__(cls, *args, **kwargs):
        raise ImportError("aiter is not installed")


class _AiterStub(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Empty aiter modules (and the aiter attention backend) so the Muse model imports where aiter is absent; every
    name looked up in them is a class that raises ImportError when called, so nothing from them can run."""

    STUBBED = ("aiter", "sglang.srt.layers.attention.aiter_backend")

    def __init__(self):
        self.made = []

    def find_spec(self, fullname, path, target=None):
        if any(fullname == s or fullname.startswith(s + ".") for s in self.STUBBED):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        module.__getattr__ = lambda name: type(name, (_Unavailable,), {})
        self.made.append(module.__name__)

    def remove(self):
        """Uninstalls the finder and drops the stub modules (also as attributes of their parent packages)."""
        sys.meta_path.remove(self)
        for name in self.made:
            stub = sys.modules.pop(name, None)
            parent, _, child = name.rpartition(".")
            if parent in sys.modules and vars(sys.modules[parent]).get(child) is stub:
                delattr(sys.modules[parent], child)


def _stub_aiter_if_absent(test_class):
    """Where aiter is absent (CPU runners), stub it until the class's cleanup; no kernel is launched."""
    if importlib.util.find_spec("triton") is None:
        raise unittest.SkipTest("triton is not installed")
    if importlib.util.find_spec("aiter") is None:
        stub = _AiterStub()
        sys.meta_path.insert(0, stub)
        test_class.addClassCleanup(stub.remove)


class TestCompactA4SplitNGuard(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        _stub_aiter_if_absent(cls)
        from sglang.kernels.ops.moe import mxfp4_compact_a4_moe_split_n as split_n

        cls.split_n = split_n

    def operands(self, m, experts=32):
        meta = dict(device="meta", dtype=torch.uint8)
        w13 = torch.empty((experts, 8192, 2048), **meta)
        w2 = torch.empty((experts, 4096, 2048), **meta)
        s13 = torch.empty((experts, 8192, 128), **meta)
        s2 = torch.empty((experts, 4096, 128), **meta)
        ids = torch.empty((m, 8), device="meta", dtype=torch.int32)
        x = torch.empty((m, 4096), device="meta", dtype=torch.bfloat16)
        q = (torch.empty((m, 2048), **meta), torch.empty((m, 128), **meta))
        return x, ids, w13, w2, s13, s2, q

    def applies(
        self, m, experts=32, shuffled=True, quantized=True, block_m=None, local=(32,)
    ):
        x, ids, w13, w2, s13, s2, q = self.operands(m, experts)
        return self.split_n.fast_path_applies(
            x, ids, w13, w2, s13, s2, shuffled=shuffled, quantized=q if quantized else None,
            block_m=block_m, local_experts=local,
        )  # fmt: skip

    def test_fast_path_rows(self):
        self.assertEqual(
            [m for m in range(8, 513, 8) if self.applies(m)], list(range(16, 129, 8))
        )

    def test_fast_path_rows_ep4(self):
        self.assertEqual(
            [m for m in range(8, 513, 8) if self.applies(m, experts=64, local=(64,))],
            list(range(16, 137, 8)),
        )

    def test_fast_path_needs_ep8_preshuffled_prequantized_default_block(self):
        for m in (16, 56, 128):
            with self.subTest(rows=m):
                self.assertTrue(self.applies(m))
                self.assertFalse(self.applies(m, experts=64))
                self.assertFalse(self.applies(m, shuffled=False))
                self.assertFalse(self.applies(m, quantized=False))
                self.assertFalse(self.applies(m, block_m=16))

    def test_each_local_expert_count_needs_its_own_switch(self):
        both = (32, 64)
        for m in (16, 24, 128):
            with self.subTest(rows=m):
                self.assertTrue(self.applies(m, experts=64, local=(64,)))
                self.assertTrue(self.applies(m, experts=64, local=both))
                self.assertTrue(self.applies(m, experts=32, local=both))
                self.assertFalse(self.applies(m, experts=32, local=(64,)))
                self.assertFalse(self.applies(m, experts=64, local=()))
                self.assertFalse(
                    self.applies(m, experts=64, local=(64,), shuffled=False)
                )
                self.assertFalse(
                    self.applies(m, experts=64, local=(64,), quantized=False)
                )
                self.assertFalse(self.applies(m, experts=64, local=(64,), block_m=32))
        self.assertTrue(self.applies(136, experts=64, local=both))
        self.assertFalse(self.applies(136, experts=32, local=both))

    def test_ep4_band_edges(self):
        sn = self.split_n
        self.assertEqual(
            (sn.MIN_ROWS, sn.EP4_FUSED_ROWS, sn.EP4_LARGE_ROWS, sn.EP4_MAX_FAST_ROWS),
            (16, 24, 40, 136),
        )
        # EP8 keeps its own bands and down K tile
        self.assertEqual(
            (sn.FUSED_ROWS, sn.MAX_FAST_ROWS, sn.EP4_DOWN_BK), (56, 128, 1024)
        )


class _StopAfterSplitN(Exception):
    pass


class TestCompactA4SplitNLoadStep(CustomTestCase):
    """post_load_weights with SGLANG_ROCM_MUSE_COMPACT_A4_SPLIT_N on a model whose MoE layers 0 and 61 stay BF16
    (Muse-Spark-Open MXFP4 excludes them from quantization): a BF16 layer has no a4w4 state and must not reach
    prepare_compact_a4_split_n; one MXFP4 layer compiles the split-N kernels, or a warning says none could."""

    N_LAYERS, BF16_LAYERS, HIDDEN, LOCAL_START = 62, (0, 61), 4096, 128

    @classmethod
    def setUpClass(cls):
        _stub_aiter_if_absent(cls)
        from sglang.kernels.ops.moe import mxfp4_compact_a4_moe_split_n as split_n
        from sglang.srt.rocm_muse_spark import model

        cls.m, cls.split_n = model, split_n

    def model(self, local_experts):
        m, layers = self.m, []
        ep = 256 // local_experts
        parallel = SimpleNamespace(
            tp_size=ep,
            moe_tp_size=1,
            moe_ep_size=ep,
            moe_ep_rank=self.LOCAL_START // local_experts,
        )
        config = SimpleNamespace(
            num_shared_experts=0,
            num_local_experts=256,
            num_experts_per_tok=8,
            hidden_size=self.HIDDEN,
            moe_hidden_size=self.HIDDEN,
            moe_intermediate_size=self.HIDDEN,
            output_multiplier=1.0,
            routed_scaling_factor=1.0,
            rms_norm_eps=1e-6,
            post_norm_eps=1e-6,
        )
        quant = SimpleNamespace(
            get_name=lambda: "quark",
            quant_config={
                "global_quant_config": {
                    "weight": {"dtype": "fp4", "scale_format": "e8m0", "group_size": 32}
                }
            },
            exclude_layers=[f"layers.{i}.mlp.experts" for i in self.BF16_LAYERS],
        )
        with (
            torch.device("meta"),
            patch.object(m, "get_parallel", return_value=parallel),
            patch.object(m.mxfp4_moe, "COMPACT_A4_ENABLED", False),
        ):
            for idx in range(self.N_LAYERS):
                layer = nn.Module()
                layer.mlp = m.MuseSpark1xMoE(
                    config, idx, False, f"layers.{idx}.mlp", quant_config=quant
                )
                self.assertEqual(
                    layer.mlp.mxfp4_checkpoint, idx not in self.BF16_LAYERS
                )
                layers.append(layer)
        inner = nn.Module()
        inner.layers = nn.ModuleList(layers)
        return SimpleNamespace(model=inner)

    def post_load(self, *, local_experts=32, keep_native=False, enabled=(32,)):
        """Runs the real post_load_weights up to the step after the split-N block; returns the warmup calls."""
        m, warmups = self.m, []

        def a4w4_shuffle(experts, *, keep_native=True):
            # The a4w4 preshuffled copy as prepare_a4w4_weights leaves it ([E * N, K] scales).
            e, h, i = local_experts, self.HIDDEN, self.HIDDEN
            meta = dict(device="meta", dtype=torch.uint8)
            experts.a4w4_weights = (
                torch.empty((e, 2 * i, h // 2), **meta),
                torch.empty((e, h, i // 2), **meta),
                torch.empty((e * 2 * i, h // 32), **meta),
                torch.empty((e * h, i // 32), **meta),
            )
            experts.native_dropped = not keep_native

        def warmup(w13, w2, s13, s2, *, local_start=0, load=None):
            warmups.append((tuple(w13.shape), local_start))

        def stop():
            raise _StopAfterSplitN

        with contextlib.ExitStack() as stack:
            for target, name, value in (
                (m.router_pooler, "prepare_joint_router_pooler", lambda moe: None),
                (m.tlx_decode_moe, "prepare", lambda model: None),
                (m, "_TLX_ROUTER_GEMM", False),
                (m, "_TLX_MOE_ROUTING", False),
                (m, "_GFX950_EXPERT_PLACEMENT", False),
                (m.mxfp4_moe, "GFX1250_A8W4", False),
                (m.mxfp4_moe, "A4W4_ENABLED", True),
                (m.mxfp4_moe, "COMPACT_A4_SPLIT_N", True),
                (m.mxfp4_moe, "COMPACT_A4_SPLIT_N_LOCAL_EXPERTS", enabled),
                (m, "_a4w4_keeps_native", lambda experts: keep_native),
                (m.mxfp4_moe, "prepare_a4w4_weights", a4w4_shuffle),
                (self.split_n, "warmup", warmup),
                (m, "ulysses_enabled", stop),
            ):
                stack.enter_context(patch.object(target, name, value))
            with self.assertRaises(_StopAfterSplitN):
                m.MuseSparkTextForCausalLM.post_load_weights(self.model(local_experts))
        return warmups

    def test_bf16_moe_layers_are_skipped(self):
        with self.assertNoLogs(self.m.mxfp4_moe.logger, "WARNING"):
            warmups = self.post_load()
        w13 = (32, 2 * self.HIDDEN, self.HIDDEN // 2)
        self.assertEqual(warmups, [(w13, self.LOCAL_START)])

    def test_ep4_layers_warm_up_with_the_ep4_switch(self):
        with self.assertNoLogs(self.m.mxfp4_moe.logger, "WARNING"):
            warmups = self.post_load(local_experts=64, enabled=(64,))
        w13 = (64, 2 * self.HIDDEN, self.HIDDEN // 2)
        self.assertEqual(warmups, [(w13, self.LOCAL_START)])

    def test_warns_when_no_layer_qualifies(self):
        for kwargs in (
            {"keep_native": True},
            {"local_experts": 64},
            {"local_experts": 32, "enabled": (64,)},
        ):
            with self.subTest(**kwargs):
                with self.assertLogs(self.m.mxfp4_moe.logger, "WARNING") as logs:
                    warmups = self.post_load(**kwargs)
                self.assertEqual(warmups, [])
                self.assertIn("SGLANG_ROCM_MUSE_COMPACT_A4_SPLIT_N", logs.output[0])


if __name__ == "__main__":
    unittest.main()
