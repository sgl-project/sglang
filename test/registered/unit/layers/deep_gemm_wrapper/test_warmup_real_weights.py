"""Grouped FP8 DeepGEMM warmups run the caller's weights and scale recipes."""

import unittest
from contextlib import ExitStack, nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.deep_gemm_wrapper import compile_utils
from sglang.srt.layers.deep_gemm_wrapper.compile_utils import (
    DeepGemmKernelType,
    _BaseWarmupExecutor,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

CONTIG = DeepGemmKernelType.GROUPED_GEMM_NT_F8F8BF16_CONTIG
MASKED = DeepGemmKernelType.GROUPED_GEMM_NT_F8F8BF16_MASKED
MXFP4_RECIPES = (("recipe_a", (1, 128)), ("recipe_b", (1, 32)))


class _MetaTorch:
    """compile_utils' torch, allocating on the meta device instead of CUDA."""

    def __getattr__(self, name):
        return getattr(torch, name)

    def _meta(factory):
        def allocate(*args, **kwargs):
            kwargs["device"] = "meta"
            return factory(*args, **kwargs)

        return allocate

    empty = staticmethod(_meta(torch.empty))
    zeros = staticmethod(_meta(torch.zeros))
    ones = staticmethod(_meta(torch.ones))


class _RecordingDeepGemm:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda *args, **kwargs: self.calls.append((name, args, kwargs))


def _weights(num_groups=4, n=256, k=128):
    # MXFP4 packs two values per byte and scales every 32 K.
    return (
        torch.empty((num_groups, n, k // 2), dtype=torch.int8, device="meta"),
        torch.empty((num_groups, n, k // 32), dtype=torch.int32, device="meta"),
    )


class TestGroupedWarmupExecutors(CustomTestCase):
    def _execute(self, kernel_type, m, **executor_kwargs):
        deep_gemm = _RecordingDeepGemm()
        with ExitStack() as stack:
            stack.enter_context(patch.object(compile_utils, "torch", _MetaTorch()))
            stack.enter_context(
                patch.object(compile_utils, "deep_gemm", deep_gemm, create=True)
            )
            # One GEMM per execute: the alignment sweep has its own tests.
            stack.enter_context(
                patch.object(
                    compile_utils, "_runner_contiguous_alignments", lambda _: []
                )
            )
            executor = _BaseWarmupExecutor.create(
                kernel_type, max_m=256, n=256, k=128, num_groups=4, **executor_kwargs
            )
            executor.execute(m=m)
        ((_, args, kwargs),) = deep_gemm.calls
        return executor, args, kwargs

    def test_contiguous_runs_the_caller_weights_and_recipes(self):
        rhs = _weights()
        _, args, kwargs = self._execute(CONTIG, 128, rhs=rhs, recipes=MXFP4_RECIPES)
        self.assertIs(args[1][0], rhs[0])
        self.assertIs(args[1][1], rhs[1])
        self.assertEqual(kwargs, dict(MXFP4_RECIPES))
        self.assertEqual(tuple(args[0][1].shape), (128, 1))

    def test_masked_runs_the_caller_weights_and_recipes(self):
        rhs = _weights()
        recipes = (("recipe_a", (1, 32)), ("recipe_b", (1, 32)))
        _, args, kwargs = self._execute(MASKED, 64, rhs=rhs, recipes=recipes)
        self.assertIs(args[1][0], rhs[0])
        self.assertEqual(kwargs["recipe_a"], (1, 32))
        self.assertEqual(kwargs["expected_m"], 64)
        # Activation scales follow recipe_a: one per 32 K.
        self.assertEqual(tuple(args[0][1].shape), (4, 256, 4))

    def test_stand_in_without_caller_weights(self):
        executor, args, kwargs = self._execute(CONTIG, 128)
        self.assertEqual(tuple(args[1][0].shape), (4, 256, 128))
        self.assertEqual(args[1][0].dtype, torch.float8_e4m3fn)
        self.assertEqual(kwargs, {})


class _AligningDeepGemm:
    """DeepGEMM's contiguous layout alignment and grouped contiguous GEMM.
    Records each GEMM's kernel key, (alignment, recipes, N, K, weights), and
    its rows."""

    def __init__(self):
        self.alignment = 128
        self.keys = []
        self.rows = []

    def get_mk_alignment_for_contiguous_layout(self):
        return self.alignment

    def set_mk_alignment_for_contiguous_layout(self, alignment):
        self.alignment = alignment

    def get_theoretical_mk_alignment_for_contiguous_layout(self, per_group_m):
        # sgl-deep-gemm 0.3.0 on SM100: the smallest multiple of 32 that holds
        # the rows per group, capped at 224.
        block_m = 224
        while block_m > 32 and block_m - 32 >= per_group_m:
            block_m -= 32
        return block_m

    def m_grouped_fp8_gemm_nt_contiguous(self, lhs, rhs, out, layout, **kwargs):
        recipes = tuple(
            (name, kwargs[name]) for name in ("recipe_a", "recipe_b") if name in kwargs
        )
        self.keys.append(
            (self.alignment, recipes, out.shape[1], lhs[0].shape[1], id(rhs[0]))
        )
        self.rows.append((self.alignment, lhs[0].shape[0]))


class TestContiguousWarmupAlignments(CustomTestCase):
    """The MoE runner picks the contiguous layout alignment per batch (32, 64,
    96 or 128 rows) and DeepGEMM compiles one kernel per alignment, while the
    warmup ran only the alignment active at its first call."""

    N, K, TOP_K, CHUNK = 6144, 7168, 8, 16384

    def test_warmed_keys_are_the_runner_keys(self):
        from sglang.srt.layers.deep_gemm_wrapper import entrypoint

        for num_groups in (256, 64, 32):
            build = _AligningDeepGemm()
            with self.subTest(num_groups=num_groups), ExitStack() as stack:
                stack.enter_context(patch.object(compile_utils, "torch", _MetaTorch()))
                for module in (compile_utils, entrypoint):
                    stack.enter_context(
                        patch.object(module, "deep_gemm", build, create=True)
                    )
                rhs = _weights(num_groups, self.N, self.K)

                # The runner's GEMMs for every assignment count of a chunk.
                for tokens in range(1, self.CHUNK + 1):
                    alignment = entrypoint.get_contiguous_layout_alignment(
                        tokens * self.TOP_K, num_groups
                    )
                    with entrypoint.contiguous_layout_alignment_scope(alignment):
                        build.m_grouped_fp8_gemm_nt_contiguous(
                            (torch.empty((alignment, self.K), device="meta"),),
                            rhs,
                            torch.empty((alignment, self.N), device="meta"),
                            None,
                            **dict(MXFP4_RECIPES),
                        )
                runner_keys = set(build.keys)
                self.assertEqual({key[0] for key in runner_keys}, {32, 64, 96, 128})

                # The warmup, triggered inside the scope of a small first batch.
                build.keys.clear()
                build.rows.clear()
                with entrypoint.contiguous_layout_alignment_scope(32):
                    executor = _BaseWarmupExecutor.create(
                        CONTIG,
                        max_m=4096,
                        n=self.N,
                        k=self.K,
                        num_groups=num_groups,
                        rhs=rhs,
                        recipes=MXFP4_RECIPES,
                    )
                    for m in range(32, 4097, 32):
                        executor.execute(m)
                self.assertEqual(build.alignment, 128)
                self.assertEqual(set(build.keys), runner_keys)
                for alignment in (64, 96, 128):
                    # Once each, at its smallest M.
                    self.assertEqual(
                        [m for a, m in build.rows if a == alignment], [alignment]
                    )


class TestWarmupMemory(CustomTestCase):
    def test_borrowed_weights_leave_the_estimate(self):
        shape = dict(max_m=2048, n=6144, k=7168, num_groups=64)
        for kernel_type in (CONTIG, MASKED):
            own = compile_utils._warmup_memory_requirement(
                kernel_type, borrows_rhs=False, **shape
            )
            borrowed = compile_utils._warmup_memory_requirement(
                kernel_type, borrows_rhs=True, **shape
            )
            weights = 64 * (6144 * 7168 + 48 * 56 * 4) / (1 << 30)
            self.assertAlmostEqual(own - borrowed, weights)


class TestExecutionHook(CustomTestCase):
    def test_forwards_weights_and_compiles_once_per_recipe(self):
        compiled = []
        rhs = _weights()
        with ExitStack() as stack:
            for name, value in (
                ("_ENABLE_JIT_DEEPGEMM_PRECOMPILE", True),
                ("_DO_COMPILE_ALL", True),
                ("_INITIALIZATION_DICT", {}),
                ("_local_rank_compile_lock", lambda *args: nullcontext()),
                (
                    "_compile_deep_gemm_one_type_all",
                    lambda **kwargs: compiled.append(kwargs),
                ),
            ):
                stack.enter_context(patch.object(compile_utils, name, value))
            for recipes in (MXFP4_RECIPES, MXFP4_RECIPES, ()):
                with compile_utils.deep_gemm_execution_hook(
                    8, 256, 128, 4, CONTIG, rhs=rhs, recipes=recipes
                ):
                    pass
        self.assertEqual([c["recipes"] for c in compiled], [MXFP4_RECIPES, ()])
        self.assertIs(compiled[0]["rhs"], rhs)


class TestEntrypoint(CustomTestCase):
    def test_contiguous_call_passes_its_weights_to_the_warmup(self):
        from sglang.srt.layers.deep_gemm_wrapper import entrypoint

        seen = []

        def hook(*args, **kwargs):
            seen.append(kwargs)
            return nullcontext()

        lhs = (
            torch.empty((8, 128), device="meta"),
            torch.empty((8, 1), device="meta"),
        )
        rhs = _weights()
        with ExitStack() as stack:
            stack.enter_context(
                patch.object(compile_utils, "deep_gemm_execution_hook", hook)
            )
            stack.enter_context(
                patch.object(
                    entrypoint,
                    "deep_gemm",
                    SimpleNamespace(
                        m_grouped_fp8_gemm_nt_contiguous=lambda *a, **k: None
                    ),
                    create=True,
                )
            )
            entrypoint.grouped_gemm_nt_f8f8bf16_contig(
                lhs, rhs, None, None, recipe_a=(1, 128), recipe_b=(1, 32)
            )
        (kwargs,) = seen
        self.assertIs(kwargs["rhs"], rhs)
        self.assertEqual(kwargs["recipes"], MXFP4_RECIPES)


if __name__ == "__main__":
    unittest.main()
