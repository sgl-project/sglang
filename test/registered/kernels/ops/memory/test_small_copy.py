import itertools
import unittest
from unittest import mock

import torch

from sglang.kernels.ops.memory import small_field_copy as small_field_copy_module
from sglang.kernels.ops.memory.small_copy import _small_copy_kernel, try_small_copy
from sglang.kernels.ops.memory.small_field_copy import SmallFieldCopyPlan
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=25, stage="base-a-jit-kernel-unit", runner_config="amd")

_DTYPES = (
    torch.bool,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.int64,
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
)


def _as_bytes(tensor):
    return (
        torch.empty(tensor.shape, device=tensor.device, dtype=tensor.dtype)
        .copy_(tensor)
        .view(torch.uint8)
    )


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestSmallCopy(CustomTestCase):
    def test_bits(self):
        for n, strided in itertools.product((0, 1, 8, 128, 4096), (False, True)):
            with self.subTest(n=n, strided=strided):
                dsts = []
                srcs = []
                backings = []
                for dtype in _DTYPES:
                    source = torch.randint(
                        0,
                        256,
                        (2 * n * torch.empty((), dtype=dtype).element_size(),),
                        device="cuda",
                        dtype=torch.uint8,
                    ).view(dtype)
                    src = source[::2] if strided else source[:n]
                    backing = torch.zeros(n * 3, device="cuda", dtype=dtype)
                    dst = backing[::3] if strided else backing[:n]
                    dsts.append(dst)
                    srcs.append(src)
                    backings.append(backing)
                expected = [s.clone() for s in srcs]
                self.assertTrue(try_small_copy(dsts, srcs))
                for d, s in zip(dsts, expected):
                    self.assertTrue(torch.equal(_as_bytes(d), _as_bytes(s)))

    def test_cast_and_mrope_graph(self):
        for n in (1, 4, 128, 2048):
            with self.subTest(n=n):
                s0 = torch.randint(
                    -(2**40), 2**40, (n * 2,), device="cuda", dtype=torch.int64
                )[::2]
                s1 = torch.arange(n * 3, device="cuda", dtype=torch.int32).reshape(3, n)
                d0 = torch.empty(n, device="cuda", dtype=torch.int32)
                backing = torch.full((3, n + 5), -7, device="cuda", dtype=torch.int64)
                d1 = backing[:, :n]
                try_small_copy([d0, d1], [s0, s1])
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    self.assertTrue(try_small_copy([d0, d1], [s0, s1]))
                for _ in range(3):
                    s0.add_(17)
                    s1.add_(13)
                    graph.replay()
                    self.assertTrue(torch.equal(d0, s0.int()))
                    self.assertTrue(torch.equal(d1, s1.long()))
                    self.assertTrue(bool((backing[:, n:] == -7).all()))

    def test_fallbacks(self):
        x = torch.arange(17, device="cuda")
        y = torch.empty_like(x)
        self.assertFalse(try_small_copy([x[1:], y[:16]], [x[:-1], x[:16]]))
        self.assertFalse(try_small_copy([x, y], [y, x]))
        self.assertFalse(try_small_copy([x[:8], x[4:12]], [y[:8], y[:8]]))
        self.assertFalse(
            try_small_copy(
                [torch.empty(8193, device="cuda")] * 2,
                [torch.empty(8193, device="cuda")] * 2,
            )
        )
        self.assertFalse(
            try_small_copy(
                [torch.empty(2, dtype=torch.complex64, device="cuda")] * 2,
                [torch.empty(2, dtype=torch.complex64, device="cuda")] * 2,
            )
        )
        a = torch.empty(2)
        self.assertFalse(try_small_copy([a, a], [a, a]))
        self.assertTrue(try_small_copy([x, y], [x, y]))

    def test_broadcast_and_negative_views(self):
        source = torch.arange(7, device="cuda", dtype=torch.float32)
        expanded = source[None, :].expand(3, 7)
        destinations = [torch.empty_like(expanded), torch.empty_like(source)]
        self.assertTrue(try_small_copy(destinations, [expanded, source]))
        self.assertTrue(torch.equal(destinations[0], expanded))
        self.assertTrue(torch.equal(destinations[1], source))
        self.assertFalse(try_small_copy(destinations, [expanded, source._neg_view()]))

    def test_grouped_copy_fast_path_matches_the_copies(self):
        """With the fill fast path, one dense integer dtype pair takes one foreach
        launch; every group shape still writes exactly the copies."""
        from sglang.srt.model_executor.cuda_graph_buffer_registry import (
            _grouped_foreach_copy_,
        )

        cuda = dict(device="cuda")
        backing = torch.full((64,), -1, dtype=torch.int64, **cuda)
        mrope = torch.full((3, 16), -1, dtype=torch.int64, **cuda)
        mask = torch.zeros(4, dtype=torch.bool, **cuda)
        cases = (
            (
                [backing[:4], backing[8:13]],
                [torch.arange(4, **cuda), torch.arange(5, **cuda) + 9],
            ),
            ([backing[16:20]], [torch.arange(4, dtype=torch.int32, **cuda)]),
            (
                [backing[24:28], mask],
                [torch.arange(4, **cuda), torch.ones(4, dtype=torch.bool, **cuda)],
            ),
            (
                [backing[32:36], mrope[:, :4]],
                [torch.arange(4, **cuda), torch.arange(12, **cuda).view(3, 4)],
            ),
        )
        with envs.SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH.override(True):
            for dsts, srcs in cases:
                _grouped_foreach_copy_(dsts, srcs)
                for dst, src in zip(dsts, srcs):
                    self.assertTrue(torch.equal(dst, src.to(dst.dtype)))
        self.assertTrue(bool((backing[13:16] == -1).all()))
        self.assertTrue(bool((mrope[:, 4:] == -1).all()))

    def test_batch_size_compiles_one_kernel(self):
        """The same fields at every batch size compile one kernel, not one each for
        bs == 1, the first other bs and bs % 16 == 0."""
        kernel_cache = _small_copy_kernel.device_caches[torch.cuda.current_device()][0]
        saved = dict(kernel_cache)
        # CI retries a failed method in the same process: start each attempt from an
        # empty cache, or the variants a failed attempt compiled make the retry pass.
        kernel_cache.clear()
        try:
            cuda = dict(device="cuda")
            ids = torch.full((64,), -1, dtype=torch.int64, **cuda)
            seq_lens = torch.full((64,), -1, dtype=torch.int32, **cuda)
            mrope = torch.full((3, 64), -1, dtype=torch.int64, **cuda)
            counts = []
            for bs in (1, 2, 3, 16, 17, 32, 64):
                srcs = [
                    torch.arange(bs, **cuda) + 5,
                    torch.arange(bs, **cuda) + 7,
                    torch.arange(3 * bs, **cuda).view(3, bs),
                ]
                dsts = [ids[:bs], seq_lens[:bs], mrope[:, :bs]]
                self.assertTrue(try_small_copy(dsts, srcs))
                for dst, src in zip(dsts, srcs):
                    self.assertTrue(torch.equal(dst, src.to(dst.dtype)))
                counts.append(len(kernel_cache))
            self.assertEqual(counts, [1] * len(counts))
        finally:
            kernel_cache.clear()
            kernel_cache.update(saved)

    def test_dynamic_metadata_has_bounded_specializations(self):
        kernel_cache = _small_copy_kernel.device_caches[torch.cuda.current_device()][0]
        initial_count = len(kernel_cache)
        specialization_count = None
        for n in [*range(1, 130), 255, 256, 511, 512, 1023, 1024, 2048, 2730]:
            step = 1 + n % 3
            source = torch.arange(n * step, device="cuda", dtype=torch.int64)[::step]
            backing = torch.full((n * step,), -7, device="cuda", dtype=torch.int32)
            destination = backing[::step]
            matrix = torch.arange(
                3 * (n + 3), device="cuda", dtype=torch.int32
            ).reshape(3, n + 3)[:, :n]
            matrix_backing = torch.full(
                (3, n + 5), -7, device="cuda", dtype=torch.int64
            )
            matrix_destination = matrix_backing[:, :n]
            self.assertTrue(
                try_small_copy([destination, matrix_destination], [source, matrix])
            )
            self.assertTrue(torch.equal(destination, source.int()))
            self.assertTrue(torch.equal(matrix_destination, matrix.long()))
            self.assertTrue(bool((matrix_backing[:, n:] == -7).all()))
            for offset in range(1, step):
                self.assertTrue(bool((backing[offset::step] == -7).all()))
            if n == 48:
                specialization_count = len(kernel_cache)
                self.assertLessEqual(specialization_count - initial_count, 16)
            elif n > 48:
                self.assertEqual(len(kernel_cache), specialization_count)


def _raw_bits(tensor):
    # Same-width integer view: compares stored bits without normalizing bool or NaN payloads.
    width = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
    return tensor.view(width[tensor.element_size()])


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestSmallFieldCopy(CustomTestCase):
    """SmallFieldCopyPlan must match try_small_copy: same bytes, same refusals."""

    def test_plan_with_cuda_default_device(self):
        with torch.device("cuda"):
            src = torch.arange(8)
            dst = torch.zeros_like(src)
            self.assertTrue(SmallFieldCopyPlan()([dst], [src]))
            self.assertTrue(torch.equal(dst, src))

    def test_bits_match_reference_copy(self):
        for n, strided in itertools.product((0, 1, 8, 128, 4096), (False, True)):
            with self.subTest(n=n, strided=strided):
                dsts, srcs, refs = [], [], []
                for dtype in _DTYPES:
                    source = torch.randint(
                        0,
                        256,
                        (2 * n * torch.empty((), dtype=dtype).element_size(),),
                        device="cuda",
                        dtype=torch.uint8,
                    ).view(dtype)
                    src = source[::2] if strided else source[:n]
                    dst = torch.zeros(n * 3, device="cuda", dtype=dtype)
                    dsts.append(dst[::3] if strided else dst[:n])
                    srcs.append(src)
                    refs.append(torch.zeros_like(dsts[-1]))
                for chunk in range(0, len(dsts), 5):
                    self.assertTrue(
                        SmallFieldCopyPlan()(
                            dsts[chunk : chunk + 5], srcs[chunk : chunk + 5]
                        )
                    )
                    self.assertTrue(
                        try_small_copy(refs[chunk : chunk + 5], srcs[chunk : chunk + 5])
                    )
                for d, r in zip(dsts, refs):
                    self.assertTrue(torch.equal(_raw_bits(d), _raw_bits(r)))

    def test_width_casts_rows_and_graph_replay(self):
        for n in (1, 4, 128, 2048):
            with self.subTest(n=n):
                s0 = torch.randint(
                    -(2**40), 2**40, (n * 2,), device="cuda", dtype=torch.int64
                )[::2]
                s1 = torch.arange(n * 3, device="cuda", dtype=torch.int32).reshape(3, n)
                d0 = torch.empty(n, device="cuda", dtype=torch.int32)
                backing = torch.full((3, n + 5), -7, device="cuda", dtype=torch.int64)
                d1 = backing[:, :n]
                self.assertTrue(SmallFieldCopyPlan()([d0, d1], [s0, s1]))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    self.assertTrue(SmallFieldCopyPlan()([d0, d1], [s0, s1]))
                for _ in range(3):
                    s0.add_(17)
                    s1.add_(13)
                    graph.replay()
                    self.assertTrue(torch.equal(d0, s0.int()))
                    self.assertTrue(torch.equal(d1, s1.long()))
                    self.assertTrue(bool((backing[:, n:] == -7).all()))

    def test_refusals_leave_destinations_untouched(self):
        x = torch.arange(17, device="cuda")
        y = torch.full_like(x, -1)
        self.assertFalse(SmallFieldCopyPlan()([x[1:], y[:16]], [x[:-1], x[:16]]))
        self.assertFalse(SmallFieldCopyPlan()([x, y], [y, x]))
        self.assertFalse(SmallFieldCopyPlan()([x[:8], x[4:12]], [y[:8], y[:8]]))
        self.assertTrue(torch.equal(x, torch.arange(17, device="cuda")))
        self.assertTrue(bool((y == -1).all()))
        self.assertFalse(
            SmallFieldCopyPlan()(
                [torch.empty(2, dtype=torch.complex64, device="cuda")] * 2,
                [torch.empty(2, dtype=torch.complex64, device="cuda")] * 2,
            )
        )
        a = torch.empty(2)
        self.assertFalse(SmallFieldCopyPlan()([a, a], [a, a]))
        self.assertTrue(SmallFieldCopyPlan()([x, y], [x, y]))

    def test_plan_refreshes_sources_and_revalidates(self):
        """A plan copies from each call's sources, re-validates a source whose layout
        changed, and still refuses overlaps and foreign devices without writing."""
        plan = SmallFieldCopyPlan()
        d0 = torch.empty(8, device="cuda", dtype=torch.int64)
        d1 = torch.empty((2, 4), device="cuda", dtype=torch.int32)
        for step in range(4):
            s0 = torch.randint(
                -(2**31), 2**31 - 1, (8,), device="cuda", dtype=torch.int32
            )
            s1 = torch.randint(0, 100, (2, 4), device="cuda", dtype=torch.int32)
            if step == 2:
                s1 = torch.randint(0, 100, (4, 4), device="cuda", dtype=torch.int32)[
                    ::2
                ]
            self.assertTrue(plan([d0, d1], [s0, s1]))
            self.assertTrue(torch.equal(d0, s0.long()))
            self.assertTrue(torch.equal(d1, s1))
        before0, before1 = d0.clone(), d1.clone()
        self.assertFalse(plan([d0, d1], [d1.view(-1), s1]))
        self.assertFalse(plan([d0, d1], [s0.cpu(), s1]))
        self.assertTrue(torch.equal(d0, before0) and torch.equal(d1, before1))
        self.assertTrue(plan([d0, d1], [s0, s1]))
        self.assertTrue(torch.equal(d0, s0.long()))

    @unittest.skipIf(torch.version.cuda is None, "cached_small_field_copy is CUDA-only")
    def test_cached_plans_follow_each_call(self):
        """cached_small_field_copy keeps one plan per destination layout: new sources,
        a source with another stride, and a destination reallocated at the same
        address all write what torch._foreach_copy_ writes."""
        cuda = dict(device="cuda")
        base = torch.empty(16, dtype=torch.int64, **cuda)
        dsts = [base[:8], torch.empty((2, 4), dtype=torch.int32, **cuda)]
        for step in range(5):
            n = 4 if step == 4 else 8
            srcs = [
                torch.randint(0, 1000, (n,), **cuda),
                torch.randint(0, 100, (2, 4), dtype=torch.int32, **cuda),
            ]
            if step == 2:
                srcs[1] = torch.randint(0, 100, (4, 4), dtype=torch.int32, **cuda)[::2]
            if step >= 3:
                # A new view at the same address: same layout, then a shorter one.
                dsts[0] = base.view(-1)[:n]
            want = [torch.empty_like(d) for d in dsts]
            torch._foreach_copy_(want, srcs)
            self.assertTrue(small_field_copy_module.cached_small_field_copy(dsts, srcs))
            for dst, ref in zip(dsts, want):
                self.assertTrue(torch.equal(_raw_bits(dst), _raw_bits(ref)))

    def test_plan_reads_pinned_host_sources_only_when_allowed(self):
        """The post-verify graphs stage a host-drawn scalar with their device inputs
        in one launch: a plan that allows it reads page-locked host memory, and every
        other host source is refused without a write."""
        host = torch.zeros(1, dtype=torch.int64, pin_memory=True)
        src = torch.arange(8, device="cuda")
        d0 = torch.empty(8, device="cuda", dtype=torch.int64)
        d1 = torch.full((1,), -1, device="cuda", dtype=torch.int64)
        plan = SmallFieldCopyPlan(allow_pinned_src=True)
        for value in (3, 5):
            host[0] = value
            self.assertTrue(plan([d0, d1], [src, host]))
            torch.cuda.synchronize()
            self.assertEqual((int(d1.item()), d0.tolist()), (value, src.tolist()))
        d1.fill_(-1)
        self.assertFalse(SmallFieldCopyPlan()([d0, d1], [src, host]))
        pageable = torch.ones(1, dtype=torch.int64)
        self.assertFalse(
            SmallFieldCopyPlan(allow_pinned_src=True)([d0, d1], [src, pageable])
        )
        # The warmed plan must refuse it too: pinned and pageable host tensors
        # both report device -1, so the fast path has to re-check is_pinned.
        self.assertFalse(plan([d0, d1], [src, pageable]))
        self.assertEqual(int(d1.item()), -1)
        host[0] = 7
        self.assertTrue(plan([d0, d1], [src, host]))
        torch.cuda.synchronize()
        self.assertEqual(int(d1.item()), 7)

    @unittest.skipIf(torch.version.cuda is None, "cached_small_field_copy is CUDA-only")
    def test_cached_plan_revalidates_destination_flags(self):
        """A destination reappearing at a cached address as a neg/conj view or
        with requires_grad is refused, as is a conj source on a warmed plan:
        the raw-storage copy would ignore those view flags."""
        cached = small_field_copy_module.cached_small_field_copy
        dst = torch.zeros(16, dtype=torch.float32, device="cuda")
        src = torch.ones(16, dtype=torch.float32, device="cuda")
        self.assertTrue(cached([dst], [src]))
        self.assertFalse(cached([torch.ops.aten._neg_view(dst)], [src]))
        self.assertFalse(cached([dst.detach().requires_grad_(True)], [src]))

        cdst = torch.zeros(16, dtype=torch.complex64, device="cuda")
        csrc = torch.ones(16, dtype=torch.complex64, device="cuda")
        self.assertTrue(cached([cdst], [csrc]))
        self.assertFalse(cached([torch.ops.aten._conj(cdst)], [csrc]))

        plan = SmallFieldCopyPlan()
        self.assertTrue(plan([cdst], [csrc]))
        self.assertFalse(plan([cdst], [torch.ops.aten._conj(csrc)]))
        # Width-cast fields get the same refusal on a fresh plan.
        idst = torch.zeros(16, dtype=torch.int32, device="cuda")
        isrc = torch.ones(16, dtype=torch.int64, device="cuda")
        self.assertFalse(SmallFieldCopyPlan()([idst], [torch.ops.aten._neg_view(isrc)]))

    def test_vec_launch_matches_default_bytes(self):
        """The vectorized launch writes the same bytes as the default one, including
        misaligned, strided and width-cast fields, and leaves row padding untouched."""
        gen = torch.Generator(device="cuda").manual_seed(0)

        def field(dtype, rows, cols, src_pad, dst_pad, offset, cast):
            size = torch.empty((), dtype=dtype).element_size()
            numel = offset + rows * (cols + src_pad)
            src = torch.randint(
                0, 256, (numel * size,), device="cuda", dtype=torch.uint8, generator=gen
            ).view(dtype)[offset:]
            src = src.view(rows, cols + src_pad)[:, :cols]
            dst_dtype = (
                {torch.int32: torch.int64, torch.int64: torch.int32}.get(dtype)
                if cast
                else dtype
            )
            backing = torch.randint(
                0,
                256,
                ((rows * (cols + dst_pad) + offset) * 8,),
                device="cuda",
                dtype=torch.uint8,
                generator=gen,
            )
            return src, backing, dst_dtype, offset

        def views(backing, dst_dtype, offset, rows, cols, dst_pad):
            numel = rows * (cols + dst_pad) + offset
            flat = backing[
                : numel * torch.empty((), dtype=dst_dtype).element_size()
            ].view(dst_dtype)
            dst = flat[offset:].view(rows, cols + dst_pad)[:, :cols]
            return dst if rows > 1 else dst.reshape(cols)

        cases = [
            # (dtype, rows, cols, src_pad, dst_pad, offset, cast)
            [
                (torch.bfloat16, 56, 4096, 0, 0, 0, False),
                (torch.int64, 1, 8, 0, 0, 0, False),
                (torch.int32, 1, 8, 0, 0, 0, True),
                (torch.int32, 1, 9, 0, 0, 0, False),
                (torch.int64, 1, 56, 0, 0, 0, False),
                (torch.int64, 3, 8, 0, 0, 0, False),
            ],
            [
                (torch.bfloat16, 8, 4096, 0, 0, 1, False),
                (torch.float32, 8, 1, 0, 0, 0, False),
                (torch.int64, 1, 64, 0, 0, 1, True),
                (torch.uint8, 5, 33, 3, 7, 0, False),
            ],
            [
                (torch.bfloat16, 7, 4096, 8, 16, 0, False),
                (torch.float16, 4, 24, 8, 8, 0, False),
                (torch.float64, 3, 2, 2, 0, 0, False),
                (torch.int16, 2, 16, 0, 8, 0, False),
                (torch.bool, 1, 100, 0, 0, 0, False),
                (torch.int32, 2, 6, 2, 2, 0, True),
            ],
            [
                (torch.bfloat16, 512, 4096, 0, 0, 0, False),
                (torch.int8, 1, 1, 0, 0, 0, False),
            ],
        ]
        for case in cases:
            with self.subTest(case=case):
                built = [(spec, field(*spec)) for spec in case]
                outs = []
                for vec in (False, True):
                    dsts, srcs, backings = [], [], []
                    for (dtype, rows, cols, _, dst_pad, _, _), (
                        src,
                        backing,
                        dst_dtype,
                        offset,
                    ) in built:
                        b = backing.clone()
                        dsts.append(views(b, dst_dtype, offset, rows, cols, dst_pad))
                        srcs.append(src if rows > 1 else src.reshape(cols))
                        backings.append(b)
                    with mock.patch.object(small_field_copy_module, "_VEC", vec):
                        plan = SmallFieldCopyPlan()
                        self.assertTrue(plan(dsts, srcs))
                        self.assertTrue(plan(dsts, srcs))
                    outs.append(backings)
                for ref, got in zip(*outs):
                    self.assertTrue(torch.equal(ref, got))

    def test_vec_launch_refusals_and_graph_replay(self):
        with mock.patch.object(small_field_copy_module, "_VEC", True):
            x = torch.arange(17, device="cuda")
            y = torch.full_like(x, -1)
            self.assertFalse(SmallFieldCopyPlan()([x[1:], y[:16]], [x[:-1], x[:16]]))
            self.assertFalse(SmallFieldCopyPlan()([x, y], [y, x]))
            self.assertTrue(torch.equal(x, torch.arange(17, device="cuda")))
            self.assertTrue(bool((y == -1).all()))
            src = torch.randn(56, 4096, device="cuda").bfloat16()
            idx = torch.arange(8, device="cuda", dtype=torch.int32)
            dst = torch.empty_like(src)
            dst_idx = torch.empty(8, device="cuda", dtype=torch.int64)
            plan = SmallFieldCopyPlan()
            self.assertTrue(plan([dst, dst_idx], [src, idx]))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self.assertTrue(plan([dst, dst_idx], [src, idx]))
            for _ in range(3):
                src.add_(1)
                idx.add_(3)
                graph.replay()
                self.assertTrue(
                    torch.equal(dst.view(torch.int16), src.view(torch.int16))
                )
                self.assertTrue(torch.equal(dst_idx, idx.long()))


if __name__ == "__main__":
    unittest.main()
