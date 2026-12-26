"""CPU tests for NPU collective dim-0 sharding helpers (stdlib only)."""

from __future__ import annotations

import gc
import importlib.util
import os
import unittest
import weakref
from pathlib import Path
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

try:
    import torch
except ModuleNotFoundError:
    torch = None

if torch is None:
    CustomTestCase = unittest.TestCase
else:
    from sglang.test.test_utils import CustomTestCase

MODULE_PATH = (
    Path(__file__).resolve().parents[4]
    / "python"
    / "sglang"
    / "srt"
    / "distributed"
    / "npu_collective_sharding.py"
)
ENVIRON_PATH = MODULE_PATH.parent.parent / "environ.py"
environ_spec = importlib.util.spec_from_file_location(
    "npu_budget_environ_under_test", ENVIRON_PATH
)
environ = importlib.util.module_from_spec(environ_spec)
environ_spec.loader.exec_module(environ)

spec = importlib.util.spec_from_file_location(
    "npu_collective_sharding_under_test", MODULE_PATH
)
shard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shard)

MiB = 1024 * 1024
LIMIT_24MIB = 24 * MiB
ROW_BYTES_BF16_6144 = 6144 * 2


class FakeTensor:
    """Minimal row-backed tensor for in-place slice tests."""

    def __init__(
        self,
        shape,
        rows=None,
        elem_size=2,
        contiguous=True,
        fill=1,
        dtype="bf16",
        device="npu",
    ):
        self.shape = tuple(shape)
        self._elem_size = elem_size
        self._contiguous = contiguous
        self.dtype = dtype
        self.device = device
        if rows is None:
            # One representative cell per row; slices share these mutable cells.
            self._rows = [[fill] for _ in range(self.shape[0] if self.shape else 0)]
        else:
            self._rows = rows

    def dim(self):
        return len(self.shape)

    def numel(self):
        total = 1
        for dim in self.shape:
            total *= dim
        return total

    def element_size(self):
        return self._elem_size

    @property
    def nbytes(self):
        return self.numel() * self._elem_size

    def is_contiguous(self):
        return self._contiguous

    def contiguous(self):
        if self._contiguous:
            return self
        return FakeTensor(
            self.shape,
            rows=[[row[0]] for row in self._rows],
            elem_size=self._elem_size,
            contiguous=True,
            dtype=self.dtype,
            device=self.device,
        )

    def new_empty(self, shape):
        return FakeTensor(
            shape,
            elem_size=self._elem_size,
            fill=0,
            dtype=self.dtype,
            device=self.device,
        )

    def copy_(self, source):
        assert self.shape == source.shape
        for dst_row, src_row in zip(self._rows, source._rows):
            dst_row[0] = src_row[0]
        return self

    def __getitem__(self, key):
        if not isinstance(key, slice):
            raise NotImplementedError("only dim-0 slices are supported")
        start, stop, step = key.indices(self.shape[0])
        if step != 1:
            raise NotImplementedError("step slicing is not supported")
        return FakeTensor(
            (stop - start, *self.shape[1:]),
            rows=self._rows[start:stop],
            elem_size=self._elem_size,
            contiguous=self._contiguous,
            dtype=self.dtype,
            device=self.device,
        )


class FakeWork:
    def __init__(self, chunk, world_size, *, success=True):
        # Hold chunk weakly so lifetime assertions test ChainedWork alone.
        self._chunk_ref = weakref.ref(chunk)
        self.world_size = world_size
        self.wait_count = 0
        self._completed = False
        self._success = success

    def _complete(self):
        if self._completed:
            return
        self._completed = True
        chunk = self._chunk_ref()
        if self._success and chunk is not None:
            for row in chunk._rows:
                row[0] *= self.world_size

    def wait(self):
        self.wait_count += 1
        self._complete()

    def is_completed(self):
        return self._completed

    def is_success(self):
        return self._completed and self._success


class MockAllReduce:
    def __init__(self, world_size=8, *, success=True):
        self.world_size = world_size
        self.success = success
        self.calls = []
        self.works = []
        self.contiguity = []

    def __call__(self, chunk, async_op=False):
        self.calls.append((tuple(chunk.shape), async_op, chunk))
        self.contiguity.append(chunk.is_contiguous())
        if async_op:
            work = FakeWork(chunk, self.world_size, success=self.success)
            self.works.append(work)
            return work
        for row in chunk._rows:
            row[0] *= self.world_size
        return None


class TestParseByteSize(CustomTestCase):
    def test_disabled_values(self):
        for value in (None, "", "   ", 0, "0", "0MiB"):
            self.assertEqual(environ.parse_byte_size(value, "TEST"), 0)

    def test_plain_bytes_and_binary_suffixes(self):
        self.assertEqual(environ.parse_byte_size("25165824", "TEST"), 25165824)
        self.assertEqual(environ.parse_byte_size(25165824, "TEST"), 25165824)
        self.assertEqual(environ.parse_byte_size("24MiB", "TEST"), LIMIT_24MIB)
        self.assertEqual(environ.parse_byte_size("24mib", "TEST"), LIMIT_24MIB)
        self.assertEqual(environ.parse_byte_size("24 MB", "TEST"), LIMIT_24MIB)
        self.assertEqual(environ.parse_byte_size("1GiB", "TEST"), 1024 * MiB)
        self.assertEqual(environ.parse_byte_size("12.5MiB", "TEST"), int(12.5 * MiB))

    def test_invalid_values_raise(self):
        for value in ("-1", "-1MiB", "abc", "24TB", "1.2.3MiB"):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    environ.parse_byte_size(value, "TEST")

    def test_registered_budgets_default_off(self):
        for name in (
            "SGLANG_NPU_ALLREDUCE_MAX_BYTES",
            "SGLANG_NPU_ALLGATHER_MAX_BYTES",
        ):
            with self.subTest(name=name), patch.dict(os.environ):
                field = getattr(environ.envs, name)
                field.clear()
                self.assertEqual(field.get(), 0)
                with field.override("2MiB"):
                    self.assertEqual(field.get(), 2 * MiB)
                with field.override("invalid"):
                    with self.assertRaisesRegex(ValueError, name):
                        field.get()

    def test_registered_budgets_validate_at_startup(self):
        for name in (
            "SGLANG_NPU_ALLREDUCE_MAX_BYTES",
            "SGLANG_NPU_ALLGATHER_MAX_BYTES",
        ):
            field = getattr(environ.envs, name)
            with self.subTest(name=name), patch.dict(os.environ, clear=True):
                with field.override("24MBB"):
                    with self.assertRaisesRegex(ValueError, name):
                        environ.validate_env_values()

    def test_byte_budget_parsing_is_cached_per_raw_value(self):
        field = environ.envs.SGLANG_NPU_ALLREDUCE_MAX_BYTES
        with patch.dict(os.environ, clear=True), field.override("18MiB"):
            with patch.object(
                environ, "parse_byte_size", wraps=environ.parse_byte_size
            ) as parser:
                self.assertEqual(field.get(), 18 * MiB)
                self.assertEqual(field.get(), 18 * MiB)
                self.assertEqual(parser.call_count, 1)
            with field.override("19MiB"):
                self.assertEqual(field.get(), 19 * MiB)


class TestPlanDim0Chunks(CustomTestCase):
    def test_small_tensor_is_not_split(self):
        # [2048, 6144] bf16 is exactly 24 MiB.
        self.assertIsNone(
            shard.plan_dim0_chunks((2048, 6144), 2, LIMIT_24MIB)
        )
        self.assertIsNone(
            shard.plan_dim0_chunks((2047, 6144), 2, LIMIT_24MIB)
        )

    def test_96mib_splits_into_four_24mib_chunks(self):
        self.assertEqual(
            shard.plan_dim0_chunks((8192, 6144), 2, LIMIT_24MIB),
            [(0, 2048), (2048, 4096), (4096, 6144), (6144, 8192)],
        )

    def test_48mib_splits_into_two_chunks(self):
        self.assertEqual(
            shard.plan_dim0_chunks((4096, 6144), 2, LIMIT_24MIB),
            [(0, 2048), (2048, 4096)],
        )

    def test_remainder_rows(self):
        self.assertEqual(
            shard.plan_dim0_chunks((5000, 6144), 2, LIMIT_24MIB),
            [(0, 2048), (2048, 4096), (4096, 5000)],
        )
        self.assertEqual(
            shard.plan_dim0_chunks((2049, 6144), 2, LIMIT_24MIB),
            [(0, 2048), (2048, 2049)],
        )

    def test_disabled_or_row_larger_than_limit_falls_back(self):
        self.assertIsNone(shard.plan_dim0_chunks((8192, 6144), 2, 0))
        self.assertIsNone(shard.plan_dim0_chunks((10, 6144), 2, 4096))
        self.assertIsNone(shard.plan_dim0_chunks((8192, 6144), 2, 12287))

    def test_unsupported_shapes_or_layout_fall_back(self):
        self.assertIsNone(shard.plan_dim0_chunks((), 2, LIMIT_24MIB))
        self.assertIsNone(shard.plan_dim0_chunks((0, 6144), 2, LIMIT_24MIB))
        # row_bytes=10 is not 16-byte aligned.
        self.assertIsNone(shard.plan_dim0_chunks((100, 5), 2, 64))


class FakeGatherWork:
    def __init__(self, out, inp, world_size, tag_stride, *, success=True):
        # Hold buffers weakly so lifetime assertions test ChainedWork alone.
        self._out_ref = weakref.ref(out)
        self._inp_ref = weakref.ref(inp)
        self.world_size = world_size
        self.tag_stride = tag_stride
        self.wait_count = 0
        self._completed = False
        self._success = success

    def _complete(self):
        if self._completed:
            return
        self._completed = True
        out = self._out_ref()
        inp = self._inp_ref()
        if self._success and out is not None and inp is not None:
            rows = inp.shape[0]
            for rank in range(self.world_size):
                for row in range(rows):
                    out._rows[rank * rows + row][0] = (
                        inp._rows[row][0] + self.tag_stride * rank
                    )

    def wait(self):
        self.wait_count += 1
        self._complete()

    def is_completed(self):
        return self._completed

    def is_success(self):
        return self._completed and self._success


class MockAllGather:
    def __init__(self, world_size=8, tag_stride=1000):
        self.world_size = world_size
        self.tag_stride = tag_stride
        self.calls = []
        self.contiguity = []

    def __call__(self, out, inp):
        self.calls.append((tuple(out.shape), tuple(inp.shape), out, inp))
        self.contiguity.append((out.is_contiguous(), inp.is_contiguous()))
        rows = inp.shape[0]
        for rank in range(self.world_size):
            for row in range(rows):
                out._rows[rank * rows + row][0] = (
                    inp._rows[row][0] + self.tag_stride * rank
                )


class MockAsyncAllGather:
    def __init__(self, world_size=8, tag_stride=1000, *, success=True):
        self.world_size = world_size
        self.tag_stride = tag_stride
        self.success = success
        self.calls = []
        self.works = []
        self.contiguity = []

    def __call__(self, out, inp, async_op=False):
        self.calls.append((tuple(out.shape), tuple(inp.shape), out, inp))
        self.contiguity.append((out.is_contiguous(), inp.is_contiguous()))
        if async_op:
            work = FakeGatherWork(
                out,
                inp,
                self.world_size,
                self.tag_stride,
                success=self.success,
            )
            self.works.append(work)
            return work
        rows = inp.shape[0]
        for rank in range(self.world_size):
            for row in range(rows):
                out._rows[rank * rows + row][0] = (
                    inp._rows[row][0] + self.tag_stride * rank
                )
        return None


class TestShardedAllReduceDim0(CustomTestCase):
    def _assert_all_scaled(self, tensor, scale):
        for row in tensor._rows:
            self.assertEqual(row[0], scale)

    def test_below_threshold_single_call(self):
        tensor = FakeTensor((2048, 6144))
        mock = MockAllReduce()
        result = shard.sharded_all_reduce_dim0(
            tensor, max_bytes=LIMIT_24MIB, all_reduce_fn=mock, async_op=False
        )
        self.assertIsNone(result)
        self.assertEqual(len(mock.calls), 1)
        self.assertEqual(mock.calls[0][0], (2048, 6144))
        self.assertFalse(mock.calls[0][1])
        self._assert_all_scaled(tensor, 8)

    def test_96mib_sync_splits_and_sums_all_rows(self):
        tensor = FakeTensor((8192, 6144))
        mock = MockAllReduce()
        result = shard.sharded_all_reduce_dim0(
            tensor, max_bytes=LIMIT_24MIB, all_reduce_fn=mock, async_op=False
        )
        self.assertIsNone(result)
        self.assertEqual(
            [shape for shape, _, _ in mock.calls],
            [(2048, 6144)] * 4,
        )
        self.assertTrue(all(not async_flag for _, async_flag, _ in mock.calls))
        self._assert_all_scaled(tensor, 8)

    def test_remainder_rows_sync(self):
        tensor = FakeTensor((5000, 6144))
        mock = MockAllReduce()
        result = shard.sharded_all_reduce_dim0(
            tensor, max_bytes=LIMIT_24MIB, all_reduce_fn=mock, async_op=False
        )
        self.assertIsNone(result)
        self.assertEqual(
            [shape for shape, _, _ in mock.calls],
            [(2048, 6144), (2048, 6144), (904, 6144)],
        )
        self._assert_all_scaled(tensor, 8)

    def test_row_larger_than_limit_falls_back_to_single_call(self):
        tensor = FakeTensor((10, 6144))
        mock = MockAllReduce()
        shard.sharded_all_reduce_dim0(
            tensor, max_bytes=4096, all_reduce_fn=mock, async_op=False
        )
        self.assertEqual([shape for shape, _, _ in mock.calls], [(10, 6144)])
        self._assert_all_scaled(tensor, 8)

    def test_non_contiguous_splits_uniformly_and_empty_falls_back(self):
        rank0 = FakeTensor(
            (8192, 6144), rows=[[i + 1] for i in range(8192)], contiguous=False
        )
        rank1 = FakeTensor(
            (8192, 6144), rows=[[i + 1] for i in range(8192)], contiguous=True
        )
        mock0 = MockAllReduce()
        mock1 = MockAllReduce()
        shard.sharded_all_reduce_dim0(
            rank0, max_bytes=LIMIT_24MIB, all_reduce_fn=mock0, async_op=False
        )
        shard.sharded_all_reduce_dim0(
            rank1, max_bytes=LIMIT_24MIB, all_reduce_fn=mock1, async_op=False
        )
        self.assertEqual(
            [shape for shape, _, _ in mock0.calls],
            [shape for shape, _, _ in mock1.calls],
        )
        self.assertEqual(len(mock0.calls), 4)
        self.assertTrue(all(mock0.contiguity))
        self.assertTrue(all(mock1.contiguity))
        # Contiguous rank stays zero-copy.
        for idx, (_, _, chunk) in enumerate(mock1.calls):
            self.assertIs(chunk._rows[0], rank1._rows[idx * 2048])
        # Non-contiguous rank copies exact reduced values back.
        for i in range(8192):
            self.assertEqual(rank0._rows[i][0], (i + 1) * 8)
            self.assertEqual(rank1._rows[i][0], (i + 1) * 8)

        empty = FakeTensor((0, 6144))
        mock = MockAllReduce()
        shard.sharded_all_reduce_dim0(
            empty, max_bytes=LIMIT_24MIB, all_reduce_fn=mock, async_op=False
        )
        # Empty tensor still goes through the original single-call path.
        self.assertEqual(len(mock.calls), 1)

    def test_async_mixed_contiguity_wait_idempotent_and_lifetime(self):
        rank0 = FakeTensor(
            (8192, 6144), rows=[[i + 1] for i in range(8192)], contiguous=False
        )
        rank1 = FakeTensor(
            (8192, 6144), rows=[[i + 1] for i in range(8192)], contiguous=True
        )
        mock0 = MockAllReduce()
        mock1 = MockAllReduce()
        w0 = shard.sharded_all_reduce_dim0(
            rank0, max_bytes=LIMIT_24MIB, all_reduce_fn=mock0, async_op=True
        )
        w1 = shard.sharded_all_reduce_dim0(
            rank1, max_bytes=LIMIT_24MIB, all_reduce_fn=mock1, async_op=True
        )
        self.assertEqual(
            [shape for shape, _, _ in mock0.calls],
            [shape for shape, _, _ in mock1.calls],
        )
        self.assertTrue(all(mock0.contiguity))
        buf_refs = [weakref.ref(chunk) for _, _, chunk in mock0.calls]
        # Drop test-side references; ChainedWork must keep buffers alive.
        mock0.calls.clear()
        gc.collect()
        self.assertTrue(all(ref() is not None for ref in buf_refs))
        self.assertEqual(rank0._rows[0][0], 1)

        w0.wait()
        w1.wait()
        gc.collect()
        self.assertTrue(all(ref() is None for ref in buf_refs))
        for i in range(8192):
            self.assertEqual(rank0._rows[i][0], (i + 1) * 8)
            self.assertEqual(rank1._rows[i][0], (i + 1) * 8)

        # Repeated wait() must not overwrite caller mutations.
        rank0._rows[0][0] = 99999
        w0.wait()
        self.assertEqual(rank0._rows[0][0], 99999)

    def test_async_non_contiguous_is_completed_polling_and_failure(self):
        tensor = FakeTensor((8192, 6144), contiguous=False)
        mock = MockAllReduce()
        work = shard.sharded_all_reduce_dim0(
            tensor, max_bytes=LIMIT_24MIB, all_reduce_fn=mock, async_op=True
        )
        self.assertFalse(work.is_completed())
        self.assertEqual(tensor._rows[0][0], 1)
        for item in mock.works:
            item._complete()
        self.assertTrue(work.is_completed())
        self.assertTrue(work.is_success())
        self._assert_all_scaled(tensor, 8)
        tensor._rows[0][0] = 777
        work.wait()
        self.assertEqual(tensor._rows[0][0], 777)

        failed_tensor = FakeTensor((8192, 6144), contiguous=False)
        failed_mock = MockAllReduce(success=False)
        failed_work = shard.sharded_all_reduce_dim0(
            failed_tensor,
            max_bytes=LIMIT_24MIB,
            all_reduce_fn=failed_mock,
            async_op=True,
        )
        for item in failed_mock.works:
            item._complete()
        self.assertTrue(failed_work.is_completed())
        self.assertFalse(failed_work.is_success())
        self._assert_all_scaled(failed_tensor, 1)

    def test_async_op_true_returns_chained_work(self):
        tensor = FakeTensor((8192, 6144))
        mock = MockAllReduce()
        work = shard.sharded_all_reduce_dim0(
            tensor, max_bytes=LIMIT_24MIB, all_reduce_fn=mock, async_op=True
        )
        self.assertIsInstance(work, shard.ChainedWork)
        self.assertEqual(len(work), 4)
        self.assertTrue(all(async_flag for _, async_flag, _ in mock.calls))
        # In-place update happens only when the returned work is waited.
        self._assert_all_scaled(tensor, 1)
        work.wait()
        self.assertEqual([w.wait_count for w in mock.works], [1, 1, 1, 1])
        self.assertTrue(work.is_completed())
        self.assertTrue(work.is_success())
        self._assert_all_scaled(tensor, 8)

    def test_async_op_true_below_threshold_preserves_original_work(self):
        tensor = FakeTensor((2048, 6144))
        mock = MockAllReduce()
        work = shard.sharded_all_reduce_dim0(
            tensor, max_bytes=LIMIT_24MIB, all_reduce_fn=mock, async_op=True
        )
        self.assertIs(mock.works[0], work)
        self.assertEqual(len(mock.calls), 1)
        self._assert_all_scaled(tensor, 1)
        work.wait()
        self._assert_all_scaled(tensor, 8)


class TestShardedAllGatherDim0(CustomTestCase):
    def _input(self, rows, width=6144):
        return FakeTensor(
            (rows, width),
            rows=[[row + 1] for row in range(rows)],
        )

    def _assert_gathered(self, output, rows, world_size=8, tag_stride=1000):
        for rank in range(world_size):
            for row in range(rows):
                self.assertEqual(
                    output._rows[rank * rows + row][0],
                    (row + 1) + tag_stride * rank,
                )

    def test_plan_requires_matching_output_shape(self):
        self.assertEqual(
            shard.plan_all_gather_chunks(
                (8192, 6144),
                (65536, 6144),
                2,
                LIMIT_24MIB,
                world_size=8,
            ),
            [(0, 2048), (2048, 4096), (4096, 6144), (6144, 8192)],
        )
        self.assertIsNone(
            shard.plan_all_gather_chunks(
                (8192, 6144),
                (8192, 6144),
                2,
                LIMIT_24MIB,
                world_size=8,
            )
        )
        self.assertIsNone(
            shard.plan_all_gather_chunks(
                (8192, 6144),
                (65536, 6144),
                2,
                LIMIT_24MIB,
                world_size=1,
            )
        )
        # Alignment fallback for a narrow, non-16B row.
        self.assertIsNone(
            shard.plan_all_gather_chunks(
                (100, 5), (800, 5), 2, 64, world_size=8
            )
        )

    def test_below_threshold_single_gather(self):
        inp = self._input(2048)
        out = FakeTensor((8 * 2048, 6144))
        mock = MockAllGather()
        shard.sharded_all_gather_dim0(
            out,
            inp,
            max_bytes=LIMIT_24MIB,
            world_size=8,
            all_gather_fn=mock,
        )
        self.assertEqual(len(mock.calls), 1)
        self.assertEqual(mock.calls[0][0], (8 * 2048, 6144))
        self._assert_gathered(out, 2048)

    def test_96mib_input_chunks_and_writes_output_slices(self):
        inp = self._input(8192)
        out = FakeTensor((8 * 8192, 6144))
        mock = MockAllGather()
        shard.sharded_all_gather_dim0(
            out,
            inp,
            max_bytes=LIMIT_24MIB,
            world_size=8,
            all_gather_fn=mock,
        )
        self.assertEqual(
            [(o_shape, i_shape) for o_shape, i_shape, _, _ in mock.calls],
            [((8 * 2048, 6144), (2048, 6144))] * 4,
        )
        self._assert_gathered(out, 8192)

    def test_remainder_rows_gather_correctly(self):
        inp = self._input(5000)
        out = FakeTensor((8 * 5000, 6144))
        mock = MockAllGather()
        shard.sharded_all_gather_dim0(
            out,
            inp,
            max_bytes=LIMIT_24MIB,
            world_size=8,
            all_gather_fn=mock,
        )
        self.assertEqual(
            [(o_shape, i_shape) for o_shape, i_shape, _, _ in mock.calls],
            [
                ((8 * 2048, 6144), (2048, 6144)),
                ((8 * 2048, 6144), (2048, 6144)),
                ((8 * 904, 6144), (904, 6144)),
            ],
        )
        self._assert_gathered(out, 5000)

    def test_incompatible_output_metadata_falls_back_to_one_gather(self):
        inp = self._input(8192)
        for overrides in (
            {"dtype": "fp32"},
            {"device": "cpu"},
            {"elem_size": 4},
        ):
            with self.subTest(overrides=overrides):
                out = FakeTensor((8 * 8192, 6144), **overrides)
                mock = MockAllGather()
                shard.sharded_all_gather_dim0(
                    out,
                    inp,
                    max_bytes=LIMIT_24MIB,
                    world_size=8,
                    all_gather_fn=mock,
                )
                self.assertEqual(len(mock.calls), 1)
                self.assertEqual(mock.calls[0][0], (8 * 8192, 6144))
                self.assertIs(mock.calls[0][2], out)
                self.assertIs(mock.calls[0][3], inp)
                self._assert_gathered(out, 8192)

    def test_fallbacks_and_mixed_contiguity_sync(self):
        inp = self._input(8192)
        out = FakeTensor((8 * 8192, 6144))
        mock = MockAllGather()
        shard.sharded_all_gather_dim0(
            out, inp, max_bytes=4096, world_size=8, all_gather_fn=mock
        )
        self.assertEqual(len(mock.calls), 1)

        baseline_mock = MockAllGather()
        baseline_out = FakeTensor((8 * 5000, 6144))
        shard.sharded_all_gather_dim0(
            baseline_out,
            self._input(5000),
            max_bytes=LIMIT_24MIB,
            world_size=8,
            all_gather_fn=baseline_mock,
        )
        expected_shapes = [
            (o_shape, i_shape) for o_shape, i_shape, _, _ in baseline_mock.calls
        ]
        for in_c, out_c in ((False, True), (True, False), (False, False)):
            with self.subTest(in_contiguous=in_c, out_contiguous=out_c):
                inp_t = FakeTensor(
                    (5000, 6144),
                    rows=[[row + 1] for row in range(5000)],
                    contiguous=in_c,
                )
                out_t = FakeTensor(
                    (8 * 5000, 6144),
                    rows=[[0] for _ in range(8 * 5000)],
                    contiguous=out_c,
                )
                mock = MockAllGather()
                shard.sharded_all_gather_dim0(
                    out_t,
                    inp_t,
                    max_bytes=LIMIT_24MIB,
                    world_size=8,
                    all_gather_fn=mock,
                )
                self.assertEqual(
                    [(o_s, i_s) for o_s, i_s, _, _ in mock.calls],
                    expected_shapes,
                )
                self.assertTrue(all(o and i for o, i in mock.contiguity))
                self._assert_gathered(out_t, 5000)

    def test_async_all_gather_mixed_contiguity_and_passthrough(self):
        inp_small = self._input(2048)
        out_small = FakeTensor((8 * 2048, 6144), fill=0)
        mock_small = MockAsyncAllGather()
        small_work = shard.sharded_all_gather_dim0(
            out_small,
            inp_small,
            max_bytes=LIMIT_24MIB,
            world_size=8,
            all_gather_fn=mock_small,
            async_op=True,
        )
        self.assertIs(small_work, mock_small.works[0])
        small_work.wait()
        self._assert_gathered(out_small, 2048)

        inp_nc = FakeTensor(
            (5000, 6144),
            rows=[[row + 1] for row in range(5000)],
            contiguous=False,
        )
        out_nc = FakeTensor(
            (8 * 5000, 6144),
            rows=[[0] for _ in range(8 * 5000)],
            contiguous=False,
        )
        mock = MockAsyncAllGather()
        work = shard.sharded_all_gather_dim0(
            out_nc,
            inp_nc,
            max_bytes=LIMIT_24MIB,
            world_size=8,
            all_gather_fn=mock,
            async_op=True,
        )
        self.assertIsInstance(work, shard.ChainedWork)
        self.assertEqual(len(work), 3)
        self.assertTrue(all(o and i for o, i in mock.contiguity))
        buf_refs = [weakref.ref(out_buf) for _, _, out_buf, _ in mock.calls]
        buf_refs += [weakref.ref(in_buf) for _, _, _, in_buf in mock.calls]
        mock.calls.clear()
        gc.collect()
        self.assertTrue(all(ref() is not None for ref in buf_refs))
        self.assertEqual(out_nc._rows[0][0], 0)
        self.assertFalse(work.is_completed())

        for item in mock.works:
            item._complete()
        self.assertTrue(work.is_completed())
        self.assertTrue(work.is_success())
        gc.collect()
        self.assertTrue(all(ref() is None for ref in buf_refs))
        self._assert_gathered(out_nc, 5000)

        out_nc._rows[0][0] = 424242
        work.wait()
        self.assertEqual(out_nc._rows[0][0], 424242)


if __name__ == "__main__":
    unittest.main()
