# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Held-row prefixes in `alloc_for_extend` and `write_cache_indices`.

A request that already holds its req_to_token row passes its prefix as an int32
view of that row marked in place. The writer (the Triton kernel, or the
per-request fallback) leaves that prefix as it is and writes only the extend
tokens. Row contents, returned indices and paged `last_loc` must equal the
copy-based path. A step that fails after the token take gives the taken slots back."""

import unittest
from array import array
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.mem_cache.allocation import (
    _HELD_LAST_LOC_MAX_PER_ROW,
    _prefix_last_locs,
    alloc_for_extend,
    write_cache_indices,
)
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.runtime_context import get_context
from sglang.srt.utils import get_device
from sglang.srt.utils.device import get_device_module
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
    register_xpu_ci,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-b", runner_config="1-gpu-small-amd")
register_xpu_ci(est_time=35, suite="extra-test-1-gpu-xpu")

# Devices whose Triton writer these cases cover; the CPU cases run without one.
_ACCEL_DEVICES = ("cuda", "xpu")


def _accelerator():
    # get_device() raises when the host has no accelerator.
    try:
        device = get_device()
    except RuntimeError:
        return None
    return device if device in _ACCEL_DEVICES else None


_ACCEL = _accelerator()
_HAS_ACCEL = _ACCEL is not None
# (device, attention backend): torch_native takes the per-request fallback
# writer, triton the kernel.
_WRITERS = [("cpu", "torch_native")] + (
    [(_ACCEL, "torch_native"), (_ACCEL, "triton")] if _HAS_ACCEL else []
)
_UNSET = -7  # every req_to_token slot no test writes


@unittest.skipUnless(_HAS_ACCEL, "needs a CUDA or XPU device")
class TestWriteReqToTokenInPlacePrefix(CustomTestCase):
    def test_null_prefix_pointer_keeps_row_and_writes_extend(self):
        from sglang.kernels.ops.memory.common import write_req_to_token_pool_triton

        device = _ACCEL
        max_context = 4096
        req_to_token = torch.full(
            (4, max_context), -7, dtype=torch.int32, device=device
        )
        # Row 2 already holds a 3000-token prefix (a resumed session chunk).
        held_prefix = torch.arange(10_000, 13_000, dtype=torch.int32, device=device)
        req_to_token[2, :3000] = held_prefix
        # Row 0 is a new request whose prefix comes from the tree.
        tree_prefix = torch.arange(500, 1700, dtype=torch.int64, device=device)

        req_pool_indices = torch.tensor([2, 0], dtype=torch.int64, device=device)
        pre_lens = torch.tensor([3000, 1200], dtype=torch.int64, device=device)
        extend_lens = torch.tensor([5, 37], dtype=torch.int64, device=device)
        seq_lens = pre_lens + extend_lens
        out_cache_loc = torch.arange(90_000, 90_042, dtype=torch.int64, device=device)
        prefix_pointers = torch.tensor(
            [0, tree_prefix.data_ptr()], dtype=torch.uint64, device=device
        )

        write_req_to_token_pool_triton[(2,)](
            req_to_token,
            req_pool_indices,
            prefix_pointers,
            pre_lens,
            seq_lens,
            extend_lens,
            out_cache_loc,
            req_to_token.shape[1],
        )
        get_device_module().synchronize()

        expected = torch.full_like(req_to_token, -7)
        expected[2, :3000] = held_prefix
        expected[2, 3000:3005] = out_cache_loc[:5].to(torch.int32)
        expected[0, :1200] = tree_prefix.to(torch.int32)
        expected[0, 1200:1237] = out_cache_loc[5:].to(torch.int32)
        torch.testing.assert_close(req_to_token, expected, rtol=0, atol=0)


@contextmanager
def _attention_backend(backend):
    override = get_context().override_server_args(attention_backend=backend, dcp_size=1)
    override.install()
    try:
        yield
    finally:
        override.restore()


class _FakeAllocator:
    state = None  # no recurrent state
    storage = None  # static pools

    def __init__(self, device, base, page_size):
        self.device = device
        self.base = base
        self.page_size = page_size
        self.last_locs = []

    def available_size(self):
        return 1 << 30

    def get_extend_allocation_demand(
        self, prefix_lens_cpu, seq_lens_cpu, *, conservative_num_tokens, shard_size
    ):
        return conservative_num_tokens

    def _slots(self, n):
        return torch.arange(
            self.base, self.base + n, dtype=torch.int64, device=self.device
        )

    def alloc(self, need_size):
        return self._slots(need_size)

    def alloc_extend(
        self,
        prefix_lens,
        prefix_lens_cpu,
        seq_lens,
        seq_lens_cpu,
        last_loc,
        extend_num_tokens,
        **kwargs,
    ):
        self.last_locs.append(last_loc.clone())
        return self._slots(extend_num_tokens)


class _FakeTreeCache:
    def __init__(self, allocator):
        self.page_size = allocator.page_size
        self.token_to_kv_pool_allocator = allocator
        self.req_to_token_pool = None

    def supports_prefix_sharing(self):
        return False

    def maybe_hand_to_session(self, req):
        pass

    def prefix_device_indices(self, req):
        return req.tree_prefix


def _pool(device, size=8):
    pool = ReqToTokenPool(
        size=size, row_width=64, device=device, enable_memory_saver=False
    )
    pool.req_to_token.fill_(_UNSET)
    return pool


def _held_req(pool, row, prefix, retained=()):
    """A request holding `row`, whose prefix (and any retained dLLM block)
    is already written there."""
    pool.free_slots.remove(row)
    n = len(prefix)
    pool.req_to_token[row, :n] = torch.tensor(prefix, dtype=torch.int32)
    pool.req_to_token[row, n : n + len(retained)] = torch.tensor(
        retained, dtype=torch.int32
    )
    return SimpleNamespace(
        rid=f"held{row}",
        tree_prefix=None,  # never read: the prefix comes from the row
        prefix_len=n,
        dllm_incomplete_ids=array("q", range(len(retained))),
        kv=ReqKvInfo(
            req_pool_idx=row,
            kv_committed_len=n,
            kv_allocated_len=max(n + len(retained), 1),
        ),
    )


def _new_req(rid, prefix, device):
    return SimpleNamespace(
        rid=rid,
        tree_prefix=torch.tensor(prefix, dtype=torch.int64, device=device),
        prefix_len=len(prefix),
        dllm_incomplete_ids=array("q"),
        kv=ReqKvInfo(),
    )


def _batch(pool, allocator, reqs, extend_lens, *, dllm=False):
    seq_lens_cpu = torch.tensor(
        [r.prefix_len + e for r, e in zip(reqs, extend_lens)], dtype=torch.int64
    )
    return SimpleNamespace(
        device=pool.device,
        reqs=reqs,
        req_to_token_pool=pool,
        token_to_kv_pool_allocator=allocator,
        tree_cache=_FakeTreeCache(allocator),
        hisparse_coordinator=None,
        prefix_lens=[r.prefix_len for r in reqs],
        extend_lens=list(extend_lens),
        seq_lens=seq_lens_cpu.to(pool.device),
        seq_lens_cpu=seq_lens_cpu,
        extend_num_tokens=sum(extend_lens),
        maybe_evict_swa=lambda: None,
        is_dllm=lambda: dllm,
    )


def _copy_based_last_loc(req_to_token, reqs):
    """`last_loc` as built before held prefixes became views: an int64 copy
    of each held row's prefix, the tree prefix otherwise, -1 when empty."""
    parts = []
    for r in reqs:
        if r.kv.holds_kv:
            t = req_to_token[r.kv.req_pool_idx][: r.prefix_len].to(torch.int64)
        elif r.prefix_len == 0:
            t = torch.empty((0,), dtype=torch.int64)
        else:
            t = r.tree_prefix
        parts.append(
            t[-1:].cpu() if len(t) > 0 else torch.full((1,), -1, dtype=torch.int64)
        )
    return torch.cat(parts)


class TestAllocForExtendHeldPrefix(CustomTestCase):
    def test_mixed_batch_keeps_held_prefix_and_writes_extends(self):
        for (device, backend), page_size in [(w, p) for w in _WRITERS for p in (1, 4)]:
            with self.subTest(device=device, backend=backend, page_size=page_size):
                with _attention_backend(backend):
                    self._check_mixed_batch(device, page_size)

    def _check_mixed_batch(self, device, page_size):
        pool = _pool(device)
        held = _held_req(pool, 1, [10, 11, 12, 13, 14, 15])
        tree = _new_req("tree", [20, 21, 22], device)
        empty = _new_req("empty", [], device)
        reqs = [held, tree, empty]
        before = pool.req_to_token.clone()
        expected_last_loc = _copy_based_last_loc(before, reqs)
        allocator = _FakeAllocator(device, base=900, page_size=page_size)

        out, _, rows_cpu = alloc_for_extend(_batch(pool, allocator, reqs, [3, 4, 2]))

        self.assertEqual(out.tolist(), list(range(900, 909)))
        rows = rows_cpu.tolist()
        self.assertEqual(rows[0], 1)
        expected = before.clone()
        expected[1, 6:9] = torch.tensor([900, 901, 902], dtype=torch.int32)
        expected[rows[1], :7] = torch.tensor(
            [20, 21, 22, 903, 904, 905, 906], dtype=torch.int32
        )
        expected[rows[2], :2] = torch.tensor([907, 908], dtype=torch.int32)
        self.assertTrue(torch.equal(pool.req_to_token, expected))
        if page_size > 1:
            (last_loc,) = allocator.last_locs
            self.assertEqual(last_loc.dtype, torch.int64)
            self.assertEqual(last_loc.tolist(), [15, 22, -1])
            self.assertTrue(torch.equal(last_loc.cpu(), expected_last_loc))
        else:
            self.assertEqual(allocator.last_locs, [])

    def test_dllm_paged_reuse_last_loc(self):
        for device, backend in _WRITERS:
            with self.subTest(device=device, backend=backend):
                with _attention_backend(backend):
                    pool = _pool(device)
                    held = _held_req(
                        pool, 1, [10, 11, 12, 13], retained=[100, 101, 102, 103]
                    )
                    tree = _new_req("tree", [20, 21, 22, 23], device)
                    before = pool.req_to_token.clone()
                    expected_last_loc = _copy_based_last_loc(before, [held, tree])
                    allocator = _FakeAllocator(device, base=500, page_size=4)

                    out, _, _ = alloc_for_extend(
                        _batch(pool, allocator, [held, tree], [4, 4], dllm=True)
                    )

                    self.assertEqual(
                        out.tolist(), [100, 101, 102, 103, 500, 501, 502, 503]
                    )
                    self.assertTrue(torch.equal(pool.req_to_token[1], before[1]))
                    (last_loc,) = allocator.last_locs
                    self.assertEqual(last_loc.dtype, torch.int64)
                    self.assertTrue(torch.equal(last_loc.cpu(), expected_last_loc))


class TestPrefixLastLocs(CustomTestCase):
    def test_matches_copy_based_including_empty_held_prefix(self):
        for device in ["cpu"] + ([_ACCEL] if _HAS_ACCEL else []):
            with self.subTest(device=device):
                pool = _pool(device)
                held = _held_req(pool, 1, [10, 11, 12, 13, 14, 15])
                held_empty = _held_req(pool, 2, [])
                tree = _new_req("tree", [20, 21, 22], device)
                empty = _new_req("empty", [], device)
                held_b = _held_req(pool, 3, [30, 31])
                reqs = [held, held_empty, tree, empty, held_b]
                allocator = _FakeAllocator(device, base=0, page_size=4)
                batch = _batch(pool, allocator, reqs, [1] * len(reqs))
                prefix_tensors = [
                    pool.req_to_token[r.kv.req_pool_idx, : r.prefix_len]
                    if r.kv.holds_kv
                    else (r.tree_prefix if r.prefix_len else torch.empty(0))
                    for r in reqs
                ]
                in_place = [r.kv.holds_kv for r in reqs]

                last_loc = torch.cat(_prefix_last_locs(batch, prefix_tensors, in_place))

                self.assertEqual(last_loc.dtype, torch.int64)
                self.assertEqual(last_loc.tolist(), [15, -1, 22, -1, 31])
                self.assertTrue(
                    torch.equal(
                        last_loc.cpu(), _copy_based_last_loc(pool.req_to_token, reqs)
                    )
                )

    def test_all_held_batch_is_int64(self):
        # With no tree or empty entry, torch.cat would not promote an int32
        # tail read off req_to_token.
        for device in ["cpu"] + ([_ACCEL] if _HAS_ACCEL else []):
            with self.subTest(device=device):
                pool = _pool(device)
                reqs = [_held_req(pool, 1, [10, 11]), _held_req(pool, 2, [40])]
                allocator = _FakeAllocator(device, base=0, page_size=4)
                batch = _batch(pool, allocator, reqs, [1, 1])
                prefix_tensors = [
                    pool.req_to_token[r.kv.req_pool_idx, : r.prefix_len] for r in reqs
                ]

                last_loc = torch.cat(
                    _prefix_last_locs(batch, prefix_tensors, [True, True])
                )

                self.assertEqual(last_loc.dtype, torch.int64)
                self.assertEqual(last_loc.tolist(), [11, 40])


class TestPrefixLastLocsHeldCounts(CustomTestCase):
    """Per-row tail reads (few held rows) and the batched gather (more) give
    the same last_loc and request table as the copy-based path."""

    _COUNTS = (
        1,
        _HELD_LAST_LOC_MAX_PER_ROW,
        _HELD_LAST_LOC_MAX_PER_ROW + 1,
        2 * _HELD_LAST_LOC_MAX_PER_ROW + 1,
    )

    def _mixed_reqs(self, pool, device, num_held, with_new):
        reqs = [
            _held_req(pool, row, [100 * row + k for k in range(1 + row % 5)])
            for row in range(1, num_held + 1)
        ]
        if with_new:
            reqs.insert(1, _new_req("tree", [20, 21, 22], device))
            reqs.insert(0, _new_req("empty", [], device))
        return reqs

    def test_last_loc_matches_copy_based(self):
        for device in ["cpu"] + ([_ACCEL] if _HAS_ACCEL else []):
            for num_held in self._COUNTS:
                for with_new in (False, True):
                    with self.subTest(
                        device=device, num_held=num_held, with_new=with_new
                    ):
                        pool = _pool(device, size=num_held + 4)
                        reqs = self._mixed_reqs(pool, device, num_held, with_new)
                        allocator = _FakeAllocator(device, base=0, page_size=16)
                        batch = _batch(pool, allocator, reqs, [1] * len(reqs))
                        prefix_tensors = [
                            pool.req_to_token[r.kv.req_pool_idx, : r.prefix_len]
                            if r.kv.holds_kv
                            else (r.tree_prefix if r.prefix_len else torch.empty(0))
                            for r in reqs
                        ]
                        in_place = [r.kv.holds_kv for r in reqs]

                        last_loc = torch.cat(
                            _prefix_last_locs(batch, prefix_tensors, in_place)
                        )

                        self.assertEqual(last_loc.dtype, torch.int64)
                        self.assertTrue(
                            torch.equal(
                                last_loc.cpu(),
                                _copy_based_last_loc(pool.req_to_token, reqs),
                            )
                        )

    def test_alloc_for_extend_table_matches_copy_based(self):
        for device, backend in _WRITERS:
            for num_held in self._COUNTS:
                with self.subTest(device=device, backend=backend, num_held=num_held):
                    with _attention_backend(backend):
                        pool = _pool(device, size=num_held + 4)
                        reqs = self._mixed_reqs(pool, device, num_held, True)
                        extend_lens = [2] * len(reqs)
                        before = pool.req_to_token.clone()
                        expected_last_loc = _copy_based_last_loc(before, reqs)
                        # alloc_for_extend gives new requests their rows.
                        was_held = [r.kv.holds_kv for r in reqs]
                        allocator = _FakeAllocator(device, base=900, page_size=16)

                        out, _, rows_cpu = alloc_for_extend(
                            _batch(pool, allocator, reqs, extend_lens)
                        )

                        (last_loc,) = allocator.last_locs
                        self.assertEqual(last_loc.dtype, torch.int64)
                        self.assertTrue(torch.equal(last_loc.cpu(), expected_last_loc))
                        expected = before.clone()
                        slot = 900
                        for r, held, row in zip(reqs, was_held, rows_cpu.tolist()):
                            n = r.prefix_len
                            if not held and n:
                                expected[row, :n] = r.tree_prefix.to(torch.int32)
                            expected[row, n : n + 2] = torch.tensor(
                                [slot, slot + 1], dtype=torch.int32
                            )
                            slot += 2
                        self.assertEqual(out.tolist(), list(range(900, slot)))
                        self.assertTrue(torch.equal(pool.req_to_token, expected))


class TestWriteCacheIndicesInPlace(CustomTestCase):
    def _write(self, pool, rows, prefix_lens, extend_lens, prefix_tensors, in_place):
        device = pool.device
        rows_cpu = torch.tensor(rows, dtype=torch.int64)
        prefix_lens_cpu = torch.tensor(prefix_lens, dtype=torch.int64)
        extend_lens_cpu = torch.tensor(extend_lens, dtype=torch.int64)
        seq_lens_cpu = prefix_lens_cpu + extend_lens_cpu
        out_cache_loc = torch.arange(
            700, 700 + sum(extend_lens), dtype=torch.int64, device=device
        )
        write_cache_indices(
            out_cache_loc,
            rows_cpu.to(device),
            rows_cpu,
            prefix_lens_cpu.to(device),
            prefix_lens_cpu,
            seq_lens_cpu.to(device),
            seq_lens_cpu,
            extend_lens_cpu.to(device),
            extend_lens_cpu,
            prefix_tensors,
            pool,
            in_place,
        )

    def test_in_place_prefix_is_not_written(self):
        # The in-place entry is a decoy, not the row's content: any write of it
        # would show up in the row.
        for device, backend in _WRITERS:
            with self.subTest(device=device, backend=backend):
                with _attention_backend(backend):
                    pool = _pool(device)
                    pool.req_to_token[1, :3] = torch.tensor([10, 11, 12])
                    decoy = torch.full((3,), -99, dtype=torch.int32, device=device)
                    tree = torch.tensor([20, 21], dtype=torch.int64, device=device)

                    self._write(
                        pool, [1, 2], [3, 2], [2, 1], [decoy, tree], [True, False]
                    )

                    self.assertEqual(
                        pool.req_to_token[1, :6].tolist(),
                        [10, 11, 12, 700, 701, _UNSET],
                    )
                    self.assertEqual(
                        pool.req_to_token[2, :4].tolist(), [20, 21, 702, _UNSET]
                    )

    def test_length_mismatch_raises(self):
        for device, backend in _WRITERS:
            with self.subTest(device=device, backend=backend):
                with _attention_backend(backend):
                    pool = _pool(device)
                    tree = torch.tensor([20], dtype=torch.int64, device=device)
                    with self.assertRaisesRegex(ValueError, "must both equal"):
                        self._write(pool, [1, 2], [1, 1], [1, 1], [tree, tree], [False])
                    with self.assertRaisesRegex(ValueError, "must both equal"):
                        self._write(
                            pool, [1, 2], [1, 1], [1, 1], [tree], [False, False]
                        )

    @unittest.skipUnless(_HAS_ACCEL, "needs a CUDA or XPU device")
    def test_kernel_rejects_int32_prefix_to_copy(self):
        with _attention_backend("triton"):
            pool = _pool(_ACCEL)
            int32_prefix = torch.tensor([20, 21], dtype=torch.int32, device=_ACCEL)
            with self.assertRaisesRegex(TypeError, "must be int64"):
                self._write(pool, [1], [2], [1], [int32_prefix], [False])
            self.assertTrue(bool((pool.req_to_token == _UNSET).all()))


class TestGetExtendIds(CustomTestCase):
    def test_matches_fill_ids_past_prefix(self):
        ids = array("q", range(100, 110))
        for prefix_len, extend_end in [(0, 10), (3, 7), (4, 15), (10, 12), (6, 4)]:
            req = SimpleNamespace(
                full_untruncated_fill_ids=ids,
                prefix_len=prefix_len,
                extend_end=extend_end,
            )
            self.assertEqual(
                Req.get_extend_ids(req), Req.get_fill_ids(req)[prefix_len:]
            )


class _RecordingAllocator(_FakeAllocator):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.freed = []

    def free(self, ids):
        self.freed.append(ids.clone())


class TestAllocForExtendFailureReturnsSlots(CustomTestCase):
    """A step of `alloc_for_extend` that fails after the token take, before the row
    lengths record the slots, gives every taken slot back before the error surfaces;
    a caller that recovers (the PP chunk-size probe) would leak them otherwise."""

    def test_failure_after_the_take_frees_the_taken_slots(self):
        for step in ("write_cache_indices", "alloc_aux_to_lengths"):
            for page_size in (1, 4):
                with (
                    self.subTest(step=step, page_size=page_size),
                    _attention_backend("torch_native"),
                ):
                    pool = _pool("cpu")
                    reqs = [
                        _new_req("new", [], "cpu"),
                        _new_req("tree", [20, 21], "cpu"),
                    ]
                    allocator = _RecordingAllocator(
                        "cpu", base=700, page_size=page_size
                    )
                    error = torch.OutOfMemoryError("synthetic out of memory")
                    if step == "write_cache_indices":
                        failing = patch(
                            "sglang.srt.mem_cache.allocation.write_cache_indices",
                            side_effect=error,
                        )
                    else:
                        failing = patch.object(
                            pool, "alloc_aux_to_lengths", side_effect=error
                        )
                    with failing, self.assertRaises(torch.OutOfMemoryError):
                        alloc_for_extend(_batch(pool, allocator, reqs, [3, 4]))

                    (freed,) = allocator.freed
                    self.assertEqual(freed.tolist(), list(range(700, 707)))
                    self.assertEqual([r.kv.kv_allocated_len for r in reqs], [0, 0])


if __name__ == "__main__":
    unittest.main()
