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
"""Tests for logical-page KV cache sharding.

Pins the pure arithmetic that rotated owner-classed allocation hangs on:

1. The placement bijection ``loc = Q*(N*ps) + r*ps + o`` — owner / local-row
   round-trip, disjoint equal partition across ranks.
2. ``PageInterleavePoolAllocator`` — N mirrored class free lists, rotated
   class draws (owners exactly cyclic along a chain), least-full root
   seeding, min-class admission accounting, zero stranding (a freed page is
   immediately reusable).
3. The host rotation base on ``UnifiedTreeNode`` — stamped at insert, copied
   on split, read through ``last_node``, and the pre-flight that declines an
   insert whose pages carry a different base than the chain it would join.
4. ``translate_loc_to_scratch`` — the per-batch page->scratch-page lookup mapping
   any consumer index vector onto the owner-major ``[prefix | chunk | trash]``
   scratch, checked against a brute-force reference.
5. ``begin_shard_extend`` plan capture (page positions, padded send rows,
   owner-congruence guard) with the gather stubbed out, following the
   SimpleNamespace binding pattern of ``test_dsa_layer_shard_utils.py``.
6. MTP draft pool construction, shared allocator/layout validation, and scratch
   sizing for separate target and draft pools.
7. The P/D send filter ``filter_kv_indices_for_shard_rank`` and the sender's
   skip of a non-final chunk this rank owns no page of.
8. Real sharded MLA pools: N ranks of stock-size pools hold N times one pool's
   tokens, each token stored on exactly one rank.

9. HiCache host offload: the host pool striped like the device pool,
   owner-classed host slots, the per-rank narrowing of a transfer, an N-rank
   backup -> evict -> load-back round trip, and the layer-load waits.

10. HiCache storage: rank-free keys, each rank reading and writing only its
    own pages, and prefetched chains stamped with a rotation base.

The real MLA/MHA/MTP gathers (multicast and NCCL) and their fallbacks live in
``test_page_interleave_gather_multi_gpu.py``; ``MulticastAllGather`` itself is
checked against NCCL in
``test/registered/unit/distributed/test_multicast_all_gather.py``. DSA indexer
and attention coverage lives in ``test_page_sharded_dsa_attention.py``.
"""

import ctypes
import gc
import math
import os
import shutil
import tempfile
import threading
import unittest
import unittest.mock
from array import array
from contextlib import contextmanager, nullcontext
from itertools import product
from types import SimpleNamespace

import numpy as np
import torch
from parameterized import parameterized_class

from sglang.srt.disaggregation.base.conn import KVArgs
from sglang.srt.disaggregation.common.conn import (
    CommonKVManager,
    CommonKVSender,
    PrefillServerInfo,
)
from sglang.srt.disaggregation.utils import filter_kv_indices_for_shard_rank
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    allocate_symmetric_buffer,
)
from sglang.srt.environ import envs
from sglang.srt.managers import cache_controller as cache_controller_module
from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.mem_cache import page_interleave
from sglang.srt.mem_cache.allocator.page_interleave import (
    PageInterleavePoolAllocator,
    page_interleave_shard_size,
)
from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictResult,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.common import _evict_until_allocatable
from sglang.srt.mem_cache.hicache_storage import (
    PoolName,
    PoolTransfer,
)
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
from sglang.srt.mem_cache.memory_pool import (
    MHATokenToKVPool,
    MLATokenToKVPool,
    ReqToTokenPool,
)
from sglang.srt.mem_cache.page_interleave import (
    PageInterleavePlacement,
    PageShardSpec,
    compute_page_shard_scratch_bytes,
    make_page_shard_spec,
    page_shard_row_bytes,
)
from sglang.srt.mem_cache.page_interleave_pool import (
    PageInterleaveKVPoolMixin,
    PageInterleaveMHATokenToKVPool,
    PageInterleaveMLATokenToKVPool,
    _PageInterleaveIndexKeyCache,
    _symmetric_scratch_layout,
)
from sglang.srt.mem_cache.pool_host import PoolEntry
from sglang.srt.mem_cache.pool_host.base import HostKVCache
from sglang.srt.mem_cache.pool_host.mha import MHATokenToKVPoolHost
from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
from sglang.srt.mem_cache.pool_host.page_interleave import (
    PageInterleaveHostPool,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.storage import StorageBackendFactory
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import ceil_div
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mem_cache_utils import finish_req
from sglang.test.test_utils import CustomTestCase, enter_scope
from sglang.test.tree_slots import tree_slots_of

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

N = 4  # shard size
PS = 16  # physical page size
GS = N * PS  # full-group span (N physical pages)


class TestPageShardScratchSizing(CustomTestCase):
    @contextmanager
    def _fixture(
        self,
        *,
        enabled=True,
        draft=False,
        shard_size=4,
        use_mla=True,
        context_len=4096,
        chunk_tokens=256,
        prefill_max_requests=None,
        max_running_requests=None,
        dp_size=1,
        tp_size=4,
        num_kv_heads=8,
        head_dim=96,
        v_head_dim=64,
    ):
        group = SimpleNamespace(world_size=shard_size, rank_in_group=0)
        parallel = SimpleNamespace(
            enable_kv_cache_sharding=enabled,
            attn_cp_group=(SimpleNamespace(world_size=1) if use_mla else group),
            attn_tp_group=group,
            attn_tp_size=tp_size,
            attn_dp_size=dp_size,
        )
        schedule = SimpleNamespace(
            chunked_prefill_size=chunk_tokens,
            prefill_max_requests=prefill_max_requests,
            max_running_requests=max_running_requests,
        )
        kvc = SimpleNamespace(
            is_draft_worker=draft,
            token_to_kv_pool_allocator=None,
            use_mla_backend=use_mla,
            page_size=16,
            kv_cache_dtype=torch.bfloat16,
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(),
                context_len=context_len,
                kv_lora_rank=16,
                qk_rope_head_dim=8,
                head_dim=head_dim,
                v_head_dim=v_head_dim,
                get_num_kv_heads=lambda tp: num_kv_heads // tp,
            ),
        )
        kvc.page_shard_scratch_row_bytes = lambda: page_shard_row_bytes(kvc)
        with (
            unittest.mock.patch.object(
                page_interleave, "get_parallel", return_value=parallel
            ),
            unittest.mock.patch.object(
                page_interleave, "get_schedule", return_value=schedule
            ),
        ):
            yield kvc

    def test_estimate_matches_actual_mla_and_gqa_scratch_tensors(self):
        for use_mla in (True, False):
            with (
                self.subTest(use_mla=use_mla),
                self._fixture(use_mla=use_mla, context_len=128, tp_size=2) as kvc,
            ):
                spec = make_page_shard_spec(kvc)
                estimated = compute_page_shard_scratch_bytes(kvc)
                pool = SimpleNamespace(
                    device="cpu",
                    store_dtype=kvc.kv_cache_dtype,
                    kv_cache_dim=24,
                    head_num=4,
                    head_dim=96,
                    v_head_dim=64,
                )
                pool_cls = (
                    PageInterleaveMLATokenToKVPool
                    if use_mla
                    else PageInterleaveMHATokenToKVPool
                )
                specs = pool_cls._scratch_tensor_specs(pool, spec.scratch_rows)
                actual = 2 * sum(
                    math.prod(shape) * dtype.itemsize for shape, dtype in specs.values()
                )
                self.assertEqual(estimated, actual)
                # The symmetric buffer adds at most one alignment per tensor.
                _, symmetric_bytes = _symmetric_scratch_layout(specs, num_slots=2)
                self.assertGreaterEqual(symmetric_bytes, estimated)
                self.assertLess(symmetric_bytes, estimated + 2 * len(specs) * 4096)


class TestZeroSmScratchLayout(CustomTestCase):
    def test_slot_tensors_are_window_aligned_and_disjoint(self):
        """Both slots share one symmetric buffer: every tensor must start on
        a 4 KiB boundary and no two tensors may overlap."""
        rows = 13 * 16  # neither row width below fills a whole 4 KiB block
        specs = {
            "kv": ((rows, 1, 576), torch.bfloat16),
            "index_k": ((rows // 16, 16 * 132), torch.uint8),
        }
        offsets, nbytes = _symmetric_scratch_layout(specs, num_slots=2)
        spans = sorted(
            (slot[name], slot[name] + math.prod(shape) * dtype.itemsize)
            for slot in offsets
            for name, (shape, dtype) in specs.items()
        )
        self.assertEqual(len(spans), 4)
        self.assertTrue(all(start % 4096 == 0 for start, _ in spans))
        for (_, end), (next_start, _) in zip(spans, spans[1:]):
            self.assertLessEqual(end, next_start)
        self.assertLessEqual(spans[-1][1], nbytes)


class TestSymmetricBufferFailureCleanup(CustomTestCase):
    @contextmanager
    def _fixture(self):
        comm = SimpleNamespace(
            device=torch.device("cuda:0"),
            nccl=SimpleNamespace(
                ncclMemAlloc=unittest.mock.Mock(return_value=1234),
                ncclMemFree=unittest.mock.Mock(),
            ),
            register_comm_window_raw=unittest.mock.Mock(
                return_value=ctypes.c_void_p(5678)
            ),
            deregister_comm_window=unittest.mock.Mock(),
        )
        with (
            unittest.mock.patch("torch.cuda.device", return_value=nullcontext()),
            unittest.mock.patch("torch.cuda.synchronize"),
            unittest.mock.patch("torch.as_tensor") as as_tensor,
        ):
            yield comm, as_tensor

    def test_cleanup_failure_preserves_setup_error_without_double_free(self):
        with self._fixture() as (comm, as_tensor):
            as_tensor.side_effect = RuntimeError("wrap failed")
            comm.deregister_comm_window.side_effect = RuntimeError("deregister failed")
            with (
                self.assertLogs(
                    "sglang.srt.distributed.device_communicators.pynccl_allocator",
                    level="ERROR",
                ),
                self.assertRaisesRegex(RuntimeError, "wrap failed"),
            ):
                allocate_symmetric_buffer(comm, 8192)
            as_tensor.reset_mock()
            gc.collect()
            comm.deregister_comm_window.assert_called_once()
            comm.nccl.ncclMemFree.assert_called_once_with(1234)


def _make_spec(shard_rank=0, max_prefix_groups=64, chunk_pages=32, *, shard_size=N):
    return PageShardSpec(
        shard_rank=shard_rank,
        shard_size=shard_size,
        page_size=PS,
        max_prefix_tokens=max_prefix_groups * shard_size * PS,
        chunk_tokens=chunk_pages * PS,
    )


def _make_allocator(pages_per_rank=32, need_sort=False):
    return PageInterleavePoolAllocator(
        size=pages_per_rank * PS,  # physical token slots of one rank
        physical_page_size=PS,
        shard_size=N,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=None,
        need_sort=need_sort,
    )


def _alloc_extend_batch(alloc, prefix_lens, seq_lens, rotation_bases, last_locs=None):
    """Drive alloc_extend for a batch; rotation_bases is resolved in place."""
    if last_locs is None:
        last_locs = [-1] * len(prefix_lens)
    return alloc.alloc_extend(
        prefix_lens=torch.tensor(prefix_lens, dtype=torch.int64),
        prefix_lens_cpu=torch.tensor(prefix_lens, dtype=torch.int64),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int64),
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int64),
        last_loc=torch.tensor(last_locs, dtype=torch.int64),
        extend_num_tokens=sum(s - p for p, s in zip(prefix_lens, seq_lens)),
        rotation_bases=rotation_bases,
    )


def _alloc_extend(alloc, prefix_len, seq_len, rotation_base, last_loc=-1):
    return _alloc_extend_batch(
        alloc, [prefix_len], [seq_len], [rotation_base], [last_loc]
    )


class TestClassedAllocator(CustomTestCase):
    def test_index_space_widened_classes_mirror_ranks(self):
        alloc = _make_allocator(pages_per_rank=32)
        self.assertEqual(alloc.size, 32 * PS * N)  # logical slots
        self.assertEqual(alloc.page_size, PS)  # the PHYSICAL page quantum
        self.assertEqual(page_interleave_shard_size(alloc), N)
        # Class r holds exactly rank r's allocatable pages: l % N == r,
        # local pages 1..32 (page 0 reserved on every rank).
        self.assertEqual(alloc.class_free_page_counts(), [32] * N)
        for r in range(N):
            pages = alloc.class_free_pages[r]
            self.assertTrue(bool((pages % N == r).all()))
            self.assertTrue(torch.equal(pages // N, torch.arange(1, 33)))

    def test_rotation_worked_example_zero_stranding(self):
        """Two-turn worked example at ps=16: turn 1 allocates cyclic owners
        from the root base; the turn-boundary free returns its page whole and
        immediately reusable; turn 2 continues the rotation and reuses the
        freed page before any fresh one."""
        alloc = _make_allocator()
        total = alloc.available_size()

        # Turn 1: 122 tokens = 8 position-pages, root base 0.
        base = alloc.least_full_class()
        self.assertEqual(base, 0)  # all classes equal -> lowest id
        out = _alloc_extend(alloc, 0, 122, base)
        pages = out[::PS] // PS
        # Owners exactly cyclic from the base; in-page offsets positional.
        self.assertTrue(torch.equal(pages % N, torch.arange(8) % N))
        self.assertTrue(torch.equal(out % PS, torch.arange(122) % PS))

        # Boundary: cache 112 (7 pages), free the sub-ps tail's page whole.
        alloc.free(out[112:122])
        # Page 7's owner is (0 + 7) % 4 = 3: back on class 3, reusable now.
        self.assertEqual(alloc.class_free_page_counts(), [30, 30, 30, 31])

        # Turn 2: prefix 112, extend to 244 (9 new pages P7..P15).
        out2 = _alloc_extend(alloc, 112, 244, base, last_loc=int(out[111]))
        pages2 = out2[::PS] // PS
        self.assertTrue(torch.equal(pages2 % N, (7 + torch.arange(9)) % N))
        # The freed page is the class-3 head: reused before any fresh page.
        self.assertEqual(int(pages2[0]), int(pages[7]))
        # Nothing stranded: freeing the chain restores full capacity.
        alloc.free(out[:112])
        alloc.free(out2)
        self.assertEqual(alloc.available_size(), total)
        self.assertEqual(alloc.class_free_page_counts(), [32] * N)

    def test_min_class_admission_accounting(self):
        """available_size is the MIN-CLASS floor: draining one class must
        zero the admission budget even while the aggregate stays large —
        an aggregate gate would over-admit into the alloc path's fail-loud
        RuntimeError when the tight class is protected."""
        alloc = _make_allocator(pages_per_rank=4)
        outs = [_alloc_extend(alloc, 0, PS, rotation_base=3) for _ in range(4)]
        self.assertEqual(alloc.class_free_page_counts(), [4, 4, 4, 0])
        self.assertEqual(alloc.available_size(), 0)
        self.assertEqual(alloc.aggregate_free_size(), 12 * PS)
        # A draw needing the empty class defers (None), never raises.
        self.assertIsNone(_alloc_extend(alloc, 0, N * PS, rotation_base=0))
        # A free of one class-3 page lifts the floor by one page per class.
        alloc.free(outs[0])
        self.assertEqual(alloc.available_size(), N * PS)

    def test_least_full_root_seeding(self):
        """Roots draw from the class with the most free pages (ties: lowest
        id). Uniform 1-page roots therefore spread with skew <= 1."""
        alloc = _make_allocator(pages_per_rank=32)
        for i in range(2 * N + 1):
            base = alloc.least_full_class()
            _alloc_extend(alloc, 0, PS, rotation_base=base)
            counts = alloc.class_free_page_counts()
            self.assertLessEqual(max(counts) - min(counts), 1, counts)
        # 9 single-page roots at N=4: classes filled 3,2,2,2.
        self.assertEqual(alloc.class_free_page_counts(), [29, 30, 30, 30])

    def test_chain_rotation_run_property(self):
        """Within one chain (root + arbitrary ps-aligned extensions) the
        owners are exactly cyclic, so per-rank owned page counts differ by
        <= 1 — the padded-allgather block contract ceil(K/N). Guards the
        class-interleave scatter in alloc_extend."""
        for shard_size in (2, 4, 8):
            alloc = PageInterleavePoolAllocator(
                size=256 * PS,
                physical_page_size=PS,
                shard_size=shard_size,
                dtype=torch.bfloat16,
                device="cpu",
                kvcache=None,
                need_sort=False,
            )
            lens = [3 * PS, 5 * PS, PS, 7 * PS]  # chunked extensions
            base = alloc.least_full_class()
            chain = []
            prefix = 0
            for ext in lens:
                out = _alloc_extend(alloc, prefix, prefix + ext, base)
                chain.append(out)
                prefix += ext
            locs = torch.cat(chain)
            pages = locs[::PS] // PS
            owners = pages % shard_size
            expect = torch.arange(pages.numel()) % shard_size
            self.assertTrue(torch.equal(owners, (int(owners[0]) + expect) % shard_size))
            per_rank = torch.bincount(owners, minlength=shard_size)
            self.assertLessEqual(int(per_rank.max() - per_rank.min()), 1)

    def test_free_splits_by_owner_class(self):
        alloc = _make_allocator()
        out = _alloc_extend(alloc, 0, 6 * PS, rotation_base=1)
        before = alloc.class_free_page_counts()
        # Free pages 2 and 3 of the chain (owners 3 and 0) in one call, via
        # the free-group batching path the scheduler uses.
        alloc.free_group_begin()
        alloc.free(out[2 * PS : 3 * PS])
        alloc.free(out[3 * PS : 4 * PS])
        alloc.free_group_end()
        after = alloc.class_free_page_counts()
        deltas = [a - b for a, b in zip(after, before)]
        self.assertEqual(deltas, [1, 0, 0, 1])  # classes (1+2)%4=3 and (1+3)%4=0

    def test_grouped_free_owns_indices_before_caller_mutation(self):
        """Deferred frees must snapshot req_to_token views: the scheduler may
        overwrite the backing row before free_group_end consumes them."""
        alloc = _make_allocator()
        out = _alloc_extend(alloc, 0, 2 * PS, rotation_base=2)
        first_page = out[:PS]
        owner = int(first_page[0] // PS % N)
        before = alloc.class_free_page_counts()

        alloc.free_group_begin()
        alloc.free(first_page)
        first_page.zero_()
        alloc.free_group_end()

        after = alloc.class_free_page_counts()
        self.assertEqual(after[owner], before[owner] + 1)
        self.assertEqual(
            [after[r] - before[r] for r in range(N)],
            [1 if r == owner else 0 for r in range(N)],
        )

    def test_free_segment_returns_pages_to_their_classes(self):
        # The radix cache frees through free_segment/free_segments. The paged
        # base routes those to the stock free_pages list, which this allocator
        # never reads, so the override must land them in the class lists.
        alloc = _make_allocator()
        total = alloc.available_size()
        out = _alloc_extend(alloc, 0, 3 * PS, rotation_base=2)
        self.assertLess(alloc.available_size(), total)
        alloc.free_segment(out, start_pos=0)
        self.assertEqual(alloc.available_size(), total)
        self.assertEqual(alloc.class_free_page_counts(), [32] * N)

    def test_free_segments_splits_at_a_page_boundary(self):
        alloc = _make_allocator()
        total = alloc.available_size()
        out = _alloc_extend(alloc, 0, 4 * PS, rotation_base=0)
        # Two disjoint ascending segments of one request's kv row.
        alloc.free_segments([(out[: 2 * PS], 0), (out[2 * PS :], 2 * PS)])
        self.assertEqual(alloc.available_size(), total)
        self.assertEqual(alloc.class_free_page_counts(), [32] * N)

    def test_need_sort_merges_per_class(self):
        alloc = _make_allocator(pages_per_rank=4, need_sort=True)
        out = _alloc_extend(alloc, 0, 4 * N * PS, rotation_base=0)  # everything
        self.assertEqual(alloc.available_size(), 0)
        alloc.free(out)  # lands in the per-class release lists
        self.assertEqual(alloc.available_size(), 4 * N * PS)
        # A fresh draw forces the per-class merge+sort and succeeds.
        out2 = _alloc_extend(alloc, 0, N * PS, rotation_base=0)
        self.assertIsNotNone(out2)
        pages = out2[::PS] // PS
        self.assertTrue(torch.equal(pages % N, torch.arange(N) % N))

    def test_batch_alloc_per_request_rotation(self):
        """bs > 1: each request draws its own cyclic run; out_cache_loc is
        the batch-order concatenation (write_cache_indices' contract), and a
        None base is resolved from the least-full class AT THAT REQUEST'S
        TURN — the draw must see earlier requests' pops in the same batch,
        or uniform short batches would all pile onto one class."""
        alloc = _make_allocator()
        # req0: extension of a base-1 chain with a 2-page prefix;
        # req1 and req2: new chains (drawn in place).
        bases = [1, None, None]
        out = _alloc_extend_batch(
            alloc,
            prefix_lens=[2 * PS, 0, 0],
            seq_lens=[5 * PS, 3 * PS, PS],
            rotation_bases=bases,
            # req0's last prefix page must carry owner (1 + 1) % 4 = 2.
            last_locs=[(5 * N + 2) * PS + PS - 1, -1, -1],
        )
        self.assertEqual(out.numel(), 3 * PS + 3 * PS + PS)
        # Batch-order concatenation, per-request cyclic owners.
        pages = out[::PS] // PS
        self.assertTrue(
            torch.equal(pages[:3] % N, (1 + 2 + torch.arange(3)) % N)  # req0
        )
        b1, b2 = bases[1], bases[2]
        self.assertIsNotNone(b1)
        self.assertIsNotNone(b2)
        self.assertTrue(torch.equal(pages[3:6] % N, (b1 + torch.arange(3)) % N))
        self.assertEqual(int(pages[6]) % N, b2)
        # req1's draw saw req0's pops (classes 3,0,1 used once each -> class
        # 2 is fullest... all equal except used {3,0,1} -> least-full = 2);
        # req2's draw saw req1's pops on top.
        self.assertEqual(b1, 2)
        self.assertEqual(b2, 1)  # after req1 used {2,3,0}: class 1 fullest
        # The whole batch is one no-duplicate allocation.
        self.assertEqual(len(torch.unique(out)), out.numel())

    def test_batch_alloc_defers_whole_when_a_class_is_short(self):
        """A batch either commits whole or returns None (mirrored decision):
        partial commits would desync the free lists from the retry."""
        alloc = _make_allocator(pages_per_rank=2)
        counts_before = alloc.class_free_page_counts()
        out = _alloc_extend_batch(
            alloc,
            prefix_lens=[0, 0],
            seq_lens=[4 * PS, 5 * PS],  # 9 pages: class need exceeds 2 somewhere
            rotation_bases=[0, 0],
        )
        self.assertIsNone(out)
        self.assertEqual(alloc.class_free_page_counts(), counts_before)

    def test_batch_alloc_matches_sequential_requests(self):
        """The batched commit pops each class once for the whole batch; it
        must hand out exactly the pages a request-by-request commit would,
        with staged (need_sort) or reordered (no sort) free lists."""
        prefix_lens = [2 * PS, 0, 0, 5 * PS, 0]
        seq_lens = [7 * PS - 3, 3 * PS + 1, 1, 6 * PS, 9 * PS - 5]
        bases = [1, None, None, 3, None]
        last_locs = [
            (5 * N + 2) * PS + PS - 1,
            -1,
            -1,
            (7 * N + 3) * PS + PS - 1,
            -1,
        ]
        for need_sort in (False, True):
            with self.subTest(need_sort=need_sort):
                batched, sequential = (
                    _make_allocator(pages_per_rank=16, need_sort=need_sort)
                    for _ in range(2)
                )
                for alloc in (batched, sequential):
                    # Free part of an allocation so the classes hold staged
                    # pages (need_sort) or reordered heads (no sort).
                    warm = _alloc_extend(alloc, 0, 12 * PS, rotation_base=2)
                    alloc.free(warm[3 * PS : 9 * PS])

                batch_bases = list(bases)
                out = _alloc_extend_batch(
                    batched, prefix_lens, seq_lens, batch_bases, last_locs
                )
                expected = torch.cat(
                    [
                        _alloc_extend(sequential, p, s, b, loc)
                        for p, s, b, loc in zip(
                            prefix_lens, seq_lens, batch_bases, last_locs
                        )
                    ]
                )
                self.assertTrue(torch.equal(out, expected))
                self.assertEqual(
                    batched.class_free_page_counts(),
                    sequential.class_free_page_counts(),
                )

    def test_grouped_free_segments_release_each_page_once(self):
        """free() and free_segment() calls in one group are released together:
        each page returns to its owner class exactly once, staged until the
        next merge under need_sort."""
        alloc = _make_allocator(need_sort=True)
        total = alloc.class_free_page_counts()
        out = _alloc_extend(alloc, 0, 6 * PS + 5, rotation_base=1)

        alloc.free_group_begin()
        alloc.free_segment(out[: 2 * PS], start_pos=0)
        alloc.free_segment(out[2 * PS : 5 * PS], start_pos=2 * PS)
        alloc.free(out[5 * PS :])
        # Grouped segment ids must not alias the caller's row.
        out[: 5 * PS].zero_()
        alloc.free_group_end()

        self.assertEqual(alloc.class_free_page_counts(), total)
        free_pages = alloc.get_all_free_pages()
        self.assertEqual(len(torch.unique(free_pages)), free_pages.numel())
        alloc.debug_check_classes()

    @staticmethod
    def _class_page_sets(alloc):
        return [
            sorted(
                torch.cat((alloc.class_free_pages[r], *alloc.class_staged_pages[r]))
                .cpu()
                .tolist()
            )
            for r in range(N)
        ]

    def test_rotation_base_free_matches_loc_owners(self):
        """The row's host rotation base types every freed page's owner, so the
        sync-free split frees exactly the pages, per class, that the
        loc-derived split would: aligned and mid-page tails, runs shorter and
        longer than one rotation, alone or grouped."""
        cases = [
            (0, 6 * PS),
            (2 * PS, 9 * PS + 3),
            (PS, 2 * PS),
            (3 * PS, 3 * PS + 9),
            (4 * PS, 11 * PS),
        ]
        for need_sort, grouped, (start, end) in product(
            (False, True), (False, True), cases
        ):
            with self.subTest(
                need_sort=need_sort, grouped=grouped, start=start, end=end
            ):
                typed, reference = (
                    _make_allocator(need_sort=need_sort) for _ in range(2)
                )
                typed_row, reference_row = (
                    _alloc_extend(alloc, 0, 11 * PS, rotation_base=3)
                    for alloc in (typed, reference)
                )
                real_free_pages = typed._free_pages

                def typed_only(pages, start_class=None):
                    assert start_class is not None, "loc-derived owners"
                    return real_free_pages(pages, start_class)

                with unittest.mock.patch.object(
                    typed, "_free_pages", side_effect=typed_only
                ):
                    if grouped:
                        typed.free_group_begin()
                    typed.free_segment(
                        typed_row[start:end], start_pos=start, rotation_base=3
                    )
                    if grouped:
                        typed.free_group_end()
                reference.free_segment(reference_row[start:end], start_pos=start)
                typed.debug_check_classes()
                self.assertEqual(
                    typed.class_free_page_counts(), reference.class_free_page_counts()
                )
                self.assertEqual(
                    self._class_page_sets(typed), self._class_page_sets(reference)
                )

    def test_grouped_rotation_base_frees_hold_until_group_end(self):
        for need_sort in (False, True):
            with self.subTest(need_sort=need_sort):
                alloc = _make_allocator(need_sort=need_sort)
                row = _alloc_extend(alloc, 0, 6 * PS, rotation_base=1)
                other = _alloc_extend(alloc, 0, 3 * PS + 5, rotation_base=2)
                untyped = _alloc_extend(alloc, 0, 2 * PS, rotation_base=0)
                before = alloc.class_free_page_counts()
                alloc.free_group_begin()
                alloc.free_segments(
                    [(row[: 2 * PS], 0), (row[2 * PS :], 2 * PS)], rotation_base=1
                )
                alloc.free_segment(other, start_pos=0, rotation_base=2)
                alloc.free_segment(untyped, start_pos=0)
                self.assertEqual(alloc.class_free_page_counts(), before)
                # The pages were taken at the call: rewriting the rows is safe.
                for t in (row, other, untyped):
                    t.zero_()
                alloc.free_group_end()
                self.assertEqual(alloc.class_free_page_counts(), [32] * N)
                free_pages = alloc.get_all_free_pages()
                self.assertEqual(len(torch.unique(free_pages)), free_pages.numel())
                alloc.debug_check_classes()

    def test_stale_rotation_base_fails_loud_in_debug(self):
        alloc = _make_allocator()
        alloc.debug_mode = True
        row = _alloc_extend(alloc, 0, 2 * PS, rotation_base=2)
        with self.assertRaisesRegex(AssertionError, "another owner"):
            alloc.free_segment(row, start_pos=0, rotation_base=3)


class TestReleaseByRotationBase(CustomTestCase):
    """Request releases pass the row's host rotation base down to the sharded
    allocator, so freeing the row's own pages reads nothing back."""

    def _tree(self):
        allocator = _make_allocator(pages_per_rank=8)
        req_pool = ReqToTokenPool(
            size=8, row_width=256, device="cpu", enable_memory_saver=False
        )
        tree = UnifiedRadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=req_pool,
                token_to_kv_pool_allocator=allocator,
                page_size=PS,
                eviction_policy="lru",
                tree_slots=tree_slots_of((ComponentType.FULL,)),
                tree_core_backend="python",
            )
        )
        return tree, allocator

    def _row(self, tree, allocator, n, base):
        req = _GraftReq(range(n))
        req.kv_rotation_base = base
        tree.req_to_token_pool.req_to_token[0, :n] = _alloc_extend(
            allocator, 0, n, rotation_base=base
        )
        return req

    def test_free_kv_row_types_pages_by_the_rotation_base(self):
        tree, allocator = self._tree()
        n = 3 * PS + 5
        req = self._row(tree, allocator, n, base=2)
        real_free_pages = allocator._free_pages
        start_classes = []

        def spy(pages, start_class=None):
            start_classes.append(start_class)
            return real_free_pages(pages, start_class)

        with unittest.mock.patch.object(allocator, "_free_pages", side_effect=spy):
            tree.free_kv_row(req.kv, [(PS, n)], rotation_base=req.kv_rotation_base)
        # Position-page 1 of a base-2 chain is owned by class 3.
        self.assertEqual(start_classes, [3])
        # Page 0 (class 2) is still held; pages 1-3 are back with classes 3, 0, 1.
        self.assertEqual(allocator.class_free_page_counts(), [8, 8, 7, 8])
        allocator.debug_check_classes()

    def test_release_rejects_a_base_out_of_sync_with_last_node(self):
        from sglang.srt.mem_cache.common import release_kv_cache

        tree, allocator = self._tree()
        tokens = list(range(2 * PS))
        _insert(
            tree,
            tokens,
            rotation_base=1,
            value=_alloc_extend(allocator, 0, len(tokens), rotation_base=1),
        )
        matched = tree.match_prefix(MatchPrefixParams(key=RadixKey(array("q", tokens))))
        req = _GraftReq(tokens + [7] * 4)
        req.last_node = matched.last_device_node
        req.kv_rotation_base = 2
        req.kv.set_row_len(len(req.fill_ids))
        req.owned_kv_len = lambda: len(req.fill_ids)
        req.skip_radix_cache_insert = False
        with self.assertRaisesRegex(AssertionError, "out of sync"):
            release_kv_cache(req, tree, checkpoint=False)


class TestEvictUntilAllocatable(CustomTestCase):
    """The evict-then-allocate contract under min-class accounting: one
    evict() sized in tokens can raise the tight class by less than the
    tokens it freed (evicted pages spread across classes), so the alloc
    path iterates. Guards the two termination conditions of
    _evict_until_allocatable."""

    def _allocator_with_tight_class(self):
        alloc = _make_allocator(pages_per_rank=4)
        # Four 1-page chains, all in class 3: the tight class.
        outs = [_alloc_extend(alloc, 0, PS, rotation_base=3) for _ in range(4)]
        assert alloc.available_size() == 0
        return alloc, outs

    def _tree_stub(self, alloc, frees):
        stub = SimpleNamespace(calls=0)

        def evict(params):
            stub.calls += 1
            if not frees:
                return EvictResult(num_tokens_evicted=0)
            head = frees.pop(0)
            alloc.free(head)
            return EvictResult(num_tokens_evicted=head.numel())

        stub.evict = evict
        return stub

    def test_iterates_until_min_class_covers(self):
        alloc, outs = self._allocator_with_tight_class()
        # Each round frees ONE class-3 page (a whole 1-page chain): reaching
        # a min-class floor of 2 pages takes 2 rounds.
        tree = self._tree_stub(alloc, list(outs))
        result = _evict_until_allocatable(tree, alloc, 2 * N * PS)
        self.assertGreaterEqual(alloc.available_size(), 2 * N * PS)
        self.assertEqual(tree.calls, 2)
        self.assertEqual(result, EvictResult(num_tokens_evicted=2 * PS))


def _unified_tree(page_size=4, pool_size=256, disable=False):
    """A CPU-only UnifiedRadixCache with only the Full component."""
    dtype = torch.float16
    kv_pool = MHATokenToKVPool(
        size=pool_size,
        page_size=page_size,
        dtype=dtype,
        head_num=2,
        head_dim=8,
        layer_num=1,
        device="cpu",
        enable_memory_saver=False,
    )
    allocator = PagedTokenToKVPoolAllocator(
        size=pool_size,
        page_size=page_size,
        dtype=dtype,
        device="cpu",
        kvcache=kv_pool,
        need_sort=False,
    )
    req_pool = ReqToTokenPool(
        size=8,
        row_width=128,
        device="cpu",
        enable_memory_saver=False,
    )
    return UnifiedRadixCache(
        CacheInitParams(
            disable=disable,
            req_to_token_pool=req_pool,
            token_to_kv_pool_allocator=allocator,
            page_size=page_size,
            eviction_policy="lru",
            tree_slots=tree_slots_of((ComponentType.FULL,)),
        )
    )


def _insert(tree, tokens, rotation_base=None, value=None):
    if value is None:
        value = tree.token_to_kv_pool_allocator.alloc(len(tokens))
    return tree.insert(
        InsertParams(
            key=RadixKey(array("q", tokens)),
            value=value.to(dtype=torch.int64),
            rotation_base=rotation_base,
        )
    )


def _match_len(tree, tokens):
    res = tree.match_prefix(MatchPrefixParams(key=RadixKey(array("q", tokens))))
    return res.device_prefix_len


class _TreeCoreBackendCase(CustomTestCase):
    def setUp(self):
        super().setUp()
        if self.tree_core_backend == "rust" and shutil.which("cargo") is None:
            self.skipTest("the Rust backend builds with cargo")
        override = envs.SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND.override(
            self.tree_core_backend
        )
        override.__enter__()
        self.addCleanup(override.__exit__, None, None, None)


class TestShardedAllocationEviction(CustomTestCase):
    def _cache_with_imbalanced_classes(self, *, cache_tight_page=True):
        allocator = _make_allocator(pages_per_rank=4)
        tree = UnifiedRadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=ReqToTokenPool(
                    size=8,
                    row_width=128,
                    device="cpu",
                    enable_memory_saver=False,
                ),
                token_to_kv_pool_allocator=allocator,
                page_size=PS,
                tree_slots=tree_slots_of((ComponentType.FULL,)),
                tree_core_backend="python",
            )
        )
        # These pages belong to active requests and cannot be evicted.
        for owner in (0, 0, 1):
            _alloc_extend(allocator, 0, PS, rotation_base=owner)

        # LRU first frees an abundant class; only the second victim raises
        # the minimum-class capacity that allocation admission uses.
        abundant = _alloc_extend(allocator, 0, PS, rotation_base=1)
        _insert(tree, [100] * PS, rotation_base=1, value=abundant)
        tight = _alloc_extend(allocator, 0, PS, rotation_base=0)
        if cache_tight_page:
            _insert(tree, [200] * PS, rotation_base=0, value=tight)
        self.assertEqual(allocator.class_free_page_counts(), [1, 2, 4, 4])
        return tree, allocator

    def test_direct_allocation_eviction_reaches_target_and_counts_all_victims(self):
        tree, allocator = self._cache_with_imbalanced_classes()
        initial_available = allocator.available_size()
        self.assertEqual(initial_available, GS)

        # A demand one page past the free capacity: the min-class capacity
        # rises only once the tight class gets a page back.
        result = tree.evict_for_alloc(KVDemand(full_tokens=initial_available + PS))

        self.assertGreaterEqual(allocator.available_size(), initial_available + PS)
        self.assertEqual(allocator.class_free_page_counts(), [2, 3, 4, 4])
        self.assertEqual(result, EvictResult(num_tokens_evicted=2 * PS))
        self.assertEqual(tree.full_evictable_size(), 0)

    def test_allocation_eviction_stops_when_tight_class_cannot_be_reclaimed(self):
        tree, allocator = self._cache_with_imbalanced_classes(cache_tight_page=False)

        result = tree.evict_for_alloc(
            KVDemand(full_tokens=allocator.available_size() + PS)
        )

        self.assertEqual(allocator.available_size(), GS)
        self.assertEqual(allocator.class_free_page_counts(), [1, 3, 4, 4])
        self.assertEqual(result, EvictResult(num_tokens_evicted=PS))
        self.assertEqual(tree.full_evictable_size(), 0)


@parameterized_class(("tree_core_backend",), [("python",), ("rust",)])
class TestUnifiedRotationBase(_TreeCoreBackendCase):
    """The host rotation base on UnifiedTreeNode: the one new piece of
    metadata. The Full component's value is a device tensor, so the base must
    survive inserts and splits purely host-side or the alloc path gains a D2H
    sync."""

    def test_insert_stamps_split_copies(self):
        tree = _unified_tree()
        _insert(tree, list(range(12)), rotation_base=2)
        # A shorter lookup splits the node at the match boundary: BOTH halves
        # keep the chain's base (position-page P keeps owner (b+P)%N on both
        # sides of any split).
        probe = list(range(8)) + [99, 98, 97, 96]
        _insert(tree, probe, rotation_base=2)
        res = tree.match_prefix(MatchPrefixParams(key=RadixKey(array("q", probe))))
        self.assertEqual(tree.rotation_base_of(res.last_device_node), 2)
        for tokens in (list(range(8)), list(range(12))):
            matched = tree.match_prefix(
                MatchPrefixParams(key=RadixKey(array("q", tokens)))
            )
            self.assertEqual(tree.rotation_base_of(matched.last_device_node), 2)

    def test_new_chain_gets_its_own_base(self):
        tree = _unified_tree()
        _insert(tree, list(range(8)), rotation_base=1)
        _insert(tree, list(range(100, 108)), rotation_base=3)
        r1 = tree.match_prefix(MatchPrefixParams(key=RadixKey(array("q", range(8)))))
        r2 = tree.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", range(100, 108))))
        )
        self.assertEqual(tree.rotation_base_of(r1.last_device_node), 1)
        self.assertEqual(tree.rotation_base_of(r2.last_device_node), 3)

    def test_extension_tail_node_stamped_from_request(self):
        tree = _unified_tree()
        _insert(tree, list(range(8)), rotation_base=1)
        # A longer insert of the same chain dedups the prefix and stamps the
        # tail node with the (same, chain-constant) base.
        _insert(tree, list(range(16)), rotation_base=1)
        res = tree.match_prefix(MatchPrefixParams(key=RadixKey(array("q", range(16)))))
        self.assertEqual(tree.rotation_base_of(res.last_device_node), 1)

    def test_rotation_base_of_reads_through_the_cache_boundary(self):
        """The alloc path holds a NodeId, not a node: the base must be
        readable through the tree-cache API (BasePrefixCache.rotation_base_of
        defaults to None, so an unsharded cache sends the alloc path to the
        request's recorded base)."""
        tree = _unified_tree()
        _insert(tree, list(range(8)), rotation_base=2)
        res = tree.match_prefix(MatchPrefixParams(key=RadixKey(array("q", range(8)))))
        self.assertEqual(tree.rotation_base_of(res.last_device_node), 2)
        self.assertIsNone(tree.rotation_base_of(None))
        self.assertIsNone(tree.rotation_base_of(tree.tree_core.root_node_handle()))


class _GraftReq:
    """Minimal Req stand-in for checkpoint."""

    def __init__(self, fill_ids, req_pool_idx=0):
        self.fill_ids = list(fill_ids)
        self.origin_input_ids = array("q", fill_ids)
        self.full_untruncated_fill_ids = self.origin_input_ids
        self.output_ids = array("q", [])
        self.kv = ReqKvInfo(req_pool_idx=req_pool_idx)
        self.extra_key = None
        self.bidir_prefix_len = -1
        self.cache_salt = None
        self.media_prefix_identity = None
        self._user_cache_salt = None
        self.prefix_len = 0
        self.last_node = None
        self.priority = 0
        self.kv_rotation_base = None
        self.swa_checkpoint_hint = None
        self.lock = None
        self.finished_reason = None
        self.finished_len = None
        self.session = None
        self.session_id = None

    def get_fill_ids(self):
        return array("q", self.fill_ids)

    def refresh_fill_ids(self):
        pass  # fill ids are fixed for the stand-in

    def finished(self):
        return self.finished_reason is not None


@parameterized_class(("tree_core_backend",), [("python",), ("rust",)])
class TestRotationGraftDecline(_TreeCoreBackendCase):
    """The overlap disagg-prefill loop plans batch t+1 before batch t's radix
    insert lands, so two requests sharing a prefix can allocate under
    different rotation bases. Grafting the second one's tail under the first
    chain leaves the cached path's page owners not one cyclic run, so a later
    reader either crashes on a negative allgather pad or silently reads the
    wrong rank's scratch rows. Inserts must refuse the graft.

    Unlike the flat radix tree, the unified insert also transfers page
    ownership inside the MATCHED region (an evicted node restored from the
    request's fresh pages, a component re-pointing a matched node's Full value
    at them). The decline therefore runs before the walk and refuses the whole
    insert, which additionally keeps the walk's duplicate frees from running
    under a request that is about to keep its own pages.
    """

    PS = 4  # tree quantum for these tests

    def _tree_with_spy(self):
        """Record every KV row release. The unified tree frees through two
        seams: the caller's free_kv_row -> free_segments, and the insert
        walk's FreeDeviceKV -> free_segment."""
        tree = _unified_tree(page_size=self.PS)
        allocator = tree.token_to_kv_pool_allocator
        freed = []
        real_free_segments = allocator.free_segments
        real_free_segment = allocator.free_segment

        def spy_segments(segments, **kwargs):
            freed.extend(torch.as_tensor(seg).clone() for seg, _start in segments)
            return real_free_segments(segments, **kwargs)

        def spy_segment(free_index, start_pos, **kwargs):
            freed.append(torch.as_tensor(free_index).clone())
            return real_free_segment(free_index, start_pos=start_pos, **kwargs)

        allocator.free_segments = spy_segments
        allocator.free_segment = spy_segment
        return tree, freed

    def _seed_chain(self, tree, tokens, base):
        _insert(tree, tokens, rotation_base=base)

    def _own_row(self, tree, req, n_tokens):
        """Give the request its own allocated KV row and return the locs."""
        locs = tree.token_to_kv_pool_allocator.alloc(n_tokens).to(dtype=torch.int64)
        tree.req_to_token_pool.req_to_token[req.kv.req_pool_idx, :n_tokens] = locs
        return locs

    def test_foreign_base_tail_declined(self):
        tree = _unified_tree(page_size=self.PS)
        self._seed_chain(tree, list(range(12)), base=1)
        # Same 8-token prefix, different suffix, allocated under base 3.
        key = list(range(8)) + [90, 91, 92, 93]
        res = _insert(tree, key, rotation_base=3)
        self.assertTrue(res.rotation_tail_declined)
        self.assertEqual(res.prefix_len, 8)
        # The suffix is NOT cached: a full-key match stops at the seam.
        self.assertEqual(_match_len(tree, key), 8)

    def test_empty_page_aligned_key_insert(self):
        """A finished request with fewer cached tokens than one tree page
        inserts an EMPTY page-aligned key; the empty-key early return must
        precede the rotation pre-flight."""
        tree = _unified_tree(page_size=self.PS)
        res = _insert(tree, [1, 2], rotation_base=1)
        self.assertEqual(res.prefix_len, 0)
        self.assertFalse(res.rotation_tail_declined)

    def test_same_base_tail_attaches(self):
        tree = _unified_tree(page_size=self.PS)
        self._seed_chain(tree, list(range(12)), base=1)
        key = list(range(8)) + [90, 91, 92, 93]
        res = _insert(tree, key, rotation_base=1)
        self.assertFalse(res.rotation_tail_declined)
        self.assertEqual(_match_len(tree, key), 12)

    def test_no_matched_chain_never_declines(self):
        """A request that matches nothing starts its own chain: the guard
        only fires against an EXISTING chain's base."""
        tree = _unified_tree(page_size=self.PS)
        self._seed_chain(tree, list(range(12)), base=1)
        res = _insert(tree, list(range(50, 62)), rotation_base=3)
        self.assertFalse(res.rotation_tail_declined)
        self.assertEqual(_match_len(tree, list(range(50, 62))), 12)

    def test_unsharded_insert_onto_a_based_chain_never_declines(self):
        """rotation_base=None means sharding is off for this insert: the
        pre-flight must not fire, or every unsharded path would stop caching."""
        tree = _unified_tree(page_size=self.PS)
        self._seed_chain(tree, list(range(8)), base=1)
        key = list(range(8)) + [90, 91, 92, 93]
        res = _insert(tree, key, rotation_base=None)
        self.assertFalse(res.rotation_tail_declined)
        self.assertEqual(_match_len(tree, key), 12)

    def test_full_match_under_a_foreign_base_declines(self):
        """No tail to graft, but the unified insert would still hand the
        request's pages to the matched chain (unevict-on-insert, component
        Full re-point). The pre-flight declines that too."""
        tree = _unified_tree(page_size=self.PS)
        self._seed_chain(tree, list(range(12)), base=1)
        res = _insert(tree, list(range(12)), rotation_base=3)
        self.assertTrue(res.rotation_tail_declined)

    def test_insert_decline_keeps_request_on_own_pages(self):
        tree, freed = self._tree_with_spy()
        self._seed_chain(tree, list(range(8)), base=1)
        req = _GraftReq(list(range(8)) + [90, 91, 92, 93])
        req.kv_rotation_base = 3
        own_locs = self._own_row(tree, req, 12)
        tree.checkpoint(req, up_to=len(req.fill_ids))
        # No dedup free, no rebind: the request keeps its own locs whole.
        self.assertEqual([t.tolist() for t in freed], [])
        row = tree.req_to_token_pool.req_to_token[req.kv.req_pool_idx, :12]
        self.assertTrue(torch.equal(row.to(dtype=torch.int64), own_locs))
        self.assertEqual(req.kv.cache_protected_len, 0)
        self.assertTrue(
            torch.equal(tree.req_to_token_pool.req_to_token[0, :12], own_locs)
        )

    def test_checkpoint_decline_frees_duplicates_and_suffix(self):
        tree, freed = self._tree_with_spy()
        self._seed_chain(tree, list(range(8)), base=1)
        req = _GraftReq(list(range(8)) + [90, 91, 92, 93])
        req.kv_rotation_base = 3
        own_locs = self._own_row(tree, req, 12)
        finish_req(tree, req, 12)
        released = torch.cat(freed)
        # Everything past the protected prefix is released: the duplicates of
        # the matched region AND the declined tail (nothing leaks, nothing is
        # grafted).
        self.assertEqual(set(released.tolist()), set(own_locs.tolist()))
        self.assertEqual(_match_len(tree, req.fill_ids), 8)

    def test_checkpoint_same_base_keeps_the_tail_cached(self):
        """Control for the decline test: with an agreeing base the tail is
        grafted and only the matched duplicates are freed."""
        tree, freed = self._tree_with_spy()
        self._seed_chain(tree, list(range(8)), base=1)
        req = _GraftReq(list(range(8)) + [90, 91, 92, 93])
        req.kv_rotation_base = 1
        own_locs = self._own_row(tree, req, 12)
        req.last_node = tree.root_node_handle()
        finish_req(tree, req, 12)
        self.assertEqual(_match_len(tree, req.fill_ids), 12)
        released = torch.cat(freed) if freed else torch.empty(0, dtype=torch.int64)
        # Only the 8 duplicate rows go back; the tail stays live in the tree.
        self.assertEqual(set(released.tolist()), set(own_locs[:8].tolist()))


def _chain_pages(base, n_pages, local_start=5):
    """Logical page ids of one chain: page P has owner (base + P) % N and an
    arbitrary (here: increasing) local page on its owner."""
    counter = {r: local_start for r in range(N)}
    pages = []
    for p in range(n_pages):
        r = (base + p) % N
        pages.append(counter[r] * N + r)
        counter[r] += 1
    return pages


def _chain_row(pages, seq_len):
    row = torch.empty(seq_len, dtype=torch.int32)
    for i in range(seq_len):
        row[i] = pages[i // PS] * PS + i % PS
    return row


def _make_pool_stub(spec, shard_rank=0, debug=True, table_pages=4096):
    """A SimpleNamespace carrying exactly the state begin_shard_extend /
    translate_loc_to_scratch read."""
    stub = SimpleNamespace()
    stub.shard_spec = spec
    stub.shard_rank = shard_rank
    stub.device = "cpu"
    stub.start_layer = 0
    stub._chunk_base = spec.max_prefix_tokens
    stub._trash_base = spec.max_prefix_tokens + spec.chunk_tokens
    stub._page_pos = torch.full(
        (table_pages,), stub._trash_base // PS, dtype=torch.int32
    )
    stub._local_page_stride = table_pages
    stub._epoch = 0
    stub._write_plan_key = stub._write_plan = None
    stub._translate_cache = {}
    stub._gather_views = {}
    stub._debug_plan_checks = debug
    stub.translate_loc_to_scratch = lambda loc: (
        PageInterleaveKVPoolMixin.translate_loc_to_scratch(stub, loc)
    )
    stub.prefetched = []
    stub._prefetch_layer = lambda layer_id: stub.prefetched.append(layer_id)
    return stub


def _run_begin(stub, prefix_lens, seq_lens, rows):
    width = max(r.numel() for r in rows)
    padded = [
        torch.cat([r, torch.zeros(width - r.numel(), dtype=torch.int32)]) for r in rows
    ]
    PageInterleaveKVPoolMixin.begin_shard_extend(
        stub,
        torch.stack(padded),
        torch.arange(len(rows)),
        prefix_lens,
        seq_lens,
    )
    return stub


def _reference_prefix_slots(per_request_prefix_pages):
    """Brute-force reference of the owner-major slot assignment: the batch's
    unique prefix pages sorted by (owner, local page), rank r's pages
    contiguous at r * block; block = sum of per-request ceil(K_i / N)."""
    block = sum(ceil_div(len(pages), N) for pages in per_request_prefix_pages)
    uniq = sorted({p for pages in per_request_prefix_pages for p in pages})
    slots = {}
    counts = {r: 0 for r in range(N)}
    for page in sorted(uniq, key=lambda p: (p % N, p // N)):
        owner = page % N
        slots[page] = owner * block + counts[owner]
        counts[owner] += 1
    return slots, block


class TestBeginShardExtendPlan(CustomTestCase):
    def test_plan_with_rotated_prefix(self):
        """7 prefix pages of a base-2 chain + 9 chunk pages (last partial):
        owner-major slots, send rows owner-filtered in the same order and
        padded to the block bound ceil(7/4) = 2 pages."""
        pages = _chain_pages(base=2, n_pages=16)
        prefix_len, seq_len = 7 * PS, 16 * PS - 5
        row = _chain_row(pages, seq_len)
        slots, block = _reference_prefix_slots([pages[:7]])
        for rank in range(N):
            stub = _run_begin(
                _make_pool_stub(_make_spec(), rank), [prefix_len], [seq_len], [row]
            )
            self.assertEqual(stub._block_pages, block)
            self.assertTrue(stub._shard_extend_active)
            self.assertEqual(stub._epoch, 1)
            self.assertEqual(stub.prefetched, [0])  # first layer kicked
            for page, slot in slots.items():
                self.assertEqual(int(stub._page_pos[page]), slot)
            for j, page in enumerate(pages[7:]):
                self.assertEqual(int(stub._page_pos[page]), stub._chunk_base // PS + j)
            own = sorted((p for p in pages[:7] if p % N == rank), key=lambda p: p // N)
            expect = torch.cat(
                [torch.arange((p // N) * PS, (p // N + 1) * PS) for p in own]
            )
            if len(own) < block:  # padded with the trash page (local page 0)
                expect = torch.cat([expect, torch.arange((block - len(own)) * PS)])
            self.assertTrue(torch.equal(stub._send_rows, expect))

    def test_multi_request_plan_shared_prefix_dedup(self):
        """bs > 1: request 0 and request 1 share a 3-page cached prefix
        (request 1 extends it by 2 pages); request 2 is an unrelated base-2
        chain. Shared pages must gather into ONE slot (no duplicate plan
        entries), the block is the per-request ceil sum, and every request's
        locs translate through the same table."""
        chain_a = _chain_pages(base=0, n_pages=5)
        chain_c = _chain_pages(base=2, n_pages=4, local_start=20)
        # rows: request 0 = A[:3] prefix + 1 chunk page; request 1 = A[:5]
        # prefix + 2 chunk pages; request 2 = C[:2] prefix + 2 chunk pages.
        chunk0 = _chain_pages(base=3, n_pages=1, local_start=40)
        chunk1 = _chain_pages(base=1, n_pages=2, local_start=50)
        chunk2 = _chain_pages(base=0, n_pages=2, local_start=60)
        rows = [
            _chain_row(chain_a[:3] + chunk0, 4 * PS),
            _chain_row(chain_a[:5] + chunk1, 7 * PS),
            _chain_row(chain_c[:2] + chunk2, 4 * PS - 3),
        ]
        stub = _run_begin(
            _make_pool_stub(_make_spec()),
            [3 * PS, 5 * PS, 2 * PS],
            [4 * PS, 7 * PS, 4 * PS - 3],
            rows,
        )
        slots, block = _reference_prefix_slots([chain_a[:3], chain_a[:5], chain_c[:2]])
        self.assertEqual(block, 1 + 2 + 1)
        self.assertEqual(stub._block_pages, block)
        for page, slot in slots.items():
            self.assertEqual(int(stub._page_pos[page]), slot)
        # Chunk slots are absolute scratch pages in batch order.
        for j, page in enumerate(chunk0 + chunk1 + chunk2):
            self.assertEqual(int(stub._page_pos[page]), stub._chunk_base // PS + j)
        # Shared pages: both requests' locs hit the SAME scratch rows.
        shared_loc_r0 = rows[0][:PS].long()
        shared_loc_r1 = rows[1][:PS].long()
        t0 = PageInterleaveKVPoolMixin.translate_loc_to_scratch(stub, shared_loc_r0)
        t1 = PageInterleaveKVPoolMixin.translate_loc_to_scratch(stub, shared_loc_r1)
        self.assertTrue(torch.equal(t0, t1))
        # Per-rank send lists fit the block and pad with the trash page.
        all_prefix = sorted(set(chain_a[:5] + chain_c[:2]))
        for rank in range(N):
            stub_r = _run_begin(
                _make_pool_stub(_make_spec(), rank),
                [3 * PS, 5 * PS, 2 * PS],
                [4 * PS, 7 * PS, 4 * PS - 3],
                rows,
            )
            own = sorted((p for p in all_prefix if p % N == rank), key=lambda p: p // N)
            self.assertLessEqual(len(own), block)
            self.assertEqual(stub_r._send_rows.numel(), block * PS)
            expect_head = torch.cat(
                [torch.arange((p // N) * PS, (p // N + 1) * PS) for p in own]
            )
            self.assertTrue(
                torch.equal(stub_r._send_rows[: len(own) * PS], expect_head)
            )

    def test_send_order_follows_local_page_not_position(self):
        """A freed-and-reused page can give a chain a LOWER local page id at
        a later position. Slot assignment and send packing must both order
        by local page id (they only need to agree — a mismatch reads the
        wrong rank rows)."""
        # Owner-0 pages appear at positions 0 and 4 with locals 9 then 3.
        pages = [9 * N + 0, 5 * N + 1, 5 * N + 2, 5 * N + 3, 3 * N + 0]
        row = _chain_row(pages, 5 * PS)
        stub = _run_begin(
            _make_pool_stub(_make_spec(), shard_rank=0),
            [5 * PS],
            [5 * PS + PS],
            [torch.cat([row, _chain_row([7 * N + 1], PS)])],
        )
        slots, block = _reference_prefix_slots([pages])
        self.assertEqual(block, 2)
        # local 3 gets owner-0's first slot although it sits at position 4.
        self.assertEqual(int(stub._page_pos[3 * N + 0]), 0)
        self.assertEqual(int(stub._page_pos[9 * N + 0]), 1)
        expect = torch.cat(
            [torch.arange(3 * PS, 4 * PS), torch.arange(9 * PS, 10 * PS)]
        )
        self.assertTrue(torch.equal(stub._send_rows, expect))

    def test_owner_congruence_guard(self):
        """A rotation-base bug that breaks a request's prefix-owner
        cyclicity invalidates the sync-free block bound (a rank can own more
        than ceil(K/N) pages); the debug guard must catch it at plan time."""
        pages = _chain_pages(base=1, n_pages=8)
        pages[2], pages[5] = pages[5], pages[2]  # same multiset, not cyclic
        with self.assertRaises(AssertionError) as ctx:
            _run_begin(
                _make_pool_stub(_make_spec()),
                [6 * PS],
                [8 * PS],
                [_chain_row(pages, 8 * PS)],
            )
        self.assertIn("cyclic", str(ctx.exception))


class TestScratchTranslation(CustomTestCase):
    def _plan(self, base=2, n_prefix=7, n_chunk=9, rank=1):
        pages = _chain_pages(base=base, n_pages=n_prefix + n_chunk)
        seq_len = (n_prefix + n_chunk) * PS
        stub = _run_begin(
            _make_pool_stub(_make_spec(), rank),
            [n_prefix * PS],
            [seq_len],
            [_chain_row(pages, seq_len)],
        )
        return stub, pages[:n_prefix], pages[n_prefix:]

    def _reference_row(self, stub, prefix_pages, chunk_pages, loc):
        """Brute-force reference: owner-major (owner, local-page)-sorted
        prefix slots, sequence-order chunk."""
        spec = stub.shard_spec
        page, off = loc // PS, loc % PS
        if page in prefix_pages:
            slots, _ = _reference_prefix_slots([prefix_pages])
            return slots[page] * PS + off
        if page in chunk_pages:
            k = chunk_pages.index(page)
            return spec.max_prefix_tokens + k * PS + off
        return stub._trash_base + off

    def test_translation_matches_reference(self):
        stub, prefix_pages, chunk_pages = self._plan()
        locs = (
            [p * PS + o for p in prefix_pages + chunk_pages for o in (0, 3, PS - 1)]
            + list(range(0, N))  # reserved pages -> trash
            + [3000, 3001]  # off-plan -> trash
        )
        got = PageInterleaveKVPoolMixin.translate_loc_to_scratch(
            stub, torch.tensor(locs, dtype=torch.int64)
        )
        expect = torch.tensor(
            [self._reference_row(stub, prefix_pages, chunk_pages, l) for l in locs],
            dtype=torch.int64,
        )
        self.assertTrue(torch.equal(got, expect))

    def test_translation_is_injective_over_the_plan(self):
        stub, prefix_pages, chunk_pages = self._plan(base=3, n_prefix=5, n_chunk=4)
        locs = [p * PS + o for p in prefix_pages + chunk_pages for o in range(PS)]
        rows = PageInterleaveKVPoolMixin.translate_loc_to_scratch(
            stub, torch.tensor(locs, dtype=torch.int64)
        )
        self.assertEqual(len(torch.unique(rows)), len(locs))
        # Prefix rows stay inside the (padded) gather span, chunk rows inside
        # the chunk region.
        n_prefix_tokens = len(prefix_pages) * PS
        self.assertTrue(
            bool((rows[:n_prefix_tokens] < N * stub._block_pages * PS).all())
        )
        self.assertTrue(
            bool(
                (rows[n_prefix_tokens:] >= stub.shard_spec.max_prefix_tokens).all()
                and (rows[n_prefix_tokens:] < stub._trash_base).all()
            )
        )

    def test_int32_page_table_input(self):
        stub, prefix_pages, chunk_pages = self._plan(base=0, n_prefix=4, n_chunk=1)
        table = torch.tensor(
            [prefix_pages[0] * PS, prefix_pages[1] * PS, chunk_pages[0] * PS, 0],
            dtype=torch.int32,
        )
        rows = PageInterleaveKVPoolMixin.translate_loc_to_scratch(stub, table)
        self.assertEqual(rows.dtype, torch.int64)
        # Page-aligned inputs land on page-aligned scratch rows (the FA3
        # stride-divide contract).
        self.assertTrue(bool((rows[:3] % PS == 0).all()))
        self.assertEqual(int(rows[3]), stub._trash_base)


class TestWritePlan(CustomTestCase):
    def _stub(self):
        spec = _make_spec(shard_rank=3)
        stub = PageInterleaveKVPoolMixin()
        stub.placement = PageInterleavePlacement(spec)
        stub.shard_rank = 3
        stub._epoch = 1
        stub._shard_extend_active = True
        stub._write_plan_key = stub._write_plan = None
        return stub

    def test_partial_tail_page_may_own_nothing(self):
        # 10 tokens: all inside owner-0's page of the group.
        loc = torch.arange(8 * GS, 8 * GS + 10)
        self.assertTrue(
            torch.equal(self._stub()._get_write_plan(loc), torch.zeros_like(loc))
        )

    def test_reused_locations(self):
        pool = self._stub()
        loc = torch.arange(5 * GS, 6 * GS)
        rows = pool._get_write_plan(loc)
        expected = torch.zeros_like(loc)
        expected[-PS:] = torch.arange(5 * PS, 6 * PS)
        self.assertTrue(torch.equal(rows, expected))
        self.assertIs(rows, pool._get_write_plan(loc))
        pool._epoch += 1
        self.assertIsNot(rows, pool._get_write_plan(loc))
        pool.end_shard_extend()
        loc.zero_()
        self.assertTrue(torch.equal(pool._get_write_plan(loc), torch.zeros_like(loc)))


class TestIndexKeySlotMappings(CustomTestCase):
    def test_masked_slots_match_the_filtered_write_targets(self):
        spec = _make_spec(shard_rank=2)
        pool = SimpleNamespace(
            placement=PageInterleavePlacement(spec),
            shard_rank=2,
            start_layer=0,
            layer_num=1,
            page_size=PS,
            device="cpu",
            index_kpool=1,
            index_bytes_per_token=128 + 4,
            index_k_with_scale_buffer_dtype=torch.uint8,
            skip_topk_layers=[False],
            use_fabric_backend=False,
            post_capture_active=False,
            custom_mem_pool=None,
            memory_saver_adapter=SimpleNamespace(region=lambda _: nullcontext()),
            translate_loc_to_scratch=lambda loc: loc.long() + 1000,
        )
        cache = _PageInterleaveIndexKeyCache(pool, index_buf_size=4 * PS)
        scratch = torch.zeros(
            cache._buffer_shape(spec.max_prefix_tokens // PS), dtype=torch.uint8
        )
        pool._slots = [SimpleNamespace(tensors={"index_k": scratch})] * 2
        # Partial pages of two groups, with owned and non-owned tokens.
        loc = torch.cat(
            [torch.arange(GS + 20, GS + 40), torch.arange(3 * GS + 33, 3 * GS + 50)]
        )
        for active in (True, False):
            with self.subTest(extend_active=active):
                pool._shard_extend_active = active
                masked = cache.slot_mappings(0, loc)
                filtered = cache.write_targets(0, loc)
                self.assertEqual(len(masked), len(filtered))
                for (buf, slots), (ref_buf, ref_slots, rows) in zip(masked, filtered):
                    self.assertIs(buf, ref_buf)
                    self.assertEqual(slots.shape, loc.shape)
                    if rows is None:
                        self.assertTrue(torch.equal(slots, ref_slots))
                        continue
                    expected = torch.full_like(slots, -1)
                    expected[rows] = ref_slots
                    self.assertTrue(torch.equal(slots, expected))
                    self.assertTrue(bool((slots >= 0).any()))
                    self.assertTrue(bool((slots < 0).any()))


class TestShardedPoolFootprint(CustomTestCase):
    """Real MLA pools on CPU: the shard group stores one copy of the KV."""

    PAGES_PER_RANK = 8
    POOL_KWARGS = dict(
        page_size=PS,
        dtype=torch.bfloat16,
        kv_lora_rank=16,
        qk_rope_head_dim=8,
        layer_num=1,
        device="cpu",
        enable_memory_saver=False,
    )

    def setUp(self):
        super().setUp()
        # The MLA write path asserts against decode context parallelism.
        enter_scope(self, get_parallel().override(dcp_enabled=False))

    def _sharded_pool(self, shard_size, shard_rank, **pool_overrides):
        spec = PageShardSpec(
            shard_rank=shard_rank,
            shard_size=shard_size,
            page_size=PS,
            max_prefix_tokens=shard_size * PS,
            chunk_tokens=PS,
        )
        group = SimpleNamespace(
            world_size=shard_size,
            rank_in_group=shard_rank,
            cpu_group=None,
            device="cpu",
        )
        with unittest.mock.patch(
            "sglang.srt.mem_cache.page_interleave_pool.PyNcclCommunicator"
        ):
            return PageInterleaveMLATokenToKVPool(
                self.PAGES_PER_RANK * PS,
                shard_spec=spec,
                shard_group=group,
                **{**self.POOL_KWARGS, **pool_overrides},
            )

    def test_full_logical_capacity_stores_each_token_once(self):
        stock = MLATokenToKVPool(self.PAGES_PER_RANK * PS, **self.POOL_KWARGS)
        for shard_size in (2, 4, 8):
            with self.subTest(shard_size=shard_size):
                pools = [self._sharded_pool(shard_size, r) for r in range(shard_size)]
                for pool in pools:
                    self.assertEqual(
                        pool.get_kv_size_bytes(), stock.get_kv_size_bytes()
                    )
                alloc = PageInterleavePoolAllocator(
                    size=stock.size,
                    physical_page_size=PS,
                    shard_size=shard_size,
                    dtype=torch.bfloat16,
                    device="cpu",
                    kvcache=pools[0],
                    need_sort=False,
                )
                num_tokens = shard_size * stock.size
                loc = _alloc_extend(alloc, 0, num_tokens, None)
                self.assertEqual(alloc.available_size(), 0)
                # Token i carries (i % 128 + 1, i // 128 + 1), exact in bf16.
                token = torch.arange(num_tokens)
                cache_k = torch.zeros(num_tokens, 1, 24, dtype=torch.bfloat16)
                cache_k[:, 0, 0] = (token % 128 + 1).to(torch.bfloat16)
                cache_k[:, 0, 1] = (token // 128 + 1).to(torch.bfloat16)
                stored = []
                for pool in pools:
                    pool.set_kv_buffer(SimpleNamespace(layer_id=0), loc, cache_k, None)
                    tags = pool.kv_buffer[0][:, 0, :2].float()
                    rows = torch.nonzero(tags[:, 0]).squeeze(1)
                    # Every row past the padded page is filled, and no more.
                    self.assertTrue(
                        torch.equal(rows, torch.arange(PS, PS + stock.size))
                    )
                    stored.append(
                        ((tags[rows, 1] - 1) * 128 + tags[rows, 0] - 1).long()
                    )
                # One copy across the group: each token on exactly one rank.
                self.assertTrue(torch.equal(torch.cat(stored).sort().values, token))

    def test_mla_rope_write_lands_owned_rows_only(self):
        """Non-owned tokens (and padding loc 0) go to the skipped slot 0."""
        enter_scope(self, get_parallel().override(attn_dcp_size=1, attn_dcp_rank=0))
        # A CUDA pool would probe the stub shard group for multicast.
        enter_scope(
            self,
            unittest.mock.patch(
                "sglang.srt.mem_cache.page_interleave_pool._multicast_gather_supported",
                return_value=False,
            ),
        )
        device = "cuda" if torch.cuda.is_available() else "cpu"
        size = self.PAGES_PER_RANK * PS
        for shard_size in (2, 4):
            with self.subTest(shard_size=shard_size):
                pools = [
                    self._sharded_pool(shard_size, r, device=device)
                    for r in range(shard_size)
                ]
                alloc = PageInterleavePoolAllocator(
                    size=size,
                    physical_page_size=PS,
                    shard_size=shard_size,
                    dtype=torch.bfloat16,
                    device="cpu",
                    kvcache=pools[0],
                    need_sort=False,
                )
                num_tokens = shard_size * size
                real = _alloc_extend(alloc, 0, num_tokens, None)
                loc = torch.cat([real, torch.zeros(3, dtype=real.dtype)])
                token = torch.arange(loc.numel())
                nope = torch.zeros(loc.numel(), 1, 16, dtype=torch.bfloat16)
                nope[:, 0, 0] = (token % 128 + 1).to(torch.bfloat16)
                nope[:, 0, 1] = (token // 128 + 1).to(torch.bfloat16)
                rope = torch.full((loc.numel(), 1, 8), 7.0, dtype=torch.bfloat16)
                for rank, pool in enumerate(pools):
                    pool.set_mla_kv_buffer(
                        SimpleNamespace(layer_id=0),
                        loc.to(device),
                        nope.to(device),
                        rope.to(device),
                    )
                    buf = pool.kv_buffer[0].float().cpu()
                    rows = torch.nonzero(buf[:, 0, 0]).squeeze(1)
                    self.assertTrue(torch.equal(rows, torch.arange(PS, PS + size)))
                    self.assertTrue((buf[rows, 0, 16:] == 7).all())
                    owned = pool.placement.local_mask(real, rank)
                    local_rows = pool.placement.local_index(real[owned])
                    self.assertTrue(
                        torch.equal(
                            buf[local_rows, 0, :2],
                            nope[: real.numel()][owned][:, 0, :2].float(),
                        )
                    )


class TestLayerAheadGather(CustomTestCase):
    """Pack on compute; one fork wait, all-gather and ready on the gather stream."""

    def _stub(self, shard_size=2, shard_rank=1, block=3, rows=16):
        calls = []

        class _Event:
            def __init__(self, name):
                self.name = name

            def record(self, stream=None):
                calls.append(("record", self.name, stream))

        class _Comm:
            @contextmanager
            def change_state(self, enable):
                calls.append(("enable", enable))
                yield

            def all_gather(self, out, send, sizes=None, stream=None):
                calls.append(("all_gather", out, send, stream))

        gather_stream = SimpleNamespace(
            wait_event=lambda e: calls.append(("wait", e.name))
        )
        pool = torch.arange(rows * 2, dtype=torch.float32).view(rows, 2)
        stub = SimpleNamespace(
            start_layer=0,
            layer_num=4,
            shard_size=shard_size,
            shard_rank=shard_rank,
            _epoch=5,
            _send_rows=torch.tensor([4, 9, 0][:block]),
            _gather_views={},
            _fork_event=_Event("fork"),
            _multicast_gather=None,
            kv_gather_stream=gather_stream,
            kv_gather_comm=_Comm(),
            layer_transfer_counter=None,
            _slots=[
                SimpleNamespace(
                    tensors={"kv": torch.full((shard_size * block + 2, 2), -1.0)},
                    ready=_Event(f"ready{i}"),
                    resident_key=None,
                )
                for i in range(2)
            ],
        )
        stub._gather_pairs = lambda local_layer: [(pool + 100 * local_layer, "kv")]
        stub._gather_send_rows = lambda name: stub._send_rows
        return stub, calls, pool

    def test_packs_on_compute_and_gathers_on_gather_stream(self):
        stub, calls, pool = self._stub()
        PageInterleaveKVPoolMixin._prefetch_layer(stub, 1)
        slot = stub._slots[1]
        block = 3
        send = slot.tensors["kv"][block : 2 * block]
        self.assertTrue(torch.equal(send, (pool + 100)[stub._send_rows]))
        kinds = [c[0] for c in calls]
        self.assertEqual(kinds, ["record", "wait", "enable", "all_gather", "record"])
        self.assertIsNone(calls[0][2])  # fork recorded on the current stream
        _, out, sent, stream = calls[3]
        self.assertIs(stream, stub.kv_gather_stream)
        self.assertEqual(out.data_ptr(), slot.tensors["kv"].data_ptr())
        self.assertEqual(out.shape[0], 2 * block)
        self.assertEqual(sent.data_ptr(), send.data_ptr())
        self.assertEqual(calls[4][1:], ("ready1", stub.kv_gather_stream))
        self.assertEqual(slot.resident_key, (1, 5))


class TestShardSendFilter(CustomTestCase):
    """P/D send side: rank r sends the pages with l % N == r, as its local page
    l // N, at their request-global send positions."""

    def test_single_host_tensor_page_preserves_ownership_and_send_position(self):
        # A short last chunk has one page. NumPy must treat its torch-derived
        # mask as a boolean mask, not scalar index 0/1.
        for rank in range(N):
            with self.subTest(rank=rank):
                local, positions = filter_kv_indices_for_shard_rank(
                    kv_indices=torch.tensor([5], dtype=torch.int32),
                    index_slice=slice(64, 65),
                    shard_rank=rank,
                    shard_size=N,
                )
                self.assertIsInstance(local, np.ndarray)
                np.testing.assert_array_equal(local, [1] if rank == 1 else [])
                np.testing.assert_array_equal(positions, [64] if rank == 1 else [])

    def test_ranks_partition_a_rotated_chunk(self):
        # A base-2 rotated chain: owners are not position-congruent.
        pages = np.array(_chain_pages(base=2, n_pages=9), dtype=np.int64)
        positions = []
        for rank in range(N):
            local, pos = filter_kv_indices_for_shard_rank(
                kv_indices=pages,
                index_slice=slice(20, 29),
                shard_rank=rank,
                shard_size=N,
            )
            np.testing.assert_array_equal(pages[pos - 20] % N, rank)
            np.testing.assert_array_equal(local, pages[pos - 20] // N)
            positions.append(pos)
        np.testing.assert_array_equal(
            np.sort(np.concatenate(positions)), np.arange(20, 29)
        )

    def test_empty_chunk_is_skipped_unless_final(self):
        # One page per owner 0..3, sent as two 2-page chunks.
        pages = np.array(_chain_pages(base=0, n_pages=4), dtype=np.int64)
        for rank, expect_skip in ((3, [True, False]), (1, [False, False])):
            sender = SimpleNamespace(
                kv_mgr=SimpleNamespace(kv_shard_rank=rank, kv_shard_size=N),
                curr_idx=0,
                num_kv_indices=len(pages),
            )
            skips = [
                CommonKVSender._prepare_send_indices(sender, chunk)[3]
                for chunk in (pages[:2], pages[2:])
            ]
            self.assertEqual(skips, expect_skip)


# ---- HiCache host offload ------------------------------------------------------


def _host_pool(
    shard_rank, device_pages=32, *, shard_size=N, layout="layer_first", is_mla=True
):
    """A real host pool (CPU, unpinned) striped for the given rank."""
    device_args = dict(
        size=device_pages * PS,
        page_size=PS,
        dtype=torch.float16,
        layer_num=2,
        start_layer=0,
        end_layer=2,
        device="cpu",
        enable_memory_saver=False,
    )
    if is_mla:
        device_pool = MLATokenToKVPool(
            **device_args,
            kv_lora_rank=8,
            qk_rope_head_dim=8 if layout == "page_unified" else 4,
        )
        host_pool_type = MLATokenToKVPoolHost
        host_args = {"target_layer_num": device_pool.layer_num}
    else:
        device_pool = MHATokenToKVPool(
            **device_args,
            head_num=2,
            head_dim=8,
            enable_alt_stream=False,
            kv_cache_layout="nhd",
        )
        host_pool_type = MHATokenToKVPoolHost
        host_args = {"head_group_num": 2}

    # These tiny CPU fixtures test ownership, not the machine's free-RAM budget.
    with (
        unittest.mock.patch(
            "sglang.srt.mem_cache.pool_host.base.host_memory_preflight",
            side_effect=lambda lengths, *args: (sum(lengths), sum(lengths)),
        ),
        unittest.mock.patch(
            "sglang.srt.mem_cache.pool_host.common.alloc_mmap",
            side_effect=lambda dims, dtype: torch.empty(dims, dtype=dtype),
        ),
        unittest.mock.patch.object(HostKVCache, "_init_page_unified_staging"),
    ):
        host_pool = host_pool_type(
            device_pool.get_device_pool_infos()[0].buffer_info,
            host_to_device_ratio=2.0,
            host_size=0,
            page_size=PS,
            layout=layout,
            pin_memory=False,
            device="cpu",
            device_capacity_tokens=device_pool.size,
            start_layer=device_pool.start_layer,
            end_layer=device_pool.end_layer,
            **host_args,
        )

    return PageInterleaveHostPool(
        host_pool,
        PageInterleavePlacement(_make_spec(shard_rank, shard_size=shard_size)),
    )


def _page_classes(indices):
    return (indices[::PS] // PS % N).tolist()


def _whole_pages(indices):
    pages = indices[::PS] // PS
    return (pages[:, None] * PS + torch.arange(PS)).reshape(-1)


class TestShardedHostSlots(CustomTestCase):
    """Host slots share the device's widened space and owner classes, so a
    backup's host pages land on the ranks that hold its device pages."""

    def test_component_only_backup_needs_no_full_page_owner(self):
        pool = _host_pool(0)
        before = pool.available_size()
        slots = pool.alloc(0)
        self.assertEqual(slots.numel(), 0)
        self.assertEqual(slots.dtype, torch.int64)
        self.assertEqual(pool.available_size(), before)
        with self.assertRaises(AssertionError):
            pool.alloc(PS)

    def test_rows_stay_per_rank_and_the_index_space_widens(self):
        pool = _host_pool(shard_rank=1)
        # ratio x the per-rank device pool, page-aligned (+1 page), as unsharded.
        self.assertEqual(pool.size, (2 * 32 + 1) * PS)
        self.assertEqual(pool.logical_size, N * pool.size)
        # Every slot maps into this rank's host rows; local page 0 stays unused.
        slots = pool.alloc(pool.available_size(), start_owner=0)
        self.assertEqual(slots.numel(), N * (pool.size - PS))
        self.assertLess(int(pool.placement.local_index(slots).max()), pool.size)

    def test_slots_are_mirrored_across_ranks(self):
        """A pure function of the mirrored alloc/free stream: the tree's host
        values agree on every shard rank."""

        def run(pool):
            first = pool.alloc(5 * PS, start_owner=2)
            pool.free(first[: 2 * PS])
            return torch.cat([first, pool.alloc(3 * PS, start_owner=0)])

        outs = [run(_host_pool(r)) for r in range(N)]
        for out in outs[1:]:
            self.assertTrue(torch.equal(out, outs[0]))


class TestOwnedRows(CustomTestCase):
    def test_round_trip_through_host_restores_every_stripe(self):
        """N simulated ranks: write a chain into owner rows, back it up with
        each rank copying only its narrowed rows, evict, re-allocate with the
        host pages' owners, load back the same way, and read every token."""
        allocator = _make_allocator()
        pools = [_host_pool(r) for r in range(N)]
        dev = [torch.zeros(33 * PS) for _ in range(N)]
        hst = [torch.zeros(pools[0].size) for _ in range(N)]
        placement = PageInterleavePlacement(_make_spec())

        chain = allocator.alloc_cyclic(start_class=3, need_size=9 * PS)
        values = torch.arange(chain.numel(), dtype=torch.float32) + 1000
        owners = placement.owner_of(chain)
        for r in range(N):
            dev[r][placement.local_index(chain[owners == r])] = values[owners == r]

        start_owner = int(chain[0]) // PS % N
        host = [p.alloc(chain.numel(), start_owner=start_owner) for p in pools][0]
        for r in range(N):
            h_rows, d_rows = pools[r].owned_rows(
                host_indices=host, device_indices=chain
            )
            hst[r][h_rows] = dev[r][d_rows]

        allocator.free(chain)
        allocator.alloc_cyclic(start_class=0, need_size=5 * PS)  # churn
        for r in range(N):
            dev[r].zero_()

        reload = allocator.alloc_cyclic(
            start_class=int(host[0]) // PS % N, need_size=host.numel()
        )
        self.assertFalse(torch.equal(reload, chain))
        self.assertEqual(_page_classes(reload), _page_classes(chain))
        for r in range(N):
            h_rows, d_rows = pools[r].owned_rows(
                host_indices=host, device_indices=reload
            )
            dev[r][d_rows] = hst[r][h_rows]

        owners = placement.owner_of(reload)
        for r in range(N):
            got = dev[r][placement.local_index(reload[owners == r])]
            self.assertTrue(torch.equal(got, values[owners == r]))

    def test_controller_narrows_before_moving_indices(self):
        pool = _host_pool(shard_rank=2)
        device = _make_allocator().alloc_cyclic(start_class=0, need_size=6 * PS)
        host = pool.alloc(6 * PS, start_owner=0)
        controller = HybridCacheController.__new__(HybridCacheController)
        controller.is_kv_sharded = True
        entry = PoolEntry(
            name=PoolName.KV, host_pool=pool, device_pool=object(), layer_mapper=None
        )
        indexer = PoolEntry(
            name=PoolName.INDEXER,
            host_pool=SimpleNamespace(can_use_write_back_jit=False),
            device_pool=object(),
            layer_mapper=None,
        )
        controller.mem_pool_host = SimpleNamespace(
            anchor_entry=entry, entry_map={PoolName.INDEXER: indexer}
        )
        controller.move_indices = lambda h, d: (h, d)
        sidecar = PoolTransfer(
            name=PoolName.INDEXER,
            host_indices=host,
            device_indices=device,
            indices_from_pool=PoolName.KV,
        )
        operation = SimpleNamespace(
            host_indices=host, device_indices=device, pool_transfers=[sidecar]
        )
        with unittest.mock.patch.object(
            pool, "owned_rows", wraps=pool.owned_rows
        ) as resolve:
            prepared = controller._move_op_indices(operation)
            resolve.assert_called_once()
        transfer, indexer_transfer = controller._l2_transfers(*prepared)
        h_rows, d_rows = transfer.host_indices, transfer.device_indices
        self.assertIs(operation.host_indices, host)
        self.assertIs(operation.device_indices, device)
        self.assertIs(sidecar.host_indices, host)
        self.assertIs(sidecar.device_indices, device)
        self.assertIsNot(prepared[2][0], sidecar)
        self.assertTrue(torch.equal(indexer_transfer.host_indices, h_rows))
        self.assertTrue(torch.equal(indexer_transfer.device_indices, d_rows))
        expected = pool.owned_rows(host_indices=host, device_indices=device)
        self.assertTrue(torch.equal(h_rows, expected[0]))
        self.assertTrue(torch.equal(d_rows, expected[1]))
        self.assertEqual(h_rows.numel(), PS)  # classes 0,1,2,3,0,1: one 2


class TestShardedStorageAttach(CustomTestCase):
    def _controller(
        self,
        rank,
        host_memory_mode="cache",
        *,
        sidecar=False,
        is_mla=True,
        shard_size=2,
        layout="page_unified",
        sharded=True,
    ):
        pool = _host_pool(
            rank, device_pages=2, shard_size=shard_size, layout=layout, is_mla=is_mla
        )
        if not sharded:
            pool = pool.host_pool
        controller = object.__new__(HiCacheController)
        controller.mem_pool_host = pool
        controller.storage_host_pool = pool
        device_pool_type = MLATokenToKVPool if is_mla else MHATokenToKVPool
        controller.mem_pool_device = object.__new__(device_pool_type)
        controller.mem_pool_device.dtype = pool.dtype
        if sidecar:
            anchor = SimpleNamespace(
                name=PoolName.KV,
                host_pool=pool,
                device_pool=controller.mem_pool_device,
                packed_draft_device_pools=(),
            )
            controller.mem_pool_host = SimpleNamespace(
                layout=layout,
                entries=[
                    anchor,
                    SimpleNamespace(name=PoolName.INDEXER, host_pool=object()),
                ],
                anchor_entry=anchor,
            )
        controller.page_size = PS
        controller.host_memory_mode = host_memory_mode
        controller.enable_storage = False
        controller.enable_storage_metrics = False
        controller.storage_stop_event = threading.Event()
        controller._stop_storage_threads = unittest.mock.Mock()
        controller._create_sync_groups = unittest.mock.Mock(return_value=[])
        controller._start_storage_threads = unittest.mock.Mock()
        return controller

    def _attach(
        self,
        controller,
        rank=0,
        storage_backend="file",
        *,
        key_scheme="unified",
        extra_config=None,
        cp_rank=0,
        cp_size=1,
        attn_tp_size=2,
        file_storage_path=None,
    ):
        parallel = SimpleNamespace(
            tp_rank=cp_rank * attn_tp_size + rank,
            tp_size=cp_size * attn_tp_size,
            pp_rank=0,
            pp_size=1,
            attn_tp_rank=rank,
            attn_tp_size=attn_tp_size,
            attn_dcp_size=1,
            attn_dcp_rank=0,
        )
        controller.get_attn_cp_rank_and_size = lambda: (cp_rank, cp_size)
        with (
            unittest.mock.patch.object(
                cache_controller_module, "get_parallel", return_value=parallel
            ),
            unittest.mock.patch.object(
                cache_controller_module, "is_dp_attention_enabled", return_value=False
            ),
            unittest.mock.patch.object(
                cache_controller_module,
                "get_memory",
                return_value=SimpleNamespace(
                    hicache_storage_key_scheme=key_scheme,
                    hicache_storage_head_partition=1,
                    hicache_storage_layer_partition=1,
                ),
            ),
            unittest.mock.patch.object(
                cache_controller_module,
                "get_serving",
                return_value=SimpleNamespace(file_storage_path=file_storage_path),
            ),
        ):
            controller.attach_storage_backend(
                storage_backend=storage_backend,
                prefetch_threshold=PS,
                model_name="model",
                storage_backend_extra_config=extra_config,
            )

    def test_reattach_uses_the_current_file_storage_path(self):
        """The launch flag reaches a runtime attach without sticking to the caller's config."""
        env = "SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR"
        for backend in ("file", "fast_file"):
            with (
                self.subTest(backend=backend),
                tempfile.TemporaryDirectory() as root,
                unittest.mock.patch.dict(os.environ),
            ):
                os.environ.pop(env, None)
                controller = self._controller(0, layout="page_first", sharded=False)
                extra_config = {"tp_lcm_size": 4}

                def attached_path(flag, extra_config):
                    self._attach(
                        controller,
                        storage_backend=backend,
                        key_scheme="rank-suffix",
                        extra_config=extra_config,
                        file_storage_path=f"{root}/{flag}",
                    )
                    path = controller.storage_backend.file_path
                    controller.detach_storage_backend()
                    return path

                for flag in ("first", "second"):
                    path = attached_path(flag, extra_config)
                    self.assertTrue(path.startswith(f"{root}/{flag}"), path)
                self.assertEqual(extra_config, {"tp_lcm_size": 4})

                explicit = {"file_storage_path": f"{root}/explicit"}
                path = attached_path("flag", explicit)
                self.assertTrue(path.startswith(f"{root}/explicit"), path)

    def test_attach_rejects_unsupported_storage_before_creating_a_backend(self):
        for backend, mode, layout, key_scheme, error, message in (
            (
                "dynamic",
                "cache",
                "layer_first",
                "rank-suffix",
                ValueError,
                "dynamic",
            ),
            (
                "fast_file",
                "cache",
                "page_unified",
                "unified",
                NotImplementedError,
                "fast_file",
            ),
            (
                "file",
                "buffer_only",
                "page_unified",
                "unified",
                ValueError,
                "host-memory-mode cache",
            ),
            (
                "file",
                "cache",
                "layer_first",
                "rank-suffix",
                ValueError,
                "key-scheme unified",
            ),
            (
                "file",
                "cache",
                "layer_first",
                "unified",
                NotImplementedError,
                "requires page_unified KV pools",
            ),
        ):
            with (
                self.subTest(
                    backend=backend,
                    mode=mode,
                    layout=layout,
                    key_scheme=key_scheme,
                ),
                unittest.mock.patch.object(
                    StorageBackendFactory, "create_backend"
                ) as create_backend,
                self.assertRaisesRegex(error, message),
            ):
                self._attach(
                    self._controller(0, mode, layout=layout),
                    storage_backend=backend,
                    key_scheme=key_scheme,
                )
            create_backend.assert_not_called()

    def test_writer_election(self):
        topologies = (
            (True, 1, {0, 1}),
            (True, 2, {0, 2}),
            (False, 2, {0, 1, 2, 3}),
        )
        for backend, (is_mla, cp_size, writers) in product(
            ("file", "mooncake"), topologies
        ):
            for cp_rank, tp_rank in product(range(cp_size), range(2)):
                with (
                    self.subTest(
                        backend=backend,
                        is_mla=is_mla,
                        cp_rank=cp_rank,
                        tp_rank=tp_rank,
                    ),
                    unittest.mock.patch.object(StorageBackendFactory, "create_backend"),
                ):
                    owner = cp_rank if cp_size > 1 else tp_rank
                    controller = self._controller(owner, is_mla=is_mla)
                    self._attach(
                        controller,
                        tp_rank,
                        cp_rank=cp_rank,
                        cp_size=cp_size,
                        storage_backend=backend,
                    )
                    config = controller.storage_config
                    self.assertTrue(config.kv_sharded_store)
                    self.assertEqual(config.model_name, "model-dtype_float16")
                    self.assertEqual(
                        config.is_storage_writer, cp_rank * 2 + tp_rank in writers
                    )
                    chunk_count = 2 if is_mla else 4
                    self.assertEqual(len(config.unified_suffixes), chunk_count)
                    self.assertEqual(len(config.unified_chunk_spans), chunk_count)

    def test_mooncake_sharded_and_unsharded_use_the_same_unified_keys(self):
        sharded = self._controller(1, is_mla=False)
        unsharded = self._controller(0, is_mla=False, sharded=False)
        with unittest.mock.patch.object(StorageBackendFactory, "create_backend"):
            self._attach(sharded, 1, storage_backend="mooncake", cp_rank=1, cp_size=2)
            self._attach(unsharded, 1, storage_backend="mooncake")
        source = sharded.storage_config
        reader = unsharded.storage_config
        self.assertNotEqual(source.tp_rank, reader.tp_rank)
        self.assertEqual(source.model_name, reader.model_name)
        self.assertEqual(source.unified_suffixes, reader.unified_suffixes)
        self.assertEqual(source.unified_chunk_spans, reader.unified_chunk_spans)

    def _check_owner_rotation(self, is_mla):
        cp_size = 1 if is_mla else 2
        keys = ["page-0", "page-1"]
        operation = SimpleNamespace(request_id="test", is_terminated=lambda: False)
        controllers = {}
        expected = {}
        extra_config = {"max_size": 0, "min_free_space": 0}
        with (
            tempfile.TemporaryDirectory() as directory,
            envs.SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR.override(directory),
        ):
            for cp_rank, tp_rank in product(range(cp_size), range(2)):
                owner = tp_rank if is_mla else cp_rank
                head = 0 if is_mla else tp_rank
                controller = self._controller(owner, is_mla=is_mla)
                self._attach(
                    controller,
                    tp_rank,
                    cp_rank=cp_rank,
                    cp_size=cp_size,
                    extra_config=extra_config,
                )
                self.assertFalse(controller.backup_skip)
                pool = controller.storage_host_pool
                source = pool.alloc(len(keys) * PS, start_owner=0)
                row = pool.placement.local_index(source[owner * PS])
                page = torch.full_like(
                    pool.get_dummy_flat_data_page(), 10 * head + owner + 1
                )
                pool.set_from_flat_data_page(row, page)
                self.assertTrue(controller.page_set_func(keys, source))
                pool.free(source)
                pool.kv_buffer.zero_()
                controllers[head, owner] = controller
                expected[head, owner] = page

            for (head, owner), controller in controllers.items():
                pool = controller.storage_host_pool
                target = pool.alloc(len(keys) * PS, start_owner=1)
                self.assertEqual(
                    controller.storage_backend.batch_exists(keys), len(keys)
                )
                self.assertEqual(
                    controller.page_get_func(operation, keys, target), len(keys)
                )
                position = (owner - 1) % len(keys)
                row = pool.placement.local_index(target[position * PS])
                torch.testing.assert_close(
                    pool.get_data_page(row), expected[head, position]
                )
                missing_keys = keys.copy()
                missing_keys[position] = "missing-page"
                self.assertEqual(
                    controller.page_get_func(operation, missing_keys, target), position
                )

            reader = self._controller(0, is_mla=is_mla, sharded=False)
            self._attach(
                reader, attn_tp_size=1 if is_mla else 2, extra_config=extra_config
            )
            pool = reader.storage_host_pool
            rows = pool.alloc(len(keys) * PS)
            self.assertEqual(reader.page_get_func(operation, keys, rows), len(keys))
            for position, row in enumerate(rows[::PS]):
                torch.testing.assert_close(
                    pool.get_data_page(row), expected[0, position]
                )

    def test_file_reads_plain_tp_mla_pages_after_owner_rotation(self):
        self._check_owner_rotation(is_mla=True)

    def test_file_reads_gqa_head_partitions_after_cp_owner_rotation(self):
        self._check_owner_rotation(is_mla=False)

    def test_attach_rejects_sidecars_before_creating_a_backend(self):
        for backend, error in (
            ("file", "Unified file storage does not support sidecar pools"),
            ("mooncake", "SWA sidecar pools only"),
        ):
            with (
                self.subTest(backend=backend),
                unittest.mock.patch.object(
                    StorageBackendFactory, "create_backend"
                ) as create_backend,
                self.assertRaisesRegex(NotImplementedError, error),
            ):
                self._attach(self._controller(0, sidecar=True), storage_backend=backend)
            create_backend.assert_not_called()

    def test_mooncake_attach_rejects_unsupported_configs_before_creating_backend(self):
        for controller_args, attach_args, error, message in (
            (
                {"host_memory_mode": "buffer_only"},
                {},
                ValueError,
                "host-memory-mode cache",
            ),
            (
                {"layout": "page_first"},
                {"key_scheme": "rank-suffix"},
                ValueError,
                "key-scheme unified",
            ),
            ({}, {"extra_config": {"tp_lcm_size": 8}}, ValueError, "tp_lcm_size"),
            (
                {"layout": "page_first", "is_mla": False},
                {},
                NotImplementedError,
                "requires page_unified KV pools",
            ),
        ):
            with (
                self.subTest(controller_args=controller_args, attach_args=attach_args),
                unittest.mock.patch.object(
                    StorageBackendFactory, "create_backend"
                ) as create_backend,
                self.assertRaisesRegex(error, message),
            ):
                self._attach(
                    self._controller(0, **controller_args),
                    storage_backend="mooncake",
                    **attach_args,
                )
            create_backend.assert_not_called()

    def test_mooncake_prefetch_acknowledges_all_batches_after_failure_or_cancel(self):
        page_count = 6
        for failure, prefix in (("read", PS), ("cancel", 2 * PS)):
            with (
                self.subTest(failure=failure),
                unittest.mock.patch.object(
                    cache_controller_module, "STORAGE_BATCH_SIZE", 2
                ),
                unittest.mock.patch.object(StorageBackendFactory, "create_backend"),
            ):
                streams = []
                for rank in range(N):
                    controller = self._controller(rank, shard_size=N)
                    self._attach(
                        controller,
                        rank,
                        attn_tp_size=N,
                        storage_backend="mooncake",
                    )
                    rows = controller.storage_host_pool.alloc(
                        page_count * PS, start_owner=1
                    )
                    controller.storage_backend.batch_get_v1.side_effect = (
                        IOError("failed read")
                        if failure == "read" and rank == 2
                        else lambda keys, *args: [True] * len(keys)
                    )
                    acks = []
                    controller.prefetch_sync_queue = SimpleNamespace(put=acks.append)
                    operation = SimpleNamespace(
                        request_id="request",
                        prefix_keys=None,
                        hash_value=[f"k{i}" for i in range(page_count)],
                        host_indices=rows,
                        is_terminated=(
                            unittest.mock.Mock(side_effect=[False, True])
                            if failure == "cancel" and rank == 2
                            else lambda: False
                        ),
                    )
                    controller._page_transfer(operation)
                    streams.append([ack.completed_tokens for ack in acks])
                self.assertEqual([len(stream) for stream in streams], [3] * N)
                self.assertEqual([min(acks) for acks in zip(*streams)], [prefix] * 3)

    def test_mooncake_write_exception_is_reported_as_failure(self):
        controller = self._controller(1)
        with unittest.mock.patch.object(StorageBackendFactory, "create_backend"):
            self._attach(controller, 1, storage_backend="mooncake")
        controller.storage_backend.batch_set_v1.side_effect = IOError("failed write")
        rows = controller.storage_host_pool.alloc(PS, start_owner=1)
        self.assertFalse(controller.page_set_func(["page"], rows))

    def test_registered_backend_keeps_its_storage_config_and_io(self):
        controller = self._controller(
            1, host_memory_mode="buffer_only", layout="layer_first"
        )
        pool = controller.storage_host_pool
        pool.host_pool.storage_format_tag = "external-format"
        with (
            unittest.mock.patch(
                "sglang.srt.arg_groups.kv_shard_hook._KV_SHARD_STORAGE_BACKENDS",
                {"file", "mooncake", "dynamic"},
            ),
            unittest.mock.patch.object(
                StorageBackendFactory, "create_backend"
            ) as create_backend,
        ):
            self._attach(
                controller, 1, storage_backend="dynamic", key_scheme="rank-suffix"
            )

        config = controller.storage_config
        create_backend.assert_called_once_with("dynamic", config, pool)
        self.assertEqual(config.model_name, "model-external-format-dtype_float16")
        self.assertFalse(config.kv_sharded_store)
        self.assertTrue(controller.backup_skip)
        self.assertEqual(controller.page_get_func, controller._generic_page_get)
        self.assertEqual(controller.page_set_func, controller._generic_page_set)


@parameterized_class(("tree_core_backend",), [("python",), ("rust",)])
class TestPrefetchRotation(_TreeCoreBackendCase):
    """An L3 prefetch lands host-only nodes: their host pages are drawn in the
    chain's owner phase and the nodes carry the chain's rotation base."""

    def test_root_prefetch_adopts_a_chain_or_seeds_a_new_one(self):
        """A root-anchored prefetch whose prefix a chain took since issue must
        draw that chain's base, or insert_host declines the whole read."""
        tree = _unified_tree()
        _insert(tree, list(range(8)), rotation_base=1)
        allocator = _make_allocator()
        allocator.alloc_cyclic(start_class=0, need_size=3 * PS)  # classes 0,1,2 used
        cache = SimpleNamespace(
            token_to_kv_pool_allocator=allocator,
            tree_core=tree.tree_core,
            _uses_sharded_storage=lambda: True,
        )
        root = tree.tree_core.root_node_handle()
        anchor = tree.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", list(range(8)))))
        ).last_device_node

        def base_of(node, tokens):
            key = RadixKey(array("q", tokens))
            return UnifiedRadixCache._prefetch_rotation_base(cache, node, key)

        self.assertEqual(base_of(root, list(range(4)) + [7] * 8), 1)  # adopted
        self.assertEqual(base_of(root, [9] * 8), 3)  # least-full class
        self.assertEqual(base_of(anchor, [9] * 8), 1)  # the anchor chain's base

    def test_insert_host_stamps_and_declines_a_cross_base_graft(self):
        tree = _unified_tree()
        core = tree.tree_core
        root = core.root_node_handle()
        existing = _insert(tree, list(range(8)), rotation_base=1).last_device_node

        def host(tokens):
            return torch.arange(len(tokens), dtype=torch.int64)

        tokens = list(range(100, 108))
        result = core.insert_host(
            root,
            RadixKey(array("q", tokens)),
            host(tokens),
            ["a", "b"],
            rotation_base=2,
        )
        self.assertEqual(core.rotation_base_of(result.inserted_host_node), 2)

        # Same first page as the base-1 chain, other base: declined untouched.
        sizes_before = core.total_size()
        tokens = list(range(4)) + [7, 7, 7, 7]
        result = core.insert_host(
            root,
            RadixKey(array("q", tokens)),
            host(tokens),
            ["c", "d"],
            rotation_base=3,
        )
        self.assertTrue(result.host_insert_dropped)
        self.assertEqual(result.prefix_len, 0)
        self.assertEqual(_match_len(tree, list(range(8))), 8)
        self.assertEqual(core.rotation_phase_of(existing), 1)
        self.assertEqual(core.total_size(), sizes_before)


class TestOwnerMatchedLoadBack(CustomTestCase):
    def test_alloc_cyclic_continues_the_given_class(self):
        out = _make_allocator().alloc_cyclic(start_class=3, need_size=6 * PS)
        self.assertEqual(_page_classes(out), [3, 0, 1, 2, 3, 0])
        self.assertTrue(torch.equal(out, _whole_pages(out)))

    def test_alloc_cyclic_defers_when_a_class_is_short(self):
        allocator = _make_allocator(pages_per_rank=2)
        allocator.alloc_cyclic(start_class=1, need_size=PS)
        allocator.alloc_cyclic(start_class=1, need_size=PS)
        before = allocator.class_free_page_counts()
        self.assertIsNone(allocator.alloc_cyclic(start_class=1, need_size=PS))
        self.assertEqual(allocator.class_free_page_counts(), before)
        self.assertIsNotNone(allocator.alloc_cyclic(start_class=2, need_size=PS))

    def test_controller_load_draws_the_host_pages_owners(self):
        host = _host_pool(0).alloc(5 * PS, start_owner=2)
        controller = SimpleNamespace(
            mem_pool_device_allocator=_make_allocator(),
            kv_storage=None,
            device="cpu",
            load_queue=[],
            _resolve_device_transfers=lambda *args, **kwargs: None,
        )
        device = HybridCacheController.load(controller, host_indices=host)
        self.assertEqual(_page_classes(device), _page_classes(host))
        self.assertEqual(len(controller.load_queue), 1)


@parameterized_class(("tree_core_backend",), [("python",), ("rust",)])
class TestRotationPhase(_TreeCoreBackendCase):
    """The backup's host start class: rotation base + the node's first
    position-page, read host-side (the device value is on the GPU)."""

    def _phase(self, tree, tokens):
        node = tree.match_prefix(
            MatchPrefixParams(key=RadixKey(array("q", tokens)))
        ).last_device_node
        return tree.tree_core.rotation_phase_of(node)

    def test_phase_counts_the_pages_above_the_node(self):
        tree = _unified_tree()
        _insert(tree, list(range(12)), rotation_base=2)
        # Split the 3-page node after 2 pages and hang a 1-page sibling there.
        probe = list(range(8)) + [99, 98, 97, 96]
        _insert(tree, probe, rotation_base=2)
        self.assertEqual(self._phase(tree, list(range(8))), 2)
        self.assertEqual(self._phase(tree, list(range(12))), 2 + 2)
        self.assertEqual(self._phase(tree, probe), 2 + 2)


def _sharded_unified_tree(pages_per_rank=8):
    """A UnifiedRadixCache over the sharded allocator; the tree core comes
    from the backend override."""
    allocator = _make_allocator(pages_per_rank=pages_per_rank)
    tree = UnifiedRadixCache(
        CacheInitParams(
            disable=False,
            req_to_token_pool=ReqToTokenPool(
                size=8, row_width=256, device="cpu", enable_memory_saver=False
            ),
            token_to_kv_pool_allocator=allocator,
            page_size=PS,
            eviction_policy="lru",
            tree_slots=tree_slots_of((ComponentType.FULL,)),
        )
    )
    return tree, allocator


@contextmanager
def _spy_free_pages(allocator):
    """Record (pages, start class) for every page run the allocator frees."""
    freed = []
    real_free_pages = allocator._free_pages

    def spy(pages, start_class=None):
        freed.append((len(pages), start_class))
        return real_free_pages(pages, start_class)

    with unittest.mock.patch.object(allocator, "_free_pages", side_effect=spy):
        yield freed


@parameterized_class(("tree_core_backend",), [("python",), ("rust",)])
class TestTreeFreesCarryRotationPhase(_TreeCoreBackendCase):
    """The tree's own frees (an insert's duplicate pages, evicted values) carry
    their first page's rotation phase, so the sharded allocator returns every
    page to its owner class without reading anything back."""

    def test_tree_frees_type_pages_by_rotation_phase(self):
        tree, allocator = _sharded_unified_tree()
        base = 1
        first = list(range(3 * PS))
        _insert(
            tree,
            first,
            rotation_base=base,
            value=_alloc_extend(allocator, 0, 3 * PS, rotation_base=base),
        )
        # A second request computed the first two pages again under the same
        # base and adds one of its own: its insert splits the cached node and
        # frees the request's two duplicate pages.
        second = first[: 2 * PS] + [7] * PS
        row = _alloc_extend(allocator, 0, 3 * PS, rotation_base=base)
        with _spy_free_pages(allocator) as freed:
            _insert(tree, second, rotation_base=base, value=row)
            dup_frees = list(freed)
            tree.evict_for_alloc(KVDemand(full_tokens=allocator.size))
        # Duplicates start at position-page 0 of a base-1 chain: class 1.
        self.assertEqual(dup_frees, [(2, 1)])
        # The two 1-page leaves sit at position-page 2 (class 3); their
        # shared 2-page parent at position-page 0 (class 1).
        self.assertEqual(sorted(freed), [(1, 3), (1, 3), (2, 1), (2, 1)])
        self.assertEqual(allocator.class_free_page_counts(), [8] * N)
        allocator.debug_check_classes()


class TestGatherWaitsForLayerLoad(CustomTestCase):
    """A HiCache load-back writes pool rows on its own stream; the gather
    reads them directly, not through the waiting getters, so it waits first,
    on the gather stream so the compute stream keeps overlapping the load."""

    def _pool(self, events, counter, multicast_gather=None):
        gather_stream = SimpleNamespace(
            wait_event=lambda event: events.append("fork_wait"),
            wait_stream=lambda stream: events.append(("wait_stream", stream)),
        )

        @contextmanager
        def on_stream(stream):
            self.assertIs(stream, gather_stream)
            events.append("enter")
            yield
            events.append("exit")

        slot = SimpleNamespace(
            tensors={"k": torch.zeros(N * PS, 1)},
            ready=SimpleNamespace(record=lambda stream: events.append("ready")),
            ticket=None,
            resident_key=None,
        )

        def gather_pairs(local_layer):
            events.append(("gather", local_layer))
            return [(torch.arange(4 * PS, dtype=torch.float32)[:, None], "k")]

        return SimpleNamespace(
            start_layer=2,
            layer_num=4,
            _slots=[slot, slot],
            _epoch=1,
            _block_pages=1,
            shard_spec=SimpleNamespace(page_size=PS),
            shard_rank=1,
            shard_size=N,
            _send_rows=torch.arange(PS),
            _gather_send_rows=lambda name: torch.arange(PS, 2 * PS),
            _gather_pairs=gather_pairs,
            _gather_views={},
            _fork_event=SimpleNamespace(record=lambda: events.append("fork")),
            kv_gather_stream=gather_stream,
            _multicast_gather=multicast_gather,
            kv_gather_comm=SimpleNamespace(
                change_state=lambda enable: nullcontext(),
                all_gather=lambda out, inp, stream: events.append("all_gather"),
            ),
            device_module=SimpleNamespace(
                current_stream=lambda: "compute", stream=on_stream
            ),
            layer_transfer_counter=counter,
        )

    def test_wait_precedes_the_gather(self):
        events = []
        counter = SimpleNamespace(wait_until=lambda i: events.append(("wait", i)))
        PageInterleaveKVPoolMixin._prefetch_layer(self._pool(events, counter), 3)
        self.assertEqual(
            events,
            [
                ("wait_stream", "compute"),
                "enter",
                ("wait", 1),
                ("gather", 1),
                "exit",
                "all_gather",
                "ready",
            ],
        )

    def test_no_counter_no_wait(self):
        events = []
        PageInterleaveKVPoolMixin._prefetch_layer(self._pool(events, None), 3)
        self.assertEqual(
            events, [("gather", 1), "fork", "fork_wait", "all_gather", "ready"]
        )


class _MLADecodeRank:
    is_mla_backend = True
    is_hybrid_mla_backend = False
    attn_cp_size = pp_size = 1
    attn_cp_rank = pp_rank = 0

    def __init__(self, tp_size: int, rank: int):
        self.attn_tp_size = tp_size
        self.kv_args = KVArgs()
        self.kv_args.engine_rank = rank


class TestShardedDecodeRankMapping(CustomTestCase):
    """Every decode attn-TP rank pulls its full MLA latent from all sharded
    prefill ranks, whatever the two attn-TP sizes are."""

    def _resolve(self, prefill_attn_tp, decode_attn_tp, decode_rank):
        decode = _MLADecodeRank(decode_attn_tp, decode_rank)
        info = PrefillServerInfo(
            attn_tp_size=prefill_attn_tp,
            attn_cp_size=1,
            dp_size=1,
            pp_size=1,
            page_size=PS,
            kv_cache_dtype="bfloat16",
            follow_bootstrap_room=False,
            enable_kv_cache_sharding=True,
        )
        CommonKVManager._resolve_rank_mapping(decode, info)
        return info

    def test_decode_pulls_from_every_prefill_rank(self):
        # (prefill attn TP, decode attn TP); decode attn TP 1 is DP attention.
        for prefill_tp, decode_tp in ((2, 2), (4, 2), (2, 4), (8, 1)):
            for decode_rank in range(decode_tp):
                info = self._resolve(prefill_tp, decode_tp, decode_rank)
                self.assertIsNone(info.target_tp_rank)
                self.assertEqual(info.target_tp_ranks, list(range(prefill_tp)))
                self.assertEqual(info.required_dst_info_num, decode_tp)
                self.assertEqual(info.required_prefill_response_num, prefill_tp)


if __name__ == "__main__":
    unittest.main()
