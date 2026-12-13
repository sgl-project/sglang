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
"""`IterationIds`: one iteration's KV ids, translated once.

- the target and a fused draft get the same physical write ids, a
  pass-through reader (a private draft pool, a static pool) the virtual
  window, which is never mutated; `bind` and a split batch's `cols_slice`
  pick the same tokens in both spaces;
- a forward whose `seq_lens` do not yet count the window it writes (a
  verify, a speculative draft decode, a draft extend) reads that window past
  them;
- one iteration's forwards translate the window once per sub-pool and build
  a sub-pool's read table at most once, only when a table reader asks; the
  table covers `seq_lens + read_extent`, padded lanes reading the sink;
- only readers of the plan's own rows read its table; a pass-through reader
  gathers `req_to_token`, and a draft with its own `req_to_token` plans its
  own reads over the shared write ids (`reads_from`);
- a runner's own write buffer and a replayed graph's padded buffer are used
  as they are, the sliding-window ids naming the sink past the plan's.

  python -m pytest test/registered/unit/mem_cache/test_iteration_ids.py -v
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import torch

from sglang.srt.mem_cache.kv.alloc import runner_ids
from sglang.srt.mem_cache.kv.alloc.chain import ChainAllocator, ChainRoles
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.alloc.iteration_ids import TokenSpan
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.mem_cache.kv.layout.mha import DraftMHAView, MHASubPoolSpec
from sglang.srt.mem_cache.kv.layout.unit import draft_owner
from sglang.srt.mem_cache.layout.fused_draft import (
    DenseDraftRegion,
    FusedDraftPlacement,
)
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import (
    FakeKVCache,
    FakeUnifiedSWAKVPool,
    arena_of,
    stand_in_views,
)

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_DEV = "cpu"
_PS = 2
_FULL = IdSpaceKind.FULL
_SWA = IdSpaceKind.SLIDING_WINDOW


def _reference(req_to_token, rows, lens, v2p, width):
    """Independent derivation of a read table: each row's pages over `lens`,
    through `v2p`, the sink past them."""
    out = torch.zeros((rows.numel(), width), dtype=torch.int32)
    for b, row in enumerate(rows.tolist()):
        for c in range(min(-(-int(lens[b]) // _PS), width)):
            out[b, c] = max(int(v2p[int(req_to_token[row, c * _PS]) // _PS]), 0)
    return out


class TestIterationIds(CustomTestCase):
    def setUp(self):
        # `RunnerIds.__init__` reads `attn_dcp_size`, a derived
        # parallel width that only exists once a config is published.
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

        full_spec = MHASubPoolSpec(
            name="full",
            layer_num=2,
            head_num=2,
            head_dim=4,
            store_dtype=torch.bfloat16,
            grow_direction="down",
            draft_region=DenseDraftRegion(
                lane_num=1, head_num=1, head_dim=8, store_dtype=torch.bfloat16
            ),
        )
        swa_spec = MHASubPoolSpec(
            name="swa",
            layer_num=1,
            head_num=2,
            head_dim=4,
            store_dtype=torch.bfloat16,
            grow_direction="up",
        )
        n_full, n_swa = 32, 16
        pool = arena_of(
            total_bytes=n_full * full_spec.entry_bytes()
            + n_swa * swa_spec.entry_bytes(),
            sub_pool_specs=[full_spec, swa_spec],
            device=_DEV,
            enable_memory_saver=False,
            page_size=_PS,
            fused_draft=FusedDraftPlacement.from_counts(
                counts={"full": [1]}, regions={"full": full_spec.draft_region}
            ),
        )
        kvcache = FakeUnifiedSWAKVPool(pool)
        self.allocator = ChainAllocator(
            roles=ChainRoles(owner="full", window="swa"),
            arena=pool,
            kvcache=kvcache,
            views=stand_in_views(ChainRoles(owner="full", window="swa"), kvcache),
            device=_DEV,
            full_max_total_num_tokens=n_full,
            swa_max_total_num_tokens=n_swa,
            page_size=_PS,
            need_sort=False,
            forward_stream=None,
        )
        draft_pool = DraftMHAView(
            arena=pool,
            host_spec=pool.spec("full"),
            layout=pool.unit_layout("full"),
            owner=draft_owner(0),
            layer_lanes={0: 0},
        )
        # Every runner of one server shares the target's req_to_token.
        self.req_to_token = torch.zeros((4, 16), dtype=torch.int32)
        self.draft_pool = draft_pool
        self.target = self._runner_ids(kvcache)
        self.fused_draft = self._runner_ids(draft_pool)
        self.private_draft = self._runner_ids(FakeKVCache(64))

        # Two requests, two pages each; the second page of each is this
        # iteration's write window (one token per request).
        self.rpi = torch.tensor([1, 2], dtype=torch.int64)
        for row in (1, 2):
            ids = self.allocator.alloc(2 * _PS)
            self.assertIsNotNone(ids)
            self.req_to_token[row, : 2 * _PS] = ids.to(torch.int32)
        self.seq_lens = torch.tensor([3, 3], dtype=torch.int64)
        self.window = self.req_to_token[self.rpi, 2:4].to(torch.int64).reshape(-1)

    def _runner_ids(self, pool):
        return RunnerIds(
            req_to_token=self.req_to_token,
            token_to_kv_pool_allocator=self.allocator,
            token_to_kv_pool=pool,
            page_size=_PS,
            device=_DEV,
        )

    def _plan(self, source=None, read_extent=1):
        return (source or self.target).plan(
            req_pool_indices=self.rpi,
            seq_lens=self.seq_lens,
            seq_lens_cpu=self.seq_lens.clone(),
            write_virtual=self.window,
            read_extent=read_extent,
        )

    def test_readers_get_ids_in_their_own_space(self):
        window = self.window.clone()
        plan = self._plan()
        physical = self.allocator.translate_write_loc(window)
        self.assertTrue(torch.equal(plan.write_ids(self.target), physical))
        # A fused draft shares the target's pages: the same tensor, untranslated.
        self.assertIs(plan.write_ids(self.fused_draft), plan.write_physical)
        # A private draft pool indexes virtual ids.
        self.assertIs(plan.write_ids(self.private_draft), self.window)
        self.assertTrue(torch.equal(self.window, window))  # never mutated

    def test_precomputed_writes_seed_each_space_independently(self):
        expected = {
            kind: self.target.space(kind).write(self.window) for kind in (_FULL, _SWA)
        }
        for kinds in ((_FULL,), (_SWA,), (_FULL, _SWA)):
            with self.subTest(precomputed=kinds):
                supplied = {kind: expected[kind] for kind in kinds}
                plan = self.target.plan(
                    req_pool_indices=self.rpi,
                    seq_lens=self.seq_lens,
                    seq_lens_cpu=self.seq_lens.clone(),
                    write_virtual=self.window,
                    translated_writes=supplied,
                )
                for kind in (_FULL, _SWA):
                    ids = plan.write_ids(self.target, kind=kind)
                    torch.testing.assert_close(ids, expected[kind])
                    self.assertIs(plan.write_ids(self.target, kind=kind), ids)
                    if kind in supplied:
                        self.assertIs(ids, supplied[kind])
                self.assertIs(plan.write_ids(self.fused_draft), plan.write_physical)
                self.assertIs(plan.write_ids(self.private_draft), self.window)

    def test_cols_slice_names_a_split_batch_s_tokens(self):
        """Two-batch overlap splits a forward's tokens; each half writes its
        own tokens of the window, whatever the forward's own columns were."""
        plan = self._plan()
        bs = int(self.rpi.numel())
        everything = plan.cols_slice(None, slice(1, None))
        self.assertEqual(everything, TokenSpan(1, self.window.numel()))
        self.assertEqual(plan.cols_slice(everything, slice(1, 3)), TokenSpan(2, 4))
        # A static plan's halves, and a translating one's, both read views.
        static = self._plan(self.private_draft)
        for p, reader in ((plan, self.target), (static, self.private_draft)):
            half = p.cols_slice(None, slice(0, 2))
            self.assertIsInstance(half, TokenSpan)
            whole = p.write_ids(reader)
            ids = p.write_ids(reader, cols=half)
            self.assertTrue(torch.equal(ids, whole[:2]))
            self.assertEqual(
                ids.untyped_storage().data_ptr(), whole.untyped_storage().data_ptr()
            )
        first = plan.cols_slice(slice(0, 1), slice(None))
        width = self.window.numel() // bs
        self.assertTrue(torch.equal(first, torch.arange(bs) * width))
        ragged = torch.tensor([3, -1, 0])
        self.assertTrue(torch.equal(plan.cols_slice(ragged, slice(1, 3)), ragged[1:]))
        for cols, tokens in (
            (None, slice(1, None)),
            (everything, slice(1, 3)),
            (slice(0, 1), slice(None)),
        ):
            self.assertTrue(
                torch.equal(
                    plan.write_ids(self.target, cols=plan.cols_slice(cols, tokens)),
                    plan.write_ids(self.target, cols=cols)[tokens],
                )
            )

    def test_one_iteration_translates_once(self):
        writes, builds = [], []
        real_write = self.allocator.translate_write_loc
        real_build = runner_ids.build_kv_read_table

        swa_writes = []
        real_swa_write = self.allocator.id_spaces()[_SWA].write

        def counting_write(ids, *a, **kw):
            writes.append(ids)
            return real_write(ids, *a, **kw)

        def counting_swa_write(ids):
            swa_writes.append(ids)
            return real_swa_write(ids)

        def counting_build(**kwargs):
            builds.append(kwargs["v2p"])
            return real_build(**kwargs)

        with patch.object(runner_ids, "build_kv_read_table", counting_build):
            # The spaces hold the allocator's translates from when the
            # `RunnerIds` was built; count through them. The fused draft's full
            # space is the target's, so it counts there too.
            for reader, kind, write in (
                (self.target, _FULL, counting_write),
                (self.fused_draft, _FULL, counting_write),
                (self.target, _SWA, counting_swa_write),
            ):
                reader._spaces[kind] = msgspec.structs.replace(
                    reader.space(kind), write=write
                )
            plan = self._plan(read_extent=2)
            draft, verify, extend = (SimpleNamespace() for _ in range(3))
            plan.bind(draft, self.fused_draft, cols=slice(0, 1))
            plan.bind(verify, self.target)
            plan.bind(extend, self.fused_draft)
            bs = int(self.rpi.numel())
            for reader in (self.target, self.fused_draft):
                # What a packed stream gathers from, and a captured table.
                reader.read_source(plan, req_pool_indices=self.rpi, bs=bs + 1)
                reader.read_table(plan)
                reader.copy_page_table(
                    plan, out=torch.zeros((bs + 2, 4), dtype=torch.int32)
                )
            # The target's sliding-window layers, written and read twice.
            for _ in range(2):
                self.target.write_ids(verify, _SWA)
                self.target.read_table(plan, kind=_SWA)
                self.target.copy_page_table(
                    plan, out=torch.zeros((bs + 2, 4), dtype=torch.int32), kind=_SWA
                )
        self.assertEqual(len(writes), 1)
        self.assertEqual(len(swa_writes), 1)
        # The full and the sliding-window id space, one build each.
        self.assertEqual(len(builds), 2)
        self.assertTrue(torch.equal(verify.out_cache_loc, plan.write_physical))
        self.assertIs(extend.out_cache_loc, verify.out_cache_loc)

    def test_a_verify_reads_the_window_it_writes(self):
        def own_plan(mode, spec_info):
            return self.target.own_plan(
                SimpleNamespace(
                    forward_mode=mode,
                    spec_info=spec_info,
                    batch_size=int(self.rpi.numel()),
                    req_pool_indices=self.rpi,
                    seq_lens=self.seq_lens,
                    seq_lens_cpu=self.seq_lens.clone(),
                    out_cache_loc=self.window,
                )
            )

        width = self.window.numel() // self.rpi.numel()
        # A verify's rows read up to `draft_token_num` past their lengths, more
        # than the window when the verify is ragged.
        spec = SimpleNamespace(draft_token_num=width + 1)
        self.assertEqual(
            own_plan(ForwardMode.TARGET_VERIFY, spec).read_extent, width + 1
        )
        self.assertEqual(own_plan(ForwardMode.DECODE, spec).read_extent, width)
        # A draft extend's lengths take its window after its batch is built.
        self.assertEqual(own_plan(ForwardMode.DRAFT_EXTEND_V2, spec).read_extent, width)
        # Their lengths already count what an extend or a plain decode writes.
        self.assertEqual(own_plan(ForwardMode.EXTEND, spec).read_extent, 0)
        self.assertEqual(own_plan(ForwardMode.DECODE, None).read_extent, 0)

    def test_a_captured_first_reader_holds_the_table(self):
        """When the plan's first reader is a captured table, the table is built
        in that buffer -- no table of the plan's own, no copy -- and serves the
        plan's other readers; the same buffer again is left alone, and another
        captured reader copies it rather than building again; an eager reader
        of the batch takes the batch's rows of it."""
        builds = []
        real = runner_ids.build_kv_read_table

        def counting(**kwargs):
            builds.append(kwargs["out"])
            return real(**kwargs)

        bs = int(self.rpi.numel())
        captured = torch.full((bs + 1, 8), 7, dtype=torch.int32)
        with patch.object(runner_ids, "build_kv_read_table", counting):
            plan = self._plan(read_extent=1)
            self.target.copy_page_table(plan, out=captured)
            self.assertEqual(len(builds), 1)
            self.assertEqual(builds[0].data_ptr(), captured.data_ptr())
            table = plan.read_table(rows=bs + 1)
            self.assertEqual(table.ids.data_ptr(), captured.data_ptr())
            self.assertEqual(table.row_stride, captured.stride(0))
            # An eager reader of the batch (fa3, trtllm_mha) gets the batch's
            # rows of that table: its kernels size the batch by them.
            eager = self.target.read_table(plan, rows=bs)
            self.assertEqual(eager.ids.shape[0], bs)
            self.assertEqual(eager.row_ids.numel(), bs)
            self.assertEqual(eager.ids.data_ptr(), captured.data_ptr())
            width = table.ids.shape[1]
            reference = _reference(
                self.req_to_token,
                self.rpi,
                self.seq_lens + 1,
                self.allocator.full_v2p_page_table,
                width,
            )
            self.assertTrue(torch.equal(captured[:bs, :width], reference))
            self.assertEqual(int(captured[bs, :width].abs().sum()), 0)  # padded lane
            self.assertTrue(bool((captured[:, width:] == 7).all()))  # past the width
            self.target.copy_page_table(plan, out=captured)
            other = torch.full_like(captured, 5)
            self.target.copy_page_table(plan, out=other)
            self.assertEqual(len(builds), 1)
            self.assertTrue(torch.equal(other[:, :width], captured[:, :width]))

    def test_a_captured_table_bounds_a_build_without_host_lengths(self):
        """Without host lengths, a captured first reader narrower than a row
        has the table built in its own buffer, to its width."""
        builds = []
        real = runner_ids.build_kv_read_table

        def counting(**kwargs):
            builds.append(kwargs["out"])
            return real(**kwargs)

        bs = int(self.rpi.numel())
        row_pages = -(-self.req_to_token.shape[1] // _PS)
        captured = torch.full((bs + 1, row_pages // 2), 7, dtype=torch.int32)
        with patch.object(runner_ids, "build_kv_read_table", counting):
            plan = self.target.plan(
                req_pool_indices=self.rpi,
                seq_lens=self.seq_lens,
                seq_lens_cpu=None,
                write_virtual=self.window,
                read_extent=1,
            )
            self.target.copy_page_table(plan, out=captured)
        self.assertEqual(len(builds), 1)
        self.assertEqual(builds[0].data_ptr(), captured.data_ptr())
        self.assertEqual(builds[0].shape[1], captured.shape[1])
        reference = _reference(
            self.req_to_token,
            self.rpi,
            self.seq_lens + 1,
            self.allocator.full_v2p_page_table,
            captured.shape[1],
        )
        self.assertTrue(torch.equal(captured[:bs], reference))
        self.assertEqual(int(captured[bs].abs().sum()), 0)  # padded lane

    def test_read_table_is_built_once_and_padded_by_copy(self):
        builds = []
        real = runner_ids.build_kv_read_table

        def counting(**kwargs):
            builds.append(kwargs["v2p"])
            return real(**kwargs)

        with patch.object(runner_ids, "build_kv_read_table", counting):
            plan = self._plan(read_extent=1)
            table = plan.read_table()
            self.assertIs(plan.read_table(), table)
            # Only the space that was read.
            self.assertEqual(len(builds), 1)
            swa = plan.read_table(kind=_SWA)
            self.assertEqual(len(builds), 2)
            padded = plan.read_table(rows=4)
            padded_swa = plan.read_table(kind=_SWA, rows=4)
            self.assertEqual(len(builds), 2)  # copied, not built again
            self.assertTrue(torch.equal(padded.ids[:2], table.ids))
            self.assertEqual(int(padded.ids[2:].abs().sum()), 0)  # the sink
            self.assertTrue(torch.equal(padded_swa.ids[:2], swa.ids))
            self.assertEqual(int(padded_swa.ids[2:].abs().sum()), 0)
        # The rows cover `seq_lens + read_extent`.
        reference = _reference(
            self.req_to_token,
            self.rpi,
            self.seq_lens + 1,
            self.allocator.full_v2p_page_table,
            table.ids.shape[1],
        )
        self.assertTrue(torch.equal(table.ids, reference))

    def test_a_compact_draft_reads_its_own_rows_over_the_shared_writes(self):
        plan = self._plan()
        compact_rows = self.req_to_token.clone()
        compact = RunnerIds(
            req_to_token=compact_rows,
            token_to_kv_pool_allocator=self.allocator,
            token_to_kv_pool=self.draft_pool,
            page_size=_PS,
            device=_DEV,
        )
        lens = torch.tensor([2, 1], dtype=torch.int64)
        derived = plan.reads_from(
            compact, seq_lens=lens, seq_lens_cpu=lens.clone(), read_extent=1
        )
        # The writes are the plan's, not translated again.
        self.assertIs(derived.write_physical, plan.write_physical)
        self.assertIs(derived.write_ids(compact), plan.write_physical)
        self.assertTrue(derived.is_read_by(compact))
        compact_rows[self.rpi, :2] = compact_rows[self.rpi, 2:4]
        reference = _reference(
            compact_rows,
            self.rpi,
            lens + 1,
            self.allocator.full_v2p_page_table,
            derived.read_table().ids.shape[1],
        )
        self.assertTrue(torch.equal(derived.read_table().ids, reference))

    def test_an_npu_dcp_target_writes_rank_local_slots(self):
        """On NPU with DCP a target writes its rank's slots, while the
        scheduler, `req_to_token` and the replicated draft pool keep
        allocator-global ones: a plan's window stays global whichever runner
        built it (a target prefill handing its plan to the draft, a draft
        handing its window to the verify), the target binds it rank-local,
        and the draft binds it global."""
        parallel = SimpleNamespace(
            dcp_enabled=True, dcp_size=2, dcp_rank=1, attn_dcp_size=1
        )
        with (
            patch.object(runner_ids, "_is_npu", True),
            patch.object(runner_ids, "get_parallel", return_value=parallel),
        ):
            target, draft = (
                RunnerIds(
                    req_to_token=self.req_to_token,
                    token_to_kv_pool_allocator=self.allocator,
                    token_to_kv_pool=FakeKVCache(64),
                    page_size=4,
                    device=_DEV,
                    is_draft_worker=is_draft_worker,
                )
                for is_draft_worker in (False, True)
            )
        global_ids = torch.arange(8, 16)
        # Rank 1 of 2 owns every other 4-slot page, compacted.
        local_ids = torch.tensor([-1, -1, -1, -1, 4, 5, 6, 7])
        for source in (target, draft):
            plan = source.plan(
                req_pool_indices=self.rpi,
                seq_lens=self.seq_lens,
                seq_lens_cpu=self.seq_lens.clone(),
                write_virtual=global_ids,
            )
            target_batch, draft_batch = SimpleNamespace(), SimpleNamespace()
            plan.bind(target_batch, target)
            plan.bind(draft_batch, draft)
            self.assertTrue(torch.equal(target_batch.out_cache_loc, local_ids))
            self.assertTrue(torch.equal(draft_batch.out_cache_loc, global_ids))
            self.assertIs(plan.write_virtual, global_ids)

    def test_an_npu_dcp_target_maps_per_call_ids_as_its_pool_does(self):
        """Only the plan's write window is rank-local on an NPU DCP target. A
        consumer outside the plan (a backend mapping its page table, a model
        writing its window) passes allocator-global ids, so it must get the
        pool's own full -> window map, not the localized one the plan writes
        through."""
        parallel = SimpleNamespace(
            dcp_enabled=True, dcp_size=2, dcp_rank=1, attn_dcp_size=1
        )
        pool = SWAKVPool.__new__(SWAKVPool)
        pool.full_to_swa_index_mapping = torch.arange(100, 132)
        with (
            patch.object(runner_ids, "_is_npu", True),
            patch.object(runner_ids, "get_parallel", return_value=parallel),
        ):
            target = RunnerIds(
                req_to_token=self.req_to_token,
                token_to_kv_pool_allocator=SimpleNamespace(hands_out_virtual_ids=False),
                token_to_kv_pool=pool,
                page_size=4,
                device=_DEV,
            )
        global_ids = torch.arange(8, 16)
        self.assertTrue(
            torch.equal(target.ids_in(_SWA, global_ids), torch.arange(108, 116))
        )
        self.assertTrue(torch.equal(target.ids_in(_FULL, global_ids), global_ids))
        # The plan's writes, by contrast, are this rank's slots.
        self.assertTrue(
            torch.equal(
                target.space(_FULL).write(global_ids),
                torch.tensor([-1, -1, -1, -1, 4, 5, 6, 7]),
            )
        )


if __name__ == "__main__":
    unittest.main()
