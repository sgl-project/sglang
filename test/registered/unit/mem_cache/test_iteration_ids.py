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
from sglang.srt.mem_cache.kv.decl import MHAGeometry
from sglang.srt.mem_cache.kv.layout.mha import DraftMHAView, MHASubPoolSpec
from sglang.srt.mem_cache.layout.fused_draft import (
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
    draft_part,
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


def _track_table_builds(field):
    builds = []
    real = runner_ids.build_kv_read_table

    def counting(**kwargs):
        builds.append(kwargs[field])
        return real(**kwargs)

    return builds, counting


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
            draft_part=draft_part(
                MHAGeometry(
                    head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.bfloat16
                )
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
            fused_draft=FusedDraftPlacement.from_parts({"full": full_spec.draft_part}),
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
            layer_lanes={0: 0},
            page_size=_PS,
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

    def _reference_table(self, width):
        return _reference(
            self.req_to_token,
            self.rpi,
            self.seq_lens + 1,
            self.allocator.full_v2p_page_table,
            width,
        )

    def test_a_captured_first_reader_holds_the_table(self):
        """When the plan's first reader is a captured table, the table is built
        in that buffer -- no table of the plan's own, no copy -- and serves the
        plan's other readers; the same buffer again is left alone, and another
        captured reader copies it rather than building again; an eager reader
        of the batch takes the batch's rows of it."""
        builds, counting = _track_table_builds("out")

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
            reference = self._reference_table(width)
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
        builds, counting = _track_table_builds("out")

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
        reference = self._reference_table(captured.shape[1])
        self.assertTrue(torch.equal(captured[:bs], reference))
        self.assertEqual(int(captured[bs].abs().sum()), 0)  # padded lane

    def test_read_table_is_built_once_and_padded_by_copy(self):
        builds, counting = _track_table_builds("v2p")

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
        reference = self._reference_table(table.ids.shape[1])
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

    def test_empty_batch_write_ids_slice(self):
        """An idle iteration plan (bs=0) slices write_ids to an empty tensor."""
        empty = torch.empty((0,), dtype=torch.int64, device=_DEV)
        plan = self.target.plan(
            req_pool_indices=empty,
            seq_lens=empty,
            seq_lens_cpu=empty.clone(),
            write_virtual=empty,
        )
        sliced = plan.write_ids(self.target, cols=slice(0, 1))
        self.assertEqual(sliced.numel(), 0)

    def test_flashmla_out_graph_preserves_full_replay_width(self):
        from sglang.srt.layers.attention.flashmla_backend import FlashMLABackend

        class ReplayBuffers:
            _apply_decode_target_verify_metadata = (
                FlashMLABackend._apply_decode_target_verify_metadata
            )
            _draft_step_tokens = FlashMLABackend._draft_step_tokens

        std = ReplayBuffers()
        std.num_draft_tokens = 2
        std.page_size = 64
        std.num_q_heads = 4
        std.is_fp8_kvcache = False
        std.speculative_step_id = None
        std.cuda_graph_kv_indices = torch.zeros((2, 8), dtype=torch.int32)
        std.cuda_graph_mla_metadata = torch.zeros((4,), dtype=torch.int32)
        std.cuda_graph_mla_metadata_view = None
        std.cuda_graph_num_splits = torch.zeros((3,), dtype=torch.int32)
        std.cuda_graph_num_splits_view = None
        std.runner_ids = SimpleNamespace(
            reads_are_translated=True,
            copy_page_table=lambda plan, out: out.copy_(plan),
        )
        std._call_get_mla_metadata = lambda *a, **kw: (
            torch.ones((2,), dtype=torch.int32),
            torch.ones((2,), dtype=torch.int32),
        )
        table = torch.arange(8, dtype=torch.int32).view(1, 8)
        replay = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            iteration_ids=table,
            batch_size=1,
            req_pool_indices=torch.tensor([0], dtype=torch.int32),
            seq_lens=torch.tensor([256], dtype=torch.int32),
            seq_lens_cpu=None,
        )
        FlashMLABackend.init_forward_metadata_out_graph(std, replay, in_capture=False)
        self.assertTrue(
            torch.equal(FlashMLABackend.physical_rows(std, replay).ids, table)
        )

    @staticmethod
    def _swa_pool(mapping):
        pool = SWAKVPool(
            size=mapping.numel(),
            size_swa=256,
            page_size=1,
            dtype=torch.float16,
            head_num=1,
            head_dim=16,
            swa_attention_layer_ids=[1],
            full_attention_layer_ids=[0],
            device=_DEV,
        )
        pool.register_mapping(mapping)
        return pool

    def test_draft_step_swa_stores_are_contiguous_for_packed_and_table_consumers(self):
        """Both eager backends borrow the selected draft column as contiguous SWA stores."""
        from sglang.srt.layers.attention.flashinfer_backend import (
            DecodeMetadata,
            FlashInferAttnBackend,
            WrapperDispatch,
        )
        from sglang.srt.layers.attention.trtllm_mha_backend import (
            TRTLLMHAAttnBackend,
            TRTLLMMHAMetadata,
        )
        from sglang.srt.speculative.eagle_utils import draft_step_writes

        mapping = torch.arange(32)
        mapping[10:18] = torch.arange(4, 12)
        pool = self._swa_pool(mapping)
        runner = RunnerIds(
            req_to_token=self.req_to_token,
            token_to_kv_pool_allocator=SimpleNamespace(hands_out_virtual_ids=False),
            token_to_kv_pool=pool,
            page_size=1,
            device=_DEV,
        )
        full_window = torch.arange(10, 18, dtype=torch.int64)
        plan = runner.plan(
            req_pool_indices=torch.tensor([0, 1], dtype=torch.int32),
            seq_lens=torch.tensor([5, 6], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([5, 6], dtype=torch.int32),
            write_virtual=full_window,
        )
        # Two requests share a four-column verify window. Each step selects one column.
        batch = SimpleNamespace(batch_size=2)
        plan.bind(batch, runner, cols=slice(0, 3))
        ids = torch.arange(1, 5, dtype=torch.int32)
        window = SimpleNamespace(
            _paged_kv_indices_buf=ids,
            _paged_kv_indptr_buf=torch.tensor([0, 2, 4], dtype=torch.int32),
        )

        class PackedRows:
            dispatch_reason = WrapperDispatch.SLIDING_WINDOW
            physical_rows = FlashInferAttnBackend.physical_rows

        class PageRows:
            page_size = 1
            physical_rows = TRTLLMHAAttnBackend.physical_rows

        flashinfer, trt = PackedRows(), PageRows()

        for step, expected in enumerate(([4, 8], [5, 9])):
            with draft_step_writes(batch, step, topk=1, num_steps=3, enabled=True):
                stores = runner.write_ids(batch, _SWA)
                self.assertEqual(stores.tolist(), expected)
                self.assertEqual(stores.stride(), (1,))
                flashinfer.forward_metadata = DecodeMetadata(
                    [window, None], swa_out_cache_loc=stores
                )
                trt.forward_metadata = TRTLLMMHAMetadata(
                    swa_page_table=ids.view(2, 2), swa_out_cache_loc=stores
                )
                for backend in (flashinfer, trt):
                    rows = plan.prepared_rows(batch, backend, sub_pool=_SWA)
                    self.assertIs(rows.stores, stores)

        # A single request can also select a strided slice across draft branches.
        plan1 = runner.plan(
            req_pool_indices=torch.tensor([0], dtype=torch.int32),
            seq_lens=torch.tensor([5], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([5], dtype=torch.int32),
            write_virtual=torch.arange(10, 16, dtype=torch.int64),
        )
        swa_step_bs1 = plan1.write_ids(runner, kind=_SWA, cols=slice(0, None, 3))
        self.assertTrue(swa_step_bs1.is_contiguous())
        self.assertEqual(swa_step_bs1.tolist(), [4, 7])

    def test_dp_padded_draft_extend_replans_swa_write_destinations_and_preserves_controls(
        self,
    ):
        """Replan eager SWA stores after DP padding while preserving other paths."""
        from sglang.kernels.ops.kvcache.physical_ids import PhysicalRows
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.speculative import eagle_worker_common as common

        # Distinct non-trivial FULL -> SWA mapping so destination values are checked.
        lut = torch.zeros(128, dtype=torch.int64)
        lut[1:65] = torch.arange(201, 265, dtype=torch.int64)
        pool = self._swa_pool(lut)

        req_to_token = torch.zeros((16, 16), dtype=torch.int32)
        for live_bs, padded_bs, wrapped in (
            (11, 12, False),
            (1, 2, False),
            (1, 2, True),
        ):
            with self.subTest(live_bs=live_bs, padded_bs=padded_bs, wrapped=wrapped):
                live_tokens = live_bs * 4
                padded_tokens = padded_bs * 4
                full_slots = torch.arange(1, 1 + live_tokens, dtype=torch.int64)
                expected_live_swa = lut[full_slots]

                runner_ids = RunnerIds(
                    req_to_token=req_to_token,
                    token_to_kv_pool_allocator=SimpleNamespace(
                        hands_out_virtual_ids=False
                    ),
                    token_to_kv_pool=pool,
                    page_size=1,
                    device=_DEV,
                )
                plan = runner_ids.plan(
                    req_pool_indices=torch.arange(live_bs, dtype=torch.int32),
                    seq_lens=torch.full((live_bs,), 8, dtype=torch.int32),
                    seq_lens_cpu=torch.full((live_bs,), 8, dtype=torch.int32),
                    write_virtual=full_slots,
                )
                fb = ForwardBatch(
                    forward_mode=ForwardMode.DRAFT_EXTEND_V2,
                    batch_size=live_bs,
                    input_ids=torch.arange(live_tokens, dtype=torch.int64),
                    req_pool_indices=torch.arange(live_bs, dtype=torch.int64),
                    seq_lens=torch.full((live_bs,), 8, dtype=torch.int64),
                    out_cache_loc=full_slots.clone(),
                    seq_lens_sum=8 * live_bs,
                    iteration_ids=plan,
                )
                backend = SimpleNamespace(
                    use_sliding_window_kv_pool=True, plan_calls=0, stores=None
                )

                def init_meta(batch_arg, _backend=backend, _rids=runner_ids):
                    _backend.plan_calls += 1
                    _backend.stores = _rids.write_ids(batch_arg, _SWA)

                backend.init_forward_metadata = init_meta
                active = backend
                if wrapped:
                    active = SimpleNamespace(
                        init_forward_metadata=init_meta, resolve=lambda mode: backend
                    )
                sched_batch = SimpleNamespace(
                    seq_lens=fb.seq_lens,
                    seq_lens_cpu=None,
                    forward_mode=fb.forward_mode,
                    model_config=SimpleNamespace(vocab_size=32),
                )
                runner = SimpleNamespace(
                    attn_backend=active,
                    spec_algorithm=SimpleNamespace(is_standalone=lambda: False),
                )
                with (
                    patch.object(common.ForwardBatch, "init_new", return_value=fb),
                    patch.object(common, "maybe_detect_oob"),
                    patch.object(common, "is_npu", return_value=False),
                ):
                    common.prepare_for_draft_extend(
                        SimpleNamespace(num_front_tokens=0),
                        sched_batch,
                        fb.input_ids,
                        4,
                        runner,
                        None,
                        return_hidden_states_before_norm=False,
                    )

                self.assertEqual(backend.plan_calls, 1)
                self.assertFalse(fb.needs_forward_metadata_init())
                self.assertTrue(fb.forward_metadata_replan_equivalent)
                self.assertEqual(backend.stores.tolist(), expected_live_swa.tolist())

                # Simulate DP MAX_LEN padding (e.g. 11->12 / 44->48 or 1->2 / 4->8).
                fb.batch_size = padded_bs
                fb.input_ids = torch.nn.functional.pad(
                    fb.input_ids, (0, padded_tokens - live_tokens)
                )
                fb.out_cache_loc = torch.nn.functional.pad(
                    fb.out_cache_loc, (0, padded_tokens - live_tokens)
                )
                self.assertTrue(fb.needs_forward_metadata_init())
                active.init_forward_metadata(fb)
                self.assertEqual(backend.plan_calls, 2)
                self.assertEqual(int(backend.stores.shape[0]), padded_tokens)
                self.assertEqual(
                    backend.stores[:live_tokens].tolist(),
                    expected_live_swa.tolist(),
                )
                self.assertEqual(
                    backend.stores[live_tokens:].tolist(),
                    [0] * (padded_tokens - live_tokens),
                )
                # Verify physical write slice passes PhysicalRows validation.
                rows = PhysicalRows.table(
                    torch.zeros((padded_bs, 16), dtype=torch.int32),
                    page_size=1,
                    stores=backend.stores,
                )
                self.assertIs(rows.stores, backend.stores)

        # Controls: non-SWA (DSA / full attention), NPU, and graph replay.
        for control in ("non_swa_dsa", "npu", "graph_replay"):
            with self.subTest(control=control):
                fb = ForwardBatch(
                    forward_mode=ForwardMode.DRAFT_EXTEND_V2,
                    batch_size=1,
                    input_ids=torch.arange(4, dtype=torch.int64),
                    req_pool_indices=torch.zeros(1, dtype=torch.int64),
                    seq_lens=torch.tensor([8], dtype=torch.int64),
                    out_cache_loc=torch.arange(1, 5, dtype=torch.int64),
                    seq_lens_sum=8,
                )
                backend = SimpleNamespace(
                    use_sliding_window_kv_pool=(control != "non_swa_dsa"),
                    plan_calls=0,
                )
                backend.init_forward_metadata = lambda _b, _be=backend: setattr(
                    _be, "plan_calls", _be.plan_calls + 1
                )
                sched_batch = SimpleNamespace(
                    seq_lens=fb.seq_lens,
                    seq_lens_cpu=None,
                    forward_mode=fb.forward_mode,
                    model_config=SimpleNamespace(vocab_size=32),
                )
                runner = SimpleNamespace(
                    attn_backend=backend,
                    spec_algorithm=SimpleNamespace(is_standalone=lambda: False),
                )
                cg_runner = (
                    SimpleNamespace(can_run_graph=lambda _b: True)
                    if control == "graph_replay"
                    else None
                )
                with (
                    patch.object(common.ForwardBatch, "init_new", return_value=fb),
                    patch.object(common, "maybe_detect_oob"),
                    patch.object(common, "is_npu", return_value=(control == "npu")),
                ):
                    common.prepare_for_draft_extend(
                        SimpleNamespace(num_front_tokens=0),
                        sched_batch,
                        fb.input_ids,
                        4,
                        runner,
                        cg_runner,
                        return_hidden_states_before_norm=False,
                    )
                if control == "non_swa_dsa":
                    self.assertEqual(backend.plan_calls, 1)
                    self.assertFalse(fb.forward_metadata_replan_equivalent)
                    fb.batch_size = 2
                    fb.input_ids = torch.zeros(8, dtype=torch.int64)
                    self.assertFalse(fb.needs_forward_metadata_init())
                elif control == "npu":
                    self.assertEqual(backend.plan_calls, 1)
                    self.assertFalse(fb.forward_metadata_ready)
                    self.assertTrue(fb.needs_forward_metadata_init())
                else:
                    self.assertEqual(backend.plan_calls, 0)
                    self.assertFalse(fb.forward_metadata_ready)


if __name__ == "__main__":
    unittest.main()
