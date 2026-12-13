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
"""RunnerIds with a fused draft region.

A FUSED-DRAFT runner (`DraftMHAView` bound to the target's allocator)
translates exactly as the target does -- same v2p table, same physical ids,
the draft parts sitting inside the host entries -- and, routing no window
layers, has no sliding-window write ids; one with window layers in the swa
sub-pool rides the target's swa rail. A PRIVATE-POOL draft (own
virtual-indexed buffer) stays a strict passthrough. The draft writers outside
the draft's forward (DFLASH/DSPARK's target-hidden writes, the multi-step
draft decode's kv indices) read the same ids.

    python -m pytest test/registered/unit/mem_cache/test_runner_ids_draft_disposition.py -v
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.kv.alloc.chain import ChainAllocator, ChainRoles
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.mem_cache.kv.decl import KV_PART, MHAGeometry, WindowLifetime
from sglang.srt.mem_cache.kv.layout.mha import DraftMHAView
from sglang.srt.mem_cache.kv.layout.unit import draft_owner
from sglang.srt.mem_cache.layout.fused_draft import (
    DenseDraftRegion,
    FusedDraftPlacement,
)
from sglang.srt.mem_cache.unified_draft_pool import (
    routed_draft_pool,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.unified_allocator_fixtures import (
    FakeUnifiedSWAKVPool,
    arena_of,
    plan_stand_in,
    stand_in_views,
    token_sub_pool,
)

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_DEV = "cpu"
_PS = 2

# The window these pools' `swa` sub-pool holds; it names no sub-pool here.
_SWA_WINDOW = 128


def _build(n_full=32, n_swa=16, *, swa_region=None):
    counts = {"full": [1]}
    regions = {
        "full": DenseDraftRegion(
            lane_num=1, head_num=1, head_dim=8, store_dtype=torch.bfloat16
        )
    }
    if swa_region is not None:
        counts["swa"] = [1]
        regions["swa"] = swa_region
    placement = FusedDraftPlacement.from_counts(
        counts=counts,
        regions=regions,
        # This pool names its window sub-pool `swa`.
        lifetimes=(
            {"swa": WindowLifetime(window=_SWA_WINDOW)} if "swa" in counts else None
        ),
    )
    geometry = MHAGeometry(
        head_num=2, head_dim=4, v_head_dim=4, kv_cache_dtype=torch.bfloat16
    )
    full = token_sub_pool(
        "full", "down", geometry=geometry, layer_num=2, fused_draft=placement
    )
    swa = token_sub_pool(
        "swa", "up", geometry=geometry, layer_num=1, fused_draft=placement
    )
    total = n_full * full.layout.entry_bytes + n_swa * swa.layout.entry_bytes
    pool = arena_of(
        [full, swa],
        total_bytes=total,
        device=_DEV,
        enable_memory_saver=False,
        page_size=_PS,
        fused_draft=placement,
    )
    kvcache = FakeUnifiedSWAKVPool(pool)
    allocator = ChainAllocator(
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
        sub_pool="full",
        layout=pool.unit_layout("full"),
        part=full.part(KV_PART, owner=draft_owner(0)),
        layer_lanes={0: 0},
    )
    return pool, allocator, kvcache, draft_pool


def _source(allocator, pool_obj):
    return RunnerIds(
        req_to_token=torch.zeros((4, 16), dtype=torch.int32),
        token_to_kv_pool_allocator=allocator,
        token_to_kv_pool=pool_obj,
        page_size=_PS,
        device=_DEV,
    )


class TestRunnerIdsDraftDisposition(unittest.TestCase):
    def setUp(self):
        # `RunnerIds.__init__` reads `attn_dcp_size`, a derived
        # parallel width that only exists once a config is published.
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def test_fused_draft_runner_translates_to_the_same_physical_ids(self):
        _, allocator, _, draft_pool = _build()
        src = _source(allocator, draft_pool)
        self.assertTrue(src.is_translating)
        # A dense draft pool: no sliding-window sub-pool.
        self.assertIsNone(src.space(IdSpaceKind.SLIDING_WINDOW))

        # Its own plan translates to the HOST's physical ids: the draft parts
        # live inside the same slots.
        v = allocator.alloc(2 * _PS)
        self.assertIsNotNone(v)
        fb = SimpleNamespace(out_cache_loc=v)
        src.bind_own_plan(fb)
        self.assertIsNot(fb.out_cache_loc, v)
        fa = allocator.full_attn_allocator
        expected = torch.clamp_min(
            fa.ids.virtual_to_physical[v // _PS] * _PS + v % _PS, 0
        )
        torch.testing.assert_close(fb.out_cache_loc, expected, rtol=0, atol=0)
        self.assertTrue(torch.equal(fb.out_cache_loc, allocator.translate_kv_loc(v)))
        # A dense draft pool routes no window layers: no swa write loc.
        self.assertIsNone(src.write_ids(fb, IdSpaceKind.SLIDING_WINDOW))

    def test_swa_shaped_fused_draft_rides_the_target_swa_rail(self):
        """A draft with window layers binds the swa sub-pool, so its runner
        gets the same swa rail as the target: the window write ids and the
        window read table are the target's, byte for byte."""
        swa_region = DenseDraftRegion(
            lane_num=1, head_num=1, head_dim=8, store_dtype=torch.bfloat16
        )
        pool, allocator, kvcache, _ = _build(swa_region=swa_region)
        composite = routed_draft_pool(
            arena=pool,
            plan=plan_stand_in(pool),
            owner="full",
            runner=0,
            page_size=_PS,
            lanes_by_host={"full": {0: 0}, "swa": {1: 0}},
        )
        v = allocator.alloc(2 * _PS)
        self.assertIsNotNone(v)
        rt = torch.zeros((4, 16), dtype=torch.int32)
        rt[0, : v.numel()] = v.to(torch.int32)
        views = []
        for pool_obj in (composite, kvcache):
            runner_ids = RunnerIds(
                req_to_token=rt,
                token_to_kv_pool_allocator=allocator,
                token_to_kv_pool=pool_obj,
                page_size=_PS,
                device=_DEV,
            )
            self.assertTrue(runner_ids.is_translating)
            fb = SimpleNamespace(
                out_cache_loc=v,
                req_pool_indices=torch.tensor([0], dtype=torch.int64),
                seq_lens=torch.tensor([2 * _PS], dtype=torch.int64),
                seq_lens_cpu=torch.tensor([2 * _PS], dtype=torch.int64),
            )
            runner_ids.bind_own_plan(fb)
            views.append(
                (
                    runner_ids.write_ids(fb, IdSpaceKind.SLIDING_WINDOW),
                    runner_ids.read_table(
                        fb.iteration_ids, kind=IdSpaceKind.SLIDING_WINDOW, rows=1
                    ).ids,
                )
            )
        (draft_write, draft_read), (target_write, target_read) = views
        self.assertTrue(
            torch.equal(
                draft_write, allocator.id_spaces()[IdSpaceKind.SLIDING_WINDOW].ids(v)
            )
        )
        self.assertTrue(torch.equal(draft_write, target_write))
        self.assertTrue(torch.equal(draft_read, target_read))

    def test_a_window_depth_reads_the_plan_a_dense_depth_built(self):
        """A multi-layer draft plans each draft extend once, through its first
        depth's runner, and every depth reads that plan. When the first depth
        is dense and a later one has window layers, the later one reads its
        window ids from a plan whose runner routes no window layers."""
        swa_region = DenseDraftRegion(
            lane_num=1, head_num=1, head_dim=8, store_dtype=torch.bfloat16
        )
        pool, allocator, kvcache, dense_pool = _build(swa_region=swa_region)
        window_pool = routed_draft_pool(
            arena=pool,
            plan=plan_stand_in(pool),
            owner="full",
            runner=0,
            page_size=_PS,
            lanes_by_host={"swa": {1: 0}},
        )
        v = allocator.alloc(2 * _PS)
        self.assertIsNotNone(v)
        rt = torch.zeros((4, 16), dtype=torch.int32)
        rt[0, : v.numel()] = v.to(torch.int32)
        dense, window, target = (
            RunnerIds(
                req_to_token=rt,
                token_to_kv_pool_allocator=allocator,
                token_to_kv_pool=pool_obj,
                page_size=_PS,
                device=_DEV,
            )
            for pool_obj in (dense_pool, window_pool, kvcache)
        )
        self.assertIsNone(dense.space(IdSpaceKind.SLIDING_WINDOW))

        def batch():
            return SimpleNamespace(
                out_cache_loc=v,
                req_pool_indices=torch.tensor([0], dtype=torch.int64),
                seq_lens=torch.tensor([2 * _PS], dtype=torch.int64),
                seq_lens_cpu=torch.tensor([2 * _PS], dtype=torch.int64),
            )

        def window_ids(runner_ids, plan):
            # The Triton backend's sliding-window buffer fill.
            out = torch.full((2 * _PS,), -1, dtype=torch.int64)
            runner_ids.pack_read_stream(
                plan,
                req_pool_indices=plan.req_pool_indices,
                seq_lens=plan.seq_lens,
                indptr=torch.tensor([0, 2 * _PS], dtype=torch.int32),
                out=out,
                kind=IdSpaceKind.SLIDING_WINDOW,
            )
            return out

        dense_fb, target_fb = batch(), batch()
        dense.bind_own_plan(dense_fb)
        target.bind_own_plan(target_fb)
        expected = allocator.id_spaces()[IdSpaceKind.SLIDING_WINDOW].ids(v)
        self.assertTrue(
            torch.equal(window_ids(window, dense_fb.iteration_ids), expected)
        )
        self.assertTrue(
            torch.equal(window_ids(target, target_fb.iteration_ids), expected)
        )
        # A captured graph's window table, which the depth's later gathers
        # then read from the plan.
        table = window.read_table(
            dense_fb.iteration_ids, kind=IdSpaceKind.SLIDING_WINDOW, rows=1
        )
        target_table = target.read_table(
            target_fb.iteration_ids, kind=IdSpaceKind.SLIDING_WINDOW, rows=1
        )
        self.assertTrue(torch.equal(table.ids, target_table.ids))
        src = window.read_source(
            dense_fb.iteration_ids,
            req_pool_indices=dense_fb.req_pool_indices,
            bs=1,
            kind=IdSpaceKind.SLIDING_WINDOW,
        )
        self.assertIs(src.ids, table.ids)


if __name__ == "__main__":
    unittest.main()
