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
"""The write loc's physical mark.

Under the token-major views a virtual id is in range and, by value, the same
kind of integer as a physical one, so a unified pool cannot tell a skipped
bind from a translated loc by looking at it. A plan's `bind` marks the
batch's loc physical, producers carry the mark in `KVWriteLoc`, composites
forward it, and the unified write doors refuse a loc without it.

    python -m pytest test/registered/unit/mem_cache/test_physical_write_loc.py -v
"""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.mem_cache.kv.decl import MHAGeometry
from sglang.srt.mem_cache.kv.layout.mha import MHAView
from sglang.srt.mem_cache.memory_pool import (
    KVWriteLoc,
    unwrap_write_loc,
)
from sglang.srt.runtime_context import reset_context
from sglang.srt.speculative.eagle_utils import per_step_draft_out_cache_loc
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.unified_allocator_fixtures import (
    arena_of,
    build_test_unified_pools,
    setup_allocator_context,
    token_sub_pool,
)

register_cpu_ci(est_time=24, suite="base-a-test-cpu")

# `set_kv_buffer` dispatches on the platform, so the pools that get written live
# on the platform's device; the mark itself is device-free.
_DEV = "cuda" if torch.cuda.is_available() else "cpu"
_L, _H, _D = 2, 2, 8
_DTYPE = torch.float16


def _plain_translator():
    return RunnerIds(
        req_to_token=torch.zeros((1, 4), dtype=torch.int64),
        token_to_kv_pool_allocator=SimpleNamespace(hands_out_virtual_ids=False),
        token_to_kv_pool=SimpleNamespace(
            id_spaces=lambda: {IdSpaceKind.FULL: IdSpace(key=(IdSpaceKind.FULL, None))}
        ),
        page_size=1,
        device="cpu",
    )


def _translating_translator(v2p):
    src = _plain_translator()
    src.is_translating = True
    src._spaces = {
        IdSpaceKind.FULL: IdSpace(
            key=(IdSpaceKind.FULL, "test"), write=lambda t: v2p[t.to(torch.int64)]
        )
    }
    return src


def _batch(loc, physical=False):
    return SimpleNamespace(
        out_cache_loc=loc,
        out_cache_loc_is_physical=physical,
        encoder_out_cache_loc=torch.tensor([8, 9]),
    )


def _unified_mha_pool(ps=1):
    full = token_sub_pool(
        "full",
        "down",
        geometry=MHAGeometry(
            head_num=_H, head_dim=_D, v_head_dim=_D, kv_cache_dtype=_DTYPE
        ),
        layer_num=_L,
    )
    swa = token_sub_pool(
        "swa",
        "up",
        geometry=MHAGeometry(
            head_num=_H, head_dim=_D, v_head_dim=_D, kv_cache_dtype=_DTYPE
        ),
        layer_num=_L,
    )
    kv = arena_of(
        [full, swa],
        total_bytes=full.layout.entry_bytes * 32 + swa.layout.entry_bytes * 16,
        device=_DEV,
        enable_memory_saver=False,
        page_size=ps,
    )
    return MHAView(
        arena=kv,
        sub_pool="full",
        geometry=kv.sub_pool("full").parts[0].geometry,
        layout=kv.unit_layout("full"),
        model_layer_ids=tuple(range(len(full.layer_ids))),
        enable_alt_stream=False,
    )


class TestRebindMarksTheBatch(unittest.TestCase):
    def test_non_translating_pool_marks_physical_without_rebinding(self):
        loc = torch.tensor([3, 5], dtype=torch.int64)
        fb = _batch(loc)
        _plain_translator().bind_own_plan(fb)
        self.assertIs(fb.out_cache_loc, loc)  # physical by allocation: untouched
        self.assertTrue(fb.out_cache_loc_is_physical)

    def test_translating_pool_rebinds_and_marks_physical(self):
        v2p = torch.tensor([7, 6, 5, 4], dtype=torch.int64)
        loc = torch.tensor([1, 2], dtype=torch.int64)
        fb = _batch(loc)
        _translating_translator(v2p).bind_own_plan(fb)
        self.assertTrue(torch.equal(fb.out_cache_loc, v2p[loc]))
        self.assertTrue(fb.out_cache_loc_is_physical)


class TestWriteLocIsDense(unittest.TestCase):
    def test_strided_loc_is_refused(self):
        strided = torch.arange(6).view(2, 3)[:, 0]
        with self.assertRaises(ValueError):
            KVWriteLoc(strided)
        with self.assertRaises(ValueError):
            KVWriteLoc(torch.tensor([1, 2]), window_locs={"window_8": strided})
        with self.assertRaises(ValueError):
            unwrap_write_loc(strided)

    def test_each_draft_step_row_is_dense(self):
        bs, topk, num_steps = 2, 2, 3
        loc = torch.arange(bs * topk * num_steps)
        per_step = per_step_draft_out_cache_loc(loc, bs, topk, num_steps)
        for step in range(num_steps):
            self.assertTrue(per_step[step].is_contiguous())
            self.assertEqual(
                per_step[step].tolist(),
                loc.view(bs, topk, num_steps)[:, :, step].reshape(-1).tolist(),
            )
            KVWriteLoc(per_step[step])


class TestUnifiedDoorsRefuseUnmarkedLocs(unittest.TestCase):
    def setUp(self):
        # The pool fixtures read the published server args and parallel config.
        setup_allocator_context()
        self.addCleanup(reset_context)

    def _kv(self, n=2):
        k = torch.ones((n, _H, _D), dtype=_DTYPE, device=_DEV)
        return k, k * 2

    def test_unified_mha_door(self):
        pool = _unified_mha_pool()
        layer = SimpleNamespace(layer_id=0)
        loc = torch.tensor([3, 4], dtype=torch.int64, device=_DEV)
        k, v = self._kv()
        with self.assertRaisesRegex(ValueError, "not marked physical"):
            pool.set_kv_buffer(layer, loc, k, v)
        with self.assertRaisesRegex(ValueError, "not marked physical"):
            pool.set_kv_buffer(layer, KVWriteLoc(loc), k, v)
        pool.set_kv_buffer(layer, KVWriteLoc(loc, physical=True), k, v)
        self.assertTrue(torch.all(pool.k_buffer[0][3] == 1))
        self.assertTrue(torch.all(pool.v_buffer[0][4] == 2))

    def test_swa_composite_forwards_the_mark(self):
        b = build_test_unified_pools(
            device=_DEV,
            kv_cache_dtype=_DTYPE,
            head_num=_H,
            head_dim=_D,
            v_head_dim=_D,
            swa_head_num=_H,
            swa_head_dim=_D,
            swa_v_head_dim=_D,
            page_size=1,
            start_layer=0,
            end_layer=4,
            swa_attention_layer_ids=[1, 3],
            full_attention_layer_ids=[0, 2],
            full_max_total_num_tokens=64,
            swa_max_total_num_tokens=32,
            enable_memory_saver=False,
            need_sort=False,
        )
        pool = b.token_to_kv_pool
        loc = torch.tensor([2, 3], dtype=torch.int64, device=_DEV)
        k, v = self._kv()
        window = {pool.layer_router.route(1).sub_pool: loc}
        for layer_id in (0, 1):  # a full layer and a swa layer
            layer = SimpleNamespace(layer_id=layer_id)
            with self.assertRaisesRegex(ValueError, "not marked physical"):
                pool.set_kv_buffer(layer, KVWriteLoc(loc, window_locs=window), k, v)
            pool.set_kv_buffer(
                layer, KVWriteLoc(loc, window_locs=window, physical=True), k, v
            )


# --------------------------------------------------------------------------
# Every producer that can reach a unified pool states the mark.
# --------------------------------------------------------------------------

# A layer router's per-layer handle (`KVLayer`) writes through these; a call is one
# when made on `<router>.layer(...)`, since other classes have a `store` too.
# The attention backends --enable-unified-memory admits, by resolved name.
# Model code and the rest of the forward path also write KV directly.
# kv_cache_hook's attention-backend allowlists for the unified pool.


if __name__ == "__main__":
    unittest.main()
