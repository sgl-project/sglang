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
"""ForwardBatch construction wires the unified write-loc rebind.

`init_new` must bind the batch to a plan (`runner_ids.own_plan`,
`iteration_ids.bind`): a construction path that skips it ships VIRTUAL write
ids to the kernels, a silent wrong-slot store. Also runs the REAL
`_pad_inputs_to_size` against a live runner_ids, since pad lanes are zeros
and must write the slot-0 sink in every id space. Sliding-window semantics
are pinned in test_runner_ids.py.

    python -m pytest test/registered/unit/model_executor/test_unified_out_cache_loc_rebind.py -v
"""

import unittest
from types import SimpleNamespace
from unittest.mock import create_autospec

import torch

from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_DEV = "cpu"


def _make_fb(out_cache_loc, **kw):
    """Minimal ForwardBatch with only the required core fields."""
    n = 0 if out_cache_loc is None else out_cache_loc.shape[0]
    defaults = dict(
        forward_mode=ForwardMode.DECODE,
        batch_size=max(n, 1),
        input_ids=torch.zeros(max(n, 1), dtype=torch.int64),
        req_pool_indices=torch.zeros(max(n, 1), dtype=torch.int64),
        seq_lens=torch.ones(max(n, 1), dtype=torch.int64),
        out_cache_loc=out_cache_loc,
        seq_lens_sum=max(n, 1),
    )
    defaults.update(kw)
    return ForwardBatch(**defaults)


def _armed_source(v2p, swa_map):
    """A RunnerIds hand-armed with fake translates: this file pins the
    ForwardBatch-side wiring, not the composite's formulas (those are pinned
    in test_runner_ids.py over the real allocator)."""
    src = RunnerIds(
        req_to_token=torch.zeros((1, 4), dtype=torch.int64),
        token_to_kv_pool_allocator=SimpleNamespace(hands_out_virtual_ids=False),
        token_to_kv_pool=SimpleNamespace(
            id_spaces=lambda: {IdSpaceKind.FULL: IdSpace(key=(IdSpaceKind.FULL, None))}
        ),
        page_size=1,
        device=_DEV,
    )
    src.is_translating = True
    src._translate_full = lambda t, out=None: v2p[t.to(torch.int64)]
    src._spaces = {
        # The WRITE loc has its own translate because under DCP it arrives
        # widened; at dcp_size == 1 it is the read translate.
        IdSpaceKind.FULL: IdSpace(
            key=(IdSpaceKind.FULL, "test"), write=src._translate_full
        ),
        # The sliding-window ids derive from the virtual window (ps=1, so the
        # swa id for virtual t is swa_map[t]).
        IdSpaceKind.SLIDING_WINDOW: IdSpace(
            key=(IdSpaceKind.SLIDING_WINDOW, "test"),
            write=lambda t: swa_map[t.to(torch.int64)],
        ),
    }
    return src


class TestPadComposesWithDerivation(CustomTestCase):
    def _fake_runner_for_pad(self, src):
        return SimpleNamespace(
            attn_backend=SimpleNamespace(get_cuda_graph_seq_len_fill_value=lambda: 0),
            runner_ids=src,
        )

    def test_pad_lanes_write_the_sink_in_both_spaces(self):
        """The REAL `_pad_inputs_to_size` pads the batch's write ids, and the
        sliding-window ids its plan hands out follow them: pad lanes write the
        slot-0 sink in both spaces, and both stay the same length as the
        batch's tokens."""
        n, padded = 3, 6
        v2p = torch.arange(64, dtype=torch.int64) * 3
        swa_map = torch.arange(64, dtype=torch.int64) * 5
        src = _armed_source(v2p, swa_map)
        virt = torch.tensor([11, 12, 13], dtype=torch.int64)
        fb = _make_fb(virt.clone())
        fb.positions = torch.arange(n, dtype=torch.int64)
        fb.lora_ids = [None] * fb.batch_size
        src.bind_own_plan(fb)
        swa = IdSpaceKind.SLIDING_WINDOW
        self.assertTrue(torch.equal(fb.out_cache_loc, v2p[virt]))
        self.assertTrue(torch.equal(src.write_ids(fb, swa), swa_map[virt]))

        fb._pad_inputs_to_size(self._fake_runner_for_pad(src), padded, fb.batch_size)

        # Padded tail lanes go to slot 0 -- the reserved dummy-write sink.
        for loc, want in (
            (fb.out_cache_loc, v2p[virt]),
            (src.write_ids(fb, swa), swa_map[virt]),
        ):
            self.assertEqual(loc.shape[0], padded)
            self.assertTrue(torch.equal(loc[:n], want))
            self.assertTrue(bool((loc[n:] == 0).all()))
            self.assertEqual(loc.dtype, torch.int64)


class TestReadRailTranslatesAtProduction(CustomTestCase):
    """The model-door READ indices are physical from their PRODUCTION site
    (a gather from the iteration's plan under the unified pool) -- the cache
    then holds the physical result and the pool door never translates."""

    def _fb_for_one_shot(self):
        fb = _make_fb(torch.tensor([1, 2], dtype=torch.int64))
        fb.batch_size = 2
        fb.seq_lens = torch.tensor([2, 3], dtype=torch.int64)
        fb.seq_lens_cpu = torch.tensor([2, 3], dtype=torch.int32)
        fb.req_pool_indices = torch.tensor([0, 1], dtype=torch.int64)
        return fb

    def test_one_shot_indices_gathered_from_the_plan_once_and_cached(self):
        from unittest.mock import patch

        from sglang.srt.model_executor import forward_batch_deepseek_mha_mixin as mix

        plans = []

        def pack(plan, *, req_pool_indices, seq_lens, indptr, out, **_):
            plans.append(plan)
            out.fill_(7)
            return True

        fb = self._fb_for_one_shot()
        fb.iteration_ids = object()
        # autospec, not a bare namespace: setting a name the `RunnerIds` does
        # not have raises, so renaming the method breaks this test loudly.
        fake_translator = create_autospec(RunnerIds, instance=True)
        fake_translator.pack_read_stream = pack
        fake_backend = SimpleNamespace(runner_ids=fake_translator)
        with patch.object(mix, "get_attn_backend", return_value=fake_backend):
            r1 = fb.fetch_mha_one_shot_kv_indices()
            r2 = fb.fetch_mha_one_shot_kv_indices()

        # One gather, from the iteration's plan; the cache holds its result.
        self.assertEqual(plans, [fb.iteration_ids])
        self.assertIs(r2, r1)
        self.assertTrue(torch.equal(r1, torch.full((5,), 7, dtype=torch.int32)))

    def _fb_for_chunks(self):
        fb = self._fb_for_one_shot()
        fb.iteration_ids = object()
        fb.num_prefix_chunks = 2
        fb.prefix_chunk_starts = [torch.tensor([0, 0]), torch.tensor([2, 1])]
        fb.prefix_chunk_seq_lens = [torch.tensor([2, 1]), torch.tensor([1, 2])]
        fb.prefix_chunk_cu_seq_lens = [
            torch.tensor([0, 2, 3], dtype=torch.int32),
            torch.tensor([0, 1, 3], dtype=torch.int32),
        ]
        fb.prefix_chunk_num_tokens = [3, 3]
        fb.prefix_chunk_starts_cpu = [[0, 0], [2, 1]]
        fb.prefix_chunk_seq_lens_cpu = [[2, 1], [1, 2]]
        return fb


if __name__ == "__main__":
    unittest.main()
