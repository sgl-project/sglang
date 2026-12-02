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
"""Routing tests for the composite write paths (`RoutedKVCache`,
`HybridLinearKVPool`).

All write-location info travels in the attention metadata (`KVWriteLoc`); the
pools hold none and never translate, so the loc reaching `set_kv_buffer` is
always PHYSICAL. Pure dispatch: the inner sub-pools are recording stubs, so no
GPU and no real buffers are needed.
"""

import types
import unittest

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


def _loc_info(virtual_loc, swa_phys=None, full_phys=None, physical=False):
    """A write loc whose window sub-pool "swa" writes at ``swa_phys``."""
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc

    return KVWriteLoc(
        virtual_loc,
        full_loc=full_phys,
        physical=physical,
        window_locs=None if swa_phys is None else {"swa": swa_phys},
    )


class _RecordingPool:
    """Stub sub-pool that records the `loc` and kwargs passed to `set_kv_buffer`."""

    dtype = torch.bfloat16
    store_dtype = torch.bfloat16

    def __init__(self):
        self.calls = []
        self.physical = []

    def set_kv_buffer(self, layer, loc_info, cache_k, cache_v, *args, **kwargs):
        from sglang.srt.mem_cache.memory_pool import (
            unwrap_write_loc,
            write_loc_is_physical,
        )

        loc, _, _ = unwrap_write_loc(loc_info)
        self.calls.append((loc, kwargs))
        self.physical.append(write_loc_is_physical(loc_info))


class TestUnifiedSWARouting(unittest.TestCase):
    """`RoutedKVCache.set_kv_buffer` routing over an owner and a window: owner
    layers write `full_loc` when present (triton's capture-stable buffer), else
    the rebound generic `loc` -- the same id space; window layers write their
    sub-pool's entry of `window_locs`, which has no fallback (a different id
    space)."""

    def _make_bare_pool(self):
        from sglang.srt.mem_cache.kv.routed_cache import RoutedKVCache

        full, swa = _RecordingPool(), _RecordingPool()
        # layer 0 -> full attention; layer 1 -> SWA, each index 0 in its view.
        pool = RoutedKVCache(
            arena=types.SimpleNamespace(device="cpu", custom_mem_pool=None),
            owner="full",
            layer_maps=[("full", full, {0: 0}), ("swa", swa, {1: 0})],
            page_size=1,
            start_layer=0,
            end_layer=None,
            size=0,
            head_num=4,
            head_dim=8,
        )
        pool.full_kv_pool, pool.swa_kv_pool = full, swa
        return pool

    def test_full_layer_writes_full_loc(self):
        pool = self._make_bare_pool()
        virtual_loc = torch.tensor([10, 11, 12], dtype=torch.int64)
        swa_phys = torch.tensor([1, 2, 0], dtype=torch.int64)
        full_phys = torch.tensor([3, 4, 5], dtype=torch.int64)

        layer = types.SimpleNamespace(layer_id=0)  # full layer
        pool.set_kv_buffer(
            layer,
            _loc_info(virtual_loc, swa_phys, full_phys),
            torch.zeros(3, 4, 8),
            torch.zeros(3, 4, 8),
        )

        self.assertEqual(len(pool.full_kv_pool.calls), 1)
        forwarded, kwargs = pool.full_kv_pool.calls[0]
        # Forward the full-physical tensor from the write metadata, NOT the
        # virtual loc; no `already_physical`, the pool only ever gets physical.
        self.assertIs(forwarded, full_phys)
        self.assertIsNot(forwarded, virtual_loc)
        self.assertNotIn("already_physical", kwargs)

    def test_full_layer_falls_back_to_generic_loc(self):
        """Bug regression: a write loc carrying window ids but no explicit
        `full_loc` must fall back to the rebound `loc` -- which IS the full-side
        physical id -- instead of failing the full-layer door."""
        pool = self._make_bare_pool()
        rebound_loc = torch.tensor([10, 11, 12], dtype=torch.int64)
        swa_phys = torch.tensor([1, 2, 0], dtype=torch.int64)

        layer = types.SimpleNamespace(layer_id=0)
        pool.set_kv_buffer(
            layer,
            _loc_info(rebound_loc, swa_phys),
            torch.zeros(3, 4, 8),
            torch.zeros(3, 4, 8),
        )

        self.assertEqual(len(pool.full_kv_pool.calls), 1)
        forwarded, kwargs = pool.full_kv_pool.calls[0]
        self.assertIs(forwarded, rebound_loc)
        self.assertNotIn("already_physical", kwargs)

    def test_swa_layer_writes_its_window_loc(self):
        pool = self._make_bare_pool()
        virtual_loc = torch.tensor([10, 11, 12], dtype=torch.int64)
        swa_phys = torch.tensor([1, 2, 0], dtype=torch.int64)

        layer = types.SimpleNamespace(layer_id=1)  # SWA layer
        pool.set_kv_buffer(
            layer,
            _loc_info(virtual_loc, swa_phys),
            torch.zeros(3, 4, 8),
            torch.zeros(3, 4, 8),
        )

        self.assertEqual(len(pool.swa_kv_pool.calls), 1)
        forwarded, kwargs = pool.swa_kv_pool.calls[0]
        # SWA write rides the backend slot: forward the swa-physical loc directly.
        self.assertIs(forwarded, swa_phys)
        self.assertNotIn("already_physical", kwargs)
        # Full pool untouched for an SWA layer.
        self.assertEqual(len(pool.full_kv_pool.calls), 0)

    def test_swa_layer_requires_its_window_loc(self):
        pool = self._make_bare_pool()
        virtual_loc = torch.tensor([10, 11, 12], dtype=torch.int64)

        layer = types.SimpleNamespace(layer_id=1)  # SWA layer
        # No window loc bundled -> the write-loc contract is violated; must assert
        # rather than silently writing wrong (un-translated) locations.
        with self.assertRaises(AssertionError):
            pool.set_kv_buffer(
                layer,
                _loc_info(virtual_loc, None),
                torch.zeros(3, 4, 8),
                torch.zeros(3, 4, 8),
            )


class TestUnifiedSWATombstoneClamp(unittest.TestCase):
    """A window band's translation (its id space's write) must clamp
    tombstoned ids to the reserved padding sink (0).

    A token whose swa page was freed carries -1 in `virtual_to_physical`, and a
    negative id makes a captured graph store at a negative offset from the
    buffer base.
    """

    def _make_bare_band(self, page_size, v2p):
        from sglang.srt.mem_cache.kv.alloc.id_space import UnitIds

        # A real unit record (not a stand-in): the translation reads its v2p
        # table. `unit_tokens` is the physical rows per page, the widened page
        # at dcp_size == 1, which is what this fixture is.
        ids = UnitIds(
            num_virtual_ids=int(v2p.numel()) - 1,
            num_physical_units=int(v2p.numel()) - 1,
            unit_tokens=page_size,
            shards_under_dcp=False,
            device="cpu",
        )
        ids.virtual_to_physical = v2p
        return types.SimpleNamespace(ids=ids)

    def test_tombstoned_id_lands_on_sink(self):
        for ps in (1, 4):
            v2p = torch.tensor([0, -1, 2], dtype=torch.int64)
            band = self._make_bare_band(ps, v2p)
            # Virtual ids covering the tombstoned page (index 1) and a live one.
            kv_indices = torch.tensor([0, ps, 2 * ps], dtype=torch.int64)
            out = band.ids.translate(kv_indices)
            self.assertEqual(out.dtype, torch.int64)
            self.assertTrue(
                bool((out >= 0).all().item()),
                f"tombstoned swa id stayed negative at page_size={ps}: {out}",
            )
            self.assertEqual(int(out[1].item()), 0)


class TestHybridLinearFullLocRouting(unittest.TestCase):
    """`HybridLinearKVPool.set_kv_buffer` writes the full-physical `full_loc`
    when present (unified memory pool), else the already-physical `loc` (static
    pool) -- the same rule on the MHA and MLA branches."""

    def _make_bare_pool(self, use_mla):
        from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool

        pool = object.__new__(HybridLinearKVPool)
        pool.full_kv_pool = _RecordingPool()
        pool.use_mla = use_mla
        pool.full_attention_layer_id_mapping = {0: 0}
        return pool

    def test_writes_full_loc_from_write_loc(self):
        for use_mla in (False, True):
            for has_full_loc in (True, False):
                with self.subTest(use_mla=use_mla, has_full_loc=has_full_loc):
                    pool = self._make_bare_pool(use_mla)
                    loc = torch.tensor([7, 8, 9], dtype=torch.int64)
                    full_phys = (
                        torch.tensor([2, 3, 4], dtype=torch.int64)
                        if has_full_loc
                        else None
                    )

                    layer = types.SimpleNamespace(layer_id=0)
                    pool.set_kv_buffer(
                        layer,
                        _loc_info(loc, full_phys=full_phys),
                        torch.zeros(3, 4, 8),
                        None if use_mla else torch.zeros(3, 4, 8),
                    )

                    self.assertEqual(len(pool.full_kv_pool.calls), 1)
                    forwarded, kwargs = pool.full_kv_pool.calls[0]
                    if has_full_loc:
                        self.assertIs(forwarded, full_phys)
                        self.assertIsNot(forwarded, loc)
                    else:
                        # Static (non-shared) pool: no full_loc bundled; `loc`
                        # is already physical, so write it directly.
                        self.assertIs(forwarded, loc)
                    self.assertNotIn("already_physical", kwargs)

    def test_forwards_the_physical_mark(self):
        # The sub-pool decides on the mark, so the composite must pass it
        # through unchanged either way.
        for physical in (True, False):
            pool = self._make_bare_pool(use_mla=False)
            pool.set_kv_buffer(
                types.SimpleNamespace(layer_id=0),
                _loc_info(
                    torch.tensor([1, 2]),
                    full_phys=torch.tensor([5, 6]),
                    physical=physical,
                ),
                torch.zeros(2, 4, 8),
                torch.zeros(2, 4, 8),
            )
            self.assertEqual(pool.full_kv_pool.physical, [physical])


class _RecordingMLAPool(_RecordingPool):
    """Also records the model-level MLA write entry point."""

    def __init__(self):
        super().__init__()
        self.mla_set_calls = []

    def set_mla_kv_buffer(
        self, layer, loc, cache_k_nope, cache_k_rope, layer_id_override=None
    ):
        self.mla_set_calls.append(loc)


class TestHybridLinearMLARouting(CustomTestCase):
    """MLA-side door contract of `HybridLinearKVPool`: `set_mla_kv_buffer`
    forwards `loc` untouched -- writes are physical since the ForwardBatch
    rebind."""

    def _make_bare_pool(self):
        from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool

        pool = object.__new__(HybridLinearKVPool)
        pool.full_kv_pool = _RecordingMLAPool()
        pool.use_mla = True
        pool.full_attention_layer_id_mapping = {0: 0}
        return pool

    def test_set_mla_kv_buffer_door_never_translates(self):
        """The translate happens exactly once, in the iteration's plan
        (`IterationIds`); a door that translated again would double-translate
        every unified MLA write."""
        pool = self._make_bare_pool()
        loc = torch.tensor([107, 108, 109], dtype=torch.int64)
        layer = types.SimpleNamespace(layer_id=0)

        pool.set_mla_kv_buffer(layer, loc, torch.zeros(3, 1, 6), torch.zeros(3, 1, 2))

        self.assertEqual(len(pool.full_kv_pool.mla_set_calls), 1)
        self.assertIs(pool.full_kv_pool.mla_set_calls[0], loc)

    def test_get_mla_kv_buffer_waits_before_layer_remap(self):
        pool = self._make_bare_pool()
        pool.start_layer = 4
        pool.full_attention_layer_id_mapping = {6: 0}
        calls = []
        pool.layer_transfer_counter = types.SimpleNamespace(
            wait_until=lambda layer_id: calls.append(("wait", layer_id))
        )

        def read(layer, loc, dst_dtype=None, layer_id_override=None):
            calls.append(("read", layer_id_override))

        pool.full_kv_pool.get_mla_kv_buffer = read
        layer = types.SimpleNamespace(layer_id=6)
        pool.get_mla_kv_buffer(layer, None)
        self.assertEqual(calls, [("wait", 2), ("read", 0)])


class TestMlaWriteDoorsUnderDcp(unittest.TestCase):
    """Which MLA write door is DCP-aware, and which refuses.

    `set_mla_kv_buffer` resolves the owner rule inside its kernel, so it owns
    the DCP write. `set_kv_buffer` (the combined latent+rope row) cannot: the
    two backends that could reach it disagree on the loc space -- flashinfer's
    `k_rope is None` branch passes a WIDENED loc, the Triton backend one it
    already collapsed -- so there is no single correct translation and refusing
    is the contract."""

    def setUp(self):
        # `set_kv_buffer` asks the parallel context whether DCP is in play, and
        # that is a value the configuration decides at publish -- so a case
        # here states its topology the way a process does, by publishing one.
        from sglang.srt.runtime_context import publish, reset_context
        from sglang.srt.server_args import ServerArgs

        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="test")

    def _bare_mla_pool(self):
        from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool

        pool = object.__new__(MLATokenToKVPool)
        pool.size = 64
        pool.page_size = 1
        pool.start_layer = 0
        pool.dtype = torch.float16
        pool.store_dtype = torch.float16
        pool.dsa_kv_cache_store_fp8 = False
        pool.kv_buffer = [torch.zeros((65, 1, 8), dtype=torch.float16)]
        return pool

    def test_set_kv_buffer_refuses_under_dcp(self):
        from sglang.srt.runtime_context import get_parallel

        pool = self._bare_mla_pool()
        layer = types.SimpleNamespace(layer_id=0)
        loc = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
        cache_k = torch.ones((4, 1, 8), dtype=torch.float16)

        with get_parallel().override(
            dcp_enabled=True, attn_dcp_size=2, attn_dcp_rank=1
        ):
            with self.assertRaises(AssertionError) as cm:
                pool.set_kv_buffer(layer, _loc_info(loc), cache_k, None)
        self.assertIn("set_mla_kv_buffer", str(cm.exception))
        # Nothing was written on the way to refusing.
        self.assertTrue(bool((pool.kv_buffer[0] == 0).all()))

    def test_set_kv_buffer_still_writes_without_dcp(self):
        pool = self._bare_mla_pool()
        layer = types.SimpleNamespace(layer_id=0)
        loc = torch.tensor([3, 5], dtype=torch.int64)
        cache_k = torch.ones((2, 1, 8), dtype=torch.float16)

        pool.set_kv_buffer(layer, _loc_info(loc), cache_k, None)

        self.assertTrue(bool((pool.kv_buffer[0][3] == 1).all()))
        self.assertTrue(bool((pool.kv_buffer[0][5] == 1).all()))
        self.assertTrue(bool((pool.kv_buffer[0][4] == 0).all()))


if __name__ == "__main__":
    unittest.main()
