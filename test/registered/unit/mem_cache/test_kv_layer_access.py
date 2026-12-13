"""A layer's reads and writes through its router's `KVLayer` address the storage, and
write at the ids, that the pool's own per-layer methods do: a plain pool's, the static
window composite's (full and window sides) and the hybrid-linear composite's. The
router's window predicates keep apart the cases backends used to tell apart by pool
class, and a backend learns a stage's row layout from its routed views."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.layers.attention.wave_backend import _require_flat_kv_rows
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    KVWriteLoc,
    MHATokenToKVPool,
    MLATokenToKVPool,
)
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.runtime_context import get_parallel
from sglang.srt.speculative.frozen_kv_mtp_utils import target_kv_pool_view
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kits.attention_unittest.pool_layouts import PlacedMHATokenToKVPool
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import (
    UnifiedGeometry,
    build_unified_bundle,
    setup_allocator_context,
)

register_cuda_ci(est_time=12, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=20, stage="base-b", runner_config="1-gpu-small-amd")

_DEV = "cuda"
_SWA = IdSpaceKind.SLIDING_WINDOW


def _plain_pool():
    return MHATokenToKVPool(
        size=32,
        page_size=1,
        dtype=torch.bfloat16,
        head_num=2,
        head_dim=8,
        layer_num=4,
        device=_DEV,
        enable_memory_saver=False,
    )


def _swa_pool(swa_ids=(0, 2), full_ids=(1, 3)):
    return SWAKVPool(
        size=32,
        size_swa=16,
        page_size=1,
        dtype=torch.bfloat16,
        head_num=2,
        head_dim=8,
        swa_attention_layer_ids=list(swa_ids),
        full_attention_layer_ids=list(full_ids),
        device=_DEV,
    )


def _hybrid_linear_pool(**kwargs):
    return HybridLinearKVPool(
        size=32,
        dtype=torch.bfloat16,
        page_size=1,
        head_num=2,
        head_dim=8,
        full_attention_layer_ids=[1, 3],
        device=_DEV,
        mamba_pool=None,
        **kwargs,
    )


_POOLS = {
    "plain": (_plain_pool, (0, 1, 2, 3)),
    "swa": (_swa_pool, (0, 1, 2, 3)),
    "hybrid_linear": (_hybrid_linear_pool, (1, 3)),
}


def _write_loc():
    # Different full and window ids, so a write at the wrong side's ids shows.
    loc = torch.tensor([3, 7, 11], device=_DEV)
    return KVWriteLoc(
        loc,
        window_locs={SWAKVPool.WINDOW_SUB_POOL: torch.tensor([2, 5, 9], device=_DEV)},
    )


class TestKVLayerAccess(CustomTestCase):
    def test_reads_address_what_the_pool_reads(self):
        for name, (make, layer_ids) in _POOLS.items():
            pool = make()
            self.assertEqual(pool.layer_router.layer_ids(), layer_ids, name)
            for layer_id in layer_ids:
                with self.subTest(pool=name, layer_id=layer_id):
                    kv = pool.layer_router.read(layer_id)
                    self.assertEqual(
                        kv.key().data_ptr(), pool.get_key_buffer(layer_id).data_ptr()
                    )
                    self.assertEqual(
                        kv.value().data_ptr(),
                        pool.get_value_buffer(layer_id).data_ptr(),
                    )
                    self.assertEqual(
                        [t.data_ptr() for t in kv.kv()],
                        [t.data_ptr() for t in pool.get_kv_buffer(layer_id)],
                    )
                    # Flat rows stay flat: the Triton kernels take their flat path.
                    for rows, flat in zip(kv.kv_rows(), kv.kv()):
                        self.assertEqual(rows.dim(), 3)
                        self.assertEqual(rows.data_ptr(), flat.data_ptr())
            self.assertFalse(pool.layer_router.paged_kv_only, name)

    def test_a_layout_without_flat_rows_is_read_by_page(self):
        pool = PlacedMHATokenToKVPool(
            pool_layout="layer_major",
            size=32,
            page_size=4,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=8,
            layer_num=2,
            device=_DEV,
            enable_memory_saver=False,
        )
        self.assertTrue(pool.layer_router.paged_kv_only)
        for layer_id in (0, 1):
            k_rows, v_rows = pool.layer_router.read(layer_id).kv_rows()
            self.assertEqual(k_rows.shape, (9, 4, 2, 8))
            self.assertEqual(
                (k_rows.data_ptr(), v_rows.data_ptr()),
                (
                    pool.get_paged_key_buffer(layer_id).data_ptr(),
                    pool.get_paged_value_buffer(layer_id).data_ptr(),
                ),
            )
        with self.assertRaises(RuntimeError):
            pool.layer_router.read(0).key()

    def test_a_unified_layer_major_pool_is_read_and_written_by_page(self):
        """Unified pages laid out layer by layer: every layer, full and
        window, MHA and MLA, reaches readers by page through `kv_rows` and a
        flat getter raises; a write through its router (the owner's ids for a
        full layer, the window's own for a window layer) lands on the rows
        `kv_rows` reads; and the router reports rows a slot-addressed writer
        cannot take, so the fused RoPE store declines."""
        setup_allocator_context()
        page = 4
        loc = torch.tensor([5, 9, 14], device=_DEV)
        window_loc = torch.tensor([6, 7, 13], device=_DEV)
        swa = build_unified_bundle(
            UnifiedGeometry(
                chain="swa",
                full_layer_ids=(0, 1),
                swa_layer_ids=(2, 3),
                head_num=2,
                swa_head_num=2,
                page_size=page,
                layer_major=True,
                device=_DEV,
            )
        )
        router = swa.token_to_kv_pool.layer_router
        self.assertTrue(router.paged_kv_only)
        self.assertFalse(router.flat_token_rows)
        window = router.sub_pool(_SWA).name
        for layer_id in (0, 1, 2, 3):
            with self.subTest(layer_id=layer_id):
                kv = router.layer(layer_id)
                with self.assertRaises(NotImplementedError):
                    kv.key()
                k = torch.randn(3, 2, 8, device=_DEV, dtype=torch.float16)
                v = torch.randn(3, 2, 8, device=_DEV, dtype=torch.float16)
                kv.store(
                    SimpleNamespace(layer_id=layer_id),
                    KVWriteLoc(loc, physical=True, window_locs={window: window_loc}),
                    k,
                    v,
                )
                ids = loc if kv.owner else window_loc
                k_rows, v_rows = router.read(layer_id).kv_rows()
                self.assertEqual(k_rows.shape[1:], (page, 2, 8))
                self.assertTrue(torch.equal(k_rows[ids // page, ids % page], k))
                self.assertTrue(torch.equal(v_rows[ids // page, ids % page], v))
        mla = build_unified_bundle(
            UnifiedGeometry(
                chain="mamba",
                full_layer_ids=(0, 1),
                state_layer_ids=(2, 3),
                mla=True,
                page_size=page,
                layer_major=True,
                device=_DEV,
            )
        )
        router = mla.token_to_kv_pool.layer_router
        self.assertTrue(router.paged_kv_only)
        for layer_id in (0, 1):
            with self.subTest(mla_layer_id=layer_id):
                kv = router.layer(layer_id)
                with self.assertRaises(NotImplementedError):
                    kv.value()
                nope = torch.randn(3, 1, 16, device=_DEV, dtype=torch.float16)
                rope = torch.randn(3, 1, 8, device=_DEV, dtype=torch.float16)
                layer = SimpleNamespace(layer_id=layer_id)
                kv.store_mla(layer, KVWriteLoc(loc, physical=True), nope, rope)
                latents, values = router.read(layer_id).kv_rows()
                self.assertEqual(values.data_ptr(), latents.data_ptr())
                self.assertEqual(values.stride()[:2], latents.stride()[:2])
                self.assertTrue(torch.equal(values[loc // page, loc % page], nope))
                got_nope, got_rope = kv.read_mla(layer, loc)
                self.assertTrue(torch.equal(got_nope, nope))
                self.assertTrue(torch.equal(got_rope, rope))

    def test_a_head_major_pool_is_read_by_token_rows(self):
        pool = MHATokenToKVPool(
            size=32,
            page_size=4,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=8,
            layer_num=1,
            device=_DEV,
            enable_memory_saver=False,
            kv_cache_layout="hnd",
        )
        kv = pool.layer_router.read(0)
        hnd = kv.key()
        self.assertEqual(hnd.shape, (9, 2, 4, 8))
        k_rows, _ = kv.kv_rows()
        self.assertEqual(k_rows.shape, (9, 4, 2, 8))
        # Token 6, head 1 sits where the head-major page keeps it.
        self.assertEqual(k_rows[1, 2, 1].data_ptr(), hnd[1, 1, 2].data_ptr())

    def test_wave_asks_a_stage_views_for_their_layout(self):
        """Regression: wave probed get_key_buffer(0), a global layer id. On a
        pipeline stage whose layers start at 8 that indexed the stage's buffers at
        -8, and a view that gives its rows only by page has no flat getter."""
        stage = dict(
            size=28,
            page_size=4,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=8,
            layer_num=4,
            start_layer=8,
            device=_DEV,
            enable_memory_saver=False,
        )
        _require_flat_kv_rows(MHATokenToKVPool(**stage).layer_router)
        refused = {
            "hnd": MHATokenToKVPool(kv_cache_layout="hnd", **stage),
            # Its flat getter raises RuntimeError.
            "paged_kv_only": PlacedMHATokenToKVPool(pool_layout="layer_major", **stage),
        }
        for layout, pool in refused.items():
            message = rf"\({type(pool).__name__}\) .* in layout '{layout}'"
            with (
                self.subTest(layout=layout),
                self.assertRaisesRegex(NotImplementedError, message),
            ):
                _require_flat_kv_rows(pool.layer_router)

    def test_writes_land_where_the_pool_writes(self):
        torch.manual_seed(0)
        for name, (make, layer_ids) in _POOLS.items():
            via_pool, via_layer = make(), make()
            for layer_id in layer_ids:
                with self.subTest(pool=name, layer_id=layer_id):
                    layer = SimpleNamespace(layer_id=layer_id)
                    k = torch.randn(3, 2, 8, device=_DEV, dtype=torch.bfloat16)
                    v = torch.randn(3, 2, 8, device=_DEV, dtype=torch.bfloat16)
                    via_pool.set_kv_buffer(layer, _write_loc(), k, v)
                    via_layer.layer_router.layer(layer_id).store(
                        layer, _write_loc(), k, v
                    )
                    for got, want in zip(
                        via_layer.get_kv_buffer(layer_id),
                        via_pool.get_kv_buffer(layer_id),
                    ):
                        self.assertTrue(torch.equal(got, want))

    def test_mla_writes_use_each_sub_pools_locations(self):
        """MLA writes must reach the window or owner slots selected for the layer,
        even when generic, window and explicit owner locations all differ."""
        kwargs = dict(
            page_size=1,
            device=_DEV,
            enable_memory_saver=False,
            kv_lora_rank=4,
            qk_rope_head_dim=2,
        )
        with get_parallel().override(
            dcp_enabled=False, attn_dcp_size=1, attn_dcp_rank=0
        ):
            pool = SWAKVPool(
                size=32,
                size_swa=16,
                page_size=1,
                dtype=torch.bfloat16,
                head_num=1,
                head_dim=6,
                swa_attention_layer_ids=[0, 2],
                full_attention_layer_ids=[1, 3],
                device=_DEV,
                full_kv_pool_class=MLATokenToKVPool,
                swa_kv_pool_class=MLATokenToKVPool,
                full_kv_pool_kwargs=kwargs,
                swa_kv_pool_kwargs=kwargs,
            )
            loc = torch.tensor([11], device=_DEV)
            window_loc = torch.tensor([2], device=_DEV)
            owner_loc = torch.tensor([7], device=_DEV)
            for full_loc in (None, owner_loc):
                for layer_id in (0, 1, 2, 3):
                    with self.subTest(
                        layer_id=layer_id, explicit_owner=full_loc is not None
                    ):
                        kv = pool.layer_router.layer(layer_id)
                        buffer = kv.key()
                        buffer.zero_()
                        nope = torch.full((1, 1, 4), 2.0, dtype=pool.dtype, device=_DEV)
                        rope = torch.full((1, 1, 2), 3.0, dtype=pool.dtype, device=_DEV)
                        layer = SimpleNamespace(layer_id=layer_id)
                        kv.store_mla(
                            layer,
                            KVWriteLoc(
                                loc,
                                full_loc=full_loc,
                                window_locs={SWAKVPool.WINDOW_SUB_POOL: window_loc},
                            ),
                            nope,
                            rope,
                        )
                        expected = torch.zeros_like(buffer)
                        slot = (
                            2 if layer_id in (0, 2) else (11 if full_loc is None else 7)
                        )
                        expected[slot] = torch.cat((nope, rope), dim=-1)[0]
                        self.assertTrue(torch.equal(buffer, expected))
                        self.assertEqual(layer.layer_id, layer_id)

    def test_hybrid_linear_mla_reaches_its_view_without_rewriting_the_layer(self):
        """The MLA write and read address the full view's layer by its local
        index while `RadixAttention.layer_id` stays the model's layer id."""
        with get_parallel().override(
            dcp_enabled=False, attn_dcp_size=1, attn_dcp_rank=0
        ):
            pool = _hybrid_linear_pool(use_mla=True, kv_lora_rank=4, qk_rope_head_dim=2)
            layer = SimpleNamespace(layer_id=3)
            loc = torch.tensor([5], device=_DEV)
            nope = torch.full((1, 1, 4), 2.0, dtype=torch.bfloat16, device=_DEV)
            rope = torch.full((1, 1, 2), 3.0, dtype=torch.bfloat16, device=_DEV)
            pool.set_mla_kv_buffer(layer, loc, nope, rope)
            self.assertEqual(layer.layer_id, 3)
            written = pool.full_kv_pool.kv_buffer[1][5].flatten().tolist()
            self.assertEqual(written, [2.0] * 4 + [3.0] * 2)
            self.assertEqual(pool.full_kv_pool.kv_buffer[0].abs().sum().item(), 0)
            got_nope, got_rope = pool.get_mla_kv_buffer(layer, loc)
            self.assertTrue(torch.equal(got_nope, nope))
            self.assertTrue(torch.equal(got_rope, rope))

    def test_window_predicates(self):
        """A window sub-pool may exist with no layer routed to it (a full-only
        draft over a hybrid pool): `sub_pool` and `routes_to` must disagree
        there, as the pool-class check and its layer-count variant did."""
        cases = {
            "window layers": (_swa_pool(swa_ids=(0,), full_ids=(1,)), True, True),
            "no window layers": (_swa_pool(swa_ids=(), full_ids=(0,)), True, False),
            "plain": (_plain_pool(), False, False),
        }
        for name, (pool, has_window, routes_window) in cases.items():
            with self.subTest(pool=name):
                router = pool.layer_router
                self.assertEqual(router.sub_pool(_SWA) is not None, has_window)
                self.assertEqual(router.routes_to(_SWA), routes_window)
                kv = router.layer(0)
                self.assertEqual(kv.route.sub_pool == _SWA, routes_window)
        plain = cases["plain"][0].layer_router.layer(1)
        self.assertIs(plain.view, cases["plain"][0])
        self.assertEqual(plain.view_layer_id, 1)

    def test_a_composite_marks_its_owner_and_a_plain_pool_is_plain(self):
        swa = _swa_pool().layer_router
        self.assertEqual(
            {i: swa.layer(i).owner for i in (0, 1, 2, 3)},
            {0: False, 1: True, 2: False, 3: True},
        )
        self.assertFalse(any(swa.layer(i).plain for i in (0, 1, 2, 3)))
        self.assertTrue(_plain_pool().layer_router.layer(2).plain)

    def test_a_backend_follows_a_swapped_pool(self):
        # A frozen-KV MTP draft swaps its backend's pool for the target's for
        # the draft forward; the backend's per-layer reads go to the target's.
        draft, target = _plain_pool(), _plain_pool()
        backend = TritonAttnBackend.__new__(TritonAttnBackend)
        backend.token_to_kv_pool = draft
        context = SimpleNamespace(target_token_to_kv_pool=target)
        with target_kv_pool_view(None, context, backend):
            self.assertEqual(
                backend.kv_layers.read(1).key().data_ptr(),
                target.get_key_buffer(1).data_ptr(),
            )
        self.assertEqual(
            backend.kv_layers.read(1).key().data_ptr(),
            draft.get_key_buffer(1).data_ptr(),
        )


if __name__ == "__main__":
    unittest.main()
