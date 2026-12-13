"""Two TP ranks restore layer-major latent pages from L3, each its own bytes.

A unified MLA sub-pool on layer-major pages keeps the same latents on every
TP rank, so L3 may keep one copy of a page for all of them, but only when
every row of the page is the same on every rank (`rank_replicated`). This
case puts a test-only part beside the latents and stamps it differently on
each of the two ranks of TP 2 (DCP 1; both ranks in one process, as in
`test_hicache_storage_identity.py`), on a prefix that crosses a page
boundary. Each rank backs the pages up from the device to its host pool and
on to the file backend, as the cache controller does: the controller's
storage config decides whether the rank writes and the key its pages are
filed under. Then each rank starts over, with empty device and host pools,
finds the prefix in L3, reads it back through its host pool and compares the
bytes it restored: the latents both ranks share and the auxiliary bytes it
alone wrote. Latent pages alone are filed once for both ranks, by rank 0.
Whichever way a backend is attached, the attach boundary refuses any one
not qualified for layer-major pages before a storage worker starts.
"""

import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers.cache_controller import storage_model_name
from sglang.srt.mem_cache.hicache_storage import HiCacheFile
from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler as hpa
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
from sglang.srt.mem_cache.kv.decl import (
    MHAGeometry,
    MLAGeometry,
    RowFamily,
    RowGeometry,
    kv_layer_decls,
    token_parts,
)
from sglang.srt.mem_cache.kv.layout.base import HostPoolOptions
from sglang.srt.mem_cache.kv.plan import plan_kv_storage
from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
from sglang.srt.mem_cache.pool_host.base import host_memory_budget_scope
from sglang.srt.mem_cache.pool_host.unified import UnifiedPageEnvelopeHostPool
from sglang.srt.mem_cache.storage.backend_factory import StorageBackendFactory
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.unified_allocator_fixtures import (
    build_declared_bundle,
    setup_allocator_context,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_PAGE = 4
_LAYERS = (0, 1)
# The restored prefix: physical pages 1 and 2 (page 0 is the padding sink).
_PAGES = 2
_DEVICE_IDS = torch.arange(_PAGE, _PAGE * (1 + _PAGES))
_KEYS = [f"page{i}" for i in range(_PAGES)]
_LATENT = MLAGeometry(
    kv_lora_rank=16, qk_rope_head_dim=8, kv_cache_dtype=torch.bfloat16
)
_AUX = RowGeometry(family=RowFamily(name="aux", row_shape=(8,), dtype=torch.uint8))


def _latents():
    """Per layer, the prefix's latent rows, the same on every rank."""
    shape = (_PAGES, _PAGE, 1, 24)
    return [
        (torch.arange(24 * _PAGES * _PAGE) % 97 + 7 * layer)
        .to(torch.bfloat16)
        .view(shape)
        for layer in range(len(_LAYERS))
    ]


def _aux(rank):
    """The prefix's auxiliary rows on ``rank``, unlike the other rank's."""
    return (
        (torch.arange(8 * _PAGES * _PAGE) % 50 + 100 * rank + 1)
        .to(torch.uint8)
        .view(_PAGES, _PAGE, 8)
    )


class _Rank:
    """One TP rank's unified MLA storage, on layer-major pages unless
    ``layer_major`` is False, its host pool of page envelopes and the
    controller that files them in L3."""

    def __init__(self, *, aux, layer_major=True):
        decls = kv_layer_decls(full_layer_ids=_LAYERS, full_geometry=_LATENT)
        plan = plan_kv_storage(
            decls,
            page_size=_PAGE,
            layer_major={"full"} if layer_major else (),
            parts=token_parts(decls, name="aux", geometry=_AUX) if aux else (),
        )
        sized = size_plan(
            plan,
            KVSizingInputs(
                full_tokens=8 * _PAGE,
                state_slots=0,
                max_running_requests=1,
                context_len=64,
                req_to_token_row_width=64,
                alignment=1,
            ),
        )
        self.storage = build_kv_storage(
            plan,
            sized,
            UnifiedBuildContext(
                device="cpu",
                start_layer=0,
                end_layer=len(_LAYERS),
                enable_memory_saver=False,
                need_sort=False,
                max_num_reqs=1,
            ),
        )
        self.aux = aux
        self.view = self.storage.view("full")
        with host_memory_budget_scope(1 << 30):
            self.host = self.storage.host_layout("full").build(
                HostPoolOptions(
                    ratio=1,
                    size=0,
                    page_size=_PAGE,
                    layout="page_first",
                    allocator_type="default",
                    pool_label="full",
                    pin_memory=False,
                )
            )
        # The L3 namespace of the plan's unit layouts, as the assembler gives
        # it to the owner's host pool (`build_unified_host_stack`).
        self.host.storage_format_tag = self.storage.storage_format_tag()
        with patch("sglang.srt.managers.cache_controller.LayerDoneCounter"):
            self.controller = HybridCacheController(
                token_to_kv_pool_allocator=self.storage.allocator,
                mem_pool_host=SimpleNamespace(
                    layout="page_first",
                    anchor_entry=SimpleNamespace(host_pool=self.host),
                    entry_map={},
                    entries=[],
                ),
                page_size=_PAGE,
                tp_group=None,
                load_cache_event=threading.Event(),
                kv_storage=self.storage,
            )

    def file_l3(self, rank, directory):
        """The file backend, under the storage config the controller derives
        for ``rank`` of TP 2."""
        with get_parallel().override(
            tp_rank=rank,
            tp_size=2,
            attn_tp_rank=rank,
            attn_tp_size=2,
            moe_tp_rank=rank,
            moe_tp_size=2,
            pp_rank=0,
        ):
            self.controller.storage_config = self.controller._generate_storage_config(
                "lm-mla"
            )
            self.controller.storage_backend = HiCacheFile(
                self.controller.storage_config, file_path=directory
            )

    def stamp(self, rank):
        for layer, rows in enumerate(_latents()):
            self.view.get_paged_key_buffer(layer)[1 : 1 + _PAGES] = rows
        if self.aux:
            self.storage.part_rows("full", "aux")[1 : 1 + _PAGES] = _aux(rank)

    def persist(self):
        """Device to host, then host to L3 unless another rank writes."""
        host_ids = self.host.alloc(_PAGE * _PAGES)
        self.host.backup_from_device_all_layer(
            self.view, host_ids, _DEVICE_IDS, "kernel"
        )
        if self.controller.backup_skip:
            return False
        assert self.controller._generic_page_set(_KEYS, host_ids)
        return True

    def restore(self):
        """The L3 hit, then L3 to host and host to device."""
        hit = self.controller.storage_backend.batch_exists(_KEYS)
        host_ids = self.host.alloc(_PAGE * _PAGES)
        read = self.controller._generic_page_get(
            SimpleNamespace(request_id="cold", is_terminated=lambda: False),
            _KEYS,
            host_ids,
        )
        self.host.load_to_device_per_layer(
            self.view, host_ids, _DEVICE_IDS, 0, "kernel"
        )
        return hit, read

    def latents(self):
        return [
            self.view.get_paged_key_buffer(layer)[1 : 1 + _PAGES].clone()
            for layer in range(len(_LAYERS))
        ]

    def aux_rows(self):
        return self.storage.part_rows("full", "aux")[1 : 1 + _PAGES].clone()


class TestTwoRanksRestoreLayerMajorLatentPages(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        setup_allocator_context()

    def _cold_restore(self, directory, *, aux):
        """Both ranks persist the prefix, then each restarts and restores
        it; per rank, whether it wrote, its storage config and what it
        restored."""
        written = {}
        configs = {}
        for rank in (0, 1):
            first = _Rank(aux=aux)
            first.file_l3(rank, directory)
            self.assertIsInstance(first.host, UnifiedPageEnvelopeHostPool)
            first.stamp(rank)
            written[rank] = first.persist()
            configs[rank] = first.controller.storage_config
        restored = {}
        for rank in (0, 1):
            cold = _Rank(aux=aux)
            cold.file_l3(rank, directory)
            hit, read = cold.restore()
            restored[rank] = (
                hit,
                read,
                cold.latents(),
                cold.aux_rows() if aux else None,
            )
        return written, configs, restored

    def test_each_rank_restores_its_own_auxiliary_bytes(self):
        """Beside an auxiliary part a page is not the same on both ranks, so
        each rank writes its pages under its own key and reads its own back:
        rank 1 never gets rank 0's bytes, and both get the latents."""
        with tempfile.TemporaryDirectory() as directory:
            written, configs, restored = self._cold_restore(directory, aux=True)
        self.assertEqual(written, {0: True, 1: True})
        for rank in (0, 1):
            with self.subTest(rank=rank):
                config = configs[rank]
                self.assertFalse(config.is_rank_replicated)
                self.assertIn("ul1-", config.model_name)
                hit, read, latents, aux = restored[rank]
                self.assertEqual((hit, read), (_PAGES, _PAGES))
                for want, got in zip(_latents(), latents):
                    torch.testing.assert_close(got, want, rtol=0, atol=0)
                torch.testing.assert_close(aux, _aux(rank), rtol=0, atol=0)
                self.assertFalse(torch.equal(aux, _aux(1 - rank)))

    def test_latent_pages_are_filed_once_for_both_ranks(self):
        """Latent pages alone are the same on both ranks: rank 0 writes them
        under a key without the rank, and rank 1 restores them from it."""
        with tempfile.TemporaryDirectory() as directory:
            written, configs, restored = self._cold_restore(directory, aux=False)
        self.assertEqual(written, {0: True, 1: False})
        for rank in (0, 1):
            with self.subTest(rank=rank):
                self.assertTrue(configs[rank].is_rank_replicated)
                hit, read, latents, _ = restored[rank]
                self.assertEqual((hit, read), (_PAGES, _PAGES))
                for want, got in zip(_latents(), latents):
                    torch.testing.assert_close(got, want, rtol=0, atol=0)


class TestTheAttachBoundaryQualifiesTheBackend(unittest.TestCase):
    """The startup attach and a runtime one (`PUT /hicache/storage-backend`)
    both reach `attach_storage_backend`, which asks the plan whether the
    backend may keep its pages before any storage worker starts. Layer-major
    pages narrow the backends to file; token-major ones keep every backend
    that stores page envelopes."""

    @classmethod
    def setUpClass(cls):
        setup_allocator_context()

    def test_an_unqualified_backend_is_refused_before_any_worker(self):
        rank = _Rank(aux=False)
        with (
            patch.object(StorageBackendFactory, "create_backend") as create,
            self.assertRaisesRegex(
                ValueError,
                "'mori' cannot keep these pages: only file is qualified for "
                "layer-major pages",
            ),
        ):
            rank.controller.attach_storage_backend(storage_backend="mori")
        create.assert_not_called()
        self.assertFalse(rank.controller.enable_storage)
        self.assertIsNone(rank.storage.l3_backend_refusal("file"))

    def test_token_major_pages_keep_every_envelope_backend(self):
        """The plan admits file and mori for token-major pages, and the
        controller takes mori on to its backend factory."""
        token_major = _Rank(aux=False, layer_major=False)
        for backend in ("file", "mori"):
            with self.subTest(backend=backend):
                self.assertIsNone(token_major.storage.l3_backend_refusal(backend))
        with (
            get_parallel().override(
                tp_rank=0,
                tp_size=1,
                attn_tp_rank=0,
                attn_tp_size=1,
                moe_tp_rank=0,
                moe_tp_size=1,
                pp_rank=0,
            ),
            patch.object(
                StorageBackendFactory, "create_backend", side_effect=_ReachedBackend
            ) as create,
            self.assertRaises(_ReachedBackend),
        ):
            token_major.controller.attach_storage_backend(storage_backend="mori")
        self.assertEqual(create.call_args.args[0], "mori")


class _ReachedBackend(Exception):
    """Raised in place of creating a storage backend."""


class TestTheL3NamespaceOfLayerMajorPages(unittest.TestCase):
    """The name a unified stack's controller files pages under comes from the
    tag of its anchor host pool, which the assembler takes from the plan
    (`build_unified_host_stack`). gpt-oss-20b's pages are the same size laid
    out either way, so only that name keeps a store written under one layout
    from being read under the other."""

    @classmethod
    def setUpClass(cls):
        setup_allocator_context()

    def _stack(self, *, layer_major):
        """gpt-oss-20b's KV at TP 1, 2 full and 2 window layers, 64 tokens a
        page; its host stack as the assembler builds it, and its storage."""
        geometry = MHAGeometry(
            head_num=8, head_dim=64, v_head_dim=64, kv_cache_dtype=torch.bfloat16
        )
        decls = kv_layer_decls(
            full_layer_ids=(1, 3),
            full_geometry=geometry,
            window_layer_ids=(0, 2),
            window_geometry=geometry,
            window=128,
        )
        storage = build_declared_bundle(
            decls,
            page_size=64,
            full_tokens=4 * 64,
            window_tokens=4 * 64,
            layer_major={"full", "window_128"} if layer_major else frozenset(),
        ).token_to_kv_pool_allocator.storage
        memory = SimpleNamespace(
            hicache_ratio=2.0,
            hicache_size=0,
            hicache_mem_layout="page_first",
            hicache_storage_backend=None,
            hicache_write_policy="write_through",
            hicache_io_backend="kernel",
            hicache_host_memory_mode="default",
        )
        params = SimpleNamespace(
            token_to_kv_pool_allocator=storage.allocator,
            req_to_token_pool=None,
            page_size=64,
            tp_cache_group=None,
            attn_cp_cache_group=None,
            attn_tp_cache_group=None,
            pp_cache_group=None,
            mtp_draft_device_pools=(),
            mtp_draft_mamba_pools=(),
        )
        pair = UnifiedPageEnvelopeHostPool.build_hybrid_swa_pool_pair
        with (
            patch.object(hpa, "get_memory", return_value=memory),
            patch.object(hpa, "_get_allocator_type", return_value="default"),
            # Host memory here is not pinned: no device to pin it for.
            patch.object(
                hpa.UnifiedPageEnvelopeHostPool,
                "build_hybrid_swa_pool_pair",
                side_effect=lambda **kwargs: pair(**kwargs, pin_memory=False),
            ),
            patch.object(hpa.HybridCacheController, "__init__", return_value=None),
            host_memory_budget_scope(1 << 30),
        ):
            result = hpa.build_unified_host_stack(
                storage=storage,
                params=params,
                cache=None,
                load_cache_event=None,
                storage_backend=None,
            )
        return storage, result.host_pool_group

    def test_layer_major_pages_are_filed_apart_from_token_major_ones(self):
        names = {}
        for layer_major in (False, True):
            with self.subTest(layer_major=layer_major):
                storage, group = self._stack(layer_major=layer_major)
                anchor, window = (entry.host_pool for entry in group.entries)
                self.assertIsInstance(anchor, UnifiedPageEnvelopeHostPool)
                # The full and window ends pair into one host backing.
                self.assertIs(
                    anchor.shared_allocation_domain, window.shared_allocation_domain
                )
                name = storage_model_name("openai/gpt-oss-20b", anchor, torch.bfloat16)
                tag = storage.storage_format_tag()
                if layer_major:
                    self.assertTrue(tag.startswith("ul1-"), tag)
                    self.assertIn(tag, name)
                else:
                    self.assertIsNone(tag)
                    self.assertIn("unified-token-major", name)
                names[layer_major] = (name, anchor.item_bytes)
        self.assertEqual(names[False][1], names[True][1])
        self.assertNotEqual(names[False][0], names[True][0])


if __name__ == "__main__":
    unittest.main()
